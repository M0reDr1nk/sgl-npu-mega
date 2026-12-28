"""SGLang + NPU megakernel stack adapter.

``scripts/launch.sh`` remains the single source of truth for launch flags.  The
harness only resolves a mode, waits for readiness, and records what ran.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from ..config import Config, ConfigError
from ..schemas import ServerKey
from ..server import ServerProcess

_DISPATCH_RE = re.compile(r"Ascend MK dispatch=([a-z_]+)")
_TARGET_REPLAY_RE = re.compile(r"^replay_target_(?:verify|decode)(?:_short)?$")
_DRAFT_REPLAY_BY_MODE = {
    "mega_spec_fused_draft": "replay_draft_decode",
    "mega_spec_no_fuse_draft": "replay_draft_decode_step",
}


class SGLangStack:
    name = "sglang-megakernel"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.repo = Path(cfg.get("paths.repo", ".")).resolve()

    def modes(self) -> list[str]:
        configured = self.cfg.get("stack.modes") or {}
        if isinstance(configured, dict) and configured:
            return list(configured)
        return [
            "sglang_nospec",
            "sglang_spec",
            "mega_nospec",
            "mega_spec_sglang_draft",
            "mega_spec_fused_draft",
            "mega_spec_no_fuse_draft",
        ]

    def _launch_env(self) -> dict[str, str]:
        import os

        env = dict(os.environ)
        model = self.cfg.require("model.path")
        env.update(
            {
                "MODEL": str(model),
                "PYTHON": str(self.cfg.get("runtime.python", "python3")),
                "CANN_ENV": str(self.cfg.get("runtime.cann_env", "")),
                "SGL_NPU_MEGA": str(self.repo),
                "HOST": str(self.cfg.get("server.host", "127.0.0.1")),
                "PORT": str(self.cfg.get("server.port", 18333)),
                "STEPS": str(self.cfg.get("server.steps", 7)),
                "MEM": str(self.cfg.get("server.mem", 0.75)),
                "CONTEXT_LENGTH": str(self.cfg.get("server.context_length", 262144)),
                "ASCEND_RT_VISIBLE_DEVICES": str(
                    self.cfg.get("server.visible_devices", "0,1,2,3,4,5,6,7")
                ),
            }
        )
        return env

    def resolve_mode(self, mode: str) -> str:
        launcher = self.repo / str(self.cfg.get("stack.launcher", "scripts/launch.sh"))
        try:
            result = subprocess.run(
                ["bash", str(launcher), "--print-config", mode],
                cwd=self.repo,
                env=self._launch_env(),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ConfigError(f"cannot resolve launch mode {mode}: {exc}") from exc
        if result.returncode != 0:
            raise ConfigError(
                f"launch.sh rejected mode {mode}: {result.stderr.strip() or result.stdout.strip()}"
            )
        line = result.stdout.strip().splitlines()[-1]
        if not line.startswith("mode="):
            raise ConfigError(f"unexpected --print-config output: {line!r}")
        return line

    def start(self, key: ServerKey, run_dir: Path, cfg: Config) -> ServerProcess:
        process = ServerProcess(cfg=cfg, key=key, run_dir=run_dir)
        process.start()
        return process

    def dispatch_summary(self, server_log: Path) -> dict[str, int]:
        counts: dict[str, int] = {}
        try:
            text = server_log.read_text(errors="replace")
        except OSError:
            return counts
        marker = str(self.cfg.get("stack.mk.dispatch_marker", "Ascend MK dispatch"))
        pattern = _DISPATCH_RE
        if marker != "Ascend MK dispatch":
            pattern = re.compile(re.escape(marker) + r"=([a-z_]+)")
        for match in pattern.finditer(text):
            route = match.group(1)
            counts[route] = counts.get(route, 0) + 1
        return counts

    def mk_served(self, mode: str, counts: dict[str, int]) -> bool:
        """True when a mega mode logged the replay routes that prove MK ran."""
        if not str(mode).startswith("mega"):
            return True
        mk_routes = {
            route: count
            for route, count in counts.items()
            if count and not route.startswith("host_")
        }
        if not any(_TARGET_REPLAY_RE.match(route) for route in mk_routes):
            return False
        draft_route = _DRAFT_REPLAY_BY_MODE.get(mode)
        if draft_route and mk_routes.get(draft_route, 0) <= 0:
            return False
        return True

    def write_dispatch(self, server_log: Path, out: Path) -> dict[str, int]:
        counts = self.dispatch_summary(server_log)
        out.write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return counts


def aggregate_spec_details(details_path: Path | str) -> dict[str, Any]:
    """Aggregate SGLang ``sglext.spec_tokens_details`` from an AISBench details file.

    Weighted exactly like the server reports it:

    * ``accept_length = sum(completion_tokens) / sum(spec_verify_ct)``
    * ``accept_rate   = sum(spec_num_correct_drafts) / sum(spec_num_proposed_drafts)``

    Returns counters plus ``None`` metrics when no speculative data was found.
    """
    import json

    path = Path(details_path)
    result: dict[str, Any] = {
        "requests": 0,
        "requests_with_spec": 0,
        "completion_tokens": 0,
        "verify_ct": 0,
        "num_correct_drafts": 0,
        "num_proposed_drafts": 0,
        "accept_length": None,
        "accept_rate": None,
        "accept_length_per_request": [],
        "accept_length_stats": {},
    }
    if not path.exists():
        return result

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            result["requests"] += 1
            details = (row.get("extra_details_data") or {}).get("spec_tokens_details")
            if not details:
                continue
            entries = details if isinstance(details, list) else [details]
            entries = [item for item in entries if isinstance(item, dict)]
            if not entries:
                continue
            result["requests_with_spec"] += 1
            row_verify = 0
            for item in entries:
                verify = int(item.get("spec_verify_ct") or 0)
                correct = int(item.get("spec_num_correct_drafts") or 0)
                proposed = int(item.get("spec_num_proposed_drafts") or 0)
                if proposed <= 0 and verify > 0:
                    # The server derives proposed = verify * (draft_tokens - 1);
                    # fall back to the per-request ratio when the raw count is absent.
                    rate = float(item.get("spec_accept_rate") or 0.0)
                    proposed = int(round(correct / rate)) if rate > 0 else 0
                result["verify_ct"] += verify
                result["num_correct_drafts"] += correct
                result["num_proposed_drafts"] += proposed
                row_verify += verify
            completion = row.get("output_tokens") or row.get("usage_completion_tokens") or 0
            result["completion_tokens"] += int(completion)
            if row_verify > 0:
                result["accept_length_per_request"].append(
                    int(completion) / row_verify
                )

    if result["verify_ct"] > 0:
        result["accept_length"] = result["completion_tokens"] / result["verify_ct"]
    if result["num_proposed_drafts"] > 0:
        result["accept_rate"] = (
            result["num_correct_drafts"] / result["num_proposed_drafts"]
        )
    per_request = result["accept_length_per_request"]
    if per_request:
        mean = sum(per_request) / len(per_request)
        result["accept_length_stats"] = {
            "n": len(per_request),
            "req_avg": mean,
            "min": min(per_request),
            "max": max(per_request),
            "std": (
                sum((value - mean) ** 2 for value in per_request) / len(per_request)
            )
            ** 0.5,
        }
    return result
