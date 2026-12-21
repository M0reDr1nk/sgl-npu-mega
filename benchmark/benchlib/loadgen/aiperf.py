"""aiperf adapter: synthetic ISL/OSL, internal performance baseline, spec details."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import Config
from ..exec import run_logged
from ..metrics import dump_json, load_json, number, perf_metrics, stat_block, tool_version
from ..schemas import Point
from .base import LoadGenError


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


class AiPerfLoadGen:
    name = "aiperf"

    def command(self, cfg: Config, point: Point) -> list[str]:
        raw = point.workload
        cmd = [
            str(cfg.get("loadgen.aiperf.binary", "aiperf")),
            "profile",
            "--model",
            str(cfg.require("model.served_name")),
            "--tokenizer",
            str(cfg.require("model.tokenizer")),
            "--tokenizer-trust-remote-code",
            "--url",
            f"http://{cfg.get('server.host', '127.0.0.1')}:{cfg.get('server.port', 18333)}",
            "--endpoint-type",
            "chat",
            "--streaming",
            "--isl",
            str(raw.isl),
            "--osl",
            str(raw.osl),
            "--isl-stddev",
            "0",
            "--osl-stddev",
            "0",
            "--concurrency",
            str(point.workload.batch_size or point.server.concurrency),
            "--request-count",
            str(raw.requests),
            "--warmup-request-count",
            str(raw.warmup_requests),
            "--extra-inputs",
            "ignore_eos:true",
            "--extra-inputs",
            "return_spec_tokens_details:true",
            "--random-seed",
            str(cfg.get("loadgen.aiperf.random_seed", 42)),
            "--no-gpu-telemetry",
            "--ui",
            "simple",
            "--wait-for-model-timeout",
            "300",
        ]
        for key, value in raw.extra_inputs.items():
            cmd.extend(["--extra-inputs", f"{key}:{_fmt(value)}"])
        return cmd

    def run(self, cfg: Config, point: Point, out: Path) -> dict[str, Any]:
        raw_dir = out / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        cmd = self.command(cfg, point) + ["--output-artifact-dir", str(raw_dir)]
        code = run_logged(
            cmd,
            cwd=Path(cfg.get("paths.bench_root", ".")),
            out_dir=out,
            label="cmd",
        )
        payload = self.parse(raw_dir, point, cfg) if code == 0 else None
        if payload is None:
            payload = perf_metrics(
                tool=self.name,
                tool_version_value=tool_version(str(cfg.get("loadgen.aiperf.binary", "aiperf"))),
                reporting_scope=point.reporting_scope,
                status=f"exit_{code}",
                ttft_ms=None,
                tpot_ms=None,
                itl_ms=None,
                out_tok_s=None,
                req_latency_ms=None,
                input_tokens=None,
                output_tokens=None,
                completed=None,
                failed=None,
            )
            payload["raw"]["artifact_dir"] = str(raw_dir)
        dump_json(out / "metrics.json", payload)
        return payload

    def parse(self, raw_dir: Path, point: Point, cfg: Config) -> dict[str, Any] | None:
        profile_path = raw_dir / "profile_export_aiperf.json"
        if not profile_path.exists():
            return None
        profile = load_json(profile_path)
        if not profile:
            return None

        def metric(name: str, stat: str = "avg") -> float | None:
            return number((profile.get(name) or {}).get(stat))

        total = metric("request_count")
        completed = metric("completed_request_count")
        failed = None
        if total is not None and completed is not None:
            failed = max(0.0, total - completed)
        accept_length = metric("spec_decode_token_weighted_acceptance_length") or metric(
            "spec_decode_acceptance_length"
        )
        accept_rate = metric("spec_decode_overall_draft_acceptance_rate") or metric(
            "spec_decode_draft_acceptance_rate"
        )
        if accept_rate is not None:
            unit = (profile.get("spec_decode_overall_draft_acceptance_rate") or {}).get("unit")
            if unit == "%" or accept_rate > 1.0:
                accept_rate = accept_rate / 100.0

        errors = profile.get("error_summary") or []
        status = "ok" if profile.get("is_complete") and not errors and not failed else "error"
        payload = perf_metrics(
            tool=self.name,
            tool_version_value=str(profile.get("aiperf_version") or tool_version(str(cfg.get("loadgen.aiperf.binary", "aiperf")))),
            reporting_scope=point.reporting_scope,
            status=status,
            ttft_ms=metric("time_to_first_token"),
            tpot_ms=metric("inter_token_latency"),
            itl_ms=metric("inter_chunk_latency"),
            out_tok_s=metric("output_token_throughput"),
            req_latency_ms=metric("request_latency"),
            input_tokens=metric("total_isl"),
            output_tokens=metric("total_osl"),
            completed=completed,
            failed=failed,
            accept_length=accept_length,
            accept_rate=accept_rate,
        )
        payload["metrics"]["ttft_ms"].update(
            {
                "p50": metric("time_to_first_token", "p50"),
                "p99": metric("time_to_first_token", "p99"),
                "n": completed,
            }
        )
        payload["metrics"]["decode_tpot_ms"].update(
            {
                "p50": metric("inter_token_latency", "p50"),
                "p99": metric("inter_token_latency", "p99"),
                "n": completed,
            }
        )
        payload["metrics"]["chunk_itl_ms"].update(
            {
                "p50": metric("inter_chunk_latency", "p50"),
                "p99": metric("inter_chunk_latency", "p99"),
                "n": completed,
            }
        )
        payload["metrics"]["req_latency_ms"].update(
            {
                "p50": metric("request_latency", "p50"),
                "p99": metric("request_latency", "p99"),
            }
        )
        payload["raw"] = {
            "artifact_dir": str(raw_dir),
            "profile": str(profile_path),
            "schema_version": profile.get("schema_version"),
            "error_summary": errors,
        }
        return payload
