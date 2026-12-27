"""Server lifecycle: start one stack instance, wait for health, stop its group."""

from __future__ import annotations

import datetime as dt
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from . import devices
from .config import Config
from .schemas import ServerKey


def apply_launch_config_env(env: dict[str, str], cfg: Config) -> None:
    """Copy YAML launch switches into the environment ``scripts/launch.sh`` reads."""
    profile = cfg.get("model.profile") or cfg.get("server.model_profile")
    if profile:
        env["MODEL_PROFILE"] = str(profile)
    algorithm = cfg.get("server.speculative_algorithm")
    if algorithm:
        env["SPECULATIVE_ALGORITHM"] = str(algorithm)
    gamma = cfg.get("server.dspark_block_size")
    if gamma is not None and gamma != "":
        env["DSPARK_BLOCK_SIZE"] = str(gamma)
    extra_env = cfg.get("server.env") or {}
    if isinstance(extra_env, dict):
        for key, value in extra_env.items():
            if value is None:
                continue
            env[str(key)] = str(value)


_BOOT_SCRIPT = r"""
if [[ -n "${CANN_ENV:-}" && -f "$CANN_ENV" ]]; then
    source "$CANN_ENV" >/dev/null 2>&1 || true
fi
cd "$SGL_NPU_MEGA" || exit 1
eval "$("$PYTHON" -m bladert.env 2>/dev/null)" || true
exec bash scripts/launch.sh "$@"
"""


class ServerError(RuntimeError):
    """Raised when a server cannot reach /health or dies during startup."""


class ServerProcess:
    def __init__(
        self,
        cfg: Config,
        key: ServerKey,
        run_dir: Path,
        log: Callable[[str], None] = print,
    ):
        self.cfg = cfg
        self.key = key
        self.run_dir = run_dir
        self.repo = Path(cfg.get("paths.repo", ".")).resolve()
        self.host = str(cfg.get("server.host", "127.0.0.1"))
        self.port = int(cfg.get("server.port", 18333))
        self.log = log
        self.pid: int | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        self._log_path = run_dir / "server.log"
        self._pid_path = run_dir / "server.pid"

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def server_log(self) -> Path:
        return self._log_path

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=3) as response:
                return 200 <= response.status < 300
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def _launch_env(self) -> dict[str, str]:
        env = dict(os.environ)
        extra = self.cfg.get("server.extra_args") or []
        if isinstance(extra, str):
            extra = extra.split()
        env.update(
            {
                "MODEL": str(self.cfg.require("model.path")),
                "PYTHON": str(self.cfg.get("runtime.python", "python3")),
                "CANN_ENV": str(self.cfg.get("runtime.cann_env", "")),
                "SGL_NPU_MEGA": str(self.repo),
                "HOST": self.host,
                "PORT": str(self.port),
                "STEPS": str(self.key.steps),
                "MEM": str(self.key.mem),
                "CONTEXT_LENGTH": str(self.key.context_length),
                "ASCEND_RT_VISIBLE_DEVICES": str(
                    self.cfg.get("server.visible_devices", "0,1,2,3,4,5,6,7")
                ),
                "MAX_RUNNING_REQUESTS": str(self.key.concurrency),
                "CUDA_GRAPH_BS": self.key.graph_bs,
            }
        )
        apply_launch_config_env(env, self.cfg)
        return env

    def start(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.healthy():
            raise ServerError(
                f"a server already answers on {self.url}; stop it before starting {self.key.key}"
            )
        if bool(self.cfg.get("server.kill_stale", True)):
            devices.kill_stale_servers(self.repo, self.port, log=self.log)
        timeout = int(self.cfg.get("server.wait_cards_timeout", 7200))
        if not devices.wait_idle(
            self.repo,
            self.port,
            timeout=timeout,
            idle_hbm_mb=int(self.cfg.get("server.idle_hbm_mb", 12000)),
            samples=int(self.cfg.get("server.idle_samples", 2)),
            log=self.log,
        ):
            raise ServerError(f"cards did not become idle within {timeout}s")

        extra = self.cfg.get("server.extra_args") or []
        if isinstance(extra, str):
            extra = extra.split()
        args = ["bash", "-c", _BOOT_SCRIPT, "bench", self.key.mode, *extra]
        self.log(f"starting {self.key.key} on {self.url}")
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_path.write_bytes(b"")
        with self._log_path.open("ab") as log_file:
            self.proc = subprocess.Popen(
                args,
                cwd=self.repo,
                env=self._launch_env(),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.pid = self.proc.pid
        self._pid_path.write_text(f"{self.pid}\n", encoding="utf-8")

        load_timeout = int(self.cfg.get("server.load_timeout", 2400))
        deadline = time.monotonic() + load_timeout
        while time.monotonic() < deadline:
            if self.healthy():
                self.log(f"server ready after {int(load_timeout - (deadline - time.monotonic()))}s")
                self.write_server_json("ready")
                return
            if self.proc.poll() is not None:
                self.write_server_json("failed")
                tail = self._tail(25)
                raise ServerError(
                    f"server exited before becoming ready (rc={self.proc.returncode}):\n{tail}"
                )
            time.sleep(5)
        self.write_server_json("timeout")
        tail = self._tail(25)
        self.stop()
        raise ServerError(f"timeout after {load_timeout}s waiting for {self.url}/health:\n{tail}")

    def _tail(self, lines: int) -> str:
        try:
            content = self._log_path.read_text(errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(content[-lines:])

    def stop(self) -> None:
        pid = self.pid
        if pid is None and self._pid_path.exists():
            try:
                pid = int(self._pid_path.read_text().strip())
            except ValueError:
                pid = None
        if pid is None:
            return
        self.log(f"stopping process group {pid}")
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        stop_timeout = int(self.cfg.get("server.stop_timeout", 90))
        deadline = time.monotonic() + stop_timeout
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                break
            try:
                os.kill(pid, 0)
            except OSError:
                break
            time.sleep(2)
        else:
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
            time.sleep(3)
        if self.proc is not None:
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        # The process can exit while the driver still holds HBM; the next
        # server would then fail the TP memory-balance check.  Wait for the
        # cards to actually settle before returning.
        self.log("waiting for HBM release after stop")
        timeout = min(600, int(self.cfg.get("server.wait_cards_timeout", 7200)))
        if not devices.wait_idle(
            self.repo,
            self.port,
            timeout=timeout,
            idle_hbm_mb=int(self.cfg.get("server.idle_hbm_mb", 12000)),
            samples=max(3, int(self.cfg.get("server.idle_samples", 2))),
            log=self.log,
        ):
            self.log("WARNING: cards still busy after stop")
        self.write_server_json("stopped")

    def write_server_json(self, status: str) -> None:
        def rev(path: Path) -> str:
            try:
                return subprocess.run(
                    ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                ).stdout.strip()
            except (OSError, subprocess.TimeoutExpired):
                return ""

        payload = {
            "key": self.key.key,
            "mode": self.key.mode,
            "steps": self.key.steps,
            "context_length": self.key.context_length,
            "mem_fraction_static": self.key.mem,
            "concurrency": self.key.concurrency,
            "graph_bs": self.key.graph_bs,
            "pid": self.pid,
            "status": status,
            "started_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "host": self.host,
            "port": self.port,
            "model": str(self.cfg.require("model.path")),
            "extra_launch_args": self.cfg.get("server.extra_args") or [],
            "git": {
                "sgl_npu_mega": rev(self.repo),
                "sglang": rev(Path(self.cfg.get("paths.sglang_src", self.repo))),
                "megakernel": rev(Path(self.cfg.get("paths.megakernel_src", self.repo))),
            },
            "npu_smi": devices.npu_smi_info().replace("\n", " "),
        }
        (self.run_dir / "server.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
