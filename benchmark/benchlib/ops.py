"""Operational commands: serve lifecycle, card wait, status."""

from __future__ import annotations

from pathlib import Path

from . import devices
from .config import Config
from .schemas import ServerKey
from .server import ServerProcess
from .stacks import SGLangStack
from .util import log


def serve_start(cfg: Config, mode: str, run_dir: Path | None = None) -> Path:
    stack = SGLangStack(cfg)
    resolved = stack.resolve_mode(mode)
    log(resolved)
    run_dir = run_dir or Path(cfg.get("results_root", "results")).resolve() / "serve" / mode
    key = ServerKey(
        mode=mode,
        steps=int(cfg.get("server.steps", 7)),
        context_length=int(cfg.get("server.context_length", 262144)),
        mem=float(cfg.get("server.mem", 0.75)),
        concurrency=1,
        graph_bs="1",
    )
    process = ServerProcess(cfg=cfg, key=key, run_dir=run_dir, log=log)
    process.start()
    (run_dir / "current.txt").write_text(str(run_dir), encoding="utf-8")
    return run_dir


def serve_stop(cfg: Config, run_dir: Path) -> None:
    key = ServerKey("unknown", 0, 0, 0.0, 0, "0")
    process = ServerProcess(cfg=cfg, key=key, run_dir=run_dir, log=log)
    process.stop()


def serve_status(cfg: Config, run_dir: Path | None = None) -> dict[str, object]:
    host = cfg.get("server.host", "127.0.0.1")
    port = cfg.get("server.port", 18333)
    key = ServerKey("status", 0, 0, 0.0, 0, "0")
    process = ServerProcess(cfg=cfg, key=key, run_dir=run_dir or Path("."), log=log)
    result = {"url": f"http://{host}:{port}", "healthy": process.healthy()}
    if run_dir and (run_dir / "server.json").exists():
        result["server_json"] = str(run_dir / "server.json")
    return result


def wait_cards(cfg: Config, check_only: bool = False) -> bool:
    repo = Path(cfg.get("paths.repo", ".")).resolve()
    port = int(cfg.get("server.port", 18333))
    hbm = devices.max_hbm_mb()
    stale = devices.stale_servers(repo, port)
    idle = hbm is not None and hbm < int(cfg.get("server.idle_hbm_mb", 12000)) and not stale
    print(f"max_hbm={hbm}MB stale_servers={len(stale)} idle={idle}")
    if check_only:
        return idle
    if idle:
        return True
    return devices.wait_idle(
        repo,
        port,
        timeout=int(cfg.get("server.wait_cards_timeout", 7200)),
        idle_hbm_mb=int(cfg.get("server.idle_hbm_mb", 12000)),
        samples=int(cfg.get("server.idle_samples", 2)),
        log=log,
    )
