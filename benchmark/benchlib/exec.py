"""Small helpers for running external benchmark CLIs with durable logs."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Mapping


def run_logged(
    cmd: list[str],
    *,
    cwd: Path,
    out_dir: Path,
    env: Mapping[str, str] | None = None,
    timeout: int | None = None,
    label: str = "cmd",
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{label}.txt").write_text(
        " ".join(_quote(part) for part in cmd) + "\n", encoding="utf-8"
    )
    started = time.monotonic()
    with (out_dir / "run.log").open("ab") as log:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=dict(env) if env is not None else None,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    elapsed = int(time.monotonic() - started)
    (out_dir / "status.txt").write_text(
        f"exit={proc.returncode} elapsed_s={elapsed}\n", encoding="utf-8"
    )
    return proc.returncode


def _quote(value: str) -> str:
    if not value or any(ch.isspace() for ch in value):
        return "'" + value.replace("'", "'\\''") + "'"
    return value
