"""NPU discovery and card hygiene.

The eight devices are shared with other containers.  A launch therefore waits
until the devices look idle, and only kills servers that belong to this
workspace (same checkout, same port).
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Callable

_HBM_RE = re.compile(r"(\d+)\s*/\s*98304")


def npu_smi_info() -> str:
    try:
        return subprocess.run(
            ["npu-smi", "info"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def max_hbm_mb() -> int | None:
    values = [int(match.group(1)) for match in _HBM_RE.finditer(npu_smi_info())]
    return max(values) if values else None


def stale_servers(repo: Path, port: int) -> list[int]:
    try:
        result = subprocess.run(
            ["pgrep", "-f", "[s]glang[.]launch_server"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    found: list[int] = []
    repo = repo.resolve()
    for line in result.stdout.splitlines():
        try:
            pid = int(line.strip())
        except ValueError:
            continue
        try:
            cwd = Path(os.readlink(f"/proc/{pid}/cwd")).resolve()
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        except OSError:
            continue
        if not (cwd == repo or repo in cwd.parents):
            continue
        if f"--port {port}" not in cmdline:
            continue
        found.append(pid)
    return found


def kill_stale_servers(
    repo: Path,
    port: int,
    grace: int = 60,
    log: Callable[[str], None] = print,
) -> bool:
    pids = stale_servers(repo, port)
    if not pids:
        return True
    log(f"killing leftover servers of this workspace: {pids}")
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        pids = stale_servers(repo, port)
        if not pids:
            return True
        time.sleep(2)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    time.sleep(2)
    return not stale_servers(repo, port)


def wait_idle(
    repo: Path,
    port: int,
    timeout: int = 7200,
    idle_hbm_mb: int = 12000,
    samples: int = 2,
    log: Callable[[str], None] = print,
) -> bool:
    deadline = time.monotonic() + timeout
    good = 0
    while time.monotonic() < deadline:
        hbm = max_hbm_mb()
        stale = stale_servers(repo, port)
        if hbm is not None and hbm < idle_hbm_mb and not stale:
            good += 1
            if good >= samples:
                return True
        else:
            good = 0
            log(
                f"cards busy: max_hbm={hbm if hbm is not None else '?'}MB "
                f"stale={len(stale)} (waiting {int(deadline - time.monotonic())}s)"
            )
        time.sleep(5)
    return False
