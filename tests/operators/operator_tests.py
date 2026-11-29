#!/usr/bin/env python3
"""Run build/examples/operators/*_exe with hang detection (kill on output stall)."""
from __future__ import annotations

import os
import re
import select
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("SGL_NPU_MEGA_ROOT", Path(__file__).resolve().parents[2]))
EXE_DIR = ROOT / "build" / "examples" / "operators"
MEGA_HOME = Path(os.environ.get("MEGA_KERNEL_HOME", ROOT / "output" / "ascendc"))

STALL_SEC = int(os.environ.get("OP_TEST_STALL_SEC", "120"))
WALL_SEC = int(os.environ.get("OP_TEST_WALL_SEC", "600"))

# Devices pinned by scripts/ci/ci.sh --devices. Multi-rank cases map rank N to
# this list, so they never touch card 0/1 just because they are the first ids.
MULTI_DEVICES = [
    int(item)
    for item in os.environ.get("CI_DEVICE_IDS", "").split(",")
    if item.strip().isdigit()
]

MULTI_RANK_OPS = frozenset(
    {
        "all_gather",
        "all_reduce",
        "moe_dispatch",
        "moe_combine",
        "moe_metadata_exchange",
    }
)

SPECIAL_ARGS: dict[str, list[str]] = {
    "kv_quant_sparse_flash_attention": ["--case", "bf16_int8.tile0"],
}


@dataclass
class Row:
    op: str
    status: str
    secs: float
    note: str


def base_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("DEVICE_ID", "0")
    env.setdefault("ALLGATHER_STRESS_ITERS", "1")
    env["MEGA_KERNEL_HOME"] = str(MEGA_HOME)
    shmem = os.environ.get("SHMEM_HOME_PATH", "")
    shmem_lib = ""
    if shmem:
        for rel in ("shmem/lib", "install/shmem/lib"):
            candidate = os.path.join(shmem, rel)
            if os.path.isdir(candidate):
                shmem_lib = candidate
                break
    env["LD_LIBRARY_PATH"] = ":".join(
        filter(
            None,
            [
                shmem_lib,
                env.get("LD_LIBRARY_PATH", ""),
                (env.get("ASCEND_TOOLKIT_HOME", "") + "/lib64") if env.get("ASCEND_TOOLKIT_HOME") else "",
                (env.get("ASCEND_TOOLKIT_HOME", "") + "/runtime/lib64") if env.get("ASCEND_TOOLKIT_HOME") else "",
            ],
        )
    )
    return env


def classify_output(text: str, exit_code: int | None) -> tuple[str, str]:
    low = text.lower()
    if exit_code == 124:
        return "TIMEOUT", "wall-clock limit"
    pass_markers = (
        "pass!",
        "passed",
        "compare success",
        "accuracy verification passed",
        "mismatches=0/",
        "errors=0/",
        "mk_verify smoke passed",
    )
    if any(m in low for m in pass_markers) or re.search(r"\bpass\b", low):
        if re.search(r"\bmismatches=([1-9]|\d{2,})", low):
            return "FAIL", "numeric mismatches in log"
        if re.search(r"\berrors=([1-9]|[1-9]\d)", low) and "errors=0/" not in low:
            return "FAIL", "errors in log"
        if re.search(r"\bfailed!\b", low) or re.search(r"\bfailed\b", low):
            if "0 failed" not in low:
                return "FAIL", "explicit failed"
        if "[pk_assert]" in low:
            return "FAIL", "PK_ASSERT"
        return "PASS", ""
    if re.search(r"\bfail(ed)?\b", low) or "[pk_assert]" in low:
        return "FAIL", ""
    if exit_code == 0:
        return "PASS", "exit 0, no explicit PASS"
    if exit_code is None:
        return "HANG", "killed (no output stall)"
    return "FAIL", f"exit {exit_code}"


def read_with_stall_watch(proc: subprocess.Popen[str]) -> tuple[str, int | None, str]:
    assert proc.stdout is not None
    chunks: list[str] = []
    last_activity = time.monotonic()
    start = last_activity
    code: int | None = 1
    while True:
        if proc.poll() is not None:
            rest = proc.stdout.read()
            if rest:
                chunks.append(rest)
            code = proc.returncode
            break
        now = time.monotonic()
        if now - start > WALL_SEC:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return "".join(chunks), 124, "wall timeout"
        if now - last_activity > STALL_SEC:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return "".join(chunks), None, f"no output for {STALL_SEC}s"

        rlist, _, _ = select.select([proc.stdout], [], [], 1.0)
        if rlist:
            line = proc.stdout.readline()
            if line:
                chunks.append(line)
                last_activity = time.monotonic()
            elif proc.poll() is not None:
                code = proc.returncode
                break
    return "".join(chunks), code, ""


def run_single(op: str, exe: Path, env: dict[str, str], extra: list[str]) -> Row:
    args = [str(exe), *extra]
    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(
            args,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
            bufsize=1,
        )
        out, code, meta = read_with_stall_watch(proc)
    except FileNotFoundError:
        return Row(op, "MISSING", 0.0, "executable not found")
    elapsed = time.monotonic() - t0
    if meta:
        status = "HANG" if code is None else "TIMEOUT"
        return Row(op, status, elapsed, meta)
    status, note = classify_output(out, code)
    if status == "FAIL" and not note:
        for line in out.splitlines()[-8:]:
            if line.strip():
                note = line.strip()[:120]
                break
    return Row(op, status, elapsed, note)


def run_multi_rank(op: str, exe: Path, env: dict[str, str], rank_size: int) -> Row:
    device = env.get("DEVICE_ID", "0")
    procs: list[subprocess.Popen] = []
    t0 = time.monotonic()
    try:
        for rank in range(rank_size):
            if rank < len(MULTI_DEVICES):
                dev = str(MULTI_DEVICES[rank])
            else:
                dev = device if rank_size == 1 else str(rank)
            p = subprocess.Popen(
                [str(exe), dev, str(rank), str(rank_size)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                text=True,
                bufsize=1,
            )
            procs.append(p)
        combined = ""
        exit_codes: list[int | None] = []
        for p in procs:
            out, code, meta = read_with_stall_watch(p)
            combined += f"\n--- rank proc {p.args[2] if len(p.args)>2 else '?'} ---\n" + out
            if meta:
                for q in procs:
                    if q.poll() is None:
                        os.killpg(q.pid, signal.SIGKILL)
                elapsed = time.monotonic() - t0
                return Row(op, "HANG" if code is None else "TIMEOUT", elapsed, meta)
            exit_codes.append(code)
        elapsed = time.monotonic() - t0
        worst = max((c or 1) for c in exit_codes)
        status, note = classify_output(combined, worst if worst else 0)
        if worst != 0 and not note:
            note = f"ranks exited {exit_codes}"
        return Row(op, status, elapsed, note)
    finally:
        for p in procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)


def run_filtered(ops: list[str] | None) -> int:
    if not EXE_DIR.is_dir():
        print(f"No {EXE_DIR}; run scripts/ci/run_operator_tests.sh --build first", file=sys.stderr)
        return 2
    env = base_env()
    exes = sorted(EXE_DIR.glob("*_exe"))
    if ops:
        wanted = {f"{op}_exe" if not op.endswith("_exe") else op for op in ops}
        exes = [e for e in exes if e.name in wanted or e.name[: -len("_exe")] in ops]
    if not exes:
        print("No matching *_exe binaries", file=sys.stderr)
        return 2

    rows: list[Row] = []
    rank_size = 2 if int(os.environ.get("OP_TEST_MULTI_RANK", "2")) >= 2 else 1
    if MULTI_DEVICES:
        rank_size = min(rank_size, len(MULTI_DEVICES))
    for exe in exes:
        op = exe.name[: -len("_exe")]
        if op in MULTI_RANK_OPS:
            rows.append(run_multi_rank(op, exe, env, rank_size))
        else:
            rows.append(run_single(op, exe, env, SPECIAL_ARGS.get(op, [])))

    print("\n| Operator | Status | Sec | Note |")
    print("| --- | --- | ---: | --- |")
    pass_n = fail_n = 0
    for r in rows:
        note = (r.note or "").replace("|", "/")
        print(f"| {r.op} | {r.status} | {r.secs:.1f} | {note} |")
        if r.status == "PASS":
            pass_n += 1
        else:
            fail_n += 1
    print(f"\nSummary: PASS={pass_n} FAIL/OTHER={fail_n} TOTAL={len(rows)}")
    return 1 if fail_n else 0


def main() -> int:
    ops = [a for a in sys.argv[1:] if not a.startswith("-")]
    return run_filtered(ops if ops else None)


if __name__ == "__main__":
    sys.exit(main())