#!/usr/bin/env python3
"""CPU unit gate: pytest over tests/unit and benchmark/benchlib/tests.

The gate runs on a machine without an NPU. Tests that need bladert, torch_npu or
the host SGLang skip themselves with a module-level ``unittest.SkipTest``
guard, so a missing dependency is a skip, never a failure.

Two suites run, each from its own working directory:

* ``tests/unit`` from the repository root;
* ``benchlib/tests`` from ``benchmark/``, because the harness imports
  ``benchlib`` as a top-level package and resolves ``configs/...`` relative to
  that directory.

Usage:
    python3 scripts/ci/unit_tests.py                    # any failure fails
    python3 scripts/ci/unit_tests.py --base <ref>       # only failures new against <ref>
    python3 scripts/ci/unit_tests.py --junit <path>     # also write a JUnit XML report
    python3 scripts/ci/unit_tests.py -- -k draft        # extra pytest arguments

With ``--base`` the same suites run in a detached worktree of <ref>; a failure
counts only when the base does not fail the same test with the same message.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# (target relative to the suite's working directory, working directory relative to ROOT)
SUITES: tuple[tuple[str, str], ...] = (
    ("tests/unit", "."),
    ("benchlib/tests", "benchmark"),
)


# A SWIG type created while sglang's model runner is imported reports a missing
# __module__ during interpreter finalization, after pytest has restored its
# filters, so the ini filterwarnings cannot reach it.
SHUTDOWN_NOISE = "ignore:builtin type swigvarlink has no __module__ attribute:DeprecationWarning"


def suite_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONWARNINGS", "").strip()
    env["PYTHONWARNINGS"] = f"{existing},{SHUTDOWN_NOISE}" if existing else SHUTDOWN_NOISE
    return env


def run_suite(root: Path, target: str, cwd_rel: str, junit: Path, extra: list[str]) -> int:
    cwd = root / cwd_rel
    cmd = [
        sys.executable, "-m", "pytest", target,
        "-q", "-p", "no:cacheprovider", f"--junitxml={junit}", *extra,
    ]
    print("+", " ".join(cmd), f"(cwd={cwd})", flush=True)
    return subprocess.call(cmd, cwd=cwd, env=suite_env())


def failures(junit: Path) -> dict[str, str]:
    """Map ``classname::name`` to the first line of its failure message."""
    if not junit.exists():
        return {}
    found: dict[str, str] = {}
    for case in ET.parse(junit).getroot().iter("testcase"):
        for tag in ("failure", "error"):
            node = case.find(tag)
            if node is None:
                continue
            raw = (node.get("message") or node.text or "").strip().splitlines()
            head = re.sub(r"\s+", " ", raw[0]) if raw else ""
            found[f"{case.get('classname')}::{case.get('name')}"] = head
    return found


def run_all(root: Path, out_dir: Path, extra: list[str]) -> tuple[int, dict[str, str]]:
    """Run every suite under *root*; return (worst exit code, failures by test id)."""
    rc = 0
    found: dict[str, str] = {}
    for index, (target, cwd_rel) in enumerate(SUITES):
        junit = out_dir / f"junit-{index}.xml"
        rc |= run_suite(root, target, cwd_rel, junit, extra)
        found.update(failures(junit))
    return rc, found


def summarize(title: str, failed: dict[str, str]) -> str:
    if not failed:
        return f"### {title}\n\nNo failures.\n"
    rows = [f"| `{name}` | {msg[:160]} |" for name, msg in sorted(failed.items())]
    return "\n".join([f"### {title}", "", "| Test | Message |", "| --- | --- |", *rows]) + "\n"


def append_summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base", help="git ref to compare against; only new failures fail")
    parser.add_argument("--junit", help="write the JUnit XML report of tests/unit here")
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER, help="extra pytest arguments after --")
    args = parser.parse_args()
    extra = [a for a in args.pytest_args if a != "--"]

    try:
        import pytest  # noqa: F401
    except ImportError:
        print("pytest is required for the CPU unit gate: pip install pytest", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="unit-gate-") as tmp:
        tmp_path = Path(tmp)
        rc, pr_failed = run_all(ROOT, tmp_path, extra)
        if args.junit:
            first = tmp_path / "junit-0.xml"
            if first.exists():
                Path(args.junit).write_bytes(first.read_bytes())
        report = summarize("Unit gate (this tree)", pr_failed)

        if not pr_failed and rc != 0:
            report += "\npytest exited non-zero without a parsable failure; treating it as a failure.\n"
            print(report)
            append_summary(report)
            return 1

        if args.base and pr_failed:
            worktree = tmp_path / "base"
            added = subprocess.run(
                ["git", "worktree", "add", "--detach", str(worktree), args.base],
                cwd=ROOT, capture_output=True, text=True,
            )
            if added.returncode != 0:
                print(added.stderr, file=sys.stderr)
                return 2
            try:
                run_all(worktree, tmp_path / "base", extra)
                base_failed = {}
                for index in range(len(SUITES)):
                    base_failed.update(failures(tmp_path / "base" / f"junit-{index}.xml"))
            finally:
                subprocess.run(
                    ["git", "worktree", "remove", "--force", str(worktree)],
                    cwd=ROOT, capture_output=True,
                )
            new = {k: v for k, v in pr_failed.items() if base_failed.get(k) != v}
            report += summarize(f"New failures against {args.base}", new)
            print(report)
            append_summary(report)
            return 1 if new else 0

        print(report)
        append_summary(report)
        return 1 if pr_failed else 0


if __name__ == "__main__":
    sys.exit(main())
