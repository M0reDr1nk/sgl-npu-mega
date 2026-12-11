#!/usr/bin/env python3
"""Which CI stages a change needs.

    python3 scripts/ci/scope.py                    # diff against the merge base
    python3 scripts/ci/scope.py --base <ref>
    python3 scripts/ci/scope.py --files a.py b.md  # explicit file list
    python3 scripts/ci/scope.py --json out.json

Stages: build, unit, operators, forward. Documentation-only changes need none
of them; anything unrecognised asks for every stage, so a new path never
silently skips the device stages.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("build", "unit", "operators", "forward")

# path prefix or suffix -> stages. First match wins, so order matters.
RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("docs/", ()),
    ("benchmark/reports/", ()),
    ("PLAN-", ()),
    (".md", ()),
    ("benchmark/benchlib/tests/", ("unit",)),
    ("benchmark/", ("unit",)),
    ("tests/unit/", ("unit",)),
    ("tests/e2e/", ("forward",)),
    ("tests/operators/", ("operators",)),
    ("tests/models/", ("forward",)),
    ("scripts/ci/unit_tests.py", ("unit",)),
    ("scripts/ci/run_glm52", ("forward",)),
    ("scripts/ci/", ("unit", "operators", "forward")),
    ("scripts/launch.sh", ("forward",)),
    ("scripts/build.sh", ("build", "unit", "operators", "forward")),
    ("sgl_npu_mega/", ("build", "unit", "operators", "forward")),
    ("setup.py", ("build", "unit", "operators", "forward")),
    ("pyproject.toml", ("build", "unit", "operators", "forward")),
    ("CMakeLists.txt", ("build", "unit", "operators", "forward")),
    (".github/workflows/", ("unit",)),
)


def stages_for(path: str) -> tuple[str, ...]:
    for prefix, stages in RULES:
        if path.startswith(prefix) or (prefix.startswith(".") and path.endswith(prefix)):
            return stages
    return STAGES


def changed_files(base: str | None, files: list[str]) -> list[str]:
    if files:
        return files
    if base:
        cmd = ["git", "diff", "--name-only", f"{base}...HEAD"]
    else:
        cmd = ["git", "diff", "--name-only", "HEAD"]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        print(out.stderr, file=sys.stderr)
        raise SystemExit(2)
    return [line for line in out.stdout.splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", help="git ref to diff against (default: the working tree)")
    parser.add_argument("--files", nargs="*", default=[], help="explicit file list")
    parser.add_argument("--json", dest="json_out", help="write the result here")
    args = parser.parse_args()

    files = changed_files(args.base, args.files)
    wanted: set[str] = set()
    per_file = {}
    for path in files:
        stages = stages_for(path)
        per_file[path] = list(stages)
        wanted.update(stages)
    ordered = [stage for stage in STAGES if stage in wanted]

    result = {"files": per_file, "stages": ordered}
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"changed files: {len(files)}")
    for path, stages in sorted(per_file.items()):
        print(f"  {path}: {' '.join(stages) or '(no stage)'}")
    print("stages:", " ".join(ordered) or "(none)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
