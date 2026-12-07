"""Compare two AISBench synthetic-perf runs for seed determinism.

Usage::

    python experiments/compare_aisbench_seed.py \
      results/seed_validation_.../run1 results/seed_validation_.../run2

Checks prompt hashes and input token counts; also reports weighted accept
length/rate so a caller can judge whether the observation is stable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def latest_run(work_dir: Path) -> Path:
    runs = sorted(
        [path for path in work_dir.iterdir() if path.is_dir()],
        key=lambda path: path.stat().st_mtime,
    )
    if not runs:
        raise SystemExit(f"no AISBench run under {work_dir}")
    return runs[-1]


def read_details(work_dir: Path) -> list[dict]:
    run = latest_run(work_dir)
    path = run / "performances" / "sglang-perf" / "synthetic_details.jsonl"
    if not path.exists():
        raise SystemExit(f"missing details file: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize(work_dir: Path) -> dict:
    rows = read_details(work_dir)
    hashes = []
    input_tokens = []
    completion = 0
    verify = 0
    correct = 0
    proposed = 0
    for row in rows:
        prompt = json.dumps(row.get("input"), sort_keys=True, ensure_ascii=False)
        hashes.append(hashlib.sha256(prompt.encode()).hexdigest()[:16])
        input_tokens.append(row.get("input_tokens"))
        completion += int(row.get("output_tokens") or 0)
        details = (row.get("extra_details_data") or {}).get("spec_tokens_details")
        entries = details if isinstance(details, list) else [details] if details else []
        for item in entries:
            if not isinstance(item, dict):
                continue
            verify += int(item.get("spec_verify_ct") or 0)
            correct += int(item.get("spec_num_correct_drafts") or 0)
            proposed += int(item.get("spec_num_proposed_drafts") or 0)
    return {
        "work_dir": str(work_dir),
        "requests": len(rows),
        "prompt_hashes": hashes,
        "input_tokens": input_tokens,
        "accept_length": completion / verify if verify else None,
        "accept_rate": correct / proposed if proposed else None,
        "verify_ct": verify,
        "num_correct_drafts": correct,
        "num_proposed_drafts": proposed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run1")
    parser.add_argument("run2")
    parser.add_argument("--report", help="write full JSON comparison here")
    args = parser.parse_args()

    first = summarize(Path(args.run1))
    second = summarize(Path(args.run2))
    prompts_equal = first["prompt_hashes"] == second["prompt_hashes"]
    tokens_equal = first["input_tokens"] == second["input_tokens"]
    accept_delta = (
        None
        if first["accept_length"] is None or second["accept_length"] is None
        else second["accept_length"] - first["accept_length"]
    )
    rate_delta = (
        None
        if first["accept_rate"] is None or second["accept_rate"] is None
        else second["accept_rate"] - first["accept_rate"]
    )
    result = {
        "schema": "bench.seed_validation.v1",
        "prompts_equal": prompts_equal,
        "input_tokens_equal": tokens_equal,
        "accept_length_delta": accept_delta,
        "accept_rate_delta": rate_delta,
        "run1": first,
        "run2": second,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return 0 if prompts_equal and tokens_equal else 1


if __name__ == "__main__":
    sys.exit(main())
