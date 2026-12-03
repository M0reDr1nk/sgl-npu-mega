#!/usr/bin/env python3
"""Diff two bench_accuracy.py runs: token agreement and logprob drift.

    compare_accuracy.py --baseline results/x/sglang_spec/accuracy.json \
                        --candidate results/x/mega_spec_fused_draft/accuracy.json

Exit code is 0 even when outputs differ; the numbers are the result.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def first_reps(record: dict) -> dict[str, dict]:
    out = {}
    for rec in record["results"]:
        if rec.get("rep", 0) == 0:
            out[rec["id"]] = rec
    return out


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def diff_one(base: dict, cand: dict) -> dict:
    b = base.get("output_ids") or []
    c = cand.get("output_ids") or []
    common = 0
    for x, y in zip(b, c):
        if x != y:
            break
        common += 1
    longest = max(len(b), len(c), 1)
    matches = sum(1 for x, y in zip(b, c) if x == y)

    deltas = []
    bl = base.get("output_logprobs") or []
    cl = cand.get("output_logprobs") or []
    for i in range(min(common, len(bl), len(cl))):
        deltas.append(abs(bl[i] - cl[i]))

    return {
        "id": base["id"],
        "baseline_tokens": len(b),
        "candidate_tokens": len(c),
        "common_prefix": common,
        "exact_match": b == c,
        "token_match_rate": round(matches / longest, 4),
        "first_divergence": None if b == c else common,
        "baseline_accept_length": base.get("meta", {}).get("spec_accept_length"),
        "candidate_accept_length": cand.get("meta", {}).get("spec_accept_length"),
        "baseline_accept_rate": base.get("meta", {}).get("spec_accept_rate"),
        "candidate_accept_rate": cand.get("meta", {}).get("spec_accept_rate"),
        "logprob_abs_delta_mean": round(statistics.fmean(deltas), 6) if deltas else None,
        "logprob_abs_delta_max": round(max(deltas), 6) if deltas else None,
        "logprob_compared_tokens": len(deltas),
        "error": base.get("error") or cand.get("error"),
    }


def summarize(rows: list[dict]) -> dict:
    good = [r for r in rows if not r["error"]]
    deltas = [r["logprob_abs_delta_mean"] for r in good
              if r["logprob_abs_delta_mean"] is not None]
    base_acc = [r["baseline_accept_length"] for r in good
                if r["baseline_accept_length"] is not None]
    cand_acc = [r["candidate_accept_length"] for r in good
                if r["candidate_accept_length"] is not None]
    return {
        "prompts": len(rows),
        "failed": len(rows) - len(good),
        "exact_match_rate": round(sum(r["exact_match"] for r in good) / len(good), 4)
        if good else None,
        "mean_token_match_rate": round(
            statistics.fmean(r["token_match_rate"] for r in good), 4) if good else None,
        "mean_common_prefix": round(
            statistics.fmean(r["common_prefix"] for r in good), 2) if good else None,
        "mean_logprob_abs_delta": round(statistics.fmean(deltas), 6) if deltas else None,
        "max_logprob_abs_delta": round(max(deltas), 6) if deltas else None,
        "baseline_mean_accept_length": round(statistics.fmean(base_acc), 4)
        if base_acc else None,
        "candidate_mean_accept_length": round(statistics.fmean(cand_acc), 4)
        if cand_acc else None,
    }


def markdown(report: dict) -> str:
    s = report["summary"]
    lines = [
        f"### {report['candidate_tag']} vs {report['baseline_tag']}",
        "",
        "| metric | value |",
        "| --- | --- |",
    ]
    for key in (
        "prompts",
        "failed",
        "exact_match_rate",
        "mean_token_match_rate",
        "mean_common_prefix",
        "mean_logprob_abs_delta",
        "max_logprob_abs_delta",
        "baseline_mean_accept_length",
        "candidate_mean_accept_length",
    ):
        lines.append(f"| {key} | {s.get(key)} |")
    lines += [
        "",
        "| prompt | exact | match | common | accept base->cand | logprob |d| max |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["prompts"]:
        acc = f"{row['baseline_accept_length']} -> {row['candidate_accept_length']}"
        lines.append(
            f"| {row['id']} | {row['exact_match']} | {row['token_match_rate']} | "
            f"{row['common_prefix']} | {acc} | {row['logprob_abs_delta_max']} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--baseline-tag", default="")
    ap.add_argument("--candidate-tag", default="")
    ap.add_argument("--out", type=Path, help="write report.json and report.md here")
    args = ap.parse_args()

    base_doc, cand_doc = load(args.baseline), load(args.candidate)
    base, cand = first_reps(base_doc), first_reps(cand_doc)
    rows = []
    for pid in sorted(base.keys() & cand.keys()):
        rows.append(diff_one(base[pid], cand[pid]))
    missing = sorted(base.keys() ^ cand.keys())

    report = {
        "baseline_tag": args.baseline_tag or base_doc.get("tag") or args.baseline.parent.name,
        "candidate_tag": args.candidate_tag or cand_doc.get("tag") or args.candidate.parent.name,
        "baseline_file": str(args.baseline),
        "candidate_file": str(args.candidate),
        "missing_prompts": missing,
        "summary": summarize(rows),
        "prompts": rows,
    }
    text = markdown(report)
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "accuracy_compare.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2))
        (args.out / "accuracy_compare.md").write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
