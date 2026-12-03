#!/usr/bin/env python3
"""Compare two aiperf accuracy runs problem by problem.

    compare_quality.py --baseline results/x/sglang_spec/quality/accuracy_export.jsonl \
                       --candidate results/x/mega_spec_fused_draft/quality/accuracy_export.jsonl

Beyond the two accuracy percentages it reports the paired discordant counts and
an exact sign-test p-value, so a small difference can be judged against noise:
with N problems the run-to-run spread is ~sqrt(p(1-p)/N) even for a deterministic
model, and a paired test removes the between-problem variance.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def load(path: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    """Return (by conversation_id, by session_num+task)."""
    by_id: dict[str, dict] = {}
    by_index: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("benchmark_phase") not in (None, "profiling"):
            continue
        key = rec.get("conversation_id") or f"{rec.get('session_num')}:{rec.get('task')}"
        by_id[key] = rec
        by_index[f"{rec.get('session_num')}:{rec.get('task')}"] = rec
    return by_id, by_index


def stats(rows: dict[str, dict]) -> dict:
    vals = list(rows.values())
    per_task: dict[str, list[int]] = {}
    for r in vals:
        task = r.get("task") or "unknown"
        acc = per_task.setdefault(task, [0, 0, 0])
        acc[0] += 1
        acc[1] += int(bool(r.get("passed")))
        acc[2] += int(bool(r.get("unparsed")))
    total = len(vals)
    passed = sum(int(bool(r.get("passed"))) for r in vals)
    return {
        "problems": total,
        "passed": passed,
        "accuracy": passed / total if total else None,
        "unparsed": sum(int(bool(r.get("unparsed"))) for r in vals),
        "tasks": {
            t: {"total": n, "passed": p, "accuracy": p / n if n else None, "unparsed": u}
            for t, (n, p, u) in sorted(per_task.items())
        },
    }


def sign_test(b: int, c: int) -> float | None:
    """Two-sided exact binomial test on the discordant pairs, p=0.5."""
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def fmt(value, digits=4):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--baseline-tag", default="")
    ap.add_argument("--candidate-tag", default="")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    base_id, base_idx = load(args.baseline)
    cand_id, cand_idx = load(args.candidate)
    base, cand, pairing = base_id, cand_id, "conversation_id"
    if len(base_id.keys() & cand_id.keys()) < 0.5 * min(len(base_id), len(cand_id)):
        # Fall back to run order when the ids were not generated identically.
        base, cand, pairing = base_idx, cand_idx, "session_num+task (ids differed)"

    keys = sorted(base.keys() & cand.keys())
    both = sum(1 for k in keys
               if base[k].get("passed") and cand[k].get("passed"))
    base_only = sum(1 for k in keys
                    if base[k].get("passed") and not cand[k].get("passed"))
    cand_only = sum(1 for k in keys
                    if not base[k].get("passed") and cand[k].get("passed"))
    both_fail = len(keys) - both - base_only - cand_only

    bsum, csum = stats(base), stats(cand)
    n = len(keys) or 1
    delta = (cand_only - base_only) / n
    se = math.sqrt(base_only + cand_only) / n if (base_only + cand_only) else 0.0
    report = {
        "baseline_tag": args.baseline_tag or args.baseline.parent.parent.name,
        "candidate_tag": args.candidate_tag or args.candidate.parent.parent.name,
        "pairing": pairing,
        "baseline": bsum,
        "candidate": csum,
        "paired": {
            "matched_problems": len(keys),
            "both_pass": both,
            "baseline_only_pass": base_only,
            "candidate_only_pass": cand_only,
            "both_fail": both_fail,
            "accuracy_delta": round(delta, 4),
            "accuracy_delta_pp": round(delta * 100, 2),
            "delta_ci95_pp": [round((delta - 1.96 * se) * 100, 2),
                              round((delta + 1.96 * se) * 100, 2)],
            "sign_test_p": (None if sign_test(base_only, cand_only) is None
                            else round(sign_test(base_only, cand_only), 4)),
        },
    }

    s, p = report["baseline"], report["paired"]
    lines = [
        f"### Accuracy: {args.candidate_tag or 'candidate'} vs "
        f"{args.baseline_tag or 'baseline'}",
        "",
        f"pairing: `{pairing}`, matched problems: {p['matched_problems']}",
        "",
        "| metric | baseline | candidate | delta |",
        "| --- | --- | --- | --- |",
        f"| accuracy | {fmt(s['accuracy'])} | {fmt(report['candidate']['accuracy'])} "
        f"| {p['accuracy_delta']:+.4f} |",
        f"| unparsed | {s['unparsed']} | {report['candidate']['unparsed']} | - |",
        "",
        "| paired outcome | count |",
        "| --- | --- |",
        f"| both pass | {p['both_pass']} |",
        f"| baseline pass / candidate fail | {p['baseline_only_pass']} |",
        f"| baseline fail / candidate pass | {p['candidate_only_pass']} |",
        f"| both fail | {p['both_fail']} |",
        "",
        f"delta = {p['accuracy_delta_pp']:+.2f} pp, 95% CI "
        f"[{p['delta_ci95_pp'][0]:+.2f}, {p['delta_ci95_pp'][1]:+.2f}] pp, "
        f"sign-test p = {p['sign_test_p']}",
        "",
        "| task | base acc | cand acc | base n | cand n |",
        "| --- | --- | --- | --- | --- |",
    ]
    for task in sorted(set(s["tasks"]) | set(report["candidate"]["tasks"])):
        b = s["tasks"].get(task, {})
        c = report["candidate"]["tasks"].get(task, {})
        lines.append(
            f"| {task} | {fmt(b.get('accuracy'))} | {fmt(c.get('accuracy'))} "
            f"| {b.get('total', 0)} | {c.get('total', 0)} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "quality_compare.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2))
        (args.out / "quality_compare.md").write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
