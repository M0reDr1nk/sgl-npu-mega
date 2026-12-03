#!/usr/bin/env python3
"""Collect one run_suite.sh run into report.md + summary.csv.

    report.py --run-dir results/20261201_190000 [--baseline-mode sglang_spec]

Reads whatever exists: perf points under <mode>/perf/*/profile_export_aiperf.json,
accuracy.json under <mode>/, and accuracy comparisons under accuracy/.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

PERF_KEYS = (
    "time_to_first_token",
    "inter_token_latency",
    "output_token_throughput_per_user",
    "output_token_throughput",
    "request_latency",
    "request_throughput",
    "total_token_throughput",
    "spec_decode_token_weighted_acceptance_length",
    "spec_decode_overall_draft_acceptance_rate",
    "output_sequence_length",
    "input_sequence_length",
    "benchmark_duration",
    "completed_request_count",
    "error_request_count",
)


def load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def metric_stats(doc: dict, key: str) -> dict:
    value = doc.get(key) if isinstance(doc, dict) else None
    return value if isinstance(value, dict) else {}


def perf_row(mode: str, scenario_dir: Path, baseline: str) -> dict:
    doc = load_json(scenario_dir / "profile_export_aiperf.json") or {}
    row = {
        "mode": mode,
        "scenario": scenario_dir.name,
        "error": None if doc else "no profile_export_aiperf.json",
    }
    for key in PERF_KEYS:
        stats = metric_stats(doc, key)
        for stat in ("avg", "p50", "p99"):
            if stats.get(stat) is not None:
                value = float(stats[stat])
                # aiperf reports this one as a percentage; keep the report in
                # ratios so it lines up with bench_accuracy.py.
                if key == "spec_decode_overall_draft_acceptance_rate":
                    value /= 100.0
                row[f"{key}.{stat}"] = round(value, 4)
    return row


def quality_row(mode: str, mode_dir: Path, run_dir: Path,
                baseline: str) -> dict:
    csv_path = mode_dir / "quality" / "accuracy_results.csv"
    row: dict = {}
    try:
        import csv as csvmod
        with csv_path.open(newline="") as fh:
            for rec in csvmod.DictReader(fh):
                if rec.get("task") == "OVERALL":
                    row["quality_accuracy"] = float(rec["accuracy"])
                    row["quality_unparsed"] = int(rec.get("unparsed") or 0)
                    row["quality_problems"] = int(rec.get("total") or 0)
                    break
    except (OSError, ValueError, KeyError):
        return row
    if mode != baseline:
        cmp_path = run_dir / "quality" / f"{mode}_vs_{baseline}.json"
        doc = load_json(cmp_path)
        if doc:
            paired = doc.get("paired", {})
            row["quality_delta_pp"] = paired.get("accuracy_delta_pp")
            row["quality_sign_test_p"] = paired.get("sign_test_p")
    return row


def accuracy_row(mode: str, path: Path) -> dict:
    doc = load_json(path)
    if not doc:
        return {}
    summary = doc.get("summary", {})
    return {
        "mode": mode,
        "acc_requests": summary.get("requests"),
        "acc_failed": summary.get("failed"),
        "acc_mean_output_tokens": summary.get("mean_output_tokens"),
        "acc_mean_wall_s": summary.get("mean_wall_s"),
        "acc_mean_accept_length": summary.get("mean_spec_accept_length"),
        "acc_mean_accept_rate": summary.get("mean_spec_accept_rate"),
    }


SWEEP_RE = re.compile(r"^sweep_isl(\d+)_osl(\d+)$")


def sweep_series(perf_rows: list[dict]) -> dict[str, dict[int, dict]]:
    series: dict[str, dict[int, dict]] = {}
    for row in perf_rows:
        m = SWEEP_RE.match(row["scenario"])
        if not m:
            continue
        series.setdefault(row["mode"], {})[int(m.group(1))] = row
    return series


def plot_sweep(run_dir: Path, series: dict[str, dict[int, dict]]) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    if not series:
        return None
    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    specs = (
        ("time_to_first_token.p50", "TTFT p50 (ms)"),
        ("inter_token_latency.p50", "ITL p50 (ms)"),
        ("output_token_throughput_per_user.avg", "output tok/s/user"),
    )
    for ax, (key, label) in zip(axes, specs):
        for mode, points in sorted(series.items()):
            xs = sorted(i for i, r in points.items() if r.get(key) is not None)
            ys = [points[x][key] for x in xs]
            if xs:
                ax.plot(xs, ys, marker="o", label=mode)
        ax.set_ylabel(label)
        ax.grid(True, which="both", alpha=0.3)
        ax.set_xscale("log", base=2)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("input sequence length (tokens, log2)")
    fig.suptitle("Length sweep")
    fig.tight_layout()
    out = run_dir / "sweep_ttft_itl.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def pct_change(value, baseline):
    try:
        value, baseline = float(value), float(baseline)
    except (TypeError, ValueError):
        return None
    if baseline == 0:
        return None
    return (value - baseline) / baseline * 100.0


def fmt(value, digits=2):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--baseline-mode", default="sglang_spec")
    args = ap.parse_args()

    run_dir: Path = args.run_dir
    modes = sorted(
        p.name for p in run_dir.iterdir()
        if p.is_dir() and (p / "server.json").exists())
    if not modes:
        raise SystemExit(f"no modes with server.json under {run_dir}")

    perf_rows = []
    for mode in modes:
        for scenario_dir in sorted((run_dir / mode / "perf").glob("*")):
            if scenario_dir.is_dir():
                perf_rows.append(perf_row(mode, scenario_dir, args.baseline_mode))
    perf_rows.sort(key=lambda r: (r["scenario"], r["mode"]))

    acc_rows = {mode: accuracy_row(mode, run_dir / mode / "accuracy.json")
                for mode in modes}

    base = {r["scenario"]: r for r in perf_rows if r["mode"] == args.baseline_mode}
    lines = [f"# Megakernel benchmark report — {run_dir.name}", ""]
    suite = load_json(run_dir / "suite.json") or {}
    if suite:
        lines += ["```", json.dumps(suite, indent=2), "```", ""]

    lines += [
        "## Latency and throughput",
        "",
        "Acceptance rate is a ratio (accepted drafts / proposed drafts); "
        "accept length is tokens per verify step.",
        "",
        "| scenario | mode | TTFT p50 ms | ITL p50 ms | out tok/s/user | out tok/s "
        "| req lat p50 ms | accept len | accept rate | errors |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in perf_rows:
        lines.append(
            "| {scenario} | {mode} | {ttft} | {itl} | {tpu} | {tpt} | {lat} "
            "| {alen} | {arate} | {err} |".format(
                scenario=r["scenario"], mode=r["mode"],
                ttft=fmt(r.get("time_to_first_token.p50")),
                itl=fmt(r.get("inter_token_latency.p50"), 3),
                tpu=fmt(r.get("output_token_throughput_per_user.avg")),
                tpt=fmt(r.get("output_token_throughput.avg")),
                lat=fmt(r.get("request_latency.p50")),
                alen=fmt(r.get("spec_decode_token_weighted_acceptance_length.avg"), 3),
                arate=fmt(r.get("spec_decode_overall_draft_acceptance_rate.avg"), 3),
                err=r.get("error_request_count.avg", r.get("error") or 0),
            ))

    if base:
        lines += ["", f"## Change vs `{args.baseline_mode}` (p50 ITL, output tok/s)", ""]
        lines += ["| scenario | mode | ITL Δ% | out tok/s Δ% |", "| --- | --- | --- | --- |"]
        for r in perf_rows:
            b = base.get(r["scenario"])
            if not b or b["mode"] == r["mode"]:
                continue
            lines.append(
                "| {} | {} | {} | {} |".format(
                    r["scenario"], r["mode"],
                    fmt(pct_change(r.get("inter_token_latency.p50"),
                                   b.get("inter_token_latency.p50"))),
                    fmt(pct_change(r.get("output_token_throughput.avg"),
                                   b.get("output_token_throughput.avg")))))

    series = sweep_series(perf_rows)
    if series:
        lines += ["", "## Length sweep", "",
                  "| ISL | OSL | mode | TTFT p50 ms | ITL p50 ms "
                  "| out tok/s/user | accept len |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        flat = [(isl, row) for points in series.values()
                for isl, row in points.items()]
        for isl, r in sorted(flat, key=lambda x: (x[0], x[1]["mode"])):
            m = SWEEP_RE.match(r["scenario"])
            lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                isl, m.group(2), r["mode"],
                fmt(r.get("time_to_first_token.p50")),
                fmt(r.get("inter_token_latency.p50"), 3),
                fmt(r.get("output_token_throughput_per_user.avg")),
                fmt(r.get("spec_decode_token_weighted_acceptance_length.avg"), 3)))
        png = plot_sweep(run_dir, series)
        if png:
            lines += ["", f"![length sweep]({png.name})", ""]

    lines += ["", "## Greedy accuracy replay", ""]
    lines += ["| mode | requests | failed | out tokens | wall s | accept len | accept rate |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for mode in modes:
        a = acc_rows.get(mode) or {}
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            mode, fmt(a.get("acc_requests")), fmt(a.get("acc_failed")),
            fmt(a.get("acc_mean_output_tokens")), fmt(a.get("acc_mean_wall_s")),
            fmt(a.get("acc_mean_accept_length"), 3),
            fmt(a.get("acc_mean_accept_rate"), 3)))

    qrows = {mode: quality_row(mode, run_dir / mode, run_dir, args.baseline_mode)
             for mode in modes}
    if any(qrows.values()):
        lines += ["", "## Model accuracy (aiperf accuracy mode)", "",
                  "Optional end-to-end quality check; greedy, paired by problem.",
                  "",
                  "| mode | problems | accuracy | unparsed | delta pp vs baseline | sign-test p |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for mode in modes:
            q = qrows.get(mode) or {}
            lines.append("| {} | {} | {} | {} | {} | {} |".format(
                mode, fmt(q.get("quality_problems")),
                fmt(q.get("quality_accuracy")), fmt(q.get("quality_unparsed")),
                fmt(q.get("quality_delta_pp")), fmt(q.get("quality_sign_test_p"))))
        compares = sorted((run_dir / "quality").glob("*.md"))
        if compares:
            lines += [""]
            for path in compares:
                lines.append(path.read_text())

    compares = sorted((run_dir / "accuracy").glob("*.md"))
    if compares:
        lines += ["", "## Accuracy diffs", ""]
        for path in compares:
            lines.append(path.read_text())

    report = "\n".join(lines) + "\n"
    (run_dir / "report.md").write_text(report)

    keys = sorted({k for r in perf_rows for k in r} |
                  {k for a in acc_rows.values() for k in a})
    with (run_dir / "summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["mode", "scenario"] +
                                [k for k in keys if k not in ("mode", "scenario")])
        writer.writeheader()
        for r in perf_rows:
            writer.writerow({**acc_rows.get(r["mode"], {}), **r})
    print(report)
    print(f"wrote {run_dir / 'report.md'} and {run_dir / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
