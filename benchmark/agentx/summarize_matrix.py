#!/usr/bin/env python3
"""Aggregate a sweep_matrix run, tolerating partial and broken results.

    summarize_matrix.py --run-root results/20261202_xxxx_bs_matrix

Reads whatever exists under the run root — ``manifest.csv`` rows (including
``launch_failed`` / ``unhealthy`` / ``server_down`` / ``failed``), plus every
``profile_export_aiperf.json`` that made it to disk — and writes
``summary.csv`` and ``summary.md`` next to it.

Nothing here raises on missing or corrupt input: an interrupted matrix still
produces a usable summary of what already ran.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

PERF_KEYS = {
    "ttft_p50": ("time_to_first_token", "p50"),
    "itl_p50": ("inter_token_latency", "p50"),
    "tok_s_user": ("output_token_throughput_per_user", "avg"),
    "accept_len": ("spec_decode_token_weighted_acceptance_length", "avg"),
    "accept_rate": ("spec_decode_overall_draft_acceptance_rate", "avg"),
    "errors": ("error_request_count", "avg"),
}

POINT_RE = re.compile(
    r"^(?P<mode>[^/]+)/bs(?P<bs>\d+)/mtp(?P<mtp>\d+)/sweep_isl(?P<isl>\d+)_osl(?P<osl>\d+)$"
)
EXTRA_RE = re.compile(
    r"^(?P<mode>[^/]+)/mtp(?P<mtp>\d+)/(?:perf/(?P<kind>decode)(?:_isl(?P<isl>\d+)_osl(?P<osl>\d+))?"
    r"|(?P<kind2>agentx))$"
)

COLUMNS = [
    "mode", "ctx", "mem", "mtp", "bs", "isl", "osl", "requests",
    "ttft_p50", "itl_p50", "tok_s_user", "accept_len", "accept_rate",
    "errors", "status", "artifact",
]


def load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def metric(doc: dict, key: tuple[str, str]):
    stats = doc.get(key[0]) if isinstance(doc, dict) else None
    if not isinstance(stats, dict):
        return None
    value = stats.get(key[1])
    return value if isinstance(value, (int, float)) else None


def manifest_rows(run_root: Path) -> dict[tuple, dict]:
    path = run_root / "manifest.csv"
    rows: dict[tuple, dict] = {}
    if not path.exists():
        return rows
    with path.open(newline="") as fh:
        for rec in csv.DictReader(fh):
            try:
                # ctx is implied by (mode, bs) within a run; keying without it
                # lets a discovered artifact merge with its manifest row.
                key = (
                    rec.get("mode", ""),
                    int(rec.get("steps") or 0),
                    int(rec.get("bs") or 0),
                    int(rec.get("isl") or 0),
                    int(rec.get("osl") or 0),
                )
            except ValueError:
                continue
            rows[key] = rec
    return rows


def discover(run_root: Path) -> list[dict]:
    records: list[dict] = []
    for json_path in sorted(run_root.rglob("profile_export_aiperf.json")):
        try:
            rel = json_path.parent.relative_to(run_root)
        except ValueError:
            continue
        match = POINT_RE.match(str(rel)) or EXTRA_RE.match(str(rel))
        if not match:
            continue
        doc = load_json(json_path) or {}
        groups = match.groupdict()
        row = {
            "mode": groups["mode"],
            "bs": int(groups.get("bs") or 1),
            "mtp": int(groups["mtp"]),
            "isl": int(groups.get("isl") or 0),
            "osl": int(groups.get("osl") or 0),
            "kind": groups.get("kind") or groups.get("kind2") or "sweep",
            "status": "ok" if doc else "bad_json",
            "artifact": str(json_path.parent),
        }
        for name, key in PERF_KEYS.items():
            row[name] = metric(doc, key)
        records.append(row)
    return records


def merge(run_root: Path) -> list[dict]:
    by_key = manifest_rows(run_root)
    rows: list[dict] = []
    seen: set[tuple] = set()
    for rec in discover(run_root):
        key = (rec["mode"], rec["mtp"], rec["bs"], rec["isl"], rec["osl"])
        manifest = by_key.get(key, {})
        rec["ctx"] = manifest.get("ctx", "")
        rec["mem"] = manifest.get("mem", "")
        rec["requests"] = manifest.get("requests", "")
        if manifest.get("status") and manifest["status"] != "ok":
            # The manifest's failure label wins over a stray artifact.
            rec["status"] = manifest["status"]
        seen.add(key)
        rows.append(rec)
    for key, rec in by_key.items():
        if key in seen:
            continue
        mode, mtp, bs, isl, osl = key
        rows.append({
            "mode": mode, "ctx": rec.get("ctx", ""), "mem": rec.get("mem", ""),
            "mtp": mtp, "bs": bs, "isl": isl, "osl": osl, "kind": "sweep",
            "requests": rec.get("requests", ""),
            **{name: None for name in PERF_KEYS},
            "status": rec.get("status", "missing"),
            "artifact": rec.get("artifact", ""),
        })
    rows.sort(key=lambda r: (str(r["mode"]), int(r["mtp"]), int(r["bs"]), int(r["isl"])))
    return rows


def write_csv(run_root: Path, rows: list[dict]) -> None:
    with (run_root / "summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for rec in rows:
            writer.writerow({k: ("" if rec.get(k) is None else rec.get(k)) for k in COLUMNS})


def fmt(value, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def write_markdown(run_root: Path, rows: list[dict]) -> None:
    lines = [f"# sweep_matrix summary — {run_root.name}", ""]

    extras: list[str] = []

    def group_of(path: Path) -> tuple[str, str]:
        rel = path.relative_to(run_root).parts
        mode = rel[0]
        mtp = next((p.removeprefix("mtp") for p in rel if re.fullmatch(r"mtp\d+", p)), "?")
        return mode, mtp

    for acc in sorted(run_root.rglob("accuracy.json")):
        if "quality" in acc.parts or "accuracy" not in acc.parent.name:
            continue
        mode, mtp = group_of(acc)
        extras.append(f"| {mode} | {mtp} | accuracy | ok | {acc} |")
    for qual in sorted(run_root.rglob("quality/accuracy_results.csv")):
        mode, mtp = group_of(qual)
        ctx_tag = next((p for p in qual.relative_to(run_root).parts if re.fullmatch(r"ctx\d+", p)), "")
        suffix = f" ({ctx_tag})" if ctx_tag else ""
        extras.append(f"| {mode} | {mtp} | quality{suffix} | ok | {qual} |")

    if not rows:
        lines += ["运行目录里还没有任何性能点。", ""]
        if extras:
            lines += ["## 附加检查", "",
                      "| mode | MTP | 项 | 状态 | 产物 |", "| --- | --- | --- | --- | --- |"]
            lines += extras
        (run_root / "summary.md").write_text("\n".join(lines) + "\n")
        return

    coverage: dict[tuple[str, int], dict[str, int]] = {}
    for rec in rows:
        bucket = coverage.setdefault((str(rec["mode"]), int(rec["mtp"])), {})
        bucket[str(rec["status"])] = bucket.get(str(rec["status"]), 0) + 1
    lines += ["## 覆盖情况", "", "| mode | MTP | ok | 失败/跳过 |", "| --- | --- | --- | --- |"]
    for (mode, mtp), bucket in sorted(coverage.items()):
        ok = bucket.get("ok", 0)
        bad = sum(v for k, v in bucket.items() if k != "ok")
        lines.append(f"| {mode} | {mtp} | {ok} | {bad} |")

    if extras:
        lines += ["", "## 附加检查", "",
                  "| mode | MTP | 项 | 状态 | 产物 |", "| --- | --- | --- | --- | --- |"]
        lines += extras

    lines += ["", "## 明细", ""]
    current = None
    for rec in rows:
        group = (rec["mode"], rec.get("ctx") or "", rec.get("mem") or "", rec["mtp"], rec["bs"])
        if group != current:
            current = group
            lines += [
                "",
                f"### {group[0]} · ctx={group[1] or '?'} · MEM={group[2] or '?'} · "
                f"MTP={group[3]} · BS={group[4]}",
                "",
                "| ISL | OSL | TTFT p50 ms | ITL p50 ms | tok/s/user | accept len | accept rate | status |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        lines.append(
            "| {isl} | {osl} | {ttft} | {itl} | {tps} | {alen} | {arate} | {status} |".format(
                isl=rec["isl"], osl=rec["osl"],
                ttft=fmt(rec.get("ttft_p50"), 0),
                itl=fmt(rec.get("itl_p50"), 2),
                tps=fmt(rec.get("tok_s_user"), 1),
                alen=fmt(rec.get("accept_len"), 2),
                arate=fmt(rec.get("accept_rate"), 3),
                status=rec["status"],
            )
        )
    (run_root / "summary.md").write_text("\n".join(lines) + "\n")


def pivot(run_root: Path, rows: list[dict]) -> None:
    """One table per (mode, ctx, bs): ISL down, MTP across."""
    groups: dict[tuple, dict[int, dict[int, dict]]] = {}
    for rec in rows:
        if rec["status"] not in ("ok", "failed"):
            continue
        key = (str(rec["mode"]), rec.get("ctx") or "", int(rec["bs"]))
        groups.setdefault(key, {}).setdefault(int(rec["isl"]), {})[int(rec["mtp"])] = rec
    if not groups:
        return
    lines = [f"# MTP pivot — {run_root.name}", "",
             "单元格 = `ITL p50 ms / accept length`；同一 (mode, 上下文, BS) 下横向比较 MTP。", ""]
    for (mode, ctx, bs), by_isl in sorted(groups.items()):
        mtps = sorted({m for per in by_isl.values() for m in per})
        lines += ["", f"## {mode} · ctx={ctx or '?'} · BS={bs}", "",
                  "| ISL | " + " | ".join(f"MTP={m}" for m in mtps) + " |",
                  "| --- | " + " | ".join("---" for _ in mtps) + " |"]
        for isl in sorted(by_isl):
            cells = []
            for mtp in mtps:
                rec = by_isl[isl].get(mtp)
                if not rec or rec.get("itl_p50") is None:
                    cells.append("-")
                else:
                    cells.append(f"{rec['itl_p50']:.2f} / {fmt(rec.get('accept_len'), 2)}")
            lines.append(f"| {isl} | " + " | ".join(cells) + " |")
    (run_root / "pivot.md").write_text("\n".join(lines) + "\n")


def plot_curves(run_root: Path, rows: list[dict]) -> list[Path]:
    """ITL vs ISL, one line per MTP, one panel per (mode, ctx)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    groups: dict[tuple, dict[int, list[tuple[int, float]]]] = {}
    for rec in rows:
        if rec["status"] != "ok" or rec.get("itl_p50") is None:
            continue
        key = (str(rec["mode"]), rec.get("ctx") or "", int(rec["bs"]))
        groups.setdefault(key, {}).setdefault(int(rec["mtp"]), []).append(
            (int(rec["isl"]), float(rec["itl_p50"]))
        )
    written: list[Path] = []
    for (mode, ctx, bs), by_mtp in sorted(groups.items()):
        fig, ax = plt.subplots(figsize=(7, 4))
        for mtp in sorted(by_mtp):
            pts = sorted(by_mtp[mtp])
            ax.plot([p[0] for p in pts], [p[1] for p in pts],
                    marker="o", markersize=3, label=f"MTP={mtp}")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("ISL (tokens)")
        ax.set_ylabel("ITL p50 (ms)")
        ax.set_title(f"{mode} · ctx={ctx or '?'} · BS={bs}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        tag = f"matrix_itl_{mode}_ctx{ctx or 'na'}_bs{bs}.png"
        out = run_root / tag
        fig.savefig(out, dpi=130)
        plt.close(fig)
        written.append(out)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", required=True, type=Path)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    root: Path = args.run_root
    if not root.exists():
        print(f"no such run root: {root}")
        return 0
    rows = merge(root)
    write_csv(root, rows)
    write_markdown(root, rows)
    pivot(root, rows)
    plots = [] if args.no_plot else plot_curves(root, rows)
    ok = sum(1 for r in rows if r["status"] == "ok")
    print(f"{len(rows)} rows ({ok} ok) -> {root/'summary.csv'}, {root/'summary.md'}, "
          f"{root/'pivot.md'}" + (f", {len(plots)} png" if plots else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
