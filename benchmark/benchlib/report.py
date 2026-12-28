"""Read standard artifacts and produce summary.csv / report.md / compare files."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml

from .compare import pair_quality, perf_delta


def _load(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _num(value: Any, digits: int = 2) -> str:
    if value is None or isinstance(value, bool):
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def _get(mapping: dict[str, Any], dotted: str, default: Any = None) -> Any:
    cur: Any = mapping
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def collect(run_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    perf_rows: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    for point_dir in sorted((run_dir / "points").glob("*")) if (run_dir / "points").exists() else []:
        point = _load(point_dir / "point.json")
        metrics = _load(point_dir / "metrics.json")
        if not point:
            continue
        server = point.get("server", {})
        workload = point.get("workload", {})
        values = metrics.get("metrics", {})
        perf_rows.append(
            {
                "suite": point.get("suite", "perf"),
                "tool": _get(metrics, "tool.name", ""),
                "tool_version": _get(metrics, "tool.version", ""),
                "scope": metrics.get("reporting_scope", point.get("reporting_scope", "")),
                "mode": server.get("mode"),
                "steps": server.get("steps"),
                "ctx": server.get("context_length"),
                "mem": server.get("mem"),
                "bs": workload.get("batch_size") or server.get("concurrency"),
                "isl": workload.get("isl"),
                "osl": workload.get("osl"),
                "requests": workload.get("requests"),
                "ttft_ms": _get(values, "ttft_ms.avg"),
                "decode_tpot_ms": _get(values, "decode_tpot_ms.avg"),
                "steady_tpot_ms": _get(values, "steady_decode_tpot_ms.avg"),
                "chunk_itl_ms": _get(values, "chunk_itl_ms.avg"),
                "itl_p50": _get(values, "chunk_itl_ms.p50"),
                "itl_p99": _get(values, "chunk_itl_ms.p99"),
                "out_tok_s": _get(values, "out_tok_s.avg"),
                "decode_tok_s_user": _get(values, "decode_tok_s_user.avg"),
                "steady_tok_s_user": _get(values, "steady_decode_tok_s_user.avg"),
                "req_latency_ms": _get(values, "req_latency_ms.avg"),
                "accept_length": _get(values, "accept_length.avg"),
                "accept_len_std": _get(values, "accept_length.std"),
                "accept_len_n": _get(values, "accept_length.n"),
                "accept_rate": _get(values, "accept_rate.avg"),
                "input_tokens": values.get("input_tokens"),
                "output_tokens": values.get("output_tokens"),
                "completed": values.get("requests_completed"),
                "failed": values.get("requests_failed"),
                "status": metrics.get("status", "missing"),
                "dir": str(point_dir),
            }
        )
    quality_root = run_dir / "quality"
    for point_dir in sorted(quality_root.glob("*")) if quality_root.exists() else []:
        quality = _load(point_dir / "quality.json")
        if not quality:
            continue
        run_yml = _load(run_dir / "run.json")
        quality_rows.append(
            {
                "tool": _get(quality, "tool.name", ""),
                "tool_version": _get(quality, "tool.version", ""),
                "benchmark": quality.get("benchmark"),
                "accuracy": _get(quality, "metrics.accuracy"),
                "correct": _get(quality, "metrics.correct"),
                "total": _get(quality, "metrics.total"),
                "unparsed": _get(quality, "metrics.unparsed"),
                "ttft_ms": _get(quality, "performance.ttft_ms.avg"),
                "decode_tpot_ms": _get(quality, "performance.decode_tpot_ms.avg"),
                "decode_tok_s": _get(quality, "performance.decode_tok_s_user.p50"),
                "itl_p50": _get(quality, "performance.chunk_itl_p50_ms.p50"),
                "steady_tpot_ms": _get(quality, "performance.steady_decode_tpot_ms.p50"),
                "steady_tok_s_user": _get(quality, "performance.steady_decode_tok_s_user.p50"),
                "accept_length": _get(quality, "performance.accept_length.avg"),
                "status": quality.get("status", "missing"),
                "samples": quality.get("samples", []),
                "dir": str(point_dir),
                "_run": run_yml,
            }
        )
    from .metrics import steady_decode_metrics

    for row in perf_rows:
        if row.get("steady_tpot_ms") is None:
            row["steady_tpot_ms"], row["steady_tok_s_user"] = steady_decode_metrics(
                row.get("itl_p50"), row.get("accept_length")
            )
    for row in quality_rows:
        if row.get("steady_tpot_ms") is None:
            row["steady_tpot_ms"], row["steady_tok_s_user"] = steady_decode_metrics(
                row.get("itl_p50"), row.get("accept_length")
            )
    perf_rows.sort(key=lambda row: (row["mode"], row["steps"], row["ctx"], row["bs"], row["isl"], row["osl"]))
    return perf_rows, quality_rows


def _quality_key(point_id: str) -> tuple[Any, ...]:
    parts = point_id.split("__")
    values: dict[str, str] = {}
    for part in parts[1:]:
        for prefix in ("mtp", "ctx", "bs"):
            if part.startswith(prefix):
                values[prefix] = part[len(prefix) :]
    return (parts[1] if len(parts) > 1 else "", values.get("mtp"), values.get("ctx"), values.get("bs"))


def generate_report(run_dir: Path) -> Path:
    perf_rows, quality_rows = collect(run_dir)
    run_json = _load(run_dir / "run.json")
    run_yml_path = run_dir / "run.yml"
    run_yml: dict[str, Any] = {}
    if run_yml_path.exists():
        with run_yml_path.open("r", encoding="utf-8") as fh:
            run_yml = yaml.safe_load(fh) or {}
    baseline = str(_get(run_yml, "run.baseline", _get(run_yml, "stack.baseline_mode", "sglang_spec")))

    summary_path = run_dir / "summary.csv"
    columns = [
        "suite",
        "tool",
        "tool_version",
        "scope",
        "mode",
        "steps",
        "ctx",
        "mem",
        "bs",
        "isl",
        "osl",
        "requests",
        "ttft_ms",
        "decode_tpot_ms",
        "steady_tpot_ms",
        "chunk_itl_ms",
        "itl_p50",
        "itl_p99",
        "out_tok_s",
        "decode_tok_s_user",
        "steady_tok_s_user",
        "req_latency_ms",
        "accept_length",
        "accept_len_std",
        "accept_len_n",
        "accept_rate",
        "input_tokens",
        "output_tokens",
        "completed",
        "failed",
        "status",
        "dir",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in perf_rows:
            writer.writerow({key: row.get(key) for key in columns})

    compare_dir = run_dir / "compare"
    compare_dir.mkdir(exist_ok=True)

    perf_compare: list[dict[str, Any]] = []
    by_key: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for row in perf_rows:
        key = (row["steps"], row["ctx"], row["bs"], row["isl"], row["osl"])
        by_key.setdefault(key, {})[str(row["mode"])] = row
    for key, modes in sorted(by_key.items()):
        base = modes.get(baseline)
        if base is None or base.get("status") != "ok":
            continue
        for mode, candidate in modes.items():
            if mode == baseline or candidate.get("status") != "ok":
                continue
            delta = perf_delta(base, candidate)
            perf_compare.append(
                {
                    "baseline": baseline,
                    "candidate": mode,
                    "steps": key[0],
                    "ctx": key[1],
                    "bs": key[2],
                    "isl": key[3],
                    "osl": key[4],
                    "baseline_tpot_ms": base.get("decode_tpot_ms"),
                    "candidate_tpot_ms": candidate.get("decode_tpot_ms"),
                    "baseline_out_tok_s": base.get("out_tok_s"),
                    "candidate_out_tok_s": candidate.get("out_tok_s"),
                    "baseline_accept_length": base.get("accept_length"),
                    "candidate_accept_length": candidate.get("accept_length"),
                    "baseline_accept_rate": base.get("accept_rate"),
                    "candidate_accept_rate": candidate.get("accept_rate"),
                    **delta,
                }
            )
    perf_compare_path = compare_dir / "perf_compare.csv"
    if perf_compare:
        with perf_compare_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(perf_compare[0]))
            writer.writeheader()
            writer.writerows(perf_compare)
    elif perf_compare_path.exists():
        perf_compare_path.unlink()

    quality_compare: list[dict[str, Any]] = []
    quality_by_key: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for row in quality_rows:
        mode, mtp, ctx, bs = _quality_key(Path(row["dir"]).name)
        quality_by_key.setdefault((mtp, ctx, bs), {})[mode] = row
    for key, modes in sorted(quality_by_key.items()):
        base = modes.get(baseline)
        if base is None or base.get("status") != "ok":
            continue
        for mode, candidate in modes.items():
            if mode == baseline or candidate.get("status") != "ok":
                continue
            pair = pair_quality(base, candidate)
            quality_compare.append(
                {
                    "baseline": baseline,
                    "candidate": mode,
                    "steps": key[0],
                    "ctx": key[1],
                    "bs": key[2],
                    "baseline_accuracy": base.get("accuracy"),
                    "candidate_accuracy": candidate.get("accuracy"),
                    **pair,
                }
            )
    quality_compare_path = compare_dir / "quality_compare.csv"
    if quality_compare:
        with quality_compare_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(quality_compare[0]))
            writer.writeheader()
            writer.writerows(quality_compare)
    elif quality_compare_path.exists():
        quality_compare_path.unlink()

    lines = [
        f"# Benchmark report: {run_json.get('run_id', run_dir.name)}",
        "",
        f"- run dir: `{run_dir}`",
        f"- status: `{run_json.get('status', 'unknown')}`",
        f"- baseline: `{baseline}`",
        "",
        "## Performance",
        "",
        "| mode | steps | ctx | bs | ISL | OSL | TTFT ms | TPOT ms | steady TPOT | ITL avg | ITL p50 | ITL p99 | out tok/s | user tok/s | steady TPS | accept len | accept σ | accept rate | done/fail | status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in perf_rows:
        lines.append(
            "| {mode} | {steps} | {ctx} | {bs} | {isl} | {osl} | {ttft} | {tpot} | {stpot} | {itl} | {itl50} | {itl99} | {out} | {user} | {stps} | {alen} | {astd} | {arate} | {done}/{fail} | {status} |".format(
                mode=row["mode"],
                steps=row["steps"],
                ctx=row["ctx"],
                bs=row["bs"],
                isl=row["isl"],
                osl=row["osl"],
                ttft=_num(row["ttft_ms"]),
                tpot=_num(row["decode_tpot_ms"], 3),
                stpot=_num(row["steady_tpot_ms"], 3),
                itl=_num(row["chunk_itl_ms"], 3),
                itl50=_num(row["itl_p50"], 1),
                itl99=_num(row["itl_p99"], 1),
                out=_num(row["out_tok_s"]),
                user=_num(row["decode_tok_s_user"]),
                stps=_num(row["steady_tok_s_user"]),
                alen=_num(row["accept_length"], 3),
                astd=_num(row["accept_len_std"], 3),
                arate=_num(row["accept_rate"], 3),
                done=_num(row["completed"], 0),
                fail=_num(row["failed"], 0),
                status=row["status"],
            )
        )

    if perf_compare:
        lines.extend(
            [
                "",
                "## Performance comparison",
                "",
                "| candidate | steps | ctx | bs | ISL | TPOT speedup | out tok/s speedup | TTFT % | accept len Δ | accept rate Δ |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in perf_compare:
            lines.append(
                "| {candidate} | {steps} | {ctx} | {bs} | {isl} | {tp} | {out} | {ttft} | {alen} | {arate} |".format(
                    candidate=row["candidate"],
                    steps=row["steps"],
                    ctx=row["ctx"],
                    bs=row["bs"],
                    isl=row["isl"],
                    tp=_num(row["tpot_speedup"], 3),
                    out=_num(row["out_tok_s_speedup"], 3),
                    ttft=_num(row["ttft_pct"], 1),
                    alen=_num(row["accept_length_delta"], 3),
                    arate=_num(row["accept_rate_delta"], 3),
                )
            )

    if quality_rows:
        lines.extend(
            [
                "",
                "## Quality",
                "",
                "| tool | mode | steps | ctx | bs | accuracy | correct/total | unparsed | TTFT ms | TPOT ms | steady TPOT | decode tok/s | steady TPS | accept len | status |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for row in quality_rows:
            mode, mtp, ctx, bs = _quality_key(Path(row["dir"]).name)
            lines.append(
                "| {tool} | {mode} | {steps} | {ctx} | {bs} | {acc} | {correct}/{total} | {unparsed} | {ttft} | {tpot} | {stpot} | {out} | {stps} | {alen} | {status} |".format(
                    tool=row["tool"],
                    mode=mode,
                    steps=mtp,
                    ctx=ctx,
                    bs=bs,
                    acc=_num(row["accuracy"]),
                    correct=_num(row["correct"], 0),
                    total=_num(row["total"], 0),
                    unparsed=_num(row["unparsed"], 0),
                    ttft=_num(row["ttft_ms"]),
                    tpot=_num(row["decode_tpot_ms"], 3),
                    stpot=_num(row.get("steady_tpot_ms"), 3),
                    out=_num(row["decode_tok_s"]),
                    stps=_num(row.get("steady_tok_s_user")),
                    alen=_num(row["accept_length"], 3),
                    status=row["status"],
                )
            )

    if quality_compare:
        lines.extend(
            [
                "",
                "## Quality comparison",
                "",
                "| candidate | steps | ctx | bs | baseline acc | candidate acc | wins | losses | ties | McNemar p |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in quality_compare:
            lines.append(
                "| {candidate} | {steps} | {ctx} | {bs} | {base} | {cand} | {wins} | {losses} | {ties} | {p} |".format(
                    candidate=row["candidate"],
                    steps=row["steps"],
                    ctx=row["ctx"],
                    bs=row["bs"],
                    base=_num(row["baseline_accuracy"]),
                    cand=_num(row["candidate_accuracy"]),
                    wins=row["candidate_only"],
                    losses=row["baseline_only"],
                    ties=row["both_pass"] + row["both_fail"],
                    p=_num(row["mcnemar_p"], 4),
                )
            )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `decode_tpot_ms` maps AISBench `TPOT`; `chunk_itl_ms` maps AISBench `ITL` (real SSE chunk gap).",
            "- `decode_tok_s_user = 1000 / decode_tpot_ms`; do not use AISBench `OutputTokenThroughput` as per-user decode speed.",
            "- `steady_tpot_ms = itl_p50 / accept_length` (and `steady_tok_s_user = 1000 / steady_tpot_ms`) measures prefill-free steady-state decode speed, immune to chunked-prefill stalls after token 1.",
            "- `accept_length = sum(completion_tokens) / sum(spec_verify_ct)`; `accept_rate = sum(correct_drafts) / sum(proposed_drafts)`.",
            "- Different tools are calibrated, not assumed identical. Compare rows only within the same `scope` and tool.",
            "",
        ]
    )
    report_path = run_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
