"""Markdown performance tables shared by reports and ad-hoc comparisons.

The tables follow ``docs/perf-report-template.md``:

* a latency/throughput table (TTFT, TPOT, ITL p50/p99, out tok/s, accept length);
* a chunk-level ITL table (p50/p90/p99/max).

ITL is the inter-*chunk* latency published by AISBench (``np.diff`` of the
streamed chunk timestamps), so under speculative decoding one chunk carries
``accept_length`` tokens and ``ITL / accept_length`` is the per-token cost.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import yaml

PointKey = tuple[int, int, int, int]
LoadedKey = tuple[str, int, int, int, int]

_TIMING_ROWS = {
    "ttft_ms": "TTFT",
    "decode_tpot_ms": "TPOT",
    "chunk_itl_ms": "ITL",
    "req_latency_ms": "E2EL",
}

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _load(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = _NUM_RE.search(str(value))
    return float(match.group(0)) if match else None


def _csv_stats(path: Path, metric: str) -> dict[str, float | None]:
    """Read ``Average/Median/P90/P99/Min/Max`` for one metric from a CSV."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return {}
    stats = rows[0][2:]
    for row in rows[1:]:
        if len(row) < 3 or row[0] != metric:
            continue
        values = dict(zip(stats, row[2:]))
        return {
            "p50": _num(values.get("Median")),
            "p90": _num(values.get("P90")),
            "p99": _num(values.get("P99")),
            "min": _num(values.get("Min")),
            "max": _num(values.get("Max")),
        }
    return {}


def _stat_block(
    payload: dict[str, Any], point_dir: Path, name: str
) -> dict[str, float | None]:
    block = dict((payload.get("metrics") or {}).get(name) or {})
    csv_name = _TIMING_ROWS.get(name)
    if csv_name and any(block.get(key) is None for key in ("p50", "p90", "p99", "max")):
        raw = (payload.get("raw") or {}).get("artifact_dir")
        candidates: list[Path] = []
        if raw:
            candidates.extend(sorted((Path(raw)).glob("*/performances/*/*.csv")))
        if not candidates:
            candidates = sorted(point_dir.glob("raw/*/performances/*/*.csv"))
        for path in candidates:
            extra = _csv_stats(path, csv_name)
            if extra:
                for key, value in extra.items():
                    if block.get(key) is None:
                        block[key] = value
                break
    return {key: _num(value) for key, value in block.items()}


def load_points(run_dir: Path) -> dict[LoadedKey, dict[str, Any]]:
    """Collect per-point numbers keyed by ``(mode, steps, bs, isl, osl)``."""
    rows: dict[LoadedKey, dict[str, Any]] = {}
    for point_dir in sorted((Path(run_dir) / "points").glob("*")):
        point = _load(point_dir / "point.json")
        metrics = _load(point_dir / "metrics.json")
        if not point or not metrics:
            continue
        server = point.get("server") or {}
        workload = point.get("workload") or {}
        mode = str(server.get("mode", ""))
        key = (
            mode,
            int(server.get("steps", 0)),
            int(workload.get("batch_size") or server.get("concurrency", 0)),
            int(workload.get("isl", 0)),
            int(workload.get("osl", 0)),
        )
        values = metrics.get("metrics") or {}
        rows[key] = {
            "mode": mode,
            "status": metrics.get("status", "missing"),
            "ttft_ms": _num((values.get("ttft_ms") or {}).get("avg")),
            "tpot_ms": _num((values.get("decode_tpot_ms") or {}).get("avg")),
            "out_tok_s": _num((values.get("out_tok_s") or {}).get("avg")),
            "accept": _num((values.get("accept_length") or {}).get("avg")),
            "accept_std": _num((values.get("accept_length") or {}).get("std")),
            "itl": _stat_block(metrics, point_dir, "chunk_itl_ms"),
            "ttft": _stat_block(metrics, point_dir, "ttft_ms"),
            "tpot": _stat_block(metrics, point_dir, "decode_tpot_ms"),
        }
    return rows


def _shape_rows(
    rows: dict[LoadedKey, dict[str, Any]], mode: str | None = None
) -> dict[PointKey, dict[str, Any]]:
    shaped: dict[PointKey, dict[str, Any]] = {}
    for (row_mode, steps, bs, isl, osl), row in rows.items():
        if mode is not None and row_mode != mode:
            continue
        shaped[(steps, bs, isl, osl)] = row
    return shaped


def _f(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _label(key: PointKey) -> str:
    _, _, isl, osl = key
    if isl % 1024 == 0 and osl % 1024 == 0:
        return f"{isl // 1024}K/{osl // 1024}K"
    return f"{isl}/{osl}"


def _delta(base: float | None, cand: float | None) -> str:
    if base is None or cand is None or base == 0:
        return "-"
    return f"{100.0 * (cand - base) / base:+.1f}%"


def _mode_name(rows: dict[PointKey, dict[str, Any]]) -> str:
    modes = {row["mode"] for row in rows.values() if row["mode"]}
    return "+".join(sorted(modes)) or "run"


def _run_baseline_mode(run_dir: Path) -> str:
    path = Path(run_dir) / "run.yml"
    if not path.exists():
        return "sglang_spec"
    with path.open("r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh) or {}
    run = payload.get("run") or {}
    return str(run.get("baseline") or payload.get("stack", {}).get("baseline_mode") or "sglang_spec")


def _short_mode(mode: str) -> str:
    if "mega" in mode:
        return "mega"
    if "sglang" in mode:
        return "sglang"
    return mode or "run"


def load_plan_points(run_dir: Path) -> set[PointKey]:
    """Planned ``(steps, bs, isl, osl)`` keys from ``plan.json``."""
    plan = _load(Path(run_dir) / "plan.json")
    keys: set[PointKey] = set()
    for group in plan.get("groups") or []:
        for point in group.get("points") or []:
            server = point.get("server") or {}
            workload = point.get("workload") or {}
            if "isl" not in workload or "osl" not in workload:
                continue
            keys.add(
                (
                    int(server.get("steps", 0)),
                    int(workload.get("batch_size") or server.get("concurrency", 0)),
                    int(workload.get("isl", 0)),
                    int(workload.get("osl", 0)),
                )
            )
    return keys


def _cell(
    rows: dict[PointKey, dict[str, Any]],
    key: PointKey,
    picker: Any,
    digits: int = 1,
) -> str:
    row = rows.get(key)
    if row is None:
        return "pending"
    if row.get("status") != "ok":
        return "failed"
    return _f(picker(row), digits)


def render_tables(
    baseline: Path,
    candidate: Path | None = None,
    *,
    title: str | None = None,
    include_perf: bool = True,
    include_itl: bool = True,
) -> str:
    loaded_base = load_points(baseline)
    loaded_cand = load_points(candidate) if candidate else {}
    if candidate is None:
        modes = sorted({row["mode"] for row in loaded_base.values() if row.get("mode")})
        if len(modes) > 2:
            raise ValueError(
                f"{baseline} contains modes {modes}; bench table compares at most two stacks"
            )
        if len(modes) == 2:
            baseline_mode = _run_baseline_mode(baseline)
            if baseline_mode not in modes:
                baseline_mode = modes[0]
            candidate_mode = next(mode for mode in modes if mode != baseline_mode)
            base_rows = _shape_rows(loaded_base, baseline_mode)
            cand_rows = _shape_rows(loaded_base, candidate_mode)
            candidate = baseline
        else:
            base_rows = _shape_rows(loaded_base)
            cand_rows = {}
    else:
        base_modes = sorted({row["mode"] for row in loaded_base.values() if row.get("mode")})
        cand_modes = sorted({row["mode"] for row in loaded_cand.values() if row.get("mode")})
        if len(base_modes) > 1 or len(cand_modes) > 1:
            raise ValueError(
                "bench table --baseline expects one mode per run directory"
            )
        base_rows = _shape_rows(loaded_base)
        cand_rows = _shape_rows(loaded_cand)
    planned = load_plan_points(baseline)
    if candidate:
        planned |= load_plan_points(candidate)
    if planned:
        keys = sorted(planned | set(base_rows) | set(cand_rows))
    elif candidate:
        keys = sorted(set(base_rows) & set(cand_rows))
    else:
        keys = sorted(base_rows)
    if not keys:
        raise ValueError("no matching points between the two runs")

    pairs: list[tuple[str, dict[PointKey, dict[str, Any]]]] = [
        (_short_mode(_mode_name(base_rows)), base_rows)
    ]
    if candidate:
        pairs.append((_short_mode(_mode_name(cand_rows)), cand_rows))

    lines: list[str] = []
    if title:
        lines.append(f"**{title}**")
        lines.append("")
    lines.append(f"- baseline: `{baseline}`")
    if candidate:
        lines.append(f"- candidate: `{candidate}`")
    lines.append(
        "- n=4 requests/point unless noted; ITL is chunk-level (one verify step per chunk)."
    )
    lines.append(
        "- `pending` = planned but not produced this time; `failed` = a result exists but its status is not ok."
    )
    lines.append("")

    if include_perf:
        header = ["MTP", "BS", "ISL/OSL"]
        rule = ["---", "---", "---"]
        for label, _ in pairs:
            header += [
                f"TTFT {label}",
                f"TPOT {label}",
                f"ITL p50 {label}",
                f"ITL p99 {label}",
                f"out tok/s {label}",
                f"accept {label}",
            ]
            rule += ["---:", "---:", "---:", "---:", "---:", "---:"]
        lines.append("### Performance")
        lines.append("")
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(rule) + "|")
        for key in keys:
            cells = [str(key[0]), str(key[1]), _label(key)]
            for _, rows in pairs:
                cells += [
                    _cell(rows, key, lambda row: row["ttft_ms"], 0),
                    _cell(rows, key, lambda row: row["tpot_ms"]),
                    _cell(rows, key, lambda row: row["itl"].get("p50")),
                    _cell(rows, key, lambda row: row["itl"].get("p99")),
                    _cell(rows, key, lambda row: row["out_tok_s"]),
                    _cell(rows, key, lambda row: row["accept"], 2),
                ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    if include_itl:
        header = ["MTP", "BS", "ISL/OSL"]
        rule = ["---", "---", "---"]
        for label, _ in pairs:
            header += [
                f"p50 {label}",
                f"p90 {label}",
                f"p99 {label}",
                f"max {label}",
            ]
            rule += ["---:", "---:", "---:", "---:"]
        if len(pairs) > 1:
            header += ["Δp50", "Δp99"]
            rule += ["---:", "---:"]
        lines.append("### ITL distribution (chunk level)")
        lines.append("")
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(rule) + "|")
        for key in keys:
            cells = [str(key[0]), str(key[1]), _label(key)]
            for _, rows in pairs:
                cells += [
                    _cell(rows, key, lambda row: row["itl"].get("p50")),
                    _cell(rows, key, lambda row: row["itl"].get("p90")),
                    _cell(rows, key, lambda row: row["itl"].get("p99")),
                    _cell(rows, key, lambda row: row["itl"].get("max"), 0),
                ]
            if len(pairs) > 1:
                bi = base_rows.get(key, {}).get("itl") or {}
                ci = cand_rows.get(key, {}).get("itl") or {}
                cells += [_delta(bi.get("p50"), ci.get("p50")), _delta(bi.get("p99"), ci.get("p99"))]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)
