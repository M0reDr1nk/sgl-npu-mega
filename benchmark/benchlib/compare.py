"""Paired comparisons for perf and quality results."""

from __future__ import annotations

import math
from typing import Any


def _f(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def perf_delta(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    def pct(name: str) -> float | None:
        base = _f(baseline.get(name))
        cand = _f(candidate.get(name))
        if base is None or cand is None or base == 0:
            return None
        return 100.0 * (cand - base) / base

    def tpot_speedup() -> float | None:
        base = _f(baseline.get("decode_tpot_ms"))
        cand = _f(candidate.get("decode_tpot_ms"))
        if base is None or cand is None or cand == 0:
            return None
        return base / cand

    def out_tok_s_speedup() -> float | None:
        base = _f(baseline.get("out_tok_s"))
        cand = _f(candidate.get("out_tok_s"))
        if base is None or cand is None or base == 0:
            return None
        return cand / base

    return {
        "ttft_pct": pct("ttft_ms"),
        "tpot_pct": pct("decode_tpot_ms"),
        "itl_pct": pct("chunk_itl_ms"),
        "out_tok_s_pct": pct("out_tok_s"),
        "user_tok_s_pct": pct("decode_tok_s_user"),
        "tpot_speedup": tpot_speedup(),
        "out_tok_s_speedup": out_tok_s_speedup(),
        "accept_length_delta": (
            (_f(candidate.get("accept_length")) or 0) - (_f(baseline.get("accept_length")) or 0)
            if candidate.get("accept_length") is not None
            and baseline.get("accept_length") is not None
            else None
        ),
        "accept_rate_delta": (
            (_f(candidate.get("accept_rate")) or 0) - (_f(baseline.get("accept_rate")) or 0)
            if candidate.get("accept_rate") is not None
            and baseline.get("accept_rate") is not None
            else None
        ),
    }


def pair_quality(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    base_samples = {row["id"]: row for row in baseline.get("samples", [])}
    cand_samples = {row["id"]: row for row in candidate.get("samples", [])}
    common = sorted(set(base_samples) & set(cand_samples))
    both_pass = both_fail = base_only = cand_only = 0
    for sample_id in common:
        base_ok = bool(base_samples[sample_id].get("passed"))
        cand_ok = bool(cand_samples[sample_id].get("passed"))
        if base_ok and cand_ok:
            both_pass += 1
        elif not base_ok and not cand_ok:
            both_fail += 1
        elif base_ok:
            base_only += 1
        else:
            cand_only += 1
    n = len(common)
    return {
        "paired": n,
        "baseline_correct": both_pass + base_only,
        "candidate_correct": both_pass + cand_only,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "baseline_only": base_only,
        "candidate_only": cand_only,
        "mcnemar_p": mcnemar_exact(base_only, cand_only),
    }


def mcnemar_exact(b: int, c: int) -> float | None:
    """Two-sided exact McNemar p-value (binomial on discordant pairs)."""
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)
