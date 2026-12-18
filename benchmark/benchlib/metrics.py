"""Normalise tool-specific output into ``bench.metrics.v1``."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def dump_json(path: Path | str, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def load_json(path: Path | str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    text = str(value).strip()
    match = _NUMBER_RE.search(text)
    if not match:
        return None
    try:
        parsed = float(match.group(0))
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def stat_block(source: Any, stat: str = "avg", n: int | None = None) -> dict[str, Any]:
    """Build ``{avg, p50, p99, n}`` from a tool metric mapping."""
    if not isinstance(source, dict):
        return {"avg": None, "p50": None, "p99": None, "n": n}
    avgs = {
        "avg": number(source.get(stat, source.get("avg", source.get("Average")))),
        "p50": number(source.get("p50", source.get("Median", source.get("median")))),
        "p99": number(source.get("p99", source.get("P99"))),
        "n": n,
    }
    return avgs


def tool_version(command: str) -> str:
    try:
        result = subprocess.run(
            [command, "--version"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    text = (result.stdout or result.stderr).strip().splitlines()
    return text[0] if text else "unknown"


def package_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "unknown"


def steady_decode_metrics(
    itl_p50_ms: float | None, accept_length: float | None
) -> tuple[float | None, float | None]:
    """Prefill-free steady-state per-token decode TPOT (ms) and TPS (tok/s/user).

    Under prefill-first continuous batching, early requests wait for later
    requests' chunked prefills after emitting token 1, inflating ``(E2E - TTFT)``
    and average TPOT/ITL. The median inter-chunk gap (``ITL p50``) is immune to
    that one-time stall, so ``ITL p50 / accept_length`` (or ``ITL p50`` when
    non-speculative) tracks the server's pure decode batch speed within ~1-2%.
    """
    if itl_p50_ms is None or itl_p50_ms <= 0:
        return None, None
    divisor = accept_length if (accept_length is not None and accept_length > 0) else 1.0
    steady_tpot = itl_p50_ms / divisor
    return steady_tpot, 1000.0 / steady_tpot


def perf_metrics(
    *,
    tool: str,
    tool_version_value: str,
    reporting_scope: str,
    status: str,
    ttft_ms: float | None,
    tpot_ms: float | None,
    itl_ms: float | None,
    out_tok_s: float | None,
    req_latency_ms: float | None,
    input_tokens: float | None,
    output_tokens: float | None,
    completed: float | None,
    failed: float | None,
    accept_length: float | None = None,
    accept_rate: float | None = None,
    accept_stats: dict[str, Any] | None = None,
    itl_p50_ms: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    user_tok_s = 1000.0 / tpot_ms if tpot_ms else None
    steady_tpot_ms, steady_tok_s_user = steady_decode_metrics(itl_p50_ms, accept_length)
    accept_block: dict[str, Any] = {"avg": accept_length}
    if accept_stats:
        accept_block.update(accept_stats)
    payload: dict[str, Any] = {
        "schema": "bench.metrics.v1",
        "tool": {"name": tool, "version": tool_version_value},
        "reporting_scope": reporting_scope,
        "status": status,
        "metrics": {
            "ttft_ms": {"avg": ttft_ms, "p50": None, "p99": None, "n": None},
            "decode_tpot_ms": {"avg": tpot_ms, "p50": None, "p99": None, "n": None},
            "chunk_itl_ms": {"avg": itl_ms, "p50": itl_p50_ms, "p99": None, "n": None},
            "out_tok_s": {"avg": out_tok_s},
            "decode_tok_s_user": {"avg": user_tok_s},
            "steady_decode_tpot_ms": {"avg": steady_tpot_ms},
            "steady_decode_tok_s_user": {"avg": steady_tok_s_user},
            "req_latency_ms": {"avg": req_latency_ms, "p50": None, "p99": None},
            "accept_length": accept_block,
            "accept_rate": {"avg": accept_rate},
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "requests_completed": completed,
            "requests_failed": failed,
        },
        "raw": {},
    }
    if extra:
        payload.update(extra)
    return payload


def is_ok(payload: dict[str, Any]) -> bool:
    return payload.get("status") == "ok"
