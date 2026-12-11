"""AISBench model class that preserves SGLang's ``sglext.spec_tokens_details``.

AISBench's stock ``VLLMCustomAPIChat`` keeps only content, reasoning and usage.
SGLang returns speculative-decoding counters in an ``sglext`` object (a separate
stream chunk, or a response-level field).  This subclass captures that object in
``extra_details_data`` so the harness can aggregate accept length/rate from the
per-request ``*_details.jsonl`` file without modifying AISBench or SGLang.

It also records per-request timing for accuracy runs (``-m all``): AISBench only
timestamps requests in perf mode, so the subclass stamps the first chunk and
every following chunk itself and appends a compact sidecar line (enabled by
``BENCH_QUALITY_METRICS``).  The evaluator turns those lines into the same
TTFT/TPOT/ITL/accept blocks used by ``bench.metrics.v1``.

Only imported by the AISBench config files under ``configs/aisbench``.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from ais_bench.benchmark.models import VLLMCustomAPIChat

SIDECAR_ENV = "BENCH_QUALITY_METRICS"


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


class SGLangAPIChat(VLLMCustomAPIChat):
    is_chat_api = True

    @staticmethod
    def _capture_sglext(payload: dict[str, Any], output: Any) -> None:
        sglext = payload.get("sglext")
        if not isinstance(sglext, dict):
            return
        details = sglext.get("spec_tokens_details")
        if details:
            output.extra_details_data["spec_tokens_details"] = details

    async def parse_stream_response(self, json_content, output):
        stamps = output.__dict__.get("bench_chunk_stamps")
        if stamps is not None:
            stamps.append(time.perf_counter())
        await super().parse_stream_response(json_content, output)
        self._capture_sglext(json_content, output)

    async def parse_text_response(self, json_content, output):
        await super().parse_text_response(json_content, output)
        self._capture_sglext(json_content, output)

    async def stream_infer(self, request_body, output):
        stamps: list[float] = [time.perf_counter()]
        output.__dict__["bench_chunk_stamps"] = stamps
        try:
            await super().stream_infer(request_body, output)
        finally:
            self._emit_request_metrics(output, stamps)

    def _emit_request_metrics(self, output: Any, stamps: list[float]) -> None:
        path = os.environ.get(SIDECAR_ENV)
        if not path or not output.success or len(stamps) < 2:
            return
        ttft_ms = (stamps[1] - stamps[0]) * 1000.0
        e2e_ms = (stamps[-1] - stamps[0]) * 1000.0
        gaps = [later - earlier for earlier, later in zip(stamps[1:], stamps[2:])]
        output_tokens = int(output.output_tokens or 0)
        tpot_ms = (
            (e2e_ms - ttft_ms) / (output_tokens - 1) if output_tokens > 1 else None
        )
        details = output.extra_details_data.get("spec_tokens_details") or {}
        entries = details if isinstance(details, list) else [details]
        verify = sum(int(item.get("spec_verify_ct") or 0) for item in entries)
        correct = sum(int(item.get("spec_num_correct_drafts") or 0) for item in entries)
        proposed = sum(
            int(item.get("spec_num_proposed_drafts") or 0) for item in entries
        )
        row = {
            "uuid": output.uuid,
            "input_tokens": int(output.input_tokens or 0),
            "output_tokens": output_tokens,
            "chunks": len(stamps),
            "ttft_ms": ttft_ms,
            "e2e_ms": e2e_ms,
            "tpot_ms": tpot_ms,
            "itl_ms": (
                sum(gaps) * 1000.0 / len(gaps) if gaps else None
            ),
            "itl_p50_ms": (
                _percentile(gaps, 0.50) * 1000.0 if gaps else None
            ),
            "itl_p99_ms": (
                _percentile(gaps, 0.99) * 1000.0 if gaps else None
            ),
            "itl_max_ms": max(gaps) * 1000.0 if gaps else None,
            "verify_ct": verify,
            "num_correct_drafts": correct,
            "num_proposed_drafts": proposed,
        }
        try:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        except OSError:
            pass
