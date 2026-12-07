"""AISBench model class that preserves SGLang's ``sglext.spec_tokens_details``.

AISBench's stock ``VLLMCustomAPIChat`` keeps only content, reasoning and usage.
SGLang returns speculative-decoding counters in an ``sglext`` object (a separate
stream chunk, or a response-level field).  This subclass captures that object in
``extra_details_data`` so the harness can aggregate accept length/rate from the
per-request ``*_details.jsonl`` file without modifying AISBench or SGLang.

Only imported by the AISBench config files under ``configs/aisbench``.
"""

from __future__ import annotations

from typing import Any

from ais_bench.benchmark.models import VLLMCustomAPIChat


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
        await super().parse_stream_response(json_content, output)
        self._capture_sglext(json_content, output)

    async def parse_text_response(self, json_content, output):
        await super().parse_text_response(json_content, output)
        self._capture_sglext(json_content, output)
