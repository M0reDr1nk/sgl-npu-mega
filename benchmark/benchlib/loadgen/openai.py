"""Dependency-free OpenAI-compatible load generator.

This is a contract reference and a fallback when neither aiperf nor AISBench is
available.  It sends repeated text and measures client-side TTFT and decode
latency; ISL is approximate because the server re-tokenizes the prompt.
"""

from __future__ import annotations

import json
import statistics
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from ..config import Config
from ..metrics import dump_json, perf_metrics
from ..schemas import Point
from .base import LoadGenError


class OpenAILoadGen:
    name = "openai"

    def command(self, cfg: Config, point: Point) -> list[str]:
        return ["builtin:openai", point.server.mode, str(point.workload.isl), str(point.workload.osl)]

    def _request(self, url: str, model: str, prompt: str, osl: int) -> dict[str, Any]:
        body = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": osl,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "ignore_eos": True,
            }
        ).encode()
        request = urllib.request.Request(
            url + "/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        first: float | None = None
        chunks: list[float] = []
        completion = 0
        with urllib.request.urlopen(request, timeout=1800) as response:
            for raw in response:
                line = raw.strip()
                if not line or not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                now = time.perf_counter()
                data = json.loads(payload)
                usage = data.get("usage") or {}
                completion = int(usage.get("completion_tokens") or completion)
                if any((choice.get("delta") or {}).get("content") for choice in data.get("choices", [])):
                    if first is None:
                        first = now
                    chunks.append(now)
        end = time.perf_counter()
        if first is None:
            raise LoadGenError("no content chunk received")
        decode = end - first
        return {
            "latency_ms": (end - started) * 1000,
            "ttft_ms": (first - started) * 1000,
            "tpot_ms": decode * 1000 / max(1, completion - 1) if completion > 1 else None,
            "chunks": len(chunks),
            "completion_tokens": completion,
        }

    def parse(self, raw_dir: Path, point: Point) -> dict[str, Any]:
        path = raw_dir / "requests.jsonl"
        rows = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                rows.append(json.loads(line))
        if not rows:
            return {}
        tpot = [row["tpot_ms"] for row in rows if row.get("tpot_ms")]
        ttft = [row["ttft_ms"] for row in rows]
        return {
            "ttft": statistics.mean(ttft),
            "tpot": statistics.mean(tpot) if tpot else None,
            "out_tok_s": 1000 / statistics.mean(tpot) if tpot else None,
            "latency": statistics.mean(row["latency_ms"] for row in rows),
            "completed": len(rows),
        }

    def run(self, cfg: Config, point: Point, out: Path) -> dict[str, Any]:
        raw_dir = out / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        url = f"http://{cfg.get('server.host', '127.0.0.1')}:{cfg.get('server.port', 18333)}"
        model = str(cfg.require("model.served_name"))
        prompt = "hello " * max(1, point.workload.isl)
        results: list[dict[str, Any]] = []
        errors: list[str] = []
        lock = threading.Lock()

        def worker() -> None:
            try:
                row = self._request(url, model, prompt, point.workload.osl)
            except Exception as exc:  # noqa: BLE001 - surfaced in metrics
                with lock:
                    errors.append(str(exc))
                return
            with lock:
                results.append(row)

        threads = [
            threading.Thread(target=worker)
            for _ in range(point.workload.batch_size or point.server.concurrency)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        with (raw_dir / "requests.jsonl").open("w", encoding="utf-8") as fh:
            for row in results:
                fh.write(json.dumps(row) + "\n")
        parsed = self.parse(raw_dir, point)
        payload = perf_metrics(
            tool=self.name,
            tool_version_value="builtin",
            reporting_scope=point.reporting_scope,
            status="ok" if results and not errors else "error",
            ttft_ms=parsed.get("ttft"),
            tpot_ms=parsed.get("tpot"),
            itl_ms=None,
            out_tok_s=parsed.get("out_tok_s"),
            req_latency_ms=parsed.get("latency"),
            input_tokens=None,
            output_tokens=None,
            completed=len(results),
            failed=len(errors),
        )
        payload["raw"] = {"artifact_dir": str(raw_dir), "errors": errors}
        dump_json(out / "metrics.json", payload)
        return payload
