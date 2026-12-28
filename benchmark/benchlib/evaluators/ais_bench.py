"""AISBench quality evaluator (GSM8K by default).

Runs AISBench's accuracy pipeline against an already-running OpenAI-compatible
service and normalises the result into ``bench.quality.v1``.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from ..config import Config, resolve_model_path
from ..exec import run_logged
SIDECAR_ENV = "BENCH_QUALITY_METRICS"
from ..metrics import dump_json, package_version, steady_decode_metrics
from .base import EvaluatorError

_MODEL_ABBR = "sglang-quality"


def _latest_run(raw_dir: Path) -> Path:
    candidates = sorted(
        [path for path in raw_dir.iterdir() if path.is_dir()],
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise EvaluatorError(f"AISBench produced no run directory under {raw_dir}")
    return candidates[-1]


def _stats(values: list[float | None]) -> dict[str, Any]:
    vals = [float(value) for value in values if value is not None]
    if not vals:
        return {
            "avg": None,
            "p50": None,
            "p90": None,
            "p99": None,
            "min": None,
            "max": None,
            "n": 0,
        }
    import statistics

    ordered = sorted(vals)

    def pick(q: float) -> float:
        index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
        return ordered[index]

    return {
        "avg": sum(vals) / len(vals),
        "p50": statistics.median(ordered),
        "p90": pick(0.90),
        "p99": pick(0.99),
        "min": ordered[0],
        "max": ordered[-1],
        "n": len(vals),
    }


_ELAPSED_RE = re.compile(r"Api infer task time elapsed:\s*([0-9.]+)s")


def _infer_elapsed_s(raw_dir: Path, benchmark: str) -> float | None:
    """Wall time AISBench reports for the inference task, seconds.

    Same ``infer_time`` AISBench perf mode divides the output tokens by for
    ``Output Token Throughput``.
    """
    for path in sorted(raw_dir.glob(f"*/logs/infer/*/{benchmark}.out"), reverse=True):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        found = _ELAPSED_RE.findall(text)
        if found:
            try:
                return float(found[-1])
            except ValueError:
                continue
    return None


def _performance(
    path: Path,
    valid_uuids: set[str] | None = None,
    elapsed_s: float | None = None,
) -> dict[str, Any] | None:
    """Aggregate the per-request sidecar written by ``SGLangAPIChat``.

    Accuracy runs use streaming inference now, so the same per-request timing
    and spec counters that perf runs get from AISBench are available here.
    """
    if not path.exists():
        return None
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("ttft_ms") is None:
            continue
        if valid_uuids and row.get("uuid") not in valid_uuids:
            # Warmup requests never reach predictions.jsonl.
            continue
        rows.append(row)
    if not rows:
        return None

    per_request_accept = [
        row["output_tokens"] / row["verify_ct"]
        for row in rows
        if row.get("verify_ct") and row.get("output_tokens")
    ]
    verify = sum(int(row.get("verify_ct") or 0) for row in rows)
    output_tokens = sum(int(row.get("output_tokens") or 0) for row in rows)
    correct = sum(int(row.get("num_correct_drafts") or 0) for row in rows)
    proposed = sum(int(row.get("num_proposed_drafts") or 0) for row in rows)
    accept = {
        "avg": output_tokens / verify if verify else None,
        "n": len(per_request_accept) or None,
    }
    if per_request_accept:
        mean = sum(per_request_accept) / len(per_request_accept)
        accept.update(
            {
                "req_avg": mean,
                "min": min(per_request_accept),
                "max": max(per_request_accept),
                "std": (
                    sum((value - mean) ** 2 for value in per_request_accept)
                    / len(per_request_accept)
                )
                ** 0.5,
            }
        )
    out_tok_s = output_tokens / elapsed_s if elapsed_s and elapsed_s > 0 else None
    decode_rates = []
    for row in rows:
        e2e = row.get("e2e_ms")
        ttft = row.get("ttft_ms")
        tokens = int(row.get("output_tokens") or 0)
        if e2e is None or ttft is None or tokens <= 1:
            continue
        decode_ms = float(e2e) - float(ttft)
        if decode_ms > 0:
            decode_rates.append((tokens - 1) * 1000.0 / decode_ms)
    itl_p50_stats = _stats([row.get("itl_p50_ms") for row in rows])
    steady_tpot, steady_tps = steady_decode_metrics(itl_p50_stats["p50"], accept["avg"])
    return {
        "requests": len(rows),
        "chunks": sum(int(row.get("chunks") or 0) for row in rows),
        "ttft_ms": _stats([row.get("ttft_ms") for row in rows]),
        "decode_tpot_ms": _stats([row.get("tpot_ms") for row in rows]),
        "decode_tok_s_user": _stats(decode_rates),
        "steady_decode_tpot_ms": {"p50": steady_tpot},
        "steady_decode_tok_s_user": {"p50": steady_tps},
        "chunk_itl_ms": _stats([row.get("itl_ms") for row in rows]),
        "chunk_itl_p50_ms": itl_p50_stats,
        "chunk_itl_p99_ms": _stats([row.get("itl_p99_ms") for row in rows]),
        "accept_length": accept,
        "accept_rate": {"avg": correct / proposed if proposed else None},
        "input_tokens": sum(int(row.get("input_tokens") or 0) for row in rows),
        "output_tokens": output_tokens,
        "out_tok_s": {"avg": out_tok_s},
    }


class AISBenchEvaluator:
    name = "ais_bench"

    def command(self, cfg: Config, spec: dict[str, Any]) -> list[str]:
        config_path = resolve_model_path(
            cfg, spec.get("model_config") or "configs/aisbench/quality_gsm8k_4shot.py"
        )
        generation = dict(spec.get("generation_kwargs") or {})
        # Needed for accept length/rate; harmless for accuracy scoring.
        generation["return_spec_tokens_details"] = True
        cmd = [
            str(cfg.get("loadgen.ais_bench.binary", "ais_bench")),
            str(config_path),
            "-m",
            "all",
            "--path",
            str(cfg.require("model.path")),
            "--model-name",
            str(cfg.require("model.served_name")),
            "--host-ip",
            str(cfg.get("server.host", "127.0.0.1")),
            "--host-port",
            str(cfg.get("server.port", 18333)),
            "--retry",
            str(cfg.get("loadgen.ais_bench.retry", 2)),
            "--model-abbr",
            _MODEL_ABBR,
            "--num-prompts",
            str(int(spec.get("limit", 100))),
            "--max-out-len",
            str(int(spec.get("max_out_len", 1024))),
            "--generation-kwargs",
            json.dumps(generation, separators=(",", ":")),
            "--trust-remote-code",
        ]
        concurrency = int(spec.get("concurrency") or 0)
        if concurrency > 0:
            radix = bool(cfg.get("server.enable_radix_cache")) or (
                os.environ.get("ENABLE_RADIX_CACHE", "0") == "1"
            )
            warmups = 1 if radix else concurrency
            cmd += ["--batch-size", str(concurrency), "--num-warmups", str(warmups)]
        return cmd

    def _env(
        self, cfg: Config, spec: dict[str, Any], out: Path
    ) -> dict[str, str]:
        env = dict(os.environ)
        bench_root = str(cfg.get("paths.bench_root", "."))
        current = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = bench_root + (f":{current}" if current else "")
        # AISBench resolves relative dataset paths against this cache dir, not
        # against the process cwd.
        env["AIS_BENCH_DATASETS_CACHE"] = bench_root
        # Per-request timing/spec sidecar written by SGLangAPIChat.
        env[SIDECAR_ENV] = str(out / "raw" / "bench_quality_metrics.jsonl")
        return env

    def run(self, spec: dict[str, Any], out: Path, cfg: Config) -> dict[str, Any]:
        raw_dir = out / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        (Path(cfg.get("paths.bench_root", ".")) / "tmp").mkdir(parents=True, exist_ok=True)
        cmd = self.command(cfg, spec) + ["--work-dir", str(raw_dir)]
        sidecar = out / "raw" / "bench_quality_metrics.jsonl"
        if sidecar.exists():
            sidecar.unlink()
        code = run_logged(
            cmd,
            cwd=Path(cfg.get("paths.bench_root", ".")),
            out_dir=out,
            env=self._env(cfg, spec, out),
            label="cmd",
        )
        payload = self.parse(raw_dir, spec) if code == 0 else None
        if payload is None:
            status = f"exit_{code}" if code != 0 else "missing_result"
            payload = self._empty(spec, status=status)
            payload["raw"] = {"artifact_dir": str(raw_dir)}
        payload.setdefault("performance", None)
        payload["raw"]["quality_metrics"] = str(sidecar)
        dump_json(out / "quality.json", payload)
        if payload.get("status") != "ok":
            raise EvaluatorError(
                f"AISBench quality failed ({payload.get('status')}); see {out / 'run.log'}"
            )
        return payload

    @staticmethod
    def _empty(spec: dict[str, Any], status: str) -> dict[str, Any]:
        return {
            "schema": "bench.quality.v1",
            "tool": {"name": "ais_bench", "version": package_version("ais-bench-benchmark")},
            "benchmark": spec.get("benchmark", "gsm8k"),
            "status": status,
            "metrics": {"accuracy": None, "correct": None, "total": None, "unparsed": None},
            "samples": [],
            "performance": None,
        }

    def parse(self, raw_dir: Path, spec: dict[str, Any]) -> dict[str, Any] | None:
        run_dir = _latest_run(raw_dir)
        benchmark = str(spec.get("benchmark", "gsm8k"))
        result_path = run_dir / "results" / _MODEL_ABBR / f"{benchmark}.json"
        predictions_path = run_dir / "predictions" / _MODEL_ABBR / f"{benchmark}.jsonl"
        if not result_path.exists():
            return None
        with result_path.open("r", encoding="utf-8") as fh:
            result = json.load(fh)

        samples = []
        uuids: set[str] = set()
        correct = 0
        unparsed = 0
        if predictions_path.exists():
            from ais_bench.benchmark.datasets import (
                Gsm8kEvaluator,
                gsm8k_dataset_postprocess,
                gsm8k_postprocess,
            )

            evaluator = Gsm8kEvaluator()
            with predictions_path.open("r", encoding="utf-8") as fh:
                for index, line in enumerate(fh):
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    prediction = row.get("prediction") or ""
                    gold_text = row.get("gold") or ""
                    pred = gsm8k_postprocess(prediction)
                    gold = gsm8k_dataset_postprocess(gold_text)
                    passed = evaluator.is_equal(pred, gold)
                    correct += int(passed)
                    if pred == "NULL":
                        unparsed += 1
                    samples.append(
                        {
                            "id": row.get("id", index),
                            "passed": passed,
                            "pred": pred,
                            "gold": gold,
                        }
                    )
                    if row.get("uuid"):
                        uuids.add(str(row["uuid"]))

        total = len(samples)
        performance = _performance(
            raw_dir / "bench_quality_metrics.jsonl",
            uuids or None,
            elapsed_s=_infer_elapsed_s(raw_dir, benchmark),
        )
        accuracy = result.get("accuracy")
        if accuracy is None and total:
            accuracy = 100.0 * correct / total
        return {
            "schema": "bench.quality.v1",
            "tool": {"name": "ais_bench", "version": package_version("ais-bench-benchmark")},
            "benchmark": benchmark,
            "status": "ok" if total else "error",
            "metrics": {
                "accuracy": accuracy,
                "correct": correct if total else None,
                "total": total if total else None,
                "unparsed": unparsed if total else None,
            },
            "samples": samples,
            "performance": performance,
            "raw": {
                "artifact_dir": str(raw_dir),
                "run_dir": str(run_dir),
                "results": str(result_path),
                "predictions": str(predictions_path),
            },
        }
