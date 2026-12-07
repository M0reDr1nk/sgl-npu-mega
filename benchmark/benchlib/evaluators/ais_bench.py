"""AISBench quality evaluator (GSM8K by default).

Runs AISBench's accuracy pipeline against an already-running OpenAI-compatible
service and normalises the result into ``bench.quality.v1``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..config import Config, resolve_model_path
from ..exec import run_logged
from ..metrics import dump_json, package_version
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


class AISBenchEvaluator:
    name = "ais_bench"

    def command(self, cfg: Config, spec: dict[str, Any]) -> list[str]:
        config_path = resolve_model_path(
            cfg, spec.get("model_config") or "configs/aisbench/quality_gsm8k.py"
        )
        generation = dict(spec.get("generation_kwargs") or {})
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
        return cmd

    def _env(self, cfg: Config, spec: dict[str, Any]) -> dict[str, str]:
        env = dict(os.environ)
        bench_root = str(cfg.get("paths.bench_root", "."))
        current = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = bench_root + (f":{current}" if current else "")
        # AISBench resolves relative dataset paths against this cache dir, not
        # against the process cwd.
        env["AIS_BENCH_DATASETS_CACHE"] = bench_root
        return env

    def run(self, spec: dict[str, Any], out: Path, cfg: Config) -> dict[str, Any]:
        raw_dir = out / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        (Path(cfg.get("paths.bench_root", ".")) / "tmp").mkdir(parents=True, exist_ok=True)
        cmd = self.command(cfg, spec) + ["--work-dir", str(raw_dir)]
        code = run_logged(
            cmd,
            cwd=Path(cfg.get("paths.bench_root", ".")),
            out_dir=out,
            env=self._env(cfg, spec),
            label="cmd",
        )
        payload = self.parse(raw_dir, spec) if code == 0 else None
        if payload is None:
            status = f"exit_{code}" if code != 0 else "missing_result"
            payload = self._empty(spec, status=status)
            payload["raw"] = {"artifact_dir": str(raw_dir)}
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

        total = len(samples)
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
            "raw": {
                "artifact_dir": str(raw_dir),
                "run_dir": str(run_dir),
                "results": str(result_path),
                "predictions": str(predictions_path),
            },
        }
