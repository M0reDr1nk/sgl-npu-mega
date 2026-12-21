"""AISBench adapter for the NPU-external performance scope.

AISBench owns the report format and the ``performances/`` artifacts.  The
harness only builds one command per point, then normalises the CSV/JSON and
SGLang's per-request spec counters into ``bench.metrics.v1``.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

from ..config import Config, resolve_model_path
from ..exec import run_logged
from ..metrics import dump_json, number, package_version, perf_metrics
from ..schemas import Point
from ..stacks.sglang import aggregate_spec_details
from .base import LoadGenError

_MODEL_ABBR = "sglang-perf"
_DATASET_ABBR = "synthetic"


def _read_perf_csv(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return {}
    header = rows[0]
    stats = header[2:]
    table: dict[str, dict[str, Any]] = {}
    for row in rows[1:]:
        if len(row) < 2:
            continue
        name, _stage = row[0], row[1]
        if name in table:
            continue
        values = dict(zip(stats, row[2:]))
        table[name] = values
    return table


def _common_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    result: dict[str, Any] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, dict) and value:
                result[key] = next(iter(value.values()))
            else:
                result[key] = value
    return result


def _avg(table: dict[str, dict[str, Any]], metric: str) -> float | None:
    row = table.get(metric) or {}
    return number(row.get("Average"))


def _stat_block(
    table: dict[str, dict[str, Any]], metric: str, n: float | None = None
) -> dict[str, Any]:
    """Per-request distribution stats published by AISBench.

    ``Average`` is already the ``avg`` field of the metric block; this adds the
    percentiles and extremes so a mean is never read without its spread.
    """
    row = table.get(metric) or {}
    block: dict[str, Any] = {
        "p50": number(row.get("Median")),
        "p75": number(row.get("P75")),
        "p90": number(row.get("P90")),
        "p99": number(row.get("P99")),
        "min": number(row.get("Min")),
        "max": number(row.get("Max")),
    }
    if n is not None:
        block["n"] = n
    return block


def _latest_run(raw_dir: Path) -> Path:
    candidates = sorted(
        [path for path in raw_dir.iterdir() if path.is_dir()],
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise LoadGenError(f"AISBench produced no run directory under {raw_dir}")
    return candidates[-1]


class AISBenchLoadGen:
    name = "ais_bench"

    def command(self, cfg: Config, point: Point) -> list[str]:
        bench_root = Path(cfg.get("paths.bench_root", "."))
        config_path = resolve_model_path(
            cfg, cfg.get("loadgen.ais_bench.model_config", "configs/aisbench/perf_sglang.py")
        )
        generation = dict(cfg.get("loadgen.ais_bench.generation_kwargs") or {})
        generation.update(point.workload.extra_inputs)
        generation.setdefault("ignore_eos", True)
        generation["return_spec_tokens_details"] = True
        shared_prefix = bool(cfg.get("loadgen.ais_bench.shared_prefix", False)) or (
            os.environ.get("BENCH_SHARED_PREFIX", "0") == "1"
        )
        prefix_len = max(0, int(point.workload.isl) - 1) if shared_prefix else 0
        cmd = [
            str(cfg.get("loadgen.ais_bench.binary", "ais_bench")),
            str(config_path),
            "-m",
            "perf",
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
            "--dataset-abbr",
            _DATASET_ABBR,
            "--batch-size",
            str(point.workload.batch_size or point.server.concurrency),
            "--request-count",
            str(point.workload.requests),
            "--tokenid-config-request-size",
            str(point.workload.isl),
            "--tokenid-config-prefix-len",
            str(prefix_len),
            "--max-out-len",
            str(point.workload.osl),
            "--generation-kwargs",
            json.dumps(generation, separators=(",", ":")),
            "--trust-remote-code",
        ]
        warmups = 1 if shared_prefix else int(point.workload.warmup_requests or 0)
        if warmups > 0:
            cmd.extend(["--num-warmups", str(warmups)])
        return cmd

    def _env(self, cfg: Config) -> dict[str, str]:
        env = dict(os.environ)
        bench_root = str(cfg.get("paths.bench_root", "."))
        current = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = bench_root + (f":{current}" if current else "")
        env["BENCH_SYNTHETIC_SEED"] = str(cfg.get("loadgen.ais_bench.seed", 42))
        env["BENCH_MODEL_PATH"] = str(cfg.require("model.path"))
        return env

    def run(self, cfg: Config, point: Point, out: Path) -> dict[str, Any]:
        raw_dir = out / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        (Path(cfg.get("paths.bench_root", ".")) / "tmp").mkdir(parents=True, exist_ok=True)
        cmd = self.command(cfg, point) + ["--work-dir", str(raw_dir)]
        code = run_logged(
            cmd,
            cwd=Path(cfg.get("paths.bench_root", ".")),
            out_dir=out,
            env=self._env(cfg),
            label="cmd",
        )
        payload = self.parse(raw_dir, point, cfg) if code == 0 else None
        if payload is None:
            payload = perf_metrics(
                tool=self.name,
                tool_version_value=package_version("ais-bench-benchmark"),
                reporting_scope=point.reporting_scope,
                status=f"exit_{code}",
                ttft_ms=None,
                tpot_ms=None,
                itl_ms=None,
                out_tok_s=None,
                req_latency_ms=None,
                input_tokens=None,
                output_tokens=None,
                completed=None,
                failed=None,
            )
            payload["raw"]["artifact_dir"] = str(raw_dir)
        dump_json(out / "metrics.json", payload)
        return payload

    def parse(self, raw_dir: Path, point: Point, cfg: Config) -> dict[str, Any] | None:
        run_dir = _latest_run(raw_dir)
        perf_dir = run_dir / "performances" / _MODEL_ABBR
        csv_path = perf_dir / f"{_DATASET_ABBR}.csv"
        json_path = perf_dir / f"{_DATASET_ABBR}.json"
        details_path = perf_dir / f"{_DATASET_ABBR}_details.jsonl"
        if not csv_path.exists() and not json_path.exists():
            return None
        table = _read_perf_csv(csv_path)
        common = _common_json(json_path)
        spec = aggregate_spec_details(details_path)

        ttft = _avg(table, "TTFT")
        tpot = _avg(table, "TPOT")
        itl = _avg(table, "ITL")
        latency = _avg(table, "E2EL")
        input_tokens = number(common.get("Total Input Tokens"))
        output_tokens = number(common.get("Total Generated Tokens"))
        completed = number(common.get("Success Requests"))
        failed = number(common.get("Failed Requests"))
        out_tok_s = number(common.get("Output Token Throughput"))
        required = {
            "ttft_ms": ttft,
            "decode_tpot_ms": tpot,
            "out_tok_s": out_tok_s,
            "accept_length": spec["accept_length"],
        }
        missing = [name for name, value in required.items() if value is None]
        status = "ok" if completed and (failed is None or failed == 0) else "error"
        if missing:
            status = "missing_metrics"
        payload = perf_metrics(
            tool=self.name,
            tool_version_value=package_version("ais-bench-benchmark"),
            reporting_scope=point.reporting_scope,
            status=str(status),
            ttft_ms=ttft,
            tpot_ms=tpot,
            itl_ms=itl,
            out_tok_s=out_tok_s,
            req_latency_ms=latency,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            completed=completed,
            failed=failed,
            accept_length=spec["accept_length"],
            accept_rate=spec["accept_rate"],
            accept_stats=spec.get("accept_length_stats") or None,
        )
        payload["metrics"]["ttft_ms"].update(_stat_block(table, "TTFT", completed))
        payload["metrics"]["decode_tpot_ms"].update(
            _stat_block(table, "TPOT", completed)
        )
        payload["metrics"]["chunk_itl_ms"].update(_stat_block(table, "ITL", completed))
        from ..metrics import steady_decode_metrics

        steady_tpot, steady_tps = steady_decode_metrics(
            payload["metrics"]["chunk_itl_ms"].get("p50"), spec["accept_length"]
        )
        payload["metrics"]["steady_decode_tpot_ms"] = {"avg": steady_tpot}
        payload["metrics"]["steady_decode_tok_s_user"] = {"avg": steady_tps}
        payload["metrics"]["req_latency_ms"].update(_stat_block(table, "E2EL"))
        payload["raw"] = {
            "artifact_dir": str(raw_dir),
            "run_dir": str(run_dir),
            "performance_csv": str(csv_path),
            "performance_json": str(json_path),
            "details": str(details_path),
            "spec": spec,
        }
        if missing:
            payload["raw"]["missing_metrics"] = missing
        return payload
