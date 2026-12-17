import csv
import json
from pathlib import Path

from benchlib.report import generate_report


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _point(mode: str, metrics: dict) -> dict:
    return {
        "schema": "bench.point.v1",
        "id": f"perf__{mode}__mtp7__ctx16384__bs1__isl512_osl128",
        "suite": "perf",
        "server": {
            "mode": mode,
            "steps": 7,
            "context_length": 16384,
            "mem": 0.75,
            "concurrency": 1,
            "graph_bs": "1",
        },
        "workload": {"isl": 512, "osl": 128, "requests": 4, "warmup_requests": 1},
        "loadgen": "ais_bench",
        "reporting_scope": "npu_external",
        "quality": None,
        "_metrics": metrics,
    }


def _metrics(mode: str, tpot: float, accept: float) -> dict:
    return {
        "schema": "bench.metrics.v1",
        "tool": {"name": "ais_bench", "version": "test"},
        "reporting_scope": "npu_external",
        "status": "ok",
        "metrics": {
            "ttft_ms": {"avg": 100.0},
            "decode_tpot_ms": {"avg": tpot},
            "chunk_itl_ms": {"avg": 20.0, "p50": 42.0},
            "out_tok_s": {"avg": 100.0 / tpot},
            "decode_tok_s_user": {"avg": 1000.0 / tpot},
            "req_latency_ms": {"avg": 500.0},
            "accept_length": {"avg": accept},
            "accept_rate": {"avg": 0.3},
            "input_tokens": 2048,
            "output_tokens": 512,
            "requests_completed": 4,
            "requests_failed": 0,
        },
    }


def test_report_builds_summary_and_comparisons(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.yml").write_text(
        "run:\n  id: t\n  baseline: sglang_spec\n", encoding="utf-8"
    )
    _write(run_dir / "run.json", {"run_id": "t", "status": "ok"})
    for mode, tpot, accept in (
        ("sglang_spec", 20.0, 2.0),
        ("mega_spec_fused_draft", 10.0, 3.0),
    ):
        point = _point(mode, _metrics(mode, tpot, accept))
        metrics = point.pop("_metrics")
        point_dir = run_dir / "points" / point["id"]
        _write(point_dir / "point.json", point)
        _write(point_dir / "metrics.json", metrics)

    for mode, correct in (("sglang_spec", 6), ("mega_spec_fused_draft", 8)):
        samples = [
            {"id": index, "passed": index < correct, "pred": str(index), "gold": str(index)}
            for index in range(10)
        ]
        _write(
            run_dir
            / "quality"
            / f"quality__{mode}__mtp7__ctx16384__bs1"
            / "quality.json",
            {
                "schema": "bench.quality.v1",
                "tool": {"name": "ais_bench", "version": "test"},
                "benchmark": "gsm8k",
                "status": "ok",
                "metrics": {
                    "accuracy": correct * 10.0,
                    "correct": correct,
                    "total": 10,
                    "unparsed": 0,
                },
                "samples": samples,
            },
        )

    report_path = generate_report(run_dir)
    report = report_path.read_text(encoding="utf-8")
    assert "Performance comparison" in report
    assert "Quality comparison" in report
    assert "2.000" in report  # TPOT speedup 20 -> 10

    with (run_dir / "summary.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert {row["mode"] for row in rows} == {"sglang_spec", "mega_spec_fused_draft"}
    assert "steady TPOT" in report and "steady TPS" in report
    by_mode = {row["mode"]: row for row in rows}
    assert abs(float(by_mode["mega_spec_fused_draft"]["steady_tpot_ms"]) - 14.0) < 1e-6
    assert abs(float(by_mode["mega_spec_fused_draft"]["steady_tok_s_user"]) - (1000.0 / 14.0)) < 1e-4

    quality_rows = list(
        csv.DictReader((run_dir / "compare" / "quality_compare.csv").open(encoding="utf-8"))
    )
    assert len(quality_rows) == 1
    assert quality_rows[0]["candidate_only"] == "2"
    assert quality_rows[0]["baseline_only"] == "0"
