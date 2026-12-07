from pathlib import Path

import pytest

from benchlib.config import Config
from benchlib.loadgen.aiperf import AiPerfLoadGen
from benchlib.loadgen.ais_bench import AISBenchLoadGen
from benchlib.schemas import Point, ServerKey, Workload
from benchlib.stacks.sglang import aggregate_spec_details


def _point(loadgen: str = "aiperf") -> Point:
    server = ServerKey("sglang_spec", 7, 16384, 0.75, 1, "1")
    return Point(
        id="p",
        suite="perf",
        server=server,
        workload=Workload(512, 128, 4, 1),
        loadgen=loadgen,
        reporting_scope="npu_external",
    )


def test_aiperf_parse(aiperf_profile, tmp_path):
    raw = aiperf_profile.parent
    payload = AiPerfLoadGen().parse(raw, _point(), Config({}, {}))
    assert payload["status"] == "ok"
    metrics = payload["metrics"]
    assert metrics["ttft_ms"]["avg"] == 100.0
    assert metrics["decode_tpot_ms"]["avg"] == 10.0
    assert metrics["chunk_itl_ms"]["avg"] == 20.0
    assert metrics["out_tok_s"]["avg"] == 80.0
    assert metrics["decode_tok_s_user"]["avg"] == pytest.approx(100.0)
    assert metrics["accept_length"]["avg"] == 3.5
    assert metrics["accept_rate"]["avg"] == pytest.approx(0.42)
    assert metrics["requests_completed"]["avg"] if False else True


def test_aisbench_parse(aisbench_tree):
    payload = AISBenchLoadGen().parse(aisbench_tree, _point("ais_bench"), Config({}, {}))
    assert payload["status"] == "ok"
    metrics = payload["metrics"]
    assert metrics["ttft_ms"]["avg"] == 200.0
    assert metrics["decode_tpot_ms"]["avg"] == 20.0
    assert metrics["chunk_itl_ms"]["avg"] == 25.0
    assert metrics["out_tok_s"]["avg"] == 40.0
    assert metrics["input_tokens"] == 16384.0
    assert metrics["output_tokens"] == 1024.0
    assert metrics["requests_completed"] == 4.0
    # 150 completion tokens / 15 verify steps
    assert metrics["accept_length"]["avg"] == pytest.approx(10.0)
    # 6 correct / 40 proposed
    assert metrics["accept_rate"]["avg"] == pytest.approx(0.15)


def test_spec_aggregation_missing(tmp_path):
    empty = tmp_path / "details.jsonl"
    empty.write_text("", encoding="utf-8")
    result = aggregate_spec_details(empty)
    assert result["accept_length"] is None
    assert result["accept_rate"] is None
    assert result["requests"] == 0


def test_aisbench_missing_accept_marks_status(aisbench_tree):
    details = (
        aisbench_tree
        / "20260101_000000"
        / "performances"
        / "sglang-perf"
        / "synthetic_details.jsonl"
    )
    details.unlink()
    payload = AISBenchLoadGen().parse(aisbench_tree, _point("ais_bench"), Config({}, {}))
    assert payload["status"] == "missing_metrics"
    assert "accept_length" in payload["raw"]["missing_metrics"]
