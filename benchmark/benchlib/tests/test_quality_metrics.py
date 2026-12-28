import json
import os

import pytest

pytest.importorskip("ais_bench")

from benchlib.evaluators.ais_bench import _infer_elapsed_s, _performance, _stats
from benchlib.loadgen.ais_bench_model import SIDECAR_ENV, SGLangAPIChat


def _row(uuid, ttft, tpot, itl, out_tokens, verify, correct, proposed, e2e):
    return {
        "uuid": uuid,
        "input_tokens": 100,
        "output_tokens": out_tokens,
        "chunks": verify + 1,
        "ttft_ms": ttft,
        "e2e_ms": e2e,
        "tpot_ms": tpot,
        "itl_ms": itl,
        "itl_p50_ms": itl,
        "itl_p99_ms": itl * 1.2,
        "itl_max_ms": itl * 1.5,
        "verify_ct": verify,
        "num_correct_drafts": correct,
        "num_proposed_drafts": proposed,
    }


def _write(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_stats_percentiles_and_bounds():
    block = _stats([1.0, 2.0, 3.0, 4.0])
    assert block["avg"] == 2.5
    assert block["min"] == 1.0
    assert block["max"] == 4.0
    assert block["p50"] == 2.5
    assert block["p99"] == 4.0
    assert block["n"] == 4
    assert _stats([])["n"] == 0


def test_performance_aggregates_and_skips_warmup(tmp_path):
    path = tmp_path / "bench_quality_metrics.jsonl"
    _write(
        path,
        [
            _row("u1", 100.0, 10.0, 30.0, 512, 128, 384, 768, 5000.0),
            _row("u2", 200.0, 12.0, 34.0, 512, 146, 366, 876, 6000.0),
            _row("warmup", 50.0, 5.0, 20.0, 512, 128, 384, 768, 3000.0),
        ],
    )
    perf = _performance(path, {"u1", "u2"})
    assert perf["requests"] == 2
    assert perf["ttft_ms"]["avg"] == 150.0
    assert perf["decode_tpot_ms"]["max"] == 12.0
    assert perf["chunk_itl_ms"]["n"] == 2
    # weighted accept = (512+512) / (128+146)
    assert abs(perf["accept_length"]["avg"] - 1024 / 274) < 1e-9
    assert perf["accept_length"]["n"] == 2
    assert perf["output_tokens"] == 1024
    assert perf["chunk_itl_p99_ms"]["n"] == 2


def test_performance_out_tok_s_uses_infer_elapsed(tmp_path):
    path = tmp_path / "bench_quality_metrics.jsonl"
    _write(
        path,
        [
            _row("u1", 100.0, 10.0, 30.0, 512, 128, 384, 768, 5000.0),
            _row("u2", 200.0, 12.0, 34.0, 512, 146, 366, 876, 6000.0),
        ],
    )
    perf = _performance(path, {"u1", "u2"}, elapsed_s=10.0)
    assert abs(perf["out_tok_s"]["avg"] - 1024 / 10.0) < 1e-9
    assert _performance(path, {"u1", "u2"})["out_tok_s"]["avg"] is None
    # decode time excludes TTFT: (512 - 1) tokens over (e2e - ttft)
    rates = [
        (512 - 1) * 1000.0 / (5000.0 - 100.0),
        (512 - 1) * 1000.0 / (6000.0 - 200.0),
    ]
    expected = sum(rates) / len(rates)
    assert perf["decode_tok_s_user"]["n"] == 2
    assert abs(perf["decode_tok_s_user"]["avg"] - expected) < 1e-9
    assert abs(perf["decode_tok_s_user"]["p50"] - (sum(rates) / len(rates))) < 1e-9


def test_infer_elapsed_reads_log(tmp_path):
    log = tmp_path / "run" / "logs" / "infer" / "sglang-quality" / "gsm8k.out"
    log.parent.mkdir(parents=True)
    log.write_text("... Api infer task time elapsed: 257.30s\n", encoding="utf-8")
    assert _infer_elapsed_s(tmp_path, "gsm8k") == 257.3
    assert _infer_elapsed_s(tmp_path, "other") is None


def test_performance_missing_sidecar(tmp_path):
    assert _performance(tmp_path / "nope.jsonl") is None


class _Output:
    success = True
    uuid = "u1"
    input_tokens = 100
    output_tokens = 8

    def __init__(self):
        self.extra_details_data = {
            "spec_tokens_details": {
                "spec_verify_ct": 2,
                "spec_num_correct_drafts": 6,
                "spec_num_proposed_drafts": 12,
            }
        }


def test_model_writes_sidecar_row(tmp_path, monkeypatch):
    path = tmp_path / "sidecar.jsonl"
    monkeypatch.setenv(SIDECAR_ENV, str(path))
    model = SGLangAPIChat.__new__(SGLangAPIChat)
    model._emit_request_metrics(_Output(), [0.0, 0.1, 0.13, 0.16, 0.20])
    row = json.loads(path.read_text().splitlines()[0])
    assert row["uuid"] == "u1"
    assert row["chunks"] == 5
    assert abs(row["ttft_ms"] - 100.0) < 1e-6
    assert row["verify_ct"] == 2
    assert row["output_tokens"] == 8
    assert row["itl_max_ms"] > 0


def test_model_skips_failed_output(tmp_path, monkeypatch):
    path = tmp_path / "sidecar.jsonl"
    monkeypatch.setenv(SIDECAR_ENV, str(path))
    output = _Output()
    output.success = False
    model = SGLangAPIChat.__new__(SGLangAPIChat)
    model._emit_request_metrics(output, [0.0, 0.1])
    assert not path.exists()


def test_quality_command_uses_group_concurrency():
    from benchlib.config import Config
    from benchlib.evaluators.ais_bench import AISBenchEvaluator

    cfg = Config(
        {"model": {"path": "/tmp/model", "served_name": "m"}}, {}
    )
    spec = {
        "model_config": "configs/aisbench/quality_gsm8k_4shot.py",
        "benchmark": "gsm8k",
        "limit": 8,
        "max_out_len": 64,
        "generation_kwargs": {},
        "concurrency": 16,
    }
    cmd = AISBenchEvaluator().command(cfg, spec)
    assert cmd[cmd.index("--batch-size") + 1] == "16"


def test_plan_quality_points_carry_concurrency():
    from benchlib.config import load_config
    from benchlib.plan import build_plan

    path = "configs/runs/glm53_sglang_quality_baseline.yml"
    plan = build_plan(load_config(path, env={"MODEL": "/tmp/bench-model"}), path)
    for group in plan.groups:
        for point in group.quality_points:
            # The client batch size is the point's own bs; the server group may be
            # pinned to a larger server_concurrency.
            assert point.quality["concurrency"] == int(point.id.rsplit("__bs", 1)[1])
