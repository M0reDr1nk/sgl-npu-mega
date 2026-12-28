from pathlib import Path

from benchlib.config import Config
from benchlib.executor import _apply_mk_check, _done, _mark_mk_not_served
from benchlib.metrics import dump_json, load_json
from benchlib.report import collect
from benchlib.stacks.sglang import SGLangStack
from benchlib.tables import load_points


def _stack() -> SGLangStack:
    return SGLangStack(Config({"stack": {"mk": {"dispatch_marker": "Ascend MK dispatch"}}}, {}))


def test_dispatch_summary_counts_routes(tmp_path: Path):
    log = tmp_path / "server.log"
    log.write_text(
        "\n".join(
            [
                "Ascend MK dispatch=host_verify N=5 rank=0",
                "Ascend MK dispatch=replay_target_verify_short N=5 rank=0",
                "Ascend MK dispatch=replay_draft_decode N=5 rank=0",
                "Ascend MK dispatch=replay_target_verify_short N=5 rank=1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    counts = _stack().dispatch_summary(log)
    assert counts["host_verify"] == 1
    assert counts["replay_target_verify_short"] == 2
    assert counts["replay_draft_decode"] == 1


def test_host_fallback_is_not_mk_served(tmp_path: Path):
    stack = _stack()
    counts = {"host_verify": 8, "host_decode": 8, "capture_target_verify": 8}
    assert not stack.mk_served("mega_spec_fused_draft", counts)
    assert stack.mk_served("sglang_spec", counts)


def test_fused_and_stepwise_require_mode_replay():
    stack = _stack()
    fused = {
        "replay_target_verify_short": 8,
        "replay_draft_decode": 8,
        "host_verify": 1,
    }
    stepwise = {
        "replay_target_verify": 8,
        "replay_draft_decode_step": 8,
    }
    assert stack.mk_served("mega_spec_fused_draft", fused)
    assert not stack.mk_served("mega_spec_fused_draft", stepwise)
    assert stack.mk_served("mega_spec_no_fuse_draft", stepwise)
    assert not stack.mk_served("mega_spec_no_fuse_draft", fused)


def test_mk_not_served_rewrites_report_and_resume_artifacts(tmp_path: Path):
    run_dir = tmp_path / "run"
    point_dir = run_dir / "points" / "perf__mega_spec_fused_draft__mtp5__ctx16384__bs1__isl1024__osl1024"
    point_dir.mkdir(parents=True)
    dump_json(
        point_dir / "point.json",
        {
            "suite": "perf",
            "server": {"mode": "mega_spec_fused_draft", "steps": 5, "context_length": 16384, "mem": 0.75, "concurrency": 1},
            "workload": {"batch_size": 1, "isl": 1024, "osl": 1024, "requests": 4},
            "reporting_scope": "steady",
        },
    )
    dump_json(
        point_dir / "metrics.json",
        {"status": "ok", "metrics": {"ttft_ms": {"avg": 10.0}, "decode_tpot_ms": {"avg": 5.0}, "out_tok_s": {"avg": 100.0}}},
    )
    dispatch = {"host_verify": 8, "host_decode": 8}
    _mark_mk_not_served(point_dir, dispatch)

    metrics = load_json(point_dir / "metrics.json")
    assert metrics["status"] == "mk_not_served"
    assert load_json(point_dir / "status.json")["status"] == "mk_not_served"
    assert not _done(point_dir / "metrics.json", resume=True)

    perf_rows, _ = collect(run_dir)
    assert perf_rows[0]["status"] == "mk_not_served"
    table_row = next(iter(load_points(run_dir).values()))
    assert table_row["status"] == "mk_not_served"


def test_report_skips_non_ok_comparisons(tmp_path: Path):
    from benchlib.report import generate_report

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.yml").write_text("run:\n  id: t\n  baseline: sglang_spec\n", encoding="utf-8")
    dump_json(run_dir / "run.json", {"run_id": "t", "status": "partial"})
    for mode, status, tpot in (
        ("sglang_spec", "ok", 20.0),
        ("mega_spec_fused_draft", "mk_not_served", 10.0),
    ):
        point_id = f"perf__{mode}__mtp7__ctx16384__bs1__isl512_osl128"
        point_dir = run_dir / "points" / point_id
        dump_json(
            point_dir / "point.json",
            {
                "suite": "perf",
                "server": {"mode": mode, "steps": 7, "context_length": 16384, "concurrency": 1},
                "workload": {"isl": 512, "osl": 128, "batch_size": 1, "requests": 4},
            },
        )
        dump_json(
            point_dir / "metrics.json",
            {
                "status": status,
                "metrics": {
                    "ttft_ms": {"avg": 100.0},
                    "decode_tpot_ms": {"avg": tpot},
                    "out_tok_s": {"avg": 100.0 / tpot},
                    "accept_length": {"avg": 3.0},
                    "accept_rate": {"avg": 0.3},
                },
            },
        )
    report = generate_report(run_dir).read_text(encoding="utf-8")
    assert "mk_not_served" in report
    assert "Performance comparison" not in report
    assert not (run_dir / "compare" / "perf_compare.csv").exists()


def test_resume_rechecks_mk_dispatch_on_finished_points(tmp_path: Path):
    run_dir = tmp_path / "run"
    point_id = "perf__mega_spec_fused_draft__mtp5__ctx16384__bs1__isl1024__osl1024"
    point_dir = run_dir / "points" / point_id
    server_dir = run_dir / "servers" / "mega_spec_fused_draft__mtp5"
    point_dir.mkdir(parents=True)
    server_dir.mkdir(parents=True)
    dump_json(point_dir / "metrics.json", {"status": "ok", "metrics": {}})
    (server_dir / "server.log").write_text(
        "Ascend MK dispatch=host_verify N=5 rank=0\n", encoding="utf-8"
    )
    _apply_mk_check(
        _stack(),
        "mega_spec_fused_draft",
        server_dir,
        run_dir,
        [point_id],
    )
    assert load_json(point_dir / "metrics.json")["status"] == "mk_not_served"


def test_regenerating_report_drops_stale_compare_csv(tmp_path: Path):
    from benchlib.report import generate_report

    run_dir = tmp_path / "run"
    compare = run_dir / "compare"
    compare.mkdir(parents=True)
    (compare / "perf_compare.csv").write_text("stale\n", encoding="utf-8")
    (run_dir / "run.yml").write_text("run:\n  id: t\n  baseline: sglang_spec\n", encoding="utf-8")
    dump_json(run_dir / "run.json", {"run_id": "t", "status": "partial"})
    point_dir = run_dir / "points" / "perf__sglang_spec__mtp7__ctx16384__bs1__isl512_osl128"
    dump_json(
        point_dir / "point.json",
        {
            "suite": "perf",
            "server": {"mode": "sglang_spec", "steps": 7, "concurrency": 1},
            "workload": {"isl": 512, "osl": 128, "batch_size": 1},
        },
    )
    dump_json(point_dir / "metrics.json", {"status": "ok", "metrics": {}})
    generate_report(run_dir)
    assert not (compare / "perf_compare.csv").exists()
