from benchlib.config import load_config
from benchlib.plan import build_plan


def test_plan_groups_and_skip_oversize(mini_config):
    cfg = load_config(mini_config)
    plan = build_plan(cfg, str(mini_config))
    assert len(plan.groups) == 2
    for group in plan.groups:
        assert group.server.steps == 7
        assert group.server.concurrency == 1
        # ISL=16384 + OSL=128 + reserve exceeds the 16384 context.
        assert [point.workload.isl for point in group.perf_points] == [512]
        assert len(group.quality_points) == 1
        assert group.quality_points[0].quality["benchmark"] == "gsm8k"


def test_plan_baseline_and_scope(mini_config):
    cfg = load_config(mini_config)
    plan = build_plan(cfg, str(mini_config))
    modes = {group.server.mode for group in plan.groups}
    assert modes == {"sglang_spec", "mega_spec_fused_draft"}
    for point in plan.points:
        assert point.reporting_scope == "npu_external"
    for group in plan.groups:
        for point in group.perf_points:
            assert point.loadgen == "ais_bench"


def test_plan_matrix_cross_product(tmp_path):
    config = tmp_path / "run.yml"
    config.write_text(
        """
include: [configs/defaults.yml]
model: {path: /tmp/bench-model, served_name: m, tokenizer: /tmp/t}
run:
  id: cross
  suites: [perf]
  modes: [sglang_spec]
  matrix:
    concurrency: [1, 2]
    steps: [7]
  isl: [1024]
  osl: [128]
""",
        encoding="utf-8",
    )
    plan = build_plan(load_config(config), str(config))
    assert len(plan.groups) == 2
    assert {group.server.concurrency for group in plan.groups} == {1, 2}


def test_quality_only_plan_has_no_perf_points(tmp_path):
    config = tmp_path / "quality.yml"
    config.write_text(
        """
include:
  - configs/defaults.yml
model: {path: /tmp/bench-model, served_name: m, tokenizer: /tmp/t}
run:
  id: q
  suites: [quality]
  modes: [sglang_spec]
  matrix:
    - {steps: 5, concurrency: 1, context_length: 16384, mem: 0.75}
quality:
  enabled: true
  benchmark: gsm8k
""",
        encoding="utf-8",
    )
    plan = build_plan(load_config(config), str(config))
    assert len(plan.groups) == 1
    assert plan.groups[0].perf_points == []
    assert len(plan.groups[0].quality_points) == 1
