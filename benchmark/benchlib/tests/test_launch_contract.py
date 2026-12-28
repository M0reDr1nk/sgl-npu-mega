from pathlib import Path

from benchlib.config import load_config
from benchlib.plan import build_plan
from benchlib.stacks.sglang import SGLangStack

REPO = Path(__file__).resolve().parents[3]
REPORT_PLANS = {
    "configs/runs/glm53_report_quality.yml": (24, 24),
    "configs/runs/glm53_report_perf.yml": (24, 72),
    "configs/runs/glm53_sglang_quality_baseline.yml": (3, 12),
}


def test_report_configs_enable_the_report_protocol():
    perf = load_config("configs/runs/glm53_report_perf.yml", env={"MODEL": "/ckpt/glm"})
    quality = load_config("configs/runs/glm53_report_quality.yml", env={"MODEL": "/ckpt/glm"})
    baseline = load_config(
        "configs/runs/glm53_sglang_quality_baseline.yml", env={"MODEL": "/ckpt/glm"}
    )
    assert perf.get("server.enable_radix_cache") is True
    assert perf.get("loadgen.ais_bench.shared_prefix") is True
    assert quality.get("server.enable_radix_cache") is True
    assert baseline.get("server.enable_radix_cache") is True


def test_report_configs_expand_the_report_matrix():
    for path, (groups, points) in REPORT_PLANS.items():
        cfg = load_config(path, env={"MODEL": "/ckpt/glm"})
        plan = build_plan(cfg, path)
        assert len(plan.groups) == groups
        assert len(plan.points) == points


def test_launch_print_config_accepts_every_stack_mode():
    cfg = load_config("configs/runs/glm53_report_perf.yml", env={"MODEL": "/ckpt/glm"})
    stack = SGLangStack(cfg)
    assert (REPO / "scripts" / "launch.sh").is_file()
    for mode in stack.modes():
        line = stack.resolve_mode(mode)
        assert line.startswith(f"mode={mode} ")
        assert "supported=1" in line
        if mode == "mega_spec_fused_draft":
            assert "mk_draft=1" in line and "fuse_draft=1" in line
        elif mode == "mega_spec_no_fuse_draft":
            assert "mk_draft=1" in line and "fuse_draft=0" in line
        elif mode.startswith("mega"):
            assert "mk_draft=0" in line and "fuse_draft=0" in line
