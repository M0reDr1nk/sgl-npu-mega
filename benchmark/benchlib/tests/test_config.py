from pathlib import Path

import pytest

from benchlib.config import ConfigError, load_config


def test_include_merge_and_reference(write_yaml):
    write_yaml("base.yml", "server:\n  port: 1\n  host: localhost\n")
    run = write_yaml(
        "run.yml",
        "include:\n  - base.yml\nserver:\n  port: 2\nurl: http://${server.host}:${server.port}\n",
    )
    cfg = load_config(run)
    assert cfg.get("server.port") == 2
    assert cfg.get("server.host") == "localhost"
    assert cfg.get("url") == "http://localhost:2"
    assert cfg.source_of("server.port").endswith("run.yml")
    assert cfg.source_of("server.host").endswith("base.yml")


def test_include_cycle_detected(write_yaml):
    a = write_yaml("a.yml", "include:\n  - b.yml\n")
    write_yaml("b.yml", "include:\n  - a.yml\n")
    with pytest.raises(ConfigError):
        load_config(a)


def test_env_override(tmp_path):
    config = tmp_path / "run.yml"
    config.write_text("server:\n  port: 1\n", encoding="utf-8")
    cfg = load_config(config, env={"PORT": "9", "STEPS": "3"})
    assert cfg.get("server.port") == 9
    assert cfg.get("server.steps") == 3
    assert cfg.source_of("server.port") == "env:PORT"


def test_generic_env_override(tmp_path):
    config = tmp_path / "run.yml"
    config.write_text("server:\n  port: 1\n", encoding="utf-8")
    cfg = load_config(config, env={"BENCH__server__port": "7"})
    assert cfg.get("server.port") == 7


def test_model_slug_and_per_model_results_dir(tmp_path):
    from benchlib.config import Config, model_slug, results_dir

    cfg = Config(
        {
            "paths": {"bench_root": str(tmp_path)},
            "results_root": "results",
            "model": {"name": "GLM-5.3"},
        },
        {},
    )
    assert model_slug(cfg) == "GLM-5.3"
    assert results_dir(cfg) == (tmp_path / "results" / "GLM-5.3").resolve()
    assert (
        results_dir(cfg, tmp_path / "elsewhere")
        == (tmp_path / "elsewhere" / "GLM-5.3").resolve()
    )
    assert (
        results_dir(cfg, "relative")
        == (tmp_path / "relative" / "GLM-5.3").resolve()
    )


def test_dsv41_flash_model_config_exposes_dspark_switches():
    cfg = load_config("configs/runs/dsv41_flash_perf.yml")
    assert cfg.get("model.profile") == "dsv41_flash"
    assert cfg.get("server.speculative_algorithm") == "DSPARK"
    assert cfg.get("server.steps") == 1
    assert cfg.get("server.context_length") == 8192
    quality = load_config("configs/runs/dsv41_flash_quality_gsm8k.yml")
    assert quality.get("quality.limit") == 200
    assert quality.get("run.modes") == ["mega_spec_no_fuse_draft"]


def test_model_slug_falls_back_when_unnamed(tmp_path):
    from benchlib.config import Config, model_slug, results_dir

    cfg = Config(
        {"paths": {"bench_root": str(tmp_path)}, "results_root": "results"}, {}
    )
    assert model_slug(cfg) == "unknown-model"
    assert results_dir(cfg) == (tmp_path / "results" / "unknown-model").resolve()
