import json
from pathlib import Path

from benchlib.tables import render_tables

POINTS = [
    (1, 1024, 1024, 3.5, 22.9, 143.7),
    (2, 65536, 4096, 4.1, 28.5, 201.0),
]


def _plan(extra: bool = False) -> dict:
    points = []
    for bs, isl, osl, acc, itl, tok in POINTS:
        points.append(
            {
                "id": f"perf__bs{bs}__isl{isl}_osl{osl}",
                "server": {"concurrency": bs},
                "workload": {"isl": isl, "osl": osl, "requests": 4},
            }
        )
    if extra:
        points.append(
            {
                "id": "perf__bs4__isl1024_osl1024",
                "server": {"concurrency": 4},
                "workload": {"isl": 1024, "osl": 1024, "requests": 4},
            }
        )
    return {"groups": [{"server": {"concurrency": 1}, "points": points}]}


def _make_run(root: Path, mode: str, offset: float, plan_extra: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "plan.json").write_text(json.dumps(_plan(plan_extra)))
    for bs, isl, osl, acc, itl, tok in POINTS:
        point_dir = root / "points" / f"perf__{mode}__mtp5__ctx262144__bs{bs}__isl{isl}_osl{osl}"
        point_dir.mkdir(parents=True)
        (point_dir / "point.json").write_text(
            json.dumps(
                {
                    "server": {"mode": mode, "concurrency": bs},
                    "workload": {"isl": isl, "osl": osl},
                }
            )
        )
        (point_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "metrics": {
                        "ttft_ms": {"avg": 300 + offset},
                        "decode_tpot_ms": {"avg": 7.0 + offset / 10},
                        "chunk_itl_ms": {
                            "avg": itl + offset,
                            "p50": itl + offset,
                            "p90": itl + offset + 1,
                            "p99": itl + offset + 2,
                            "max": itl + offset + 10,
                        },
                        "out_tok_s": {"avg": tok},
                        "accept_length": {"avg": acc, "std": 0.2},
                    },
                    "raw": {},
                }
            )
        )
    return root


def test_render_pair_has_both_tables(tmp_path):
    base = _make_run(tmp_path / "base", "sglang_spec", 0.0)
    cand = _make_run(tmp_path / "cand", "mega_spec_fused_draft", 1.0)
    text = render_tables(base, cand)
    assert "### 性能" in text
    assert "### ITL 分布（chunk 级）" in text
    assert "TTFT sglang" in text and "TTFT mega" in text
    assert "ITL p50 sglang" in text
    assert "Δp50" in text
    assert "| 1 | 1K/1K |" in text
    assert "| 2 | 64K/4K |" in text


def test_render_single_run(tmp_path):
    run = _make_run(tmp_path / "run", "mega_spec_fused_draft", 0.0)
    text = render_tables(run)
    assert "Δp50" not in text
    assert "TTFT mega" in text
    assert "ITL/token mega" in text


def test_itl_per_token_matches_tpot(tmp_path):
    base = _make_run(tmp_path / "base", "sglang_spec", 0.0)
    text = render_tables(base, include_perf=False)
    # 22.9 / 3.5 = 6.54, 28.5 / 4.1 = 6.95
    assert "| 6.54 |" in text
    assert "| 6.95 |" in text


def test_planned_but_missing_point_is_marked(tmp_path):
    base = _make_run(tmp_path / "base", "sglang_spec", 0.0, plan_extra=True)
    cand = _make_run(tmp_path / "cand", "mega_spec_fused_draft", 1.0)
    text = render_tables(base, cand)
    row = next(line for line in text.splitlines() if line.startswith("| 4 | 1K/1K"))
    assert "待测试" in row
    assert "| 4 | 1K/1K |" in text


def test_failed_point_is_marked(tmp_path):
    run = _make_run(tmp_path / "run", "mega_spec_fused_draft", 0.0)
    metrics_path = next((run / "points").glob("*bs1__isl1024*")) / "metrics.json"
    payload = json.loads(metrics_path.read_text())
    payload["status"] = "server_down"
    metrics_path.write_text(json.dumps(payload))
    text = render_tables(run)
    row = next(line for line in text.splitlines() if line.startswith("| 1 | 1K/1K"))
    assert "失败" in row
