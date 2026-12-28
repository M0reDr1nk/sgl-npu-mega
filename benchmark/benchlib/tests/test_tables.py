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
                "server": {"concurrency": bs, "steps": 5},
                "workload": {"isl": isl, "osl": osl, "requests": 4},
            }
        )
    if extra:
        points.append(
            {
                "id": "perf__bs4__isl1024_osl1024",
                "server": {"concurrency": 4, "steps": 5},
                "workload": {"isl": 1024, "osl": 1024, "requests": 4},
            }
        )
    return {"groups": [{"server": {"concurrency": 1, "steps": 5}, "points": points}]}


def _write_point(root: Path, mode: str, bs: int, isl: int, osl: int, acc: float, itl: float, tok: float, offset: float, steps: int = 5) -> None:
    point_dir = root / "points" / f"perf__{mode}__mtp{steps}__ctx262144__bs{bs}__isl{isl}_osl{osl}"
    point_dir.mkdir(parents=True)
    (point_dir / "point.json").write_text(
        json.dumps(
            {
                "server": {"mode": mode, "concurrency": bs, "steps": steps},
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


def _make_run(root: Path, mode: str, offset: float, plan_extra: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "plan.json").write_text(json.dumps(_plan(plan_extra)))
    (root / "run.yml").write_text("run:\n  baseline: sglang_spec\n", encoding="utf-8")
    for bs, isl, osl, acc, itl, tok in POINTS:
        _write_point(root, mode, bs, isl, osl, acc, itl, tok, offset)
    return root


def test_render_pair_has_both_tables(tmp_path):
    base = _make_run(tmp_path / "base", "sglang_spec", 0.0)
    cand = _make_run(tmp_path / "cand", "mega_spec_fused_draft", 1.0)
    text = render_tables(base, cand)
    assert "### Performance" in text
    assert "### ITL distribution (chunk level)" in text
    assert "TTFT sglang" in text and "TTFT mega" in text
    assert "ITL p50 sglang" in text
    assert "Δp50" in text
    assert "`pending` = planned but not produced this time" in text
    assert "| 5 | 1 | 1K/1K |" in text
    assert "| 5 | 2 | 64K/4K |" in text


def test_render_single_run(tmp_path):
    run = _make_run(tmp_path / "run", "mega_spec_fused_draft", 0.0)
    text = render_tables(run)
    assert "Δp50" not in text
    assert "TTFT mega" in text
    assert "ITL/token" not in text


def test_planned_but_missing_point_is_marked(tmp_path):
    base = _make_run(tmp_path / "base", "sglang_spec", 0.0, plan_extra=True)
    cand = _make_run(tmp_path / "cand", "mega_spec_fused_draft", 1.0)
    text = render_tables(base, cand)
    row = next(line for line in text.splitlines() if line.startswith("| 5 | 4 | 1K/1K"))
    assert "pending" in row
    assert "| 5 | 4 | 1K/1K |" in text


def test_failed_point_is_marked(tmp_path):
    run = _make_run(tmp_path / "run", "mega_spec_fused_draft", 0.0)
    metrics_path = next((run / "points").glob("*bs1__isl1024*")) / "metrics.json"
    payload = json.loads(metrics_path.read_text())
    payload["status"] = "server_down"
    metrics_path.write_text(json.dumps(payload))
    text = render_tables(run)
    row = next(line for line in text.splitlines() if line.startswith("| 5 | 1 | 1K/1K"))
    assert "failed" in row


def test_combined_two_mode_run_keeps_both_stacks(tmp_path):
    run = tmp_path / "combined"
    run.mkdir()
    (run / "plan.json").write_text(json.dumps(_plan()))
    (run / "run.yml").write_text("run:\n  baseline: sglang_spec\n", encoding="utf-8")
    for mode, offset in (("sglang_spec", 0.0), ("mega_spec_fused_draft", 1.0)):
        for bs, isl, osl, acc, itl, tok in POINTS:
            _write_point(run, mode, bs, isl, osl, acc, itl, tok, offset)
    text = render_tables(run)
    assert "TTFT sglang" in text and "TTFT mega" in text
    row = next(line for line in text.splitlines() if line.startswith("| 5 | 1 | 1K/1K"))
    assert "300" in row and "301" in row
