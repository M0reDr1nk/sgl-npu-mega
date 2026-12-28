from benchlib.executor import _cards_blocked, _resume_base

CARD_MESSAGES = [
    "ServerError: cards did not become idle within 7200s",
    "RuntimeError: The memory capacity is unbalanced. Some GPUs may be occupied by other processes.",
    "RuntimeError: device is occupied by other processes",
]


def test_cards_blocked_matches_scheduling_conditions():
    for message in CARD_MESSAGES:
        assert _cards_blocked(Exception(message))


def test_cards_blocked_ignores_real_failures():
    for message in ["port already in use", "config parse error", "rc=1"]:
        assert not _cards_blocked(Exception(message))


def test_resume_base_keeps_only_finished_groups():
    previous = {
        "started_at": "2026-12-07T19:13:53+0000",
        "tools": {"ais_bench": "1.0"},
        "groups": [
            {"status": "done", "points": {"a": "ok"}},
            {"status": "done", "points": {"b": "ok"}},
            {"status": "done", "points": {"c": "exit_1"}},
            {"status": "waiting_cards", "points": {}},
            {"status": "server_down", "points": {"c": "server_down"}},
        ],
    }
    carried = _resume_base(previous, "2026-12-07T21:00:00+0000")
    assert [group["status"] for group in carried["groups"]] == ["done", "done"]
    assert carried["started_at"] == previous["started_at"]
    assert carried["resumed_at"] == ["2026-12-07T21:00:00+0000"]
    assert carried["tools"] == {"ais_bench": "1.0"}


def test_resume_base_appends_resume_markers():
    previous = {"resumed_at": ["t1"], "groups": []}
    carried = _resume_base(previous, "t2")
    assert carried["resumed_at"] == ["t1", "t2"]
    assert carried["groups"] == []


def test_pick_resume_dir_skips_empty_runs(tmp_path):
    from benchlib.executor import _pick_resume_dir

    real = tmp_path / "20260101_000000_r"
    (real / "points" / "perf__a").mkdir(parents=True)
    (real / "points" / "perf__a" / "metrics.json").write_text("{}")
    stray = tmp_path / "20260102_000000_r"
    (stray / "points").mkdir(parents=True)
    (stray / "run.json").write_text("{}")
    assert _pick_resume_dir(tmp_path, "r") == real


def test_pick_resume_dir_keeps_quality_only_runs(tmp_path):
    from benchlib.executor import _pick_resume_dir

    real = tmp_path / "20260101_000000_q"
    (real / "quality" / "quality__a").mkdir(parents=True)
    (real / "quality" / "quality__a" / "quality.json").write_text("{}")
    stray = tmp_path / "20260102_000000_q"
    (stray / "quality").mkdir(parents=True)
    (stray / "run.json").write_text("{}")
    assert _pick_resume_dir(tmp_path, "q") == real
