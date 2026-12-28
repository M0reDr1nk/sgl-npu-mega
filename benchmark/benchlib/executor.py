"""Execute a plan: one server per group, isolated points, resumable output."""

from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path
from typing import Any, Iterable

import yaml

from . import devices
from .config import Config, results_dir
from .metrics import dump_json, is_ok, load_json
from .plan import Plan
from .report import generate_report
from .schemas import Group, Point
from .stacks import SGLangStack
from .suites import perf, quality
from .util import log


def _retryable_start(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "memory capacity is unbalanced" in text
        or "occupied by other processes" in text
        or "rc=-9" in text
    )


def _cards_blocked(exc: Exception) -> bool:
    """True when the start failed because the cards are busy right now.

    This is a scheduling condition, not a defect of the run: the executor
    waits for idle cards without consuming the retry budget.
    """
    text = str(exc).lower()
    return (
        "cards did not become idle" in text
        or "memory capacity is unbalanced" in text
        or "occupied by other processes" in text
    )


def _selected_points(
    group: Group,
    suites: set[str] | None,
    only: str | None,
    loadgen_override: str | None,
) -> tuple[list[Point], list[Point]]:
    def keep(point: Point) -> bool:
        if suites is not None and point.suite not in suites:
            return False
        if only and only not in point.id:
            return False
        return True

    perf_points = [point for point in group.perf_points if keep(point)]
    quality_points = [point for point in group.quality_points if keep(point)]
    if loadgen_override:
        perf_points = [
            Point(
                id=point.id,
                suite=point.suite,
                server=point.server,
                workload=point.workload,
                loadgen=loadgen_override,
                reporting_scope=point.reporting_scope,
                quality=point.quality,
            )
            for point in perf_points
        ]
    return perf_points, quality_points


def _done(path: Path, resume: bool) -> bool:
    if not resume or not path.exists():
        return False
    try:
        payload = load_json(path)
    except (OSError, json.JSONDecodeError):
        return False
    return is_ok(payload) or payload.get("status") == "ok"


def _mark_mk_not_served(point_dir: Path, dispatch: dict[str, int]) -> None:
    """Fail a mega point in every artifact that reports and resume read."""
    payload = {
        "status": "mk_not_served",
        "error": "mega mode produced no MK replay routes",
        "dispatch": dispatch,
    }
    dump_json(point_dir / "status.json", payload)
    for name in ("metrics.json", "quality.json"):
        path = point_dir / name
        if not path.exists():
            continue
        try:
            data = load_json(path)
        except (OSError, json.JSONDecodeError):
            data = {}
        data["status"] = "mk_not_served"
        data["error"] = payload["error"]
        data["dispatch"] = dispatch
        dump_json(path, data)


def _resume_base(previous: dict[str, Any], now: str) -> dict[str, Any]:
    """Carry over finished groups from an interrupted run.

    Unfinished groups are rebuilt by the caller, so keeping their stale
    ``starting``/``running`` entries would duplicate them in ``run.json``.
    """
    return {
        "started_at": previous.get("started_at", now),
        "resumed_at": [*previous.get("resumed_at", []), now],
        "tools": previous.get("tools", {}),
        "groups": [
            group
            for group in previous.get("groups", [])
            if group.get("status") == "done"
            and all(value == "ok" for value in (group.get("points") or {}).values())
        ],
    }


def _has_run_artifacts(path: Path) -> bool:
    for name in ("points", "quality"):
        root = path / name
        if root.is_dir() and any(root.iterdir()):
            return True
    return False


def _pick_resume_dir(root: Path, run_id: str) -> Path | None:
    """Latest run dir that actually produced perf or quality artifacts.

    Empty/stray directories (for example an aborted launch or a dry-run that
    reused the run id) must not shadow the real run on ``--resume``.
    """
    candidates = sorted(
        root.glob(f"*_{run_id}"),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        return None
    with_artifacts = [path for path in candidates if _has_run_artifacts(path)]
    return (with_artifacts or candidates)[-1]


def _point_dir(run_dir: Path, point_id: str) -> Path:
    if point_id.startswith("quality__"):
        return run_dir / "quality" / point_id
    return run_dir / "points" / point_id


def _point_status(point_dir: Path) -> str:
    for name in ("metrics.json", "quality.json", "status.json"):
        path = point_dir / name
        if not path.exists():
            continue
        try:
            return str(load_json(path).get("status") or "")
        except (OSError, json.JSONDecodeError):
            continue
    return ""


def _apply_mk_check(
    stack: Any,
    mode: str,
    server_dir: Path,
    run_dir: Path,
    point_ids: Iterable[str],
    group_state: dict[str, Any] | None = None,
) -> dict[str, int]:
    dispatch = stack.dispatch_summary(server_dir / "server.log")
    if not dispatch and (server_dir / "dispatch.json").exists():
        try:
            loaded = load_json(server_dir / "dispatch.json")
            dispatch = {str(key): int(value) for key, value in loaded.items()}
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            dispatch = {}
    server_dir.mkdir(parents=True, exist_ok=True)
    (server_dir / "dispatch.json").write_text(
        json.dumps(dispatch, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if stack.mk_served(mode, dispatch):
        return dispatch
    log(f"MK replay missing for {server_dir.name}: {dispatch or '{}'}")
    for point_id in point_ids:
        point_dir = _point_dir(run_dir, point_id)
        if _point_status(point_dir) != "ok":
            continue
        _mark_mk_not_served(point_dir, dispatch)
        if group_state is not None:
            group_state["points"][point_id] = "mk_not_served"
    return dispatch


def execute(
    plan: Plan,
    cfg: Config,
    *,
    suites: Iterable[str] | None = None,
    resume: bool = False,
    dry_run: bool = False,
    no_stop: bool = False,
    loadgen_override: str | None = None,
    evaluator_override: str | None = None,
    only: str | None = None,
    run_id: str | None = None,
    results_root: str | None = None,
    quality_limit: int | None = None,
) -> Path:
    root = results_dir(cfg, results_root)
    effective_run_id = run_id or plan.run_id
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = root / f"{stamp}_{effective_run_id}"
    if resume:
        existing = _pick_resume_dir(root, effective_run_id)
        if existing:
            run_dir = existing
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.yml").write_text(
        yaml.safe_dump(plan.config, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "plan.json").write_text(
        json.dumps(plan.to_dict(), indent=2) + "\n", encoding="utf-8"
    )

    selected_suites = set(suites) if suites else None
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    state: dict[str, Any] = {
        "schema": "bench.run.v1",
        "run_id": run_id or plan.run_id,
        "started_at": now,
        "status": "running",
        "tools": {},
        "groups": [],
    }
    previous: dict[str, Any] = {}
    if resume and (run_dir / "run.json").exists():
        try:
            previous = load_json(run_dir / "run.json")
        except (OSError, json.JSONDecodeError):
            previous = {}
    if previous:
        # Keep completed groups only; unfinished ones are rebuilt below, so a
        # stale "starting"/"running" group left by an interrupted run cannot
        # be duplicated in run.json.
        carried = _resume_base(previous, now)
        state["started_at"] = carried["started_at"]
        state["resumed_at"] = carried["resumed_at"]
        state["tools"] = carried["tools"]
        state["groups"] = carried["groups"]
        log(
            f"resume: keep {len(state['groups'])} finished group(s), "
            f"drop unfinished entries from {run_dir.name}"
        )
    dump_json(run_dir / "run.json", state)

    os.environ["ENABLE_RADIX_CACHE"] = (
        "1" if cfg.get("server.enable_radix_cache") else "0"
    )
    os.environ["BENCH_SHARED_PREFIX"] = (
        "1" if cfg.get("loadgen.ais_bench.shared_prefix") else "0"
    )

    stack = SGLangStack(cfg)
    if dry_run:
        for group in plan.groups:
            stack.resolve_mode(group.server.mode)
            perf_points, quality_points = _selected_points(
                group, selected_suites, only, loadgen_override
            )
            for point in perf_points:
                from .loadgen import get_loadgen

                cmd = get_loadgen(point.loadgen).command(cfg, point)
                print(f"[dry-run] {point.id}")
                print("  " + " ".join(cmd))
            for point in quality_points:
                from .evaluators import get_evaluator

                spec = dict(point.quality or {})
                if quality_limit is not None:
                    spec["limit"] = quality_limit
                evaluator = get_evaluator(evaluator_override or spec.get("evaluator", "ais_bench"))
                cmd = evaluator.command(cfg, spec)  # type: ignore[attr-defined]
                print(f"[dry-run] {point.id}")
                print("  " + " ".join(cmd))
        state["status"] = "dry_run"
        dump_json(run_dir / "run.json", state)
        return run_dir

    try:
        for group in plan.groups:
            perf_points, quality_points = _selected_points(
                group, selected_suites, only, loadgen_override
            )
            if not perf_points and not quality_points:
                continue

            pending_perf = [
                point
                for point in perf_points
                if not _done(run_dir / "points" / point.id / "metrics.json", resume)
            ]
            pending_quality = [
                point
                for point in quality_points
                if not _done(run_dir / "quality" / point.id / "quality.json", resume)
            ]
            if not pending_perf and not pending_quality:
                if resume:
                    server_dir = run_dir / "servers" / group.server.key
                    _apply_mk_check(
                        stack,
                        group.server.mode,
                        server_dir,
                        run_dir,
                        [point.id for point in perf_points]
                        + [point.id for point in quality_points],
                    )
                log(f"skip group {group.server.key}: all points already done")
                continue

            server_dir = run_dir / "servers" / group.server.key
            group_state: dict[str, Any] = {
                "server": group.server.to_dict(),
                "status": "starting",
                "server_dir": str(server_dir),
                "points": {},
            }
            state["groups"].append(group_state)
            dump_json(run_dir / "run.json", state)

            use_existing = os.environ.get("BENCH_USE_EXISTING_SERVER", "0") == "1"
            process = None
            start_error: Exception | None = None
            retries = int(cfg.get("server.start_retries", 2))
            attempts = 0
            wait_window = int(cfg.get("server.start_retry_wait", 1800))
            settle = int(cfg.get("server.start_retry_settle", 10))
            repo = Path(cfg.get("paths.repo", ".")).resolve()
            port = int(cfg.get("server.port", 18333))
            card_wait_limit = int(cfg.get("server.card_wait_limit", 0))
            card_deadline = (
                time.monotonic() + card_wait_limit if card_wait_limit > 0 else None
            )
            while not use_existing:
                try:
                    process = stack.start(group.server, server_dir, cfg)
                    group_state["status"] = "running"
                    group_state.pop("wait_reason", None)
                    log(f"server ready: {group.server.key}")
                    break
                except Exception as exc:  # noqa: BLE001 - failure isolation
                    start_error = exc
                    if _cards_blocked(exc):
                        # Waiting for free cards is not a failure: no retry is
                        # consumed and the group is not marked server_down.
                        reason = str(exc).splitlines()[0][:300]
                        group_state["status"] = "waiting_cards"
                        group_state["wait_reason"] = reason
                        dump_json(run_dir / "run.json", state)
                        log(
                            f"cards busy for {group.server.key}, waiting "
                            f"(not counted as failure): {reason}"
                        )
                        if card_deadline is not None and time.monotonic() > card_deadline:
                            start_error = exc
                            break
                        devices.wait_idle(
                            repo,
                            port,
                            timeout=wait_window,
                            idle_hbm_mb=int(cfg.get("server.idle_hbm_mb", 12000)),
                            samples=max(4, int(cfg.get("server.idle_samples", 2))),
                            log=log,
                        )
                        continue
                    attempts += 1
                    if attempts > retries or not _retryable_start(exc):
                        break
                    log(
                        f"server start failed for {group.server.key} "
                        f"(attempt {attempts}/{retries + 1}): {exc}"
                    )
                    devices.wait_idle(
                        repo,
                        port,
                        timeout=wait_window,
                        idle_hbm_mb=int(cfg.get("server.idle_hbm_mb", 12000)),
                        samples=max(4, int(cfg.get("server.idle_samples", 2))),
                        log=log,
                    )
                    time.sleep(settle)
            if use_existing:
                server_dir.mkdir(parents=True, exist_ok=True)
                group_state["status"] = "running"
                log(f"reusing existing server for {group.server.key}")
            elif process is None:
                error_text = str(start_error) if start_error is not None else "unknown"
                group_state["status"] = "server_down"
                group_state["error"] = error_text
                log(f"server failed for {group.server.key}: {error_text}")
                for point in pending_perf:
                    point_dir = run_dir / "points" / point.id
                    point_dir.mkdir(parents=True, exist_ok=True)
                    dump_json(
                        point_dir / "status.json",
                        {"status": "server_down", "error": error_text},
                    )
                    group_state["points"][point.id] = "server_down"
                for point in pending_quality:
                    point_dir = run_dir / "quality" / point.id
                    point_dir.mkdir(parents=True, exist_ok=True)
                    dump_json(
                        point_dir / "status.json",
                        {"status": "server_down", "error": error_text},
                    )
                    group_state["points"][point.id] = "server_down"
                dump_json(run_dir / "run.json", state)
                continue

            try:
                for point in pending_perf:
                    point_dir = run_dir / "points" / point.id
                    log(f"perf {point.id}")
                    try:
                        payload = perf.run_point(
                            cfg, point, point_dir, loadgen_name=loadgen_override
                        )
                        status = payload.get("status", "error")
                    except Exception as exc:  # noqa: BLE001 - failure isolation
                        status = "error"
                        dump_json(
                            point_dir / "status.json",
                            {"status": status, "error": str(exc), "traceback": traceback.format_exc()},
                        )
                        log(f"perf failed {point.id}: {exc}")
                    group_state["points"][point.id] = status
                    dump_json(run_dir / "run.json", state)

                for point in pending_quality:
                    point_dir = run_dir / "quality" / point.id
                    spec = dict(point.quality or {})
                    if quality_limit is not None:
                        spec["limit"] = quality_limit
                    log(f"quality {point.id}")
                    try:
                        payload = quality.run_point(
                            cfg,
                            Point(
                                id=point.id,
                                suite=point.suite,
                                server=point.server,
                                workload=point.workload,
                                loadgen=point.loadgen,
                                reporting_scope=point.reporting_scope,
                                quality=spec,
                            ),
                            point_dir,
                            evaluator_name=evaluator_override,
                        )
                        status = payload.get("status", "error")
                    except Exception as exc:  # noqa: BLE001 - failure isolation
                        status = "error"
                        dump_json(
                            point_dir / "status.json",
                            {"status": status, "error": str(exc), "traceback": traceback.format_exc()},
                        )
                        log(f"quality failed {point.id}: {exc}")
                    group_state["points"][point.id] = status
                    dump_json(run_dir / "run.json", state)

                _apply_mk_check(
                    stack,
                    group.server.mode,
                    server_dir,
                    run_dir,
                    [point.id for point in perf_points]
                    + [point.id for point in quality_points],
                    group_state,
                )
                dump_json(run_dir / "run.json", state)
            finally:
                if process is not None and not no_stop:
                    process.stop()
                group_state["status"] = "done"

        point_statuses = [
            status
            for group in state["groups"]
            for status in group.get("points", {}).values()
        ]
        state["status"] = (
            "ok" if point_statuses and all(status == "ok" for status in point_statuses) else "partial"
        )
    except KeyboardInterrupt:
        state["status"] = "interrupted"
        raise
    finally:
        state["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        dump_json(run_dir / "run.json", state)
        try:
            generate_report(run_dir)
        except Exception:  # noqa: BLE001 - keep the run artifacts
            log(f"report generation failed:\n{traceback.format_exc()}")
    return run_dir
