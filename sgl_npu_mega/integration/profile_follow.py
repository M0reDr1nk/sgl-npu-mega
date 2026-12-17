"""Open MegaKernel profiling for the same window as SGLang's v1 profiler."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path

from sgl_npu_mega.integration.env import env_flag

logger = logging.getLogger(__name__)

_START = (
    "sglang.srt.managers.scheduler_components.profiler_manager."
    "SchedulerProfilerManager._start_profile"
)
_STOP = (
    "sglang.srt.managers.scheduler_components.profiler_manager."
    "SchedulerProfilerManager._stop_profile"
)
_WRITTEN = (
    "ENABLE_PROFILE",
    "ENABLE_PROFILE_AICORE",
    "MEGA_PROFILE_OUTPUT_DIR",
    "MEGA_PROFILE_HOST_OUTPUT_DIR",
    "MK_PROFILE_MAX_STEPS",
    "MK_PROFILE_WINDOW_ID",
)
_SNAPSHOT_NAMES = _WRITTEN + ("PROFILE_FILTER_LEVEL",)
_UINT64_MAX = (1 << 64) - 1

_snapshot: dict[str, str | None] | None = None  # pylint: disable=invalid-name
_window_open = False  # pylint: disable=invalid-name
_window_started_at = 0.0  # pylint: disable=invalid-name
_window_seq = 0  # pylint: disable=invalid-name
_installed = False  # pylint: disable=invalid-name


def follow_enabled() -> bool:
    """Return whether profile-follow is enabled (default: on)."""
    try:
        return env_flag("MK_PROFILE_FOLLOW_SGLANG", default=True, strict=True)
    except ValueError:
        logger.error(
            "[sgl_npu_mega] MK_PROFILE_FOLLOW_SGLANG=%s is not a recognized switch; "
            "profile follow is not installed",
            os.environ.get("MK_PROFILE_FOLLOW_SGLANG"),
        )
        return False


def profile_v2_enabled() -> bool:
    """Return whether SGLang profile v2 is enabled, which profile-follow does not support."""
    return env_flag("SGLANG_PROFILE_V2", default=False)


def _profile_step_budget() -> str | None:
    raw = os.environ.get("MK_PROFILE_MAX_STEPS")
    if raw is None:
        return "2"
    value = raw.strip()
    if value and value.isascii() and value.isdigit():
        number = int(value)
        if number <= _UINT64_MAX:
            return str(number)
    logger.error(
        "[sgl_npu_mega] MK_PROFILE_MAX_STEPS=%r is invalid; "
        "the MK profile follow window is not opened; "
        "SGLang profiling and serving continue",
        raw,
    )
    return None


def _capture_snapshot() -> None:
    global _snapshot
    if _snapshot is None:
        _snapshot = {name: os.environ.get(name) for name in _SNAPSHOT_NAMES}


def _result_ok(result) -> bool:
    return bool(getattr(result, "success", False))


def _stage_name(stage) -> str:
    if stage is None:
        return ""
    name = getattr(stage, "name", None)
    return str(name or stage)


def trace_path(output_dir: str, stage=None) -> str:
    """Return the trace output path for a profiling window and optional stage."""
    stage_name = _stage_name(stage)
    suffix = f"_{stage_name}" if stage_name else ""
    return str(Path(output_dir) / f"bladert_trace_view{suffix}.json.gz")


def _capture_dir(manager, window_token: str = "", *, min_mtime: float = 0.0) -> Path:
    """The per-scheduler ``*_ascend_pt`` directory SGLang created for this window."""
    profiler = getattr(manager, "torch_profiler", None)
    prof_path = getattr(getattr(profiler, "prof_if", None), "prof_path", None)
    if prof_path:
        return Path(prof_path)
    root = Path(manager.torch_profiler_output_dir)
    matches = [
        p for p in root.glob(f"*_{os.getpid()}_*_ascend_pt")
        if p.is_dir() and (min_mtime <= 0.0 or p.stat().st_mtime >= min_mtime)
    ]
    if matches:
        return max(matches, key=lambda p: p.stat().st_mtime)
    suffix = f"_{window_token}" if window_token else ""
    return root / f"bladert_{os.getpid()}{suffix}"


def open_window(result, manager) -> bool:
    """Return True when this start opened the MegaKernel window."""
    global _window_open, _window_started_at, _window_seq
    if _window_open or not _result_ok(result):
        return False
    if not getattr(manager, "profile_in_progress", False):
        return False
    budget = _profile_step_budget()
    if budget is None:
        return False
    _capture_snapshot()
    _window_seq += 1
    started_at = time.time()
    profile_id = getattr(manager, "profile_id", None) or time.time_ns()
    window_token = "".join(
        char if char.isalnum() or char in "-._" else "_"
        for char in f"{profile_id}_{_window_seq}"
    )
    window_id = f"{os.getpid()}:{profile_id}:{_window_seq}"
    output = _capture_dir(manager, window_token, min_mtime=max(0.0, started_at - 1.0)) / "bladert"
    os.environ["ENABLE_PROFILE"] = "ON"
    os.environ["ENABLE_PROFILE_AICORE"] = "ON"
    os.environ["MEGA_PROFILE_OUTPUT_DIR"] = str(output)
    os.environ["MEGA_PROFILE_HOST_OUTPUT_DIR"] = str(output / "host")
    os.environ["MK_PROFILE_MAX_STEPS"] = budget
    os.environ.setdefault("PROFILE_FILTER_LEVEL", "0")
    os.environ["MK_PROFILE_WINDOW_ID"] = window_id
    _window_started_at = started_at
    _window_open = True
    _write_profile_status(str(output), "running")
    logger.info(
        "[sgl_npu_mega] profile follow opened ENABLE_PROFILE=ON "
        "ENABLE_PROFILE_AICORE=ON PROFILE_FILTER_LEVEL=%s "
        "MK_PROFILE_MAX_STEPS=%s output=%s",
        os.environ.get("PROFILE_FILTER_LEVEL", "<unset>"),
        os.environ.get("MK_PROFILE_MAX_STEPS", "<unset>"),
        output,
    )
    return True


def _dump_host_profile() -> int:
    from bladert.graph.native import load_pybind_module

    load_pybind_module("_bladert")
    import _bladert

    return int(_bladert.dump_host_profile())


def _convert_profile(output: str, destination: str) -> str:
    from bladert.graph.profiling import convert_profile_dir

    return convert_profile_dir(output, destination)


def _flush_graph_registry(output: str) -> None:
    from sgl_npu_mega.integration.graph_registry import flush_graph_registry

    flush_graph_registry(output)


def _copy_dag_nodes(output: str) -> None:
    """Stage the legacy DAG dumps next to the raw data for op labels."""
    import shutil

    from sgl_npu_mega.integration.graph_registry import profile_dir

    destination = Path(output)
    if not destination.is_dir():
        return
    directory = profile_dir()
    sources = [directory / name for name in ("dag_nodes_target.txt", "dag_nodes_draft.txt")]
    for src in sources:
        if not src.is_file():
            continue
        try:
            shutil.copyfile(src, destination / src.name)
        except OSError:
            logger.exception("[sgl_npu_mega] could not stage %s", src)


def _read_profile_export_errors(output: str) -> list[str]:
    try:
        path = Path(output) / "bladert_export_errors.jsonl"
        errors = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                payload = json.loads(line)
            except ValueError:
                continue
            error = str(payload.get("error") or "").strip()
            result = payload.get("result")
            errors.append(error or f"profile export result={result}")
        return errors
    except OSError:
        return []


def _write_profile_status(
    output: str,
    state: str,
    *,
    stage: str = "",
    trace: str | None = None,
    error: str | None = None,
) -> None:
    if not output:
        return
    try:
        directory = Path(output)
        status_path = directory / "bladert_status.json"
        directory.mkdir(parents=True, exist_ok=True)
        try:
            previous = json.loads(status_path.read_text(encoding="utf-8"))
            started_at = float(previous.get("started_at") or _window_started_at or time.time())
        except (OSError, ValueError, TypeError):
            started_at = float(_window_started_at or time.time())
        metadata = [
            path for path in directory.rglob("profile_*_*.json")
            if path.name.startswith(("profile_dynamic_", "profile_static_"))
        ]
        graph_ids = set()
        for path in metadata:
            try:
                graph_id = json.loads(path.read_text(encoding="utf-8")).get("graph_id")
            except (OSError, ValueError):
                continue
            if isinstance(graph_id, int):
                graph_ids.add(graph_id)
        trace_file = Path(trace) if trace else None
        payload = {
            "schema_version": 1,
            "state": state,
            "stage": stage,
            "pid": os.getpid(),
            "capture_dir": str(directory),
            "started_at": started_at,
            "finished_at": time.time() if state != "running" else None,
            "trace_path": str(trace_file) if trace_file else None,
            "trace_size_bytes": (
                trace_file.stat().st_size if trace_file and trace_file.is_file() else None
            ),
            "error": error,
            "counts": {
                "captures": len(metadata),
                "aicore_raw_files": len(list(directory.rglob("raw_profile_aicore_*.data"))),
                "host_raw_files": len(list(directory.rglob("raw_host_profile*.data"))),
            },
            "graph_ids": sorted(graph_ids),
        }
        handle, temporary = tempfile.mkstemp(
            prefix=".bladert_status-", suffix=".tmp", dir=directory
        )
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
            stream.write("\n")
        os.replace(temporary, status_path)
    except (OSError, TypeError, ValueError) as exc:
        logger.warning(
            "[sgl_npu_mega] could not write profile status for %s: %s", output, exc
        )


def _restore_written() -> None:
    if _snapshot is None:
        return
    for name in _SNAPSHOT_NAMES:
        value = _snapshot[name]
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def close_window(result, manager, stage=None, *, force: bool = False) -> str | None:
    """Close the window after a stop attempt. Return the trace path, if any."""
    global _window_open
    if not _window_open:
        return None
    if not force and getattr(manager, "profile_in_progress", False):
        return None
    try:
        if not _result_ok(result):
            output = os.environ.get("MEGA_PROFILE_OUTPUT_DIR", "")
            _write_profile_status(
                output,
                "failed",
                stage=_stage_name(stage),
                error="sglang profile stop failed",
            )
            logger.warning("[sgl_npu_mega] profile stop failed; restoring startup env")
            return None
        output = os.environ.get("MEGA_PROFILE_OUTPUT_DIR", "")
        destination = trace_path(output, stage) if output else ""
        stage_name = _stage_name(stage)
        status_error = None
        dump_status = 0
        try:
            dump_status = _dump_host_profile()
            if dump_status:
                status_error = f"host flush failed: result={dump_status}"
        except Exception as exc:
            status_error = f"host flush failed: {type(exc).__name__}: {exc}"
            logger.exception("[sgl_npu_mega] profile follow could not flush the host buffer")
        written = None
        if output:
            try:
                _copy_dag_nodes(output)
                _flush_graph_registry(output)
                written = _convert_profile(output, destination)
                if not written:
                    status_error = status_error or "profile converter returned no trace path"
            except Exception as exc:
                status_error = status_error or f"conversion failed: {type(exc).__name__}: {exc}"
                logger.exception(
                    "[sgl_npu_mega] profile follow left raw files in %s", output
                )
            export_errors = _read_profile_export_errors(output)
            if export_errors:
                export_detail = "; ".join(export_errors)
                status_error = status_error or f"device profile export failed: {export_detail}"
            _write_profile_status(
                output,
                "succeeded" if written and not status_error and not export_errors
                else "partial" if written
                else "failed",
                stage=stage_name,
                trace=written,
                error=status_error or ("; ".join(export_errors) if export_errors else None),
            )
        if written:
            logger.info("[sgl_npu_mega] profile follow restored startup env trace=%s", written)
        else:
            logger.info(
                "[sgl_npu_mega] profile follow restored startup env; no trace was written"
            )
        return written
    finally:
        _restore_written()
        _window_open = False


def _after_start(result, manager, *args, **kwargs):
    del args, kwargs
    try:
        open_window(result, manager)
    except Exception:
        logger.exception("[sgl_npu_mega] profile follow start hook failed")


def _around_stop(original_fn, manager, *args, **kwargs):
    stage = kwargs.get("stage")
    if stage is None and args:
        stage = args[0]
    result = None
    raised = False
    try:
        result = original_fn(manager, *args, **kwargs)
        return result
    except BaseException:
        raised = True
        raise
    finally:
        try:
            if raised:
                close_window(None, manager, stage, force=True)
            else:
                close_window(result, manager, stage)
        except Exception:
            logger.exception("[sgl_npu_mega] profile follow stop hook failed")


def install_profile_follow() -> bool:
    """Register the v1 hooks. Never raises and never writes profile env vars."""
    global _installed
    if _installed:
        return True
    if not follow_enabled():
        logger.info("[sgl_npu_mega] profile follow is not installed")
        return False
    if profile_v2_enabled():
        logger.error(
            "[sgl_npu_mega] profile follow is not installed: "
            "SGLANG_PROFILE_V2 is set and is not followed"
        )
        return False
    try:
        import importlib

        from sglang.srt.plugins.hook_registry import HookRegistry, HookType

        manager = importlib.import_module(
            "sglang.srt.managers.scheduler_components.profiler_manager"
        )
        target = manager.SchedulerProfilerManager
        if not hasattr(target, "_start_profile") or not hasattr(target, "_stop_profile"):
            raise AttributeError("SchedulerProfilerManager profile methods are missing")
        _capture_snapshot()
        HookRegistry.register(_START, _after_start, HookType.AFTER)
        HookRegistry.register(_STOP, _around_stop, HookType.AROUND)
    except Exception:
        logger.exception("[sgl_npu_mega] profile follow is not installed")
        return False
    _installed = True
    logger.info("[sgl_npu_mega] profile follow is installed")
    return True


def reset_for_tests() -> None:
    """Reset module-level profile-follow state (test isolation only)."""
    global _snapshot, _window_open, _window_started_at, _window_seq, _installed
    _snapshot = None
    _window_open = False
    _window_started_at = 0.0
    _window_seq = 0
    _installed = False
