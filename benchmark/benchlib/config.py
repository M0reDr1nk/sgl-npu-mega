"""Layered YAML configuration with source tracking.

Load order (later wins)::

    built-in paths
      < defaults.yml
      < models/<model>.yml
      < stacks/<stack>.yml
      < workloads/<workload>.yml
      < runs/<run>.yml
      < environment variables

A file declares its inputs with an ``include`` list.  Paths are resolved
relative to the benchmark root, which keeps run files independent of the
caller's working directory.
"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

BENCH_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = BENCH_ROOT.parent

_REF = re.compile(r"\$\{([^}]+)\}")

_ENV_OVERRIDES = {
    "MODEL": "model.path",
    "SERVED_MODEL_NAME": "model.served_name",
    "PYTHON": "runtime.python",
    "CANN_ENV": "runtime.cann_env",
    "STEPS": "server.steps",
    "MEM": "server.mem",
    "CONTEXT_LENGTH": "server.context_length",
    "HOST": "server.host",
    "PORT": "server.port",
    "ASCEND_RT_VISIBLE_DEVICES": "server.visible_devices",
    "RESULTS_ROOT": "results_root",
    "WAIT_CARDS_TIMEOUT": "server.wait_cards_timeout",
    "LOAD_TIMEOUT": "server.load_timeout",
    "STOP_TIMEOUT": "server.stop_timeout",
    "IDLE_HBM_MB": "server.idle_hbm_mb",
    "IDLE_SAMPLES": "server.idle_samples",
}

_INT_KEYS = {
    "server.port",
    "server.steps",
    "server.context_length",
    "server.load_timeout",
    "server.stop_timeout",
    "server.wait_cards_timeout",
    "server.idle_hbm_mb",
    "server.idle_samples",
    "loadgen.ais_bench.request_count",
    "loadgen.ais_bench.warmup_requests",
    "loadgen.ais_bench.retry",
    "quality.limit",
    "quality.max_out_len",
    "quality.few_shot_num",
}


class ConfigError(RuntimeError):
    """Raised for missing files, unknown references, or invalid values."""


def _builtin_defaults() -> dict[str, Any]:
    return {
        "paths": {
            "bench_root": str(BENCH_ROOT),
            "repo": str(REPO_ROOT),
            "sglang_src": os.environ.get("SGLANG_SRC", str(REPO_ROOT.parent / "sglang")),
            "megakernel_src": os.environ.get(
                "MEGAKERNEL_SRC", str(REPO_ROOT.parent / "megakernel")
            ),
        }
    }


class Config:
    def __init__(self, data: dict[str, Any], sources: dict[str, str]):
        self.data = data
        self.sources = sources

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def require(self, dotted: str) -> Any:
        sentinel = object()
        value = self.get(dotted, sentinel)
        if value is sentinel:
            raise ConfigError(f"missing required config key: {dotted}")
        return value

    def set(self, dotted: str, value: Any, source: str = "override") -> None:
        parts = dotted.split(".")
        cur = self.data
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = value
        self.sources[dotted] = source

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.data)

    def source_of(self, dotted: str) -> str:
        return self.sources.get(dotted, "built-in")


def _deep_merge(
    dst: dict[str, Any],
    src: dict[str, Any],
    sources: dict[str, str],
    prefix: str,
    source: str,
) -> None:
    for key, value in src.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            if not isinstance(dst.get(key), dict):
                dst[key] = {}
            _deep_merge(dst[key], value, sources, dotted, source)
        else:
            dst[key] = copy.deepcopy(value)
            sources[dotted] = source


def _resolve_path(path: str, parent: Path | None) -> Path:
    candidate = Path(os.path.expanduser(path))
    if candidate.is_absolute():
        return candidate
    if parent is not None:
        local = (parent / candidate).resolve()
        if local.exists():
            return local
    return (BENCH_ROOT / candidate).resolve()


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config {path} must be a mapping")
    return data


def _load_file(
    path: Path,
    merged: dict[str, Any],
    sources: dict[str, str],
    seen: tuple[Path, ...],
) -> None:
    path = path.resolve()
    if path in seen:
        chain = " -> ".join(str(item) for item in (*seen, path))
        raise ConfigError(f"include cycle: {chain}")
    data = _read_yaml(path)
    includes = data.pop("include", []) or []
    if not isinstance(includes, list):
        raise ConfigError(f"include must be a list in {path}")
    for entry in includes:
        include_path = _resolve_path(str(entry), path.parent)
        _load_file(include_path, merged, sources, (*seen, path))
    try:
        display = str(path.relative_to(BENCH_ROOT))
    except ValueError:
        display = str(path)
    _deep_merge(merged, data, sources, "", display)


def _lookup(data: dict[str, Any], dotted: str) -> Any:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _interpolate(value: Any, data: dict[str, Any], env: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {key: _interpolate(item, data, env) for key, item in value.items()}
    if isinstance(value, list):
        return [_interpolate(item, data, env) for item in value]
    if not isinstance(value, str) or "${" not in value:
        return value

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        found = _lookup(data, key)
        if found is not None and found is not value:
            return str(found)
        if key in env:
            return env[key]
        return match.group(0)

    return _REF.sub(replace, value)


def _apply_env(config: Config, env: dict[str, str] | None = None) -> None:
    env = dict(os.environ if env is None else env)
    for name, dotted in _ENV_OVERRIDES.items():
        raw = env.get(name)
        if raw is None or raw == "":
            continue
        value: Any = raw
        if dotted in _INT_KEYS:
            try:
                value = int(raw)
            except ValueError as exc:
                raise ConfigError(f"env {name} must be an integer, got {raw!r}") from exc
        config.set(dotted, value, f"env:{name}")
    extra = env.get("EXTRA_LAUNCH_ARGS")
    if extra:
        config.set("server.extra_args", extra.split(), "env:EXTRA_LAUNCH_ARGS")
    # Generic escape hatch: BENCH__server__port=18334
    for name, raw in env.items():
        if not name.startswith("BENCH__"):
            continue
        dotted = name[len("BENCH__") :].replace("__", ".")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        config.set(dotted, value, f"env:{name}")


def load_config(path: str | os.PathLike[str], env: dict[str, str] | None = None) -> Config:
    cfg_path = _resolve_path(str(path), None)
    merged = _builtin_defaults()
    sources: dict[str, str] = {
        "paths.bench_root": "built-in",
        "paths.repo": "built-in",
        "paths.sglang_src": "built-in",
        "paths.megakernel_src": "built-in",
    }
    _load_file(cfg_path, merged, sources, ())
    config = Config(merged, sources)
    _apply_env(config, env)

    current = config.data
    for _ in range(8):
        resolved = _interpolate(current, current, dict(os.environ if env is None else env))
        if resolved == current:
            break
        current = resolved
    config.data = current

    _validate_scalars(config)
    _validate_model_path(config)
    return config


def _validate_model_path(config: Config) -> None:
    """Reject a model path that interpolation could not resolve.

    ``${MODEL}`` stays in the merged config when the variable is unset, and a
    literal ``${MODEL}`` would otherwise reach the server launcher as a
    directory name. Fail here, where the cause is still obvious.
    """
    path = config.get("model.path")
    if path is None:
        return
    if not isinstance(path, str) or not path.strip():
        raise ConfigError("model.path must be a non-empty string")
    unresolved = _REF.search(path)
    if unresolved:
        name = unresolved.group(1)
        raise ConfigError(
            f"model.path is unresolved: {path!r}. "
            f"Set the {name} environment variable to the checkpoint directory."
        )


def _validate_scalars(config: Config) -> None:
    for dotted in _INT_KEYS:
        value = _lookup(config.data, dotted)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{dotted} must be an integer, got {value!r}")
    results_root = config.get("results_root", "results")
    if not isinstance(results_root, str):
        raise ConfigError("results_root must be a string")


def resolve_model_path(config: Config, path: str | os.PathLike[str]) -> Path:
    """Resolve a config-relative path, preferring paths under the bench root."""
    candidate = Path(os.path.expanduser(str(path)))
    if candidate.is_absolute():
        return candidate
    root = Path(config.get("paths.bench_root", str(BENCH_ROOT)))
    return (root / candidate).resolve()


def model_slug(config: Config) -> str:
    """Filesystem-safe model name used as the first path segment.

    Run artifacts, serve directories and reports are grouped per model, so
    ``model.name`` becomes a directory name: ``GLM-5.3`` stays as is and
    anything unsafe is folded to ``-``. A config without a model name lands in
    ``unknown-model``.
    """
    name = str(config.get("model.name", "") or "").strip()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._")
    return slug or "unknown-model"


def results_dir(config: Config, override: str | os.PathLike[str] | None = None) -> Path:
    """Per-model results root: ``<results_root>/<model-slug>``.

    Every run, serve directory and report snapshot of one model stays under its
    own directory, so several models can share one ``results_root`` without
    mixing timestamped run dirs. ``override`` is the ``--results-root`` value:
    it replaces the configured root but still gets the model segment.
    """
    bench_root = Path(config.get("paths.bench_root", str(BENCH_ROOT)))
    if override is not None:
        root = Path(override)
    else:
        root = Path(config.get("results_root", "results"))
    if not root.is_absolute():
        root = (bench_root / root).resolve()
    return root / model_slug(config)
