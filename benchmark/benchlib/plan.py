"""Expand a run configuration into server groups and test points."""

from __future__ import annotations

import copy
import itertools
from dataclasses import replace
from typing import Any, Iterable

from .config import Config, ConfigError
from .schemas import Group, Plan, Point, ServerKey, Workload

_SUITE_ALIASES = {
    "perf": "perf",
    "performance": "perf",
    "quality": "quality",
    "quality_accuracy": "quality",
    "capacity": "capacity",
}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _suites(run: dict[str, Any]) -> list[str]:
    raw = run.get("suites")
    if raw is None:
        raw = ["perf"]
    suites: list[str] = []
    for item in _as_list(raw):
        name = _SUITE_ALIASES.get(str(item).lower())
        if name is None:
            raise ConfigError(f"unknown suite {item!r}; expected perf/quality/capacity")
        if name not in suites:
            suites.append(name)
    return suites


def _matrix_entries(run: dict[str, Any]) -> list[dict[str, Any]]:
    matrix = run.get("matrix")
    if not matrix:
        return [{}]
    if isinstance(matrix, dict):
        keys = list(matrix)
        values = [_as_list(matrix[key]) for key in keys]
        return [dict(zip(keys, combo)) for combo in itertools.product(*values)]
    if isinstance(matrix, list):
        if not all(isinstance(item, dict) for item in matrix):
            raise ConfigError("run.matrix entries must be mappings")
        return [dict(item) for item in matrix]
    raise ConfigError("run.matrix must be a mapping or a list of mappings")


def _first(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, list):
        if not value:
            return default
        return value[0]
    return value


def _graph_bs(entry: dict[str, Any], run: dict[str, Any], concurrency: int) -> str:
    explicit = entry.get("graph_bs", run.get("graph_bs"))
    if explicit is not None:
        if isinstance(explicit, (list, tuple)):
            return ",".join(str(item) for item in explicit)
        return str(explicit)
    return ",".join(str(item) for item in range(1, concurrency + 1))


def _workload(
    cfg: Config,
    entry: dict[str, Any],
    run: dict[str, Any],
    workload_cfg: dict[str, Any],
    isl: int,
    osl: int,
) -> Workload:
    extra = copy.deepcopy(workload_cfg.get("extra_inputs") or {})
    extra.update(copy.deepcopy(run.get("extra_inputs") or {}))
    extra.update(copy.deepcopy(entry.get("extra_inputs") or {}))
    requests = int(
        entry.get("requests", run.get("requests", workload_cfg.get("requests", 4)))
    )
    warmup = int(
        entry.get(
            "warmup_requests",
            run.get(
                "warmup_requests",
                workload_cfg.get("warmup_requests", cfg.get("loadgen.aiperf.warmup_requests", 0)),
            ),
        )
    )
    return Workload(
        isl=int(isl),
        osl=int(osl),
        requests=max(1, requests),
        warmup_requests=max(0, warmup),
        scenario=str(entry.get("scenario", workload_cfg.get("scenario", "synthetic"))),
        extra_inputs=extra,
    )


def build_plan(cfg: Config, config_path: str) -> Plan:
    run = cfg.get("run") or {}
    if not isinstance(run, dict):
        raise ConfigError("run must be a mapping")
    run_id = str(run.get("id") or "bench")
    suites = _suites(run)
    workload_cfg = cfg.get("workload") or {}
    if not isinstance(workload_cfg, dict):
        raise ConfigError("workload must be a mapping")

    modes = [str(item) for item in _as_list(run.get("modes") or [cfg.get("stack.baseline_mode", "sglang_spec")])]
    scope = str(run.get("perf_scope", "internal"))
    if scope == "npu_external":
        default_loadgen = "ais_bench"
    else:
        default_loadgen = str(run.get("perf_loadgen") or cfg.get("loadgen.default", "aiperf"))
    reserve = int(run.get("context_reserve", 512))

    quality_cfg = cfg.get("quality") or {}
    if not isinstance(quality_cfg, dict):
        raise ConfigError("quality must be a mapping")
    want_perf = "perf" in suites
    want_quality = "quality" in suites and bool(quality_cfg.get("enabled", False))
    quality_spec = None
    if want_quality:
        quality_spec = {
            "evaluator": str(quality_cfg.get("evaluator", "ais_bench")),
            "benchmark": str(quality_cfg.get("benchmark", "gsm8k")),
            "limit": int(quality_cfg.get("limit", 100)),
            "max_out_len": int(quality_cfg.get("max_out_len", 1024)),
            "few_shot_num": int(quality_cfg.get("few_shot_num", 0)),
            "generation_kwargs": copy.deepcopy(quality_cfg.get("generation_kwargs") or {}),
            "model_config": quality_cfg.get("model_config"),
        }

    groups: dict[str, Group] = {}
    order: list[str] = []

    for entry in _matrix_entries(run):
        steps = int(entry.get("steps", run.get("steps", cfg.get("server.steps", 7))))
        context_length = int(
            entry.get(
                "context_length",
                run.get("context_length", cfg.get("server.context_length", 262144)),
            )
        )
        mem = float(entry.get("mem", run.get("mem", cfg.get("server.mem", 0.75))))
        concurrency = int(entry.get("concurrency", entry.get("bs", run.get("concurrency", 1))))
        # server_concurrency pins the server group (and its captured batch
        # sizes) while the point keeps its own client batch size.
        server_concurrency = int(entry.get("server_concurrency", concurrency))
        graph_bs = _graph_bs(entry, run, server_concurrency)

        isls = _as_list(entry.get("isl", run.get("isl", workload_cfg.get("isl", [2048]))))
        osls = _as_list(entry.get("osl", run.get("osl", workload_cfg.get("osl", [256]))))

        for mode in modes:
            server = ServerKey(
                mode=mode,
                steps=steps,
                context_length=context_length,
                mem=mem,
                concurrency=server_concurrency,
                graph_bs=graph_bs,
            )
            if server.key not in groups:
                groups[server.key] = Group(server=server)
                order.append(server.key)

            if want_perf:
                for isl in isls:
                    for osl in osls:
                        if int(isl) + int(osl) + reserve > context_length:
                            continue
                        workload = _workload(
                            cfg, entry, run, workload_cfg, int(isl), int(osl)
                        )
                        if server_concurrency != concurrency:
                            workload = replace(workload, batch_size=concurrency)
                        point_id = (
                            f"perf__{mode}__mtp{steps}__ctx{context_length}"
                            f"__bs{concurrency}__isl{workload.isl}_osl{workload.osl}"
                        )
                        groups[server.key].perf_points.append(
                            Point(
                                id=point_id,
                                suite="perf",
                                server=server,
                                workload=workload,
                                loadgen=default_loadgen,
                                reporting_scope=scope,
                            )
                        )

            if quality_spec is not None:
                quality_id = (
                    f"quality__{mode}__mtp{steps}__ctx{context_length}"
                    f"__bs{concurrency}"
                )
                groups[server.key].quality_points.append(
                    Point(
                        id=quality_id,
                        suite="quality",
                        server=server,
                        workload=Workload(
                            isl=0,
                            osl=int(quality_spec["max_out_len"]),
                            requests=int(quality_spec["limit"]),
                            warmup_requests=0,
                        ),
                        loadgen=str(quality_spec["evaluator"]),
                        reporting_scope=scope,
                        # Quality runs submit requests at the group concurrency so
                        # bs>1 actually shortens the sweep; accuracy is unaffected.
                        quality=dict(quality_spec, concurrency=concurrency),
                    )
                )

    if "capacity" in suites:
        for mode in modes:
            for row in cfg.get("model.capacity") or []:
                context_length = int(row["context_length"])
                concurrency = int(row.get("concurrency", 1))
                mem = float(row.get("mem", cfg.get("server.mem", 0.75)))
                osl = int(_first(run.get("osl"), _first(workload_cfg.get("osl"), 1024)))
                isl = context_length - osl - reserve
                if isl <= 0:
                    continue
                server = ServerKey(
                    mode=mode,
                    steps=int(run.get("steps", cfg.get("server.steps", 7))),
                    context_length=context_length,
                    mem=mem,
                    concurrency=concurrency,
                    graph_bs=_graph_bs({}, run, concurrency),
                )
                if server.key not in groups:
                    groups[server.key] = Group(server=server)
                    order.append(server.key)
                workload = _workload(cfg, {}, run, workload_cfg, isl, osl)
                groups[server.key].perf_points.append(
                    Point(
                        id=(
                            f"capacity__{mode}__ctx{context_length}"
                            f"__bs{concurrency}__isl{isl}_osl{osl}"
                        ),
                        suite="capacity",
                        server=server,
                        workload=workload,
                        loadgen=default_loadgen,
                        reporting_scope=scope,
                    )
                )

    plan_groups = [groups[key] for key in order if groups[key].perf_points or groups[key].quality_points]
    if not plan_groups:
        raise ConfigError(
            "plan is empty: check run.matrix, run.isl/osl, and context_length reserve"
        )
    return Plan(
        run_id=run_id,
        groups=plan_groups,
        config_path=str(config_path),
        config=cfg.as_dict(),
    )


def iter_points(plan: Plan, suites: Iterable[str] | None = None) -> Iterable[Point]:
    selected = set(suites) if suites else None
    for group in plan.groups:
        for point in (*group.perf_points, *group.quality_points):
            if selected is None or point.suite in selected:
                yield point
