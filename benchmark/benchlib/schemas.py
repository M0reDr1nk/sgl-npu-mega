"""Typed plan / metrics / quality records shared by the harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ServerKey:
    mode: str
    steps: int
    context_length: int
    mem: float
    concurrency: int
    graph_bs: str

    @property
    def key(self) -> str:
        mem = f"{self.mem:g}"
        return (
            f"{self.mode}__mtp{self.steps}__ctx{self.context_length}"
            f"__mem{mem}__bs{self.concurrency}__gb{self.graph_bs}"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Workload:
    isl: int
    osl: int
    requests: int
    warmup_requests: int = 0
    batch_size: int | None = None
    scenario: str = "synthetic"
    extra_inputs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Point:
    id: str
    suite: str
    server: ServerKey
    workload: Workload
    loadgen: str
    reporting_scope: str
    quality: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "suite": self.suite,
            "server": self.server.to_dict(),
            "workload": self.workload.to_dict(),
            "loadgen": self.loadgen,
            "reporting_scope": self.reporting_scope,
            "quality": self.quality,
        }


@dataclass
class Group:
    server: ServerKey
    perf_points: list[Point] = field(default_factory=list)
    quality_points: list[Point] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "server": self.server.to_dict(),
            "points": [point.to_dict() for point in self.perf_points],
            "quality_points": [point.to_dict() for point in self.quality_points],
        }


@dataclass
class Plan:
    run_id: str
    groups: list[Group]
    config_path: str
    config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "bench.plan.v1",
            "run_id": self.run_id,
            "config": self.config_path,
            "groups": [group.to_dict() for group in self.groups],
        }

    @property
    def points(self) -> list[Point]:
        return [
            point
            for group in self.groups
            for point in (*group.perf_points, *group.quality_points)
        ]
