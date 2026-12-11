"""Performance point execution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import Config
from ..loadgen import get_loadgen
from ..metrics import dump_json
from ..schemas import Point


def run_point(cfg: Config, point: Point, out: Path, loadgen_name: str | None = None) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    dump_json(
        out / "point.json",
        {
            "schema": "bench.point.v1",
            **point.to_dict(),
        },
    )
    loadgen = get_loadgen(loadgen_name or point.loadgen)
    payload = loadgen.run(cfg, point, out)
    return payload
