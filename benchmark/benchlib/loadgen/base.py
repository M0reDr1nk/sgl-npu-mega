"""Load-generator protocol: one point against an already running server."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from ..config import Config
from ..schemas import Point


class LoadGenerator(Protocol):
    name: str

    def command(self, cfg: Config, point: Point) -> list[str]: ...

    def parse(self, raw_dir: Path, point: Point) -> dict[str, Any]: ...

    def run(self, cfg: Config, point: Point, out: Path) -> dict[str, Any]: ...


class LoadGenError(RuntimeError):
    """Raised when the load generator cannot produce a valid metrics file."""
