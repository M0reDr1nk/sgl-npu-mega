"""Stack protocol: turn a mode name into a server process and endpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from ..config import Config
from ..schemas import ServerKey
from ..server import ServerProcess


class Stack(Protocol):
    name: str

    def modes(self) -> list[str]: ...

    def resolve_mode(self, mode: str) -> str: ...

    def start(self, key: ServerKey, run_dir: Path, cfg: Config) -> ServerProcess: ...

    def dispatch_summary(self, server_log: Path) -> dict[str, int]: ...
