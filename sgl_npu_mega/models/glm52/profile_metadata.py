"""Best-effort graph metadata registration for MegaKernel profiling."""

from __future__ import annotations

import datetime
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

GRAPH_HISTORY_LIMIT = 64

_lock = threading.Lock()
_records: OrderedDict[tuple[str, int], dict] = OrderedDict()


def record_graph(
    nodes,
    *,
    model_label: str,
    graph_id: int,
    tp_rank: int,
    device_id: int,
    shape: dict | None = None,
) -> None:
    """Remember one graph build without touching the filesystem.

    Builds happen on shape misses and prewarm, and profiling is usually off, so
    the metadata stays in process memory until ``flush_graph_registry`` is
    called by the profile stop hook. Keeping only the latest build per
    ``(role, graph_id)`` bounds memory for long-running services.
    """
    try:
        names = [node if isinstance(node, str) else node.op_name for node in nodes]
        role = model_label.lower()
        graph = int(graph_id)
        record = {
            "schema_version": 1,
            "timestamp": datetime.datetime.now().isoformat(),
            "pid": os.getpid(),
            "device_id": int(device_id),
            "tp_rank": int(tp_rank),
            "model": role,
            "graph_id": graph,
            "shape": shape or {},
            "op_count": len(names),
            "op_names": names,
        }
        with _lock:
            _records[(role, graph)] = record
            _records.move_to_end((role, graph))
            while len(_records) > GRAPH_HISTORY_LIMIT:
                _records.popitem(last=False)
    except Exception as exc:
        print(
            f"[graph registry] WARNING: failed to register {model_label} "
            f"graph_id={graph_id}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )


def flush_graph_registry(destination) -> list[Path]:
    """Write the in-memory graph records into a profile capture directory."""
    with _lock:
        records = list(_records.values())
    written: list[Path] = []
    if not records:
        return written
    try:
        directory = Path(destination)
        directory.mkdir(parents=True, exist_ok=True)
        pid = os.getpid()
        stamp = time.time_ns()
        registry = directory / f"graph_registry_{pid}.jsonl"
        for index, record in enumerate(records):
            ops_path = directory / (
                f"graph_ops_{record['model']}_{record['graph_id']}_{pid}_"
                f"{stamp + index}.txt"
            )
            temporary = ops_path.with_suffix(".tmp")
            temporary.write_text(
                "".join(f"{name}\n" for name in record["op_names"]), encoding="utf-8"
            )
            os.replace(temporary, ops_path)
            payload = {key: value for key, value in record.items() if key != "op_names"}
            payload["op_names_file"] = ops_path.name
            with registry.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
            written.append(ops_path)
        return written
    except Exception as exc:
        print(
            f"[graph registry] WARNING: failed to flush graph metadata to "
            f"{destination}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return written


def reset_for_tests() -> None:
    with _lock:
        _records.clear()
