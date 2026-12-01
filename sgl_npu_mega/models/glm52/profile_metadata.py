"""Best-effort graph metadata registration for MegaKernel profiling."""

from __future__ import annotations

import datetime
import json
import os
import sys
import time
from pathlib import Path


def profile_directory() -> Path:
    configured = os.environ.get("MK_PROFILE_DIR")
    if configured:
        return Path(configured)
    legacy = os.environ.get("MEGA_KERNEL_DIR")
    if legacy:
        return Path(legacy) / "tools" / "profile"
    from blade.graph.constants import operator_home

    return Path(operator_home()) / "tools" / "profile"


def record_graph(
    nodes,
    *,
    model_label: str,
    graph_id: int,
    tp_rank: int,
    device_id: int,
    shape: dict | None = None,
) -> None:
    """Append one graph build without sharing files between processes."""
    try:
        names = [node if isinstance(node, str) else node.op_name for node in nodes]
        directory = profile_directory()
        directory.mkdir(parents=True, exist_ok=True)
        pid = os.getpid()
        stamp = time.time_ns()
        role = model_label.lower()
        ops_path = directory / f"graph_ops_{role}_{int(graph_id)}_{pid}_{stamp}.txt"
        temporary = ops_path.with_suffix(".tmp")
        temporary.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")
        os.replace(temporary, ops_path)
        record = {
            "schema_version": 1,
            "timestamp": datetime.datetime.now().isoformat(),
            "pid": pid,
            "device_id": int(device_id),
            "tp_rank": int(tp_rank),
            "model": role,
            "graph_id": int(graph_id),
            "shape": shape or {},
            "op_count": len(names),
            "op_names_file": ops_path.name,
        }
        with (directory / f"graph_registry_{pid}.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        print(
            f"[graph registry] {role} graph_id={int(graph_id)} "
            f"ops={len(names)} record={directory / f'graph_registry_{pid}.jsonl'}",
            flush=True,
        )
    except Exception as exc:
        print(
            f"[graph registry] WARNING: failed to register {model_label} "
            f"graph_id={graph_id}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
