"""Best-effort graph metadata registration and DAG dumps for MegaKernel profiling."""

from __future__ import annotations

import datetime
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

logger = logging.getLogger(__name__)
GRAPH_HISTORY_LIMIT = 256

_lock = threading.Lock()
_records: OrderedDict[tuple[str, int], dict] = OrderedDict()


def profile_dir() -> Path:
    """Resolve the legacy DAG dump directory.

    Precedence: ``MK_PROFILE_DIR``, the installed payload's
    ``tools/profile``, then ``<cwd>/tools/profile``. Graph dumps and the
    profile-stop copy use the same directory.
    """
    configured = os.environ.get("MK_PROFILE_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    try:
        from bladert.graph.constants import operator_home  # pylint: disable=import-outside-toplevel

        return operator_home() / "tools" / "profile"
    except Exception:  # pylint: disable=broad-exception-caught
        return Path.cwd() / "tools" / "profile"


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
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning(
            "[graph registry] failed to register %s graph_id=%s: %s: %s",
            model_label,
            graph_id,
            type(exc).__name__,
            exc,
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
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning(
            "[graph registry] failed to flush graph metadata to %s: %s: %s",
            destination,
            type(exc).__name__,
            exc,
        )
        return written


def dump_dag_nodes_to_file(
    nodes,
    *,
    model_label: str,
    filename: str,
    tp_rank: int = 0,
    graph_id: int = 0,
) -> None:
    """Write captured DAG nodes to a fixed file under ``tools/profile/``.

    Shared by Target and Draft. Reports use ``MK_PROFILE_DIR``, otherwise
    ``./tools/profile``. Writing a Native graph report must not require an
    optional handwritten operator payload.

    ``nodes`` may be either a list of ``OpNode`` objects (pre-fusion) or
    a list of ``str`` op names (post-fusion from C++ ``Session.getOpNames()``).
    """
    directory = profile_dir()
    try:
        os.makedirs(directory, exist_ok=True)
        dag_file = os.path.join(directory, filename)
        with open(dag_file, "w", encoding="utf-8") as f:
            f.write(f"# MODEL={model_label}\n")
            f.write(f"# GRAPH_ID={int(graph_id)}\n")
            f.write(f"# TIMESTAMP={datetime.datetime.now().isoformat()}\n")
            f.write(f"# TP_RANK={tp_rank}\n")
            f.write(f"# NODE_COUNT={len(nodes)}\n")
            for op_id, node in enumerate(nodes):
                if isinstance(node, str):
                    op_name = node
                    layer_id = ""
                    inputs_desc = ""
                    outputs_desc = ""
                else:
                    op_name = node.op_name
                    layer_id = node.layer_id
                    inputs_desc = str([(tuple(t.shape), str(t.dtype)) for t in node.inputs])
                    outputs_desc = str([(tuple(t.shape), str(t.dtype)) for t in node.outputs])
                f.write(
                    f"opId={op_id}\t"
                    f"op={op_name}\t"
                    f"layer_id={layer_id}\t"
                    f"inputs={inputs_desc}\t"
                    f"outputs={outputs_desc}\n"
                )
        logger.info(
            "[DAG dump] %s DAG nodes (%d ops, graph_id=%d) written to %s",
            model_label,
            len(nodes),
            int(graph_id),
            dag_file,
        )
    except OSError as exc:
        logger.warning(
            "[DAG dump] failed to write %s DAG nodes file: %s: %s",
            model_label,
            type(exc).__name__,
            exc,
        )


def reset_for_tests() -> None:
    """Clear all recorded graph metadata (test isolation only)."""
    with _lock:
        _records.clear()
