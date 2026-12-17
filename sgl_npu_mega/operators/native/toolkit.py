"""Read Ascend950 capability metadata shared by native operator contracts."""

import ctypes
from functools import cache
import json
import os
from pathlib import Path


@cache
def _vector_core_count(device):
    acl = ctypes.CDLL('libascendcl.so')
    count = ctypes.c_int64()
    if acl.aclrtGetDeviceInfo(device, 201, ctypes.byref(count)) or count.value <= 0:
        raise RuntimeError(f'Cannot query AIV core count for NPU {device}')
    return count.value


def active_toolkit_root() -> str:
    return os.path.expanduser(os.getenv("ASCEND_HOME_PATH") or os.getenv("ASCEND_TOOLKIT_HOME") or "")


@cache
def toolkit_op_supports(
    toolkit_path: str,
    op_name: str,
    *,
    attrs: tuple[str, ...] = (),
    inputs: tuple[str, ...] = (),
    cfg_glob: str = "*-ops-info*.json",
) -> bool:
    """Check whether built-in Ascend950 CANN OPP metadata advertises ``op_name`` with required attrs/inputs."""
    root = Path(toolkit_path)
    if not toolkit_path:
        return False
    if not root.is_dir():
        # Preserve offline compilation with a mock toolkit path.
        return True
    cfg_dir = root / "opp/built-in/op_impl/ai_core/tbe/config/ascend950"
    for cfg in sorted(cfg_dir.glob(cfg_glob)):
        try:
            metadata = json.loads(cfg.read_text(encoding="utf-8", errors="ignore"))
            if not isinstance(metadata, dict):
                continue
            entry = metadata.get(op_name)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("attr", {}), dict):
            continue
        supported_attrs = {s.strip() for s in str(entry.get("attr", {}).get("list", "")).split(",") if s.strip()}
        supported_inputs = {str(v.get("name", "")).strip() for k, v in entry.items() if k.startswith("input") and isinstance(v, dict)}
        return supported_attrs.issuperset(attrs) and supported_inputs.issuperset(inputs)
    return False
