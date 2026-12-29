#!/usr/bin/env python3
"""Print the serving constraints a model declares for itself.

`scripts/launch.sh` derives `--page-size` / `--kv-cache-dtype` / `--tp-size`
from `ModelConstraints` instead of hardcoding them, so the launch arguments and
the declaration cannot drift. The script knows nothing about models or launch
profiles: it takes an architecture name and reads that model's own declaration
through the supported-model index. It imports nothing that pulls torch or
bladert, because the index only depends on standard library modules.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

# Running this file puts scripts/ on sys.path, not the repository root, so a
# source checkout would fail to import the package. Prepend the root.
_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sgl_npu_mega.integration.supported_models import SUPPORTED_MODELS  # noqa: E402


def resolve(architecture: str) -> tuple[int, str, int, tuple[int, ...]]:
    """Return ``(page_size, kv_cache_dtype, tp_size, tp_sizes)`` for a model."""
    constraints = SUPPORTED_MODELS[architecture].constraints
    return (
        constraints.page_size,
        constraints.kv_cache_dtype,
        constraints.tp_size,
        constraints.declared_tp_sizes(),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("architecture", choices=sorted(SUPPORTED_MODELS))
    args = parser.parse_args()
    page_size, kv_dtype, tp_size, tp_sizes = resolve(args.architecture)
    sizes = ",".join(str(size) for size in tp_sizes)
    print(f"page_size={page_size} kv_cache_dtype={kv_dtype} tp_size={tp_size} tp_sizes={sizes}")


if __name__ == "__main__":
    main()
