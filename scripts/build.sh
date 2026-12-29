#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)

clean=0
no_install=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|--clean) clean=1; shift ;;
        --no-install) no_install=1; shift ;;
        -h|--help)
            echo "Usage: scripts/build.sh [-c|--clean] [--no-install]"
            echo "  -c, --clean   Remove CMake, output, and wheel trees, then rebuild."
            echo "  --no-install  Build the wheel into dist/ without installing it into the active environment."
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

python=${PYTHON:-python3}
python=$("$python" -c 'import sys; print(sys.executable)')
# set_env.sh probes `python3` for bladert.env; make it see the same interpreter.
PATH="$(dirname "$python"):$PATH"
export PATH
# shellcheck disable=SC1091
source "$root/scripts/set_env.sh"
: "${ASCEND_TOOLKIT_HOME:?source scripts/set_env.sh first}"
export ENABLE_PLATFORM_A5=ON ENABLE_PLATFORM_A3=OFF
export ENABLE_PRE_DISPATCH=${ENABLE_PRE_DISPATCH:-ON}
export PIP_DISABLE_PIP_VERSION_CHECK=${PIP_DISABLE_PIP_VERSION_CHECK:-1}
# CMake installs here. Not exported: setup.py already defaults to this
# directory, and a sourced set_env.sh must not point serving at it.
operator_home="$root/output/ascendc"
if [[ "$clean" -eq 1 ]]; then
    echo "Removing CMake, install, and wheel build trees"
    rm -rf "$root/build" "$root/output" "$root/dist"
    find "$root" -maxdepth 1 -type d -name '*.egg-info' -exec rm -rf {} +
fi
# The BladeRT runtime comes from an installed bladert wheel. No third-party header
# tree is needed: the remaining kernels include neither Catlass nor SHMEM.
cmake -S "$root" -B "$root/build" -DCMAKE_BUILD_TYPE=Release -DAICORE_ARCH=c310 \
    -DPython3_EXECUTABLE="$python"
cmake --build "$root/build" --parallel "${JOBS:-8}"
# Refresh the installed kernel list when operators are removed between builds.
rm -rf "$operator_home/kernels"
cmake --install "$root/build"
# libmega / libaicpu_manager now come from the bladert wheel, not from this build.
for path in ascendc_ops.so kernels/{moe_init_routing,pack_scatter_dsa_c8_kv,pack_scatter_dsa_index_k,pack_scatter_dsa_index_k_fold,split_last_dim}.o; do
    test -s "$operator_home/$path" || { echo "Missing $operator_home/$path" >&2; exit 1; }
done
wheels=$(mktemp -d)
trap 'rm -rf "$wheels"' EXIT
wheel_args=(--no-build-isolation --no-deps)
if [[ "$clean" -eq 1 ]]; then
    wheel_args+=(--no-cache-dir)
fi
env -u MEGA_KERNEL_HOME \
    "$python" -m pip wheel "${wheel_args[@]}" -w "$wheels" "$root"
if [[ "$no_install" -eq 0 ]]; then
    (cd "$wheels" && env -u PYTHONPATH \
        "$python" -m pip install --force-reinstall --no-deps "$wheels"/*.whl)
    # Import from the wheel only (no dev-tree PYTHONPATH or operator-home environment override).
    (cd "$wheels" && env -u PYTHONPATH -u MEGA_KERNEL_HOME "$python" -c '
import importlib.util
import json
from bladert.graph.constants import operator_home
from bladert.graph.native import load_native
load_native()
import sgl_npu_mega.paths as paths
payload = paths.packaged_ascendc_root()
assert payload, "wheel missing sgl_npu_mega/operators/runtime"
home = paths.ensure_operator_home()
assert operator_home() == home, (
    f"operator_home()={operator_home()} != {home}"
)
so_path = paths.ascendc_payload_so()
assert so_path.name == paths.PAYLOAD_SO_NAME, (
    f"payload library is {so_path.name}, expected {paths.PAYLOAD_SO_NAME}"
)
assert so_path.parent in (home, home / "lib"), (
    f"{paths.PAYLOAD_SO_NAME}={so_path} does not belong to operator home {home}"
)
manifest = json.loads((payload / "artifacts.json").read_text())
assert manifest.get("operator_so") == paths.PAYLOAD_SO_NAME.removesuffix(".so"), (
    f"artifacts.json operator_so={manifest.get('operator_so')!r} does not name the payload library"
)
for name in ("moe_init_routing", "pack_scatter_dsa_c8_kv", "pack_scatter_dsa_index_k",
             "pack_scatter_dsa_index_k_fold", "split_last_dim"):
    assert name in manifest.get("kernels", {}), (
        f"wheel payload is missing the {name} kernel"
    )
from sgl_npu_mega import operators
from sgl_npu_mega.operators.ascendc import _payload
assert _payload.ASCENDC_OPS is not None, "ascendc_ops.so failed to load from the installed wheel"
if importlib.util.find_spec("sglang") is not None:
    from sgl_npu_mega.integration.graph_backend import MegaGraphBackend
    from sgl_npu_mega.integration.supported_models import SUPPORTED_MODELS

    for architecture, provider in SUPPORTED_MODELS.items():
        module, attr = provider.spec_path.split(":", 1)
        spec = getattr(importlib.import_module(module), attr)
        role = "nextn" if architecture.endswith("NextN") else "target"
        assert spec is not None and spec.role == role, f"Invalid {role} spec for {architecture}: {provider.spec_path}"
from sgl_npu_mega.models.glm52.adapter import Target, NextN
')
fi
mkdir -p "$root/dist"
rm -f "$root"/dist/sgl_npu_mega-*.whl "$root"/dist/sgl-npu-mega-*.whl
cp -f "$wheels"/*.whl "$root/dist/"
