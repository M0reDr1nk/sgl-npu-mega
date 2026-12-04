#!/usr/bin/env bash
# Build, package and install the pure Python sgl-npu-mega wheel.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)

clean=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|--clean) clean=1; shift ;;
        -h|--help)
            echo "Usage: scripts/build.sh [-c|--clean]"
            echo "  -c, --clean  Remove build, output, dist and egg-info trees, then rebuild."
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

python=${PYTHON:-python3}
python=$("$python" -c 'import sys; print(sys.executable)')
export PIP_DISABLE_PIP_VERSION_CHECK=${PIP_DISABLE_PIP_VERSION_CHECK:-1}

if [[ "$clean" -eq 1 ]]; then
    echo "Removing build, install and wheel trees"
    rm -rf "$root/build" "$root/output" "$root/dist"
    find "$root" -maxdepth 1 -type d -name '*.egg-info' -exec rm -rf {} +
fi

wheels=$(mktemp -d)
trap 'rm -rf "$wheels"' EXIT
wheel_args=(--no-build-isolation --no-deps)
if [[ "$clean" -eq 1 ]]; then
    wheel_args+=(--no-cache-dir)
fi
env -u MK_OPERATOR_HOME -u MEGA_KERNEL_HOME \
    "$python" -m pip wheel "${wheel_args[@]}" -w "$wheels" "$root"
"$python" -m pip install --force-reinstall --no-deps "$wheels"/*.whl

# Import from the wheel only (no dev-tree PYTHONPATH or operator-home override).
(cd "$wheels" && env -u PYTHONPATH -u MK_OPERATOR_HOME -u MEGA_KERNEL_HOME "$python" -c '
import importlib.util
from blade.graph.native import load_native
load_native()
import sgl_npu_mega.paths as paths
assert paths.packaged_ascendc_root() is None, "unexpected AscendC payload in pure Python wheel"
from sgl_npu_mega import operators
if importlib.util.find_spec("sglang") is not None:
    from sgl_npu_mega.integration.graph_backend import MegaGraphBackend
from sgl_npu_mega.models.glm52.adapter import Target, NextN
')
mkdir -p "$root/dist"
rm -f "$root"/dist/sgl_npu_mega-*.whl "$root"/dist/sgl-npu-mega-*.whl
cp -f "$wheels"/*.whl "$root/dist/"
