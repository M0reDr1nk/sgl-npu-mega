#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck disable=SC1091
source "$root/scripts/set_env.sh"
python=${PYTHON:-python3}
python=$("$python" -c 'import sys; print(sys.executable)')
: "${ASCEND_TOOLKIT_HOME:?source scripts/set_env.sh first}"
: "${SHMEM_HOME_PATH:?source scripts/set_env.sh first}"
export BLOCKRT_EXTERNAL_RUNTIME=1
export ENABLE_PLATFORM_A5=ON ENABLE_PLATFORM_A3=OFF
export ENABLE_PRE_DISPATCH=${ENABLE_PRE_DISPATCH:-ON}
export MEGA_KERNEL_HOME="$root/output"
git -C "$root" submodule update --init --recursive
for module in megakernel catlass catlass_a5; do
    revision=$(git -C "$root" rev-parse "HEAD:3rdparty/$module")
    if [[ $(git -C "$root/3rdparty/$module" rev-parse HEAD) != "$revision" ]]; then
        echo "Submodule $module not at $revision after submodule update" >&2
        exit 1
    fi
done
cmake -S "$root" -B "$root/build" -DCMAKE_BUILD_TYPE=Release -DAICORE_ARCH=c310 \
    -DBUILD_OPERATOR_EXAMPLES=OFF -DPython3_EXECUTABLE="$python"
cmake --build "$root/build" --parallel "${JOBS:-8}"
cmake --install "$root/build"
for path in lib/blockrt_ops.so lib/libmega.so libaicpu_manager.so examples/operators/add_rms_norm/add_rms_norm.o; do
    test -s "$MEGA_KERNEL_HOME/$path" || { echo "Missing $path" >&2; exit 1; }
done
wheels=$(mktemp -d)
trap 'rm -rf "$wheels"' EXIT
"$python" -m pip wheel --no-build-isolation --no-deps -w "$wheels" "$root/3rdparty/megakernel" "$root"
"$python" -m pip install --force-reinstall --no-deps "$wheels"/*.whl
(cd "$wheels" && "$python" -c 'from blockrt import load_native; load_native(); from sgl_npu_mega import operators; from sgl_npu_mega.integration.graph_backend import MegaGraphBackend; from sgl_npu_mega.models.glm52.adapter import Target, NextN')
