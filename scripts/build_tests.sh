#!/usr/bin/env bash
# Build the standalone single-operator executables.
#
# scripts/build.sh leaves BUILD_OPERATOR_EXAMPLES=OFF, so a wheel build does
# not produce these binaries. This script reuses the existing CMake tree,
# turns that option on, and builds build_<op> for every registered example
# (or for the names passed on the command line).
#
# Usage:
#   scripts/build_tests.sh              # every example for the current platform
#   scripts/build_tests.sh matmul_rope masked_fill     # only those operators
#   scripts/build_tests.sh -h
#
# Executables land in build/examples/operators/<op>_exe.
# Kernel objects are not rebuilt here; run scripts/build.sh first.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)

usage() {
    cat <<EOF
Usage: scripts/build_tests.sh [OPERATOR ...]

Build single-operator executables into build/examples/operators/<op>_exe.
With no names, build every example CMake registered for this platform.

Environment:
  SHMEM_HOME_PATH   Required. Source tree or install prefix with shmem.h
  JOBS              Parallel jobs (default: 8)
  ASCEND_TOOLKIT_HOME  Set by scripts/set_env.sh when unset
EOF
}

# Configure the existing build tree with example targets enabled, then build
# build_<op>. Names are operator directory names (matmul_rope, moe_dispatch, ...).
build_operator_examples() {
    local -a requested=("$@")
    # shellcheck disable=SC1091
    source "$root/scripts/set_env.sh"

    local python=${PYTHON:-python3}
    python=$("$python" -c 'import sys; print(sys.executable)')
    : "${ASCEND_TOOLKIT_HOME:?source scripts/set_env.sh first}"
    : "${SHMEM_HOME_PATH:?Set SHMEM_HOME_PATH to the shmem source tree}"
    if [[ ! -f "${SHMEM_HOME_PATH}/include/shmem.h" && ! -f "${SHMEM_HOME_PATH}/shmem/include/shmem.h" ]]; then
        echo "SHMEM_HOME_PATH=${SHMEM_HOME_PATH} does not contain include/shmem.h" >&2
        exit 1
    fi
    if ! "$python" -c 'import blade' >/dev/null 2>&1; then
        echo "blade is not importable; install the runtime wheel before building examples" >&2
        exit 1
    fi

    export ENABLE_PLATFORM_A5=ON ENABLE_PLATFORM_A3=OFF
    export ENABLE_PRE_DISPATCH=${ENABLE_PRE_DISPATCH:-ON}

    echo "Configuring single-operator examples (BUILD_OPERATOR_EXAMPLES=ON)"
    cmake -S "$root" -B "$root/build" -DCMAKE_BUILD_TYPE=Release -DAICORE_ARCH=c310 \
        -DBUILD_OPERATOR_EXAMPLES=ON -DPython3_EXECUTABLE="$python"

    local -a targets=()
    if [[ ${#requested[@]} -eq 0 ]]; then
        local name
        # Makefile help prints "... build_<op>". Kernel objects are
        # build_<op>_kernel; build_libmega is the wheel placeholder.
        while IFS= read -r name; do
            [[ -n "$name" ]] || continue
            targets+=("build_${name}")
        done < <(cmake --build "$root/build" --target help \
            | sed -n 's/.*[[:space:]]build_\([A-Za-z0-9_]*\)$/\1/p' \
            | grep -v '_kernel$' \
            | grep -v '^libmega$' \
            | sort -u)
        if [[ ${#targets[@]} -eq 0 ]]; then
            echo "No build_<op> example targets. Check ENABLE_PLATFORM_A5 and operators/ascendc/CMakeLists.txt" >&2
            exit 1
        fi
    else
        local op
        for op in "${requested[@]}"; do
            targets+=("build_${op}")
        done
    fi

    echo "Building ${#targets[@]} single-operator executable(s)"
    cmake --build "$root/build" --parallel "${JOBS:-8}" --target "${targets[@]}"

    local exe_dir="$root/build/examples/operators"
    local target op exe missing=0
    for target in "${targets[@]}"; do
        op=${target#build_}
        exe="$exe_dir/${op}_exe"
        if [[ ! -x "$exe" ]]; then
            echo "Missing executable: $exe" >&2
            missing=1
            continue
        fi
        echo "Executable: $exe"
    done
    if [[ "$missing" -ne 0 ]]; then
        exit 1
    fi
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

build_operator_examples "$@"
