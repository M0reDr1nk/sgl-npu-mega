#!/bin/bash
# Plugin environment for the current shell.
# Usage: source scripts/set_env.sh
#
# Exports CANN, SHMEM, MK_OPERATOR_HOME, and the source trees on PYTHONPATH.
# Running this file does not leave those variables in the caller.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "source this file: source scripts/set_env.sh" >&2
    exit 1
fi

_plugin_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

export CANN_DIR="${CANN_DIR:-/usr/local/Ascend/cann}"
if [[ -f "${CANN_DIR}/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${CANN_DIR}/set_env.sh"
fi
export ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-$CANN_DIR}"

# Compile includes come from the pip package cann-shmem. A source-tree
# SHMEM_HOME_PATH is optional and only used to source that tree's runtime
# libraries when the caller already pointed it at an install.
if [[ -n "${SHMEM_HOME_PATH:-}" ]]; then
    _shmem_given="${SHMEM_HOME_PATH}"
    if [[ "${_shmem_given}" == */scripts ]]; then
        _shmem_given="${_shmem_given%/scripts}"
    fi
    if [[ -f "${_shmem_given}/install/set_env.sh" ]]; then
        _shmem_root="${_shmem_given}/install"
    elif [[ -f "${_shmem_given}/set_env.sh" ]]; then
        _shmem_root="${_shmem_given}"
    else
        _shmem_root="${_shmem_given}"
    fi
    if [[ -f "${_shmem_root}/set_env.sh" ]]; then
        # shellcheck disable=SC1091
        source "${_shmem_root}/set_env.sh"
    fi
    export SHMEM_HOME_PATH="${_shmem_root}"
    unset _shmem_given _shmem_root
fi

# blockrt reads this once at import. Unset stays static for serving.
export SCHEDULING_MODE="${SCHEDULING_MODE:-static}"

# Dev/build: CMake writes kernel objects here. Installed wheels ship the same
# tree under ``sgl_npu_mega/operators/runtime/``; runtime uses ``MK_OPERATOR_HOME``.
export MK_OPERATOR_HOME="${MK_OPERATOR_HOME:-${_plugin_root}/output/ascendc}"
case ":${LD_LIBRARY_PATH:-}:" in
    *":${MK_OPERATOR_HOME}:"*) ;;
    *) export LD_LIBRARY_PATH="${MK_OPERATOR_HOME}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
esac

# megakernel's set_env.sh prepends its python/ tree. That tree imports as
# blockrt but has no blade/cmake payload, so it hides the installed wheel
# from CMake and from ``python -m blockrt.env``. Drop those entries; the two
# repositories are meant to be used together.
_drop_shadowing_blockrt() {
    local cleaned="" entry init cfg
    local IFS=':'
    for entry in ${PYTHONPATH:-}; do
        [[ -n "$entry" ]] || continue
        init="${entry%/}/blockrt/__init__.py"
        cfg="${entry%/}/blockrt/blade/cmake/megakernelConfig.cmake"
        if [[ -f "$init" && ! -f "$cfg" ]]; then
            echo "warning: removing ${entry} from PYTHONPATH; it shadows the installed blockrt wheel" >&2
            continue
        fi
        cleaned="${cleaned:+${cleaned}:}${entry}"
    done
    export PYTHONPATH="${cleaned}"
}
_drop_shadowing_blockrt
unset -f _drop_shadowing_blockrt

if [[ -z "${ARCH_PREFIX:-}" ]]; then
    case "$(uname -m)" in
        aarch64|arm64) export ARCH_PREFIX=aarch64-linux ;;
        x86_64|amd64) export ARCH_PREFIX=x86_64-linux ;;
    esac
fi

# Blade runtime comes from the installed blockrt wheel. mk-env prepends
# blade/lib onto LD_LIBRARY_PATH. MK_SOURCE_DIR is not exported: the builder
# resolves the package root from libmk_system_builder.so.
if "$(command -v python3 || command -v python)" -c "import blockrt" >/dev/null 2>&1; then
    eval "$("$(command -v python3 || command -v python)" -m blockrt.env)"
else
    echo "warning: blockrt is not importable; install the runtime wheel" >&2
fi

# sgl_npu_mega itself is imported from this source tree during development.
_prepend_pythonpath() {
    local dir="$1"
    [[ -d "$dir" ]] || return 0
    case ":${PYTHONPATH:-}:" in
        *":${dir}:"*) ;;
        *) export PYTHONPATH="${dir}${PYTHONPATH:+:${PYTHONPATH}}" ;;
    esac
}
_prepend_pythonpath "${_plugin_root}"

if [[ -z "${SG:-}" && -d "${_plugin_root}/../sglang/python" ]]; then
    SG=$(cd "${_plugin_root}/../sglang" && pwd)
    export SG
fi
if [[ -n "${SG:-}" && -d "${SG}/python" ]]; then
    _prepend_pythonpath "${SG}/python"
else
    echo "SG is unset and ../sglang/python was not found; PYTHONPATH unchanged" >&2
fi
unset -f _prepend_pythonpath

unset _plugin_root
