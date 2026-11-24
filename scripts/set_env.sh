#!/bin/bash
# Plugin environment for the current shell.
# Usage: source scripts/set_env.sh
#
# Exports CANN, SHMEM, MEGA_KERNEL_HOME, and the SGLang checkout on PYTHONPATH.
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

export SHMEM_HOME_PATH="${SHMEM_HOME_PATH:-/usr/local/Ascend/shmem/latest}"
if [[ -f "${SHMEM_HOME_PATH}/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${SHMEM_HOME_PATH}/set_env.sh"
fi
export SHMEM_HOME_PATH

export MEGA_KERNEL_HOME="${_plugin_root}/output"
case ":${LD_LIBRARY_PATH:-}:" in
    *":${MEGA_KERNEL_HOME}/lib:"*) ;;
    *) export LD_LIBRARY_PATH="${MEGA_KERNEL_HOME}/lib:${MEGA_KERNEL_HOME}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
esac

if [[ -z "${SG:-}" && -d "${_plugin_root}/../sglang/python" ]]; then
    SG=$(cd "${_plugin_root}/../sglang" && pwd)
    export SG
fi
if [[ -n "${SG:-}" && -d "${SG}/python" ]]; then
    case ":${PYTHONPATH:-}:" in
        *":${SG}/python:"*) ;;
        *) export PYTHONPATH="${SG}/python${PYTHONPATH:+:${PYTHONPATH}}" ;;
    esac
else
    echo "SG is unset and ../sglang/python was not found; PYTHONPATH unchanged" >&2
fi

unset _plugin_root
