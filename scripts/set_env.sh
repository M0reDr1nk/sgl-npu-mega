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

# Source the installed SHMEM tree. scripts/set_env.sh belongs to the source
# tree and points SHMEM_HOME_PATH at that scripts directory.
_shmem_given="${SHMEM_HOME_PATH:-/usr/local/Ascend/shmem/latest}"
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
