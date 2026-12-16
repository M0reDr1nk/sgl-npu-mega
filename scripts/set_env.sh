#!/bin/bash
# Plugin environment for the current shell.
# Usage: source scripts/set_env.sh
#
# Exports CANN and the source trees on PYTHONPATH.
# Enabled runtime initialization resolves the operator payload from the
# installed wheel and publishes it to BladeRT through BladeRT's config API.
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

# BladeRT reads this once at import. Unset stays static for serving.
export SCHEDULING_MODE="${SCHEDULING_MODE:-static}"

# A megakernel source checkout imports as bladert but has no bladert/lib payload,
# so it hides the installed wheel. Drop those entries.
_drop_shadowing_blade() {
    local cleaned="" entry init lib
    local -a entries=()
    IFS=':' read -r -a entries <<< "${PYTHONPATH:-}"
    for entry in "${entries[@]}"; do
        [[ -n "$entry" ]] || continue
        init="${entry%/}/bladert/__init__.py"
        lib="${entry%/}/bladert/lib/libbladert.so"
        if [[ -f "$init" && ! -f "$lib" ]]; then
            echo "warning: removing ${entry} from PYTHONPATH; it shadows the installed bladert wheel" >&2
            continue
        fi
        cleaned="${cleaned:+${cleaned}:}${entry}"
    done
    export PYTHONPATH="${cleaned}"
}
_drop_shadowing_blade
unset -f _drop_shadowing_blade

if [[ -z "${ARCH_PREFIX:-}" ]]; then
    case "$(uname -m)" in
        aarch64|arm64) export ARCH_PREFIX=aarch64-linux ;;
        x86_64|amd64) export ARCH_PREFIX=x86_64-linux ;;
    esac
fi

# BladeRT runtime comes from the installed bladert wheel. mk-env prepends
# bladert/lib onto LD_LIBRARY_PATH. MK_SOURCE_DIR is not exported: the builder
# resolves the package root from libbladert_builder.so.
if "$(command -v python3 || command -v python)" -c "import bladert" >/dev/null 2>&1; then
    eval "$("$(command -v python3 || command -v python)" -m bladert.env)"
else
    echo "warning: bladert is not importable; install the runtime wheel" >&2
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
