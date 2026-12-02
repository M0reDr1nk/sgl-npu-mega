# shellcheck shell=bash
# Internal helpers for scripts/ci/*.sh — not meant to be sourced alone by operators.
# Resolves CANN and SHMEM (the only off-box inputs) and exports runtime test env.

ci_repo_root() {
    local here
    here=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
    printf '%s\n' "$here"
}

ci_resolve_python() {
    local py candidate
    for py in "${PYTHON:-}" python3 python; do
        [[ -n "$py" ]] || continue
        candidate=$("$py" -c 'import sys; print(sys.executable)' 2>/dev/null) || continue
        if "$candidate" -c 'import blade' >/dev/null 2>&1; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

ci_resolve_cann_dir() {
    local d
    if [[ -n "${CANN_DIR:-}" && -f "${CANN_DIR}/set_env.sh" ]]; then
        printf '%s\n' "$CANN_DIR"
        return 0
    fi
    if [[ -n "${ASCEND_TOOLKIT_HOME:-}" && -f "${ASCEND_TOOLKIT_HOME}/set_env.sh" ]]; then
        printf '%s\n' "$ASCEND_TOOLKIT_HOME"
        return 0
    fi
    for d in \
        /usr/local/Ascend/cann \
        /usr/local/Ascend/cann-9.2.0 \
        /usr/local/Ascend/ascend-toolkit/latest; do
        if [[ -f "$d/set_env.sh" ]]; then
            printf '%s\n' "$d"
            return 0
        fi
    done
    return 1
}

ci_resolve_shmem_home() {
    local root="$1" d candidate
    if [[ -n "${SHMEM_HOME_PATH:-}" ]]; then
        if [[ -f "${SHMEM_HOME_PATH}/include/shmem.h" ]] \
            || [[ -f "${SHMEM_HOME_PATH}/shmem/include/shmem.h" ]]; then
            printf '%s\n' "$SHMEM_HOME_PATH"
            return 0
        fi
        echo "SHMEM_HOME_PATH=${SHMEM_HOME_PATH} does not contain include/shmem.h" >&2
        return 1
    fi
    for d in \
        /usr/local/Ascend/shmem/latest \
        "${root}/../shmem/install" \
        "${root}/../shmem" \
        "${root}/../../shmem/install" \
        "${root}/../../shmem" \
        "${HOME}/shmem/install" \
        "${HOME}/shmem"; do
        [[ -d "$d" ]] || continue
        if [[ -f "$d/include/shmem.h" ]] || [[ -f "$d/shmem/include/shmem.h" ]]; then
            printf '%s\n' "$d"
            return 0
        fi
    done
    echo "Set SHMEM_HOME_PATH to the shmem install or source tree (include/shmem.h)." >&2
    return 1
}

ci_count_npus() {
    if ! command -v npu-smi >/dev/null 2>&1; then
        echo 1
        return 0
    fi
    local n
    n=$(npu-smi info -m 2>/dev/null | awk '/^[[:space:]]*[0-9]+[[:space:]]/ {c++} END {print c+0}')
    if [[ "${n:-0}" -lt 1 ]]; then
        echo 1
    else
        echo "$n"
    fi
}

# Shared environment for A5 model and operator tests.
ci_bootstrap_npu_test_env() {
    local root py cann
    root=$(ci_repo_root)
    py=$(ci_resolve_python) || {
        echo "python3 with blade installed is required" >&2
        return 1
    }
    cann=$(ci_resolve_cann_dir) || {
        echo "Set CANN_DIR or install CANN under /usr/local/Ascend/cann" >&2
        return 1
    }

    export CANN_DIR="$cann"
    # shellcheck disable=SC1091
    source "$CANN_DIR/set_env.sh"
    export ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-$CANN_DIR}"
    export PYTHON="$py"
    export SCHEDULING_MODE="${SCHEDULING_MODE:-static}"

    case ":${PYTHONPATH:-}:" in
        *":${root}:"*) ;;
        *) export PYTHONPATH="${root}${PYTHONPATH:+:${PYTHONPATH}}" ;;
    esac

    if "$py" -c 'import blade' >/dev/null 2>&1; then
        eval "$("$py" -m blade.env)"
    fi

    export SGL_NPU_MEGA_ROOT="$root"
    export MEGA_KERNEL_HOME="${MEGA_KERNEL_HOME:-$root/output/ascendc}"
    export DEVICE_ID="${DEVICE_ID:-0}"
    export FORWARD_STALL_SEC="${FORWARD_STALL_SEC:-180}"
}

ci_bootstrap_operator_test_env() {
    ci_bootstrap_npu_test_env || return 1
    local shmem npu_count
    shmem=$(ci_resolve_shmem_home "$SGL_NPU_MEGA_ROOT") || return 1
    export SHMEM_HOME_PATH="$shmem"

    local shmem_lib=""
    if [[ -d "${SHMEM_HOME_PATH}/shmem/lib" ]]; then
        shmem_lib="${SHMEM_HOME_PATH}/shmem/lib"
    elif [[ -d "${SHMEM_HOME_PATH}/install/shmem/lib" ]]; then
        shmem_lib="${SHMEM_HOME_PATH}/install/shmem/lib"
    fi
    if [[ -n "$shmem_lib" ]]; then
        case ":${LD_LIBRARY_PATH:-}:" in
            *":${shmem_lib}:"*) ;;
            *) export LD_LIBRARY_PATH="${shmem_lib}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
        esac
    fi

    export JOBS="${JOBS:-8}"
    export ALLGATHER_STRESS_ITERS="${ALLGATHER_STRESS_ITERS:-1}"
    export OP_TEST_STALL_SEC="${OP_TEST_STALL_SEC:-120}"
    export OP_TEST_WALL_SEC="${OP_TEST_WALL_SEC:-600}"

    npu_count=$(ci_count_npus)
    if [[ "${OP_TEST_MULTI_RANK:-}" == "" ]]; then
        if [[ "$npu_count" -ge 2 ]]; then
            export OP_TEST_MULTI_RANK=2
        else
            export OP_TEST_MULTI_RANK=1
        fi
    fi

    return 0
}

# Export runtime env for Python wheel tests (forward / MTP) without source-tree overrides.
ci_bootstrap_wheel_test_env() {
    local root py cann shmem npu_count
    root=$(ci_repo_root)
    py=$(ci_resolve_python) || {
        echo "python3 with blade installed is required" >&2
        return 1
    }
    cann=$(ci_resolve_cann_dir) || {
        echo "Set CANN_DIR or install CANN under /usr/local/Ascend/cann" >&2
        return 1
    }
    shmem=$(ci_resolve_shmem_home "$root") || return 1

    export CANN_DIR="$cann"
    # shellcheck disable=SC1091
    source "$CANN_DIR/set_env.sh"
    export ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-$CANN_DIR}"
    export SHMEM_HOME_PATH="$shmem"
    export PYTHON="$py"
    export SCHEDULING_MODE="${SCHEDULING_MODE:-static}"

    # Ensure the installed sgl_npu_mega wheel and its packaged ascendc payload are used.
    unset MK_OPERATOR_HOME MEGA_KERNEL_HOME
    if [[ -n "${PYTHONPATH:-}" ]]; then
        local cleaned="" part
        local -a parts=()
        IFS=':' read -r -a parts <<< "$PYTHONPATH"
        for part in "${parts[@]}"; do
            [[ -z "$part" || "$part" == "$root" ]] && continue
            cleaned="${cleaned:+${cleaned}:}${part}"
        done
        if [[ -n "$cleaned" ]]; then
            export PYTHONPATH="$cleaned"
        else
            unset PYTHONPATH
        fi
    fi

    if "$py" -c 'import blade' >/dev/null 2>&1; then
        eval "$("$py" -m blade.env)"
    fi

    local shmem_lib=""
    if [[ -d "${SHMEM_HOME_PATH}/shmem/lib" ]]; then
        shmem_lib="${SHMEM_HOME_PATH}/shmem/lib"
    elif [[ -d "${SHMEM_HOME_PATH}/install/shmem/lib" ]]; then
        shmem_lib="${SHMEM_HOME_PATH}/install/shmem/lib"
    fi
    if [[ -n "$shmem_lib" ]]; then
        case ":${LD_LIBRARY_PATH:-}:" in
            *":${shmem_lib}:"*) ;;
            *) export LD_LIBRARY_PATH="${shmem_lib}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
        esac
    fi

    export DEVICE_ID="${DEVICE_ID:-0}"
    export FORWARD_STALL_SEC="${FORWARD_STALL_SEC:-180}"

    npu_count=$(ci_count_npus)
    if [[ "${OP_TEST_MULTI_RANK:-}" == "" ]]; then
        if [[ "$npu_count" -ge 2 ]]; then
            export OP_TEST_MULTI_RANK=2
        else
            export OP_TEST_MULTI_RANK=1
        fi
    fi

    return 0
}

# Lines from `npu-smi info` that name a process on any NPU.
ci_npu_process_lines() {
    if ! command -v npu-smi >/dev/null 2>&1; then
        echo "npu-smi not found" >&2
        return 1
    fi
    npu-smi info 2>/dev/null | awk '
        /Process name/ {show=1; next}
        show && /\|[[:space:]]*[0-9]+[[:space:]]*\|[[:space:]]*[0-9]+[[:space:]]*\|/ {print}
    '
}

# sglang on the host (top) and inside containers (npu-smi process names).
ci_sglang_lines() {
    local host_hits npu_hits
    host_hits=$(top -b -n 1 -c -w 200 2>/dev/null | grep -i '[s]glang' || true)
    npu_hits=$(npu-smi info 2>/dev/null | grep -i '[s]glang' || true)
    printf '%s\n%s\n' "$host_hits" "$npu_hits" | sed '/^$/d'
}

# Return 0 when every NPU process table is empty and no sglang process is visible.
ci_devices_idle() {
    local busy sglang
    busy=$(ci_npu_process_lines || true)
    sglang=$(ci_sglang_lines || true)
    if [[ -n "$busy" || -n "$sglang" ]]; then
        CI_NPU_BUSY=$busy
        CI_SGLANG_HITS=$sglang
        return 1
    fi
    CI_NPU_BUSY=""
    CI_SGLANG_HITS=""
    return 0
}

# Poll until ci_devices_idle succeeds. Interval is 5–10s (default 8).
ci_wait_devices_idle() {
    local interval=${CI_DEVICE_POLL_SEC:-8}
    if [[ "$interval" -lt 5 ]]; then
        interval=5
    elif [[ "$interval" -gt 10 ]]; then
        interval=10
    fi
    while true; do
        if ci_devices_idle; then
            echo "[preflight] NPUs are idle and no sglang process is running"
            return 0
        fi
        echo "[preflight] NPU or sglang is busy; checking again in ${interval}s" >&2
        if [[ -n "${CI_NPU_BUSY:-}" ]]; then
            echo "$CI_NPU_BUSY" >&2
        fi
        if [[ -n "${CI_SGLANG_HITS:-}" ]]; then
            echo "$CI_SGLANG_HITS" >&2
        fi
        sleep "$interval"
    done
}

# Kill a setsid child and its group. Never signal this shell's own group.
# Pin explicit device ids and skip the idle preflight.
# Usage: ci_pin_devices 3,4,5   (comma list or ranges like 3-5)
ci_pin_devices() {
    local spec=$1 part
    local -a ids=()
    local -A seen=()
    for part in ${spec//,/ }; do
        if [[ "$part" =~ ^([0-9]+)-([0-9]+)$ ]] && (( BASH_REMATCH[1] <= BASH_REMATCH[2] )); then
            mapfile -t -O "${#ids[@]}" ids < <(seq "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}")
        elif [[ "$part" =~ ^[0-9]+$ ]]; then
            ids+=("$part")
        else
            echo "invalid --devices item: $part" >&2; return 1
        fi
    done
    (( ${#ids[@]} > 0 )) || { echo "--devices needs at least one id" >&2; return 1; }
    for part in "${ids[@]}"; do
        [[ -z "${seen[$part]:-}" ]] || { echo "duplicate device id: $part" >&2; return 1; }
        seen[$part]=1
    done
    export DEVICE_ID="${ids[0]}"
    export CI_DEVICE_IDS="$(IFS=,; printf '%s' "${ids[*]}")"
    if [[ -z "${OP_TEST_MULTI_RANK:-}" ]]; then
        export OP_TEST_MULTI_RANK=$(( ${#ids[@]} >= 2 ? 2 : 1 ))
    fi
    echo "[preflight] pinned devices: ${ids[*]} (idle wait skipped)"
    echo "[preflight] DEVICE_ID=$DEVICE_ID OP_TEST_MULTI_RANK=$OP_TEST_MULTI_RANK"
}

ci_kill_tree() {
    local pid="${1:-}" pgid self_pgid
    [[ -n "$pid" ]] || return 0
    kill -0 "$pid" 2>/dev/null || return 0
    self_pgid=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ' || true)
    pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ' || true)
    if [[ -n "$pgid" && "$pgid" != "$self_pgid" ]]; then
        kill -TERM -- "-$pgid" 2>/dev/null || true
        sleep 2
        kill -KILL -- "-$pgid" 2>/dev/null || true
    else
        kill -TERM "$pid" 2>/dev/null || true
        sleep 1
        kill -KILL "$pid" 2>/dev/null || true
    fi
}

# Background: kill pid when log size stays unchanged for stall seconds,
# or when wall seconds elapse. Polls every 5s.
_ci_watch_stall() {
    local pid="$1" log="$2" stall="$3" wall="$4"
    local idle=0 elapsed=0 size last reason
    last=$(stat -c %s "$log" 2>/dev/null || echo 0)
    while kill -0 "$pid" 2>/dev/null; do
        sleep 5
        elapsed=$((elapsed + 5))
        size=$(stat -c %s "$log" 2>/dev/null || echo 0)
        if [[ "$size" != "$last" ]]; then
            idle=0
            last=$size
        else
            idle=$((idle + 5))
        fi
        reason=""
        if [[ "$idle" -ge "$stall" ]]; then
            reason="no output for ${idle}s"
        elif [[ "$elapsed" -ge "$wall" ]]; then
            reason="wall timeout ${elapsed}s"
        fi
        if [[ -n "$reason" ]]; then
            echo "[stall] killing pid=${pid}: ${reason} log=${log}" | tee -a "$log" >&2
            ci_kill_tree "$pid"
            return 0
        fi
    done
}

# Start "$@ " in its own session, appending to log. Sets CI_SPAWN_PID and CI_WATCH_PID.
# Do not call this inside a command substitution; the watcher must stay in this shell.
ci_spawn_watched() {
    local log="$1" stall="$2" wall="$3"
    shift 3
    if [[ "${1:-}" == "--" ]]; then
        shift
    fi
    mkdir -p "$(dirname "$log")"
    : >"$log"
    setsid "$@" >>"$log" 2>&1 &
    CI_SPAWN_PID=$!
    _ci_watch_stall "$CI_SPAWN_PID" "$log" "$stall" "$wall" &
    CI_WATCH_PID=$!
}

ci_link_callback_libs() {
    local root="$1" mega="${MEGA_KERNEL_HOME}" lib_dir
    lib_dir=$("$PYTHON" -c 'import blade.graph.paths as p; print(p.blade_lib_dir())' 2>/dev/null) || return 0
    mkdir -p "$mega"
    local name
    for name in libprint_callback.so libdefault_callback.so libskip_inactive_callback.so; do
        if [[ -f "${lib_dir}/${name}" && ! -e "${mega}/${name}" ]]; then
            ln -sfn "${lib_dir}/${name}" "${mega}/${name}"
        fi
    done
}