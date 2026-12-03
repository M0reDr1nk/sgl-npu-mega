#!/usr/bin/env bash
# Wait for eight idle NPUs, then run one default suite and exit.
#
#   wait_and_run.sh [run_suite args...]
#   wait_and_run.sh --check          # print free/busy and exit
#
# Environment: INTERVAL (120 s), MAX_WAIT (21600 s), RUN_DIR (default
# results/<timestamp>_default), PERF_EXTRA_INPUTS (default greedy).
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib/common.sh
source "$HERE/lib/common.sh"
load_config

check_only=0
if [[ "${1:-}" == "--check" ]]; then
    check_only=1
    shift
fi
suite_args=("$@")

INTERVAL=${INTERVAL:-120}
MAX_WAIT=${MAX_WAIT:-21600}
LOG="$RESULTS_ROOT/wait_and_run.log"
LOCK="/tmp/agentx_wait_and_run.lock"

max_hbm_mb() {
    local values
    values=$(npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ 98304' | awk '{print $1}' | sort -n)
    [[ -n "$values" ]] && printf '%s\n' "$values" | tail -1 || echo 999999
}

cards_free() {
    local used running
    used=$(max_hbm_mb)
    running=$(pgrep -fc "[s]glang[.]launch_server|[s]glang::schedul" || true)
    (( used < 10000 )) && (( running == 0 )) && ! server_healthy
}

if (( check_only )); then
    used=$(max_hbm_mb)
    running=$(pgrep -fc "[s]glang[.]launch_server|[s]glang::schedul" || true)
    printf 'max_hbm_mb=%s running=%s port_health=%s free=%s\n' \
        "$used" "$running" "$(server_healthy && echo up || echo down)" \
        "$(cards_free && echo yes || echo no)"
    exit 0
fi

mkdir -p "$(dirname "$LOG")"
if [[ -e "$LOCK" ]]; then
    echo "another wait_and_run is active ($LOCK); exiting" | tee -a "$LOG"
    exit 0
fi
printf '%s\n' $$ >"$LOCK"
cleanup() { rm -f "$LOCK"; }
trap cleanup EXIT INT TERM

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$LOG"; }

log "waiting for 8 idle cards (interval=${INTERVAL}s max_wait=${MAX_WAIT}s)"
waited=0
while (( waited < MAX_WAIT )); do
    if cards_free; then
        log "cards free: $(npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ 98304' | head -1)"
        run_dir=${RUN_DIR:-$RESULTS_ROOT/$(date +%Y%m%d_%H%M%S)_default}
        mkdir -p "$run_dir"
        log "starting suite -> $run_dir"
        (
            cd "$HERE" || exit 1
            PERF_EXTRA_INPUTS="${PERF_EXTRA_INPUTS:-temperature:0 top_k:1}" \
                ./run_suite.sh --run-dir "$run_dir" "${suite_args[@]}"
        ) >"$run_dir/suite.log" 2>&1
        rc=$?
        printf 'rc=%s\n' "$rc" >"$run_dir/SUITE_RC"
        log "suite finished rc=$rc; log=$run_dir/suite.log"
        exit "$rc"
    fi
    if (( waited % 600 == 0 )); then
        log "still busy (max_hbm_mb=$(max_hbm_mb), running=$(pgrep -fc 'sglang[.]launch_server|sglang::schedul' || true))"
    fi
    sleep "$INTERVAL"
    waited=$((waited + INTERVAL))
done
log "timed out after ${MAX_WAIT}s; still busy"
exit 2
