#!/usr/bin/env bash
# Launch the GLM-5.2 MTP test with one process per NPU device.
# Counterpart of megakernel examples/models/glm_5_2/run_mtp_tp2.sh.
#
# Usage:
#   bash scripts/ci/run_glm52_mtp.sh           # TP2 on devices 0 and 1
#   bash scripts/ci/run_glm52_mtp.sh 4 5       # TP2 on devices 4 and 5
#   bash scripts/ci/run_glm52_mtp.sh 0 1 2 3   # TP4 on devices 0, 1, 2 and 3
#
# Optional environment variables:
#   MTP_TP_LOG_DIR=/tmp/mtp_tp_logs
#   MTP_TEST_ARGS="--num-spec-steps 7"
#   MTP_STALL_SEC=180     kill a rank when its log stops growing
#   MTP_WALL_SEC=300      kill a rank after this much wall time
#   CI_DEVICE_POLL_SEC    seconds between NPU/sglang preflight polls (5–10, default: 8)

set -u -o pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TEST_SCRIPT="$REPO_ROOT/tests/models/test_glm52_mtp.py"

if [[ -f "$SCRIPT_DIR/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/env.sh"
    ci_bootstrap_wheel_test_env || exit 1
fi

export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-lo}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"

if [[ ! -f "$TEST_SCRIPT" ]]; then
    echo "[run_mtp_tp] test script not found: $TEST_SCRIPT" >&2
    exit 1
fi

preflight=1
DEVS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-preflight) preflight=0; shift ;;
        *) DEVS+=("$1"); shift ;;
    esac
done
if [[ ${#DEVS[@]} -eq 0 ]]; then
    DEVS=(0 1)
fi

TP_SIZE=${#DEVS[@]}
LOG_DIR=${MTP_TP_LOG_DIR:-/tmp/mtp_tp_${USER:-user}_$$}
PYTHON_BIN=${PYTHON_BIN:-${PYTHON:-python}}
STALL_SEC=${MTP_STALL_SEC:-${FORWARD_STALL_SEC:-180}}
WALL_SEC=${MTP_WALL_SEC:-${FORWARD_TIMEOUT:-300}}
mkdir -p "$LOG_DIR"

# Split optional test arguments in the same way as ordinary shell arguments.
# shellcheck disable=SC2206
EXTRA_ARGS=(${MTP_TEST_ARGS:-})

PIDS=()
LOGS=()

terminate_children() {
    local pid
    for pid in "${PIDS[@]+"${PIDS[@]}"}"; do
        ci_kill_tree "$pid"
    done
}
trap terminate_children INT TERM

if (( preflight == 1 )); then
    ci_wait_devices_idle
else
    echo "[run_mtp_tp] preflight skipped (--no-preflight); devices: ${DEVS[*]}"
fi
echo "[run_mtp_tp] launching TP${TP_SIZE} on devices: ${DEVS[*]}"
echo "[run_mtp_tp] logs: $LOG_DIR"
echo "[run_mtp_tp] stall=${STALL_SEC}s wall=${WALL_SEC}s"

# Run from LOG_DIR so Python imports the installed sgl_npu_mega wheel, not the repo root.
cd "$LOG_DIR"
for rank in "${!DEVS[@]}"; do
    device_id=${DEVS[$rank]}
    log="$LOG_DIR/rank${rank}.log"
    echo "[run_mtp_tp] starting rank $rank on npu:$device_id"
    ci_spawn_watched "$log" "$STALL_SEC" "$WALL_SEC" -- \
        "$PYTHON_BIN" -u "$TEST_SCRIPT" \
        --tp_size "$TP_SIZE" \
        --rank "$rank" \
        --device_id "$device_id" \
        "${EXTRA_ARGS[@]}"
    PIDS[$rank]=$CI_SPAWN_PID
    LOGS[$rank]="$log"
done
cd "$REPO_ROOT"

echo "[run_mtp_tp] pids: ${PIDS[*]}"
echo "[run_mtp_tp] waiting for all ranks..."

ALL_OK=1
declare -A RANK_EXIT=()
while true; do
    running=0
    for rank in "${!PIDS[@]}"; do
        pid=${PIDS[$rank]}
        if kill -0 "$pid" 2>/dev/null; then
            running=1
            continue
        fi
        if [[ -z "${RANK_EXIT[$rank]:-}" ]]; then
            if wait "$pid"; then
                RANK_EXIT[$rank]=0
            else
                RANK_EXIT[$rank]=$?
                ALL_OK=0
            fi
            echo "[run_mtp_tp] rank $rank exit code=${RANK_EXIT[$rank]}"
            if [[ "${RANK_EXIT[$rank]}" -ne 0 ]]; then
                echo "[run_mtp_tp] rank $rank stopped; killing the other ranks"
                terminate_children
            fi
        fi
    done
    if [[ "$running" -eq 0 ]]; then
        break
    fi
    sleep 5
done
trap - INT TERM

if [[ $ALL_OK -eq 1 ]]; then
    echo "[run_mtp_tp] SUCCESS — all $TP_SIZE ranks completed."
    tail_lines=10
else
    echo "[run_mtp_tp] FAILURE — inspect the rank logs below."
    tail_lines=50
fi

for rank in "${!LOGS[@]}"; do
    echo "────── rank $rank (tail $tail_lines) ──────"
    tail -n "$tail_lines" "${LOGS[$rank]}"
    echo
done

if [[ $ALL_OK -eq 1 ]]; then
    exit 0
fi
exit 1
