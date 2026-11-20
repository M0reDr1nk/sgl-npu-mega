#!/bin/bash
# Usage:
#   ./run_moe_dispatch.sh <rankSize> <device_spec>
#
# device_spec:
#   A-B       contiguous devices in rank order
#   A,B,...   explicit mapping; devices need not be contiguous
#
# Examples:
#   ./run_moe_dispatch.sh 2 10,12
#   ./run_moe_dispatch.sh 4 0-3
#   ./run_moe_dispatch.sh 4 0,2,4,6

set -euo pipefail

if [ $# -ne 2 ]; then
    echo "Usage: $0 <rankSize> <device_spec>"
    echo "Examples:"
    echo "  $0 2 10,12"
    echo "  $0 4 0-3"
    echo "  $0 4 0,2,4,6"
    exit 1
fi

RANK_SIZE=$1
DEVICE_SPEC=$2

if ! [[ "$RANK_SIZE" =~ ^[0-9]+$ ]] || [ "$RANK_SIZE" -le 0 ] || [ "$RANK_SIZE" -gt 8 ]; then
    echo "ERROR: rankSize must be an integer in [1, 8]"
    exit 1
fi

DEVICES=()
if [[ "$DEVICE_SPEC" =~ ^([0-9]+)-([0-9]+)$ ]]; then
    DEVICE_BEGIN=${BASH_REMATCH[1]}
    DEVICE_END=${BASH_REMATCH[2]}
    if [ "$DEVICE_BEGIN" -gt "$DEVICE_END" ]; then
        echo "ERROR: invalid device range: $DEVICE_SPEC"
        exit 1
    fi
    for ((dev=DEVICE_BEGIN; dev<=DEVICE_END; dev++)); do
        DEVICES+=("$dev")
    done
elif [[ "$DEVICE_SPEC" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    IFS=',' read -r -a DEVICES <<< "$DEVICE_SPEC"
else
    echo "ERROR: expected A-B or an explicit list such as 0,2,4,6"
    exit 1
fi

if [ "${#DEVICES[@]}" -ne "$RANK_SIZE" ]; then
    echo "ERROR: rankSize=$RANK_SIZE, but device spec contains ${#DEVICES[@]} devices"
    exit 1
fi

for ((i=0; i<RANK_SIZE; i++)); do
    for ((j=0; j<i; j++)); do
        if [ "${DEVICES[$i]}" -eq "${DEVICES[$j]}" ]; then
            echo "ERROR: device ${DEVICES[$i]} appears more than once"
            exit 1
        fi
    done
done

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_DIR}/../../../"

source set_env.sh
source "${SHMEM_HOME_PATH}/set_env.sh"

EXE=./build/examples/operators/moe_dispatch_exe
export MEGA_KERNEL_HOME="${MEGA_KERNEL_HOME:-$(pwd)/output}"

if [ ! -x "$EXE" ]; then
    echo "ERROR: executable not found: $EXE"
    exit 1
fi

LOG_DIR=${MOE_DISPATCH_LOG_DIR:-"$(mktemp -d "${TMPDIR:-/tmp}/moe_dispatch.XXXXXX")"}
mkdir -p "$LOG_DIR"

echo "=== Launching moe_dispatch ==="
echo "    rankSize : $RANK_SIZE"
echo "    devices  : ${DEVICES[*]} (rank order)"
echo "    logs     : $LOG_DIR"

PIDS=()
LOG_FILES=()
for ((rank=0; rank<RANK_SIZE; rank++)); do
    device=${DEVICES[$rank]}
    log_file="${LOG_DIR}/rank${rank}.log"
    "$EXE" "$device" "$rank" "$RANK_SIZE" >"$log_file" 2>&1 &
    PIDS+=("$!")
    LOG_FILES+=("$log_file")
    echo "  rank=$rank device=$device pid=${PIDS[$rank]}"
done

FINAL_RET=0
for ((rank=0; rank<RANK_SIZE; rank++)); do
    if wait "${PIDS[$rank]}"; then
        echo "  rank=$rank PASSED"
    else
        ret=$?
        echo "  rank=$rank FAILED: exit=$ret"
        FINAL_RET=$ret
    fi
    echo "----- rank=$rank log -----"
    sed -n '1,$p' "${LOG_FILES[$rank]}"
done

if [ "$FINAL_RET" -eq 0 ]; then
    echo "ALL moe_dispatch tests PASSED (${RANK_SIZE} ranks)"
else
    echo "moe_dispatch test FAILED: exit=$FINAL_RET"
fi
exit "$FINAL_RET"
