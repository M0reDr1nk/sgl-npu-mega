#!/bin/bash
# Usage:
#   ./run_all_gather.sh <rankSize> <device_spec> [stress_iters]
#
# device_spec:
#   A-B       contiguous devices; rank 0 maps to A, rank 1 maps to A+1, ...
#   A,B,...   explicit rank-to-device mapping in rank order
#
# Examples:
#   ./run_all_gather.sh 2 0-1
#   ./run_all_gather.sh 8 0-7
#   ./run_all_gather.sh 4 1,2,3,0

set -euo pipefail

if [ $# -lt 2 ] || [ $# -gt 3 ]; then
    echo "Usage: $0 <rankSize> <device_spec> [stress_iters]"
    echo ""
    echo "device_spec:"
    echo "  A-B       contiguous devices"
    echo "  A,B,...   explicit devices in rank order"
    echo ""
    echo "Examples:"
    echo "  $0 2 0-1"
    echo "  $0 8 0-7"
    echo "  $0 4 1,2,3,0"
    exit 1
fi

RANK_SIZE=$1
DEVICE_SPEC=$2
STRESS_ITERS=${3:-${ALLGATHER_STRESS_ITERS:-100}}

if ! [[ "$RANK_SIZE" =~ ^[0-9]+$ ]] || [ "$RANK_SIZE" -le 0 ]; then
    echo "ERROR: invalid rankSize: $RANK_SIZE"
    exit 1
fi

if ! [[ "$STRESS_ITERS" =~ ^[0-9]+$ ]] || [ "$STRESS_ITERS" -le 0 ]; then
    echo "ERROR: stress_iters must be a positive integer"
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
    echo "ERROR: invalid device specification: $DEVICE_SPEC"
    echo "Expected A-B or an explicit list such as 1,2,3,0"
    exit 1
fi

DEVICE_COUNT=${#DEVICES[@]}
if [ "$DEVICE_COUNT" -ne "$RANK_SIZE" ]; then
    echo "ERROR: rankSize=$RANK_SIZE, but device spec $DEVICE_SPEC contains $DEVICE_COUNT devices"
    exit 1
fi

for ((i=0; i<DEVICE_COUNT; i++)); do
    for ((j=0; j<i; j++)); do
        if [ "${DEVICES[$i]}" -eq "${DEVICES[$j]}" ]; then
            echo "ERROR: device ${DEVICES[$i]} appears more than once in device spec $DEVICE_SPEC"
            exit 1
        fi
    done
done

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_DIR}/../../../"

source set_env.sh
source "${SHMEM_HOME_PATH}/set_env.sh"

EXE=./build/examples/operators/all_gather_exe
export MEGA_KERNEL_HOME="${MEGA_KERNEL_HOME:-$(pwd)/output}"
export ALLGATHER_STRESS_ITERS="$STRESS_ITERS"

if [ ! -x "$EXE" ]; then
    echo "ERROR: executable not found: $EXE"
    exit 1
fi

LOG_DIR=${ALLGATHER_LOG_DIR:-"$(mktemp -d "${TMPDIR:-/tmp}/all_gather.XXXXXX")"}
mkdir -p "$LOG_DIR"

echo "=== Launching all_gather ==="
echo "    rankSize : $RANK_SIZE"
echo "    devices  : ${DEVICES[*]} (rank order)"
echo "    iters    : $STRESS_ITERS"
echo "    logs     : $LOG_DIR"
echo ""

PIDS=()
LOG_FILES=()

for ((rank=0; rank<RANK_SIZE; rank++)); do
    dev=${DEVICES[$rank]}
    log_file="${LOG_DIR}/rank${rank}.log"
    "$EXE" "$dev" "$rank" "$RANK_SIZE" >"$log_file" 2>&1 &
    pid=$!
    PIDS+=("$pid")
    LOG_FILES+=("$log_file")
    echo "  rank=$rank  pid=$pid  device=$dev"
done

FINAL_RET=0
for ((rank=0; rank<RANK_SIZE; rank++)); do
    pid=${PIDS[$rank]}
    if wait "$pid"; then
        echo "  rank=$rank PASSED"
    else
        ret=$?
        echo "  rank=$rank FAILED: exit=$ret"
        FINAL_RET=$ret
    fi
    echo ""
    echo "----- rank=$rank log -----"
    sed -n '1,$p' "${LOG_FILES[$rank]}"
done

echo ""
echo "============================================"
if [ "$FINAL_RET" -eq 0 ]; then
    echo "ALL all_gather tests PASSED (${RANK_SIZE} ranks)"
else
    echo "all_gather test FAILED: exit=$FINAL_RET"
fi
echo "============================================"

exit "$FINAL_RET"
