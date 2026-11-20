#!/bin/bash
# Usage:
#   ./run_all_reduce.sh <rankSize> <device_spec> [dim0] [dim1] [measure_iters] [warmup_iters]
#
# device_spec:
#   A-B       contiguous devices; rank 0 maps to A, rank 1 maps to A+1, ...
#   A,B,...   explicit rank-to-device mapping in rank order
#
# Examples:
#   ./run.sh 2 0-1
#   ./run.sh 4 0-3
#   ./run.sh 4 4-7
#   ./run.sh 4 1,2,3,0
#   ./run.sh 8 0-7 8 6144

set -euo pipefail

if [ $# -lt 2 ] || [ $# -gt 6 ]; then
    echo "Usage: $0 <rankSize> <device_spec> [dim0] [dim1] [measure_iters] [warmup_iters]"
    echo ""
    echo "device_spec:"
    echo "  A-B       contiguous devices"
    echo "  A,B,...   explicit devices in rank order"
    echo ""
    echo "Examples:"
    echo "  $0 2 0-1"
    echo "  $0 4 0-3"
    echo "  $0 4 1,2,3,0"
    echo "  $0 8 0-7 8 6144"
    exit 1
fi

RANK_SIZE=$1
DEVICE_SPEC=$2
DIM0=${3:-8}
DIM1=${4:-6144}
MEASURE_ITERS=${5:-20}
WARMUP_ITERS=${6:-5}

# ── Validate rank size ──
if ! [[ "$RANK_SIZE" =~ ^[0-9]+$ ]] || [ "$RANK_SIZE" -le 0 ]; then
    echo "ERROR: invalid rankSize: $RANK_SIZE"
    exit 1
fi

if ! [[ "$DIM0" =~ ^[0-9]+$ ]] || [ "$DIM0" -le 0 ] ||
   ! [[ "$DIM1" =~ ^[0-9]+$ ]] || [ "$DIM1" -le 0 ]; then
    echo "ERROR: dim0 and dim1 must be positive integers"
    exit 1
fi

if ! [[ "$MEASURE_ITERS" =~ ^[0-9]+$ ]] || [ "$MEASURE_ITERS" -le 0 ]; then
    echo "ERROR: measure_iters must be a positive integer"
    exit 1
fi

if ! [[ "$WARMUP_ITERS" =~ ^[0-9]+$ ]]; then
    echo "ERROR: warmup_iters must be a non-negative integer"
    exit 1
fi

# ── Parse device specification ──
DEVICES=()
if [[ "$DEVICE_SPEC" =~ ^([0-9]+)-([0-9]+)$ ]]; then
    DEVICE_BEGIN=${BASH_REMATCH[1]}
    DEVICE_END=${BASH_REMATCH[2]}

    if [ "$DEVICE_BEGIN" -gt "$DEVICE_END" ]; then
        echo "ERROR: invalid device range: $DEVICE_SPEC"
        echo "DEVICE_BEGIN must be <= DEVICE_END"
        exit 1
    fi

    # Example: 4-7 -> rank0..3 map to device4..7.
    for ((dev=DEVICE_BEGIN; dev<=DEVICE_END; dev++)); do
        DEVICES+=("$dev")
    done
elif [[ "$DEVICE_SPEC" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    # Example: 1,2,3,0 -> rank0->1, rank1->2, rank2->3, rank3->0.
    IFS=',' read -r -a DEVICES <<< "$DEVICE_SPEC"
else
    echo "ERROR: invalid device specification: $DEVICE_SPEC"
    echo "Expected A-B or an explicit list such as 1,2,3,0"
    exit 1
fi

DEVICE_COUNT=${#DEVICES[@]}

# rankSize must match the number of entries because list order defines the
# logical-rank mapping.
if [ "$DEVICE_COUNT" -ne "$RANK_SIZE" ]; then
    echo "ERROR: rankSize=$RANK_SIZE, but device spec $DEVICE_SPEC contains $DEVICE_COUNT devices"
    exit 1
fi

# Running two SHMEM ranks on one device is not a useful mapping experiment and
# can produce misleading failures, so reject duplicate device IDs.
for ((i=0; i<DEVICE_COUNT; i++)); do
    for ((j=0; j<i; j++)); do
        if [ "${DEVICES[$i]}" -eq "${DEVICES[$j]}" ]; then
            echo "ERROR: device ${DEVICES[$i]} appears more than once in device spec $DEVICE_SPEC"
            exit 1
        fi
    done
done

# ── Environment ──
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_DIR}/../../../"

source set_env.sh
source "${SHMEM_HOME_PATH}/set_env.sh"

EXE=./build/examples/operators/all_reduce_exe
export MEGA_KERNEL_HOME="${MEGA_KERNEL_HOME:-$(pwd)/output}"

if [ ! -x "$EXE" ]; then
    echo "ERROR: executable not found: $EXE"
    exit 1
fi

LOG_DIR=${ALLREDUCE_LOG_DIR:-"$(mktemp -d "${TMPDIR:-/tmp}/all_reduce.XXXXXX")"}
mkdir -p "$LOG_DIR"

# ── Launch ──
echo "=== Launching all_reduce ==="
echo "    mode     : single Mega launch per round, host-side repeats"
echo "    rankSize : $RANK_SIZE"
echo "    devices  : ${DEVICES[*]} (rank order)"
echo "    shape    : [$DIM0, $DIM1]"
echo "    warmup   : $WARMUP_ITERS"
echo "    iters    : $MEASURE_ITERS"
echo "    logs     : $LOG_DIR"
echo ""

PIDS=()
LOG_FILES=()

for ((rank=0; rank<RANK_SIZE; rank++)); do
    dev=${DEVICES[$rank]}

    log_file="${LOG_DIR}/rank${rank}.log"
    "$EXE" "$dev" "$rank" "$RANK_SIZE" "$DIM0" "$DIM1" "$MEASURE_ITERS" "$WARMUP_ITERS" >"$log_file" 2>&1 &
    pid=$!
    PIDS+=("$pid")
    LOG_FILES+=("$log_file")

    echo "  rank=$rank  pid=$pid  device=$dev"
done

# ── Wait ──
FINAL_RET=0

for ((rank=0; rank<RANK_SIZE; rank++)); do
    pid=${PIDS[$rank]}

    # Use if here instead of bare `wait`, otherwise set -e would make
    # the script exit immediately when one rank returns non-zero.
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
    echo "ALL all_reduce tests PASSED (${RANK_SIZE} ranks)"
else
    echo "all_reduce test FAILED: exit=$FINAL_RET"
fi

echo "============================================"

exit "$FINAL_RET"
