#!/bin/bash
# Usage: ./run_moe_combine.sh <rankSize> <device_spec>

set -euo pipefail

if [ $# -ne 2 ]; then
    echo "Usage: $0 <rankSize> <device_spec>"
    echo "Examples: $0 2 10,12  OR  $0 4 0-3"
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
    for ((dev=BASH_REMATCH[1]; dev<=BASH_REMATCH[2]; dev++)); do DEVICES+=("$dev"); done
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
EXE=./build/examples/operators/moe_combine_exe
export MEGA_KERNEL_HOME="${MEGA_KERNEL_HOME:-$(pwd)/output}"
if [ ! -x "$EXE" ]; then
    echo "ERROR: executable not found: $EXE"
    exit 1
fi
LOG_DIR=${MOE_COMBINE_LOG_DIR:-"$(mktemp -d "${TMPDIR:-/tmp}/moe_combine.XXXXXX")"}
mkdir -p "$LOG_DIR"

PIDS=()
for ((rank=0; rank<RANK_SIZE; rank++)); do
    "$EXE" "${DEVICES[$rank]}" "$rank" "$RANK_SIZE" >"$LOG_DIR/rank${rank}.log" 2>&1 &
    PIDS+=("$!")
done
FINAL_RET=0
for ((rank=0; rank<RANK_SIZE; rank++)); do
    if wait "${PIDS[$rank]}"; then
        :
    else
        FINAL_RET=$?
    fi
    echo "----- rank=$rank log -----"
    sed -n '1,$p' "$LOG_DIR/rank${rank}.log"
done
if [ "$FINAL_RET" -eq 0 ]; then
    echo "ALL moe_combine tests PASSED (${RANK_SIZE} ranks)"
else
    echo "moe_combine test FAILED: exit=$FINAL_RET"
fi
exit "$FINAL_RET"
