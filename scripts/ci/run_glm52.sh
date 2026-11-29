#!/usr/bin/env bash
# GLM-5.2 forward + MTP CI.
# Counterpart of megakernel ci/forward.sh (A5 path: test_glm52_forward.py + run_mtp).
#
# Usage (from the repository root):
#   scripts/ci/run_glm52.sh                         # up to 2 visible NPUs, starting at 0
#   scripts/ci/run_glm52.sh 0 1                     # TP2 on devices 0 and 1
#   scripts/ci/run_glm52.sh tp=2 deviceid=0,1       # same shape as megakernel CI
#   scripts/ci/run_glm52.sh model=/path/to/GLM 0 1  # real checkpoint
#   scripts/ci/run_glm52.sh weights=synthetic       # construct weights, no checkpoint
#   scripts/ci/run_glm52.sh --no-preflight 3 4     # skip the idle wait (caller pinned cards)
#
# Environment:
#   MODEL               checkpoint directory (same name as scripts/launch.sh)
#   MODEL_PATH          used when MODEL is unset
#   GLM_WEIGHTS         real | synthetic. CLI weights= wins. Unset follows MODEL:
#                       a checkpoint selects real; no checkpoint selects synthetic.
#   NUM_LAYERS          transformer layers to build (default: 15)
#   ITERATIONS          timed forward iterations (default: 100)
#   BATCH_SIZE          synthetic batch (default: 8)
#   MTP_TEST_ARGS       extra args for test_glm52_mtp.py (default: --iterations 100)
#   FORWARD_TIMEOUT     wall-clock seconds for each rank or MTP launch (default: 300)
#   FORWARD_STALL_SEC   kill a rank when its log stops growing (default: 180)
#   CI_DEVICE_POLL_SEC  seconds between NPU/sglang preflight polls (5–10, default: 8)
#   OUTPUT_DIR          JSON + logs (default: <repo>/report)
set -euo pipefail

ci_dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$ci_dir/../.." && pwd)
# shellcheck disable=SC1091
source "$ci_dir/env.sh"

FORWARD_TIMEOUT=${FORWARD_TIMEOUT:-300}
FORWARD_STALL_SEC=${FORWARD_STALL_SEC:-180}
NUM_LAYERS=${NUM_LAYERS:-15}
ITERATIONS=${ITERATIONS:-100}
BATCH_SIZE=${BATCH_SIZE:-8}
MTP_TEST_ARGS=${MTP_TEST_ARGS:---iterations 100}

usage() {
    sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
}

device_ids=()
tp=""
cli_model=""
cli_weights=""
preflight=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --no-preflight) preflight=0 ;;
        tp=[0-9]*) tp="${1#tp=}" ;;
        deviceid=*)
            IFS=',' read -ra device_ids <<< "${1#deviceid=}"
            ;;
        weights=*|--weights=*)
            cli_weights="${1#*=}"
            ;;
        --weights)
            cli_weights="${2:-}"
            if [[ -z "$cli_weights" ]]; then
                echo "--weights requires synthetic or real" >&2
                exit 2
            fi
            shift
            ;;
        model=*|--model-path=*)
            cli_model="${1#*=}"
            ;;
        --model-path)
            cli_model="${2:-}"
            if [[ -z "$cli_model" ]]; then
                echo "--model-path requires a directory" >&2
                exit 2
            fi
            shift
            ;;
        [0-9]*) device_ids+=("$1") ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

# Explicit model= / --model-path wins. Otherwise use exported MODEL, then MODEL_PATH.
if [[ -n "$cli_model" ]]; then
    MODEL="$cli_model"
else
    MODEL="${MODEL:-${MODEL_PATH:-}}"
fi
if [[ -n "$cli_weights" ]]; then
    GLM_WEIGHTS="$cli_weights"
elif [[ -z "${GLM_WEIGHTS:-}" ]]; then
    if [[ -n "$MODEL" ]]; then
        GLM_WEIGHTS=real
    else
        GLM_WEIGHTS=synthetic
    fi
fi
if [[ "$GLM_WEIGHTS" != "real" && "$GLM_WEIGHTS" != "synthetic" ]]; then
    echo "weights must be synthetic or real, got: $GLM_WEIGHTS" >&2
    exit 2
fi
if [[ "$GLM_WEIGHTS" == "real" ]]; then
    if [[ -z "$MODEL" ]]; then
        echo "real weights require MODEL=/path or: scripts/ci/run_glm52.sh model=/path" >&2
        exit 2
    fi
    if [[ ! -d "$MODEL" ]]; then
        echo "MODEL directory not found: $MODEL" >&2
        exit 2
    fi
    export MODEL
fi

ci_bootstrap_wheel_test_env
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-lo}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"

if [[ ${#device_ids[@]} -eq 0 ]]; then
    npu_count=$(ci_count_npus)
    if [[ "$npu_count" -ge 2 ]]; then
        device_ids=(0 1)
    else
        device_ids=(0)
    fi
fi
if [[ -z "$tp" ]]; then
    tp=${#device_ids[@]}
fi
if [[ "$tp" -ne ${#device_ids[@]} ]]; then
    echo "device count (${#device_ids[@]}) does not match tp=${tp}" >&2
    exit 2
fi

report_dir="${OUTPUT_DIR:-$root/report}"
mkdir -p "$report_dir"
log_file="${report_dir}/forward_test.log"
: >"$log_file"

forward_script="$root/tests/models/test_glm52_forward.py"
mtp_script="$ci_dir/run_glm52_mtp.sh"
if [[ ! -f "$forward_script" || ! -f "$mtp_script" ]]; then
    echo "missing GLM CI scripts under tests/models or scripts/ci" >&2
    exit 1
fi

echo "GLM forward CI  tp=${tp}  devices=${device_ids[*]}  layers=${NUM_LAYERS}  weights=${GLM_WEIGHTS}  model=${MODEL:-<synthetic>}  stall=${FORWARD_STALL_SEC}s"
if (( preflight == 1 )); then
    ci_wait_devices_idle
else
    echo "[preflight] skipped (--no-preflight); devices: ${device_ids[*]}"
fi
start_ns=$(date +%s%N)
rc=0

forward_log_dir="${report_dir}/forward_logs"
mkdir -p "$forward_log_dir"
echo "=== test_glm52_forward.py ===" | tee -a "$log_file"
pids=()
# Run from forward_log_dir so Python imports the installed sgl_npu_mega wheel, not the repo root.
cd "$forward_log_dir"
for rank in $(seq 0 $((tp - 1))); do
    rank_log="${forward_log_dir}/rank${rank}.log"
    echo "starting forward rank ${rank} on npu:${device_ids[$rank]} -> ${rank_log}" | tee -a "$log_file"
    ci_spawn_watched "$rank_log" "$FORWARD_STALL_SEC" "$FORWARD_TIMEOUT" -- \
        "$PYTHON" -u "$forward_script" \
        --tp_size "$tp" \
        --rank "$rank" \
        --device_id "${device_ids[$rank]}" \
        --num_layers "$NUM_LAYERS" \
        --iterations "$ITERATIONS" \
        --batch-size "$BATCH_SIZE" \
        --weights "$GLM_WEIGHTS" \
        ${MODEL:+--model-path "$MODEL"}
    pids+=("$CI_SPAWN_PID")
done
cd "$root"

kill_forward_ranks() {
    local pid
    for pid in "${pids[@]}"; do
        ci_kill_tree "$pid"
    done
}
trap kill_forward_ranks INT TERM

while true; do
    running=0
    failed=0
    for pid in "${pids[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            running=1
        fi
    done
    if [[ "$running" -eq 0 ]]; then
        break
    fi
    sleep 5
done
trap - INT TERM
for pid in "${pids[@]}"; do
    if wait "$pid"; then
        :
    else
        rc=1
        failed=1
    fi
done
for rank in $(seq 0 $((tp - 1))); do
    echo "────── forward rank ${rank} ──────" >>"$log_file"
    cat "${forward_log_dir}/rank${rank}.log" >>"$log_file" || true
done
if [[ "$failed" -ne 0 ]]; then
    echo "forward ranks failed; skipping MTP" | tee -a "$log_file" >&2
fi

if [[ "$rc" -eq 0 ]]; then
    echo "=== run_mtp.sh ===" | tee -a "$log_file"
    if [[ "$GLM_WEIGHTS" == "synthetic" ]]; then
        MTP_TEST_ARGS="${MTP_TEST_ARGS} --weights synthetic"
    fi
    export MTP_TEST_ARGS
    export MTP_STALL_SEC="$FORWARD_STALL_SEC"
    export MTP_WALL_SEC="$FORWARD_TIMEOUT"
    export MTP_TP_LOG_DIR="${report_dir}/mtp_logs"
    mtp_args=()
    if (( preflight == 0 )); then
        mtp_args+=(--no-preflight)
    fi
    if ! timeout "$FORWARD_TIMEOUT" \
        bash "$mtp_script" "${mtp_args[@]}" "${device_ids[@]}" \
        >>"$log_file" 2>&1; then
        rc=1
    fi
fi

end_ns=$(date +%s%N)
duration_ms=$(( (end_ns - start_ns) / 1000000 ))
if [[ "$rc" -eq 0 ]]; then
    status=PASS
    echo "GLM forward CI passed (${duration_ms} ms)"
else
    status=FAIL
    echo "GLM forward CI failed (${duration_ms} ms); tail of ${log_file}:" >&2
    tail -50 "$log_file" >&2 || true
fi

"$PYTHON" - "$report_dir/forward_results.json" "$status" "$duration_ms" "$tp" "${device_ids[*]}" <<'PY'
import json
import sys

path, status, duration_ms, tp, devices = sys.argv[1:]
payload = {
    "forward_results": [{
        "status": status,
        "duration_ms": int(duration_ms),
        "tp": int(tp),
        "devices": devices,
    }]
}
with open(path, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2)
    handle.write("\n")
PY
echo "Wrote ${report_dir}/forward_results.json"

if [[ "$status" == "FAIL" ]]; then
    exit 1
fi
