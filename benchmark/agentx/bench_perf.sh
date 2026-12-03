#!/usr/bin/env bash
# One load-generation point against a running server.
#
#   bench_perf.sh --mode NAME --out DIR [options]
#
# Options
#   --scenario synthetic|agentx   default synthetic
#   --isl N --osl N --requests N  synthetic shape (defaults from config.env)
#   --duration S                  agentx wall-clock budget
#   --concurrency N               default $CONCURRENCY (1)
#   --url URL                     default http://$HOST:$PORT
#   --tag NAME                    label for the point, default "<scenario>_isl<isl>_osl<osl>"
#   --dry-run                     print the client command only
#
# Artifacts: <out>/cmd.txt, <out>/run.log, <out>/profile_export_aiperf.json
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib/common.sh
source "$HERE/lib/common.sh"
load_config

mode="" out="" scenario="synthetic" isl="$ISL" osl="$OSL" requests="$REQUEST_COUNT"
duration="$AGENTX_DURATION" concurrency="$CONCURRENCY" url="" tag="" dry_run=0

while (( $# )); do
    case "$1" in
    --mode) mode=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    --scenario) scenario=$2; shift 2 ;;
    --isl) isl=$2; shift 2 ;;
    --osl) osl=$2; shift 2 ;;
    --requests) requests=$2; shift 2 ;;
    --duration) duration=$2; shift 2 ;;
    --concurrency) concurrency=$2; shift 2 ;;
    --url) url=$2; shift 2 ;;
    --tag) tag=$2; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    -h | --help) sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
    esac
done

[[ -n "$mode" ]] || die "--mode is required"
[[ -n "$out" ]] || die "--out is required"
[[ -n "$url" ]] || url=$(server_url)
[[ -n "$tag" ]] || tag="${scenario}_isl${isl}_osl${osl}"

mkdir -p "$out"

cmd=()
envs=()
if [[ "$scenario" == agentic ]]; then
    if [[ -z "$AGENTIC_DATASET" ]]; then
        (( dry_run )) && { echo "DRY-RUN: AGENTIC_DATASET is unset; generate one with aiperf synthesize agentic-code"; exit 0; }
        die "set AGENTIC_DATASET to a Mooncake-format dataset.jsonl (aiperf synthesize agentic-code ...)"
    fi
    [[ -f "$AGENTIC_DATASET" ]] || die "AGENTIC_DATASET not found: $AGENTIC_DATASET"
    cmd=("$AIPERF_BIN" profile
        --model "$SERVED_MODEL_NAME"
        --tokenizer "$MODEL" --tokenizer-trust-remote-code
        --url "$url" --endpoint-type chat --streaming
        --custom-dataset-type mooncake-trace --input-file "$AGENTIC_DATASET"
        --concurrency "$concurrency"
        --benchmark-duration "$duration"
        --extra-inputs ignore_eos:true
        --extra-inputs return_spec_tokens_details:true
        --random-seed "$RANDOM_SEED"
        --no-gpu-telemetry
        --ui simple
        --wait-for-model-timeout 300
        --output-artifact-dir "$out")
elif [[ "$scenario" == agentx ]]; then
    cmd=("$AGENTX_BIN" profile
        --model "$SERVED_MODEL_NAME"
        --tokenizer "$MODEL" --tokenizer-trust-remote-code
        --url "$url" --endpoint /v1/chat/completions
        --concurrency "$concurrency"
        --public-dataset "$AGENTX_DATASET"
        --benchmark-duration "$duration"
        --benchmark-grace-period "$AGENTX_GRACE"
        --max-context-length "$AGENTX_MAX_CONTEXT"
        --output-artifact-dir "$out")
    [[ -n "$AGENTX_ENTRIES" ]] && cmd+=(--num-dataset-entries "$AGENTX_ENTRIES")
    envs=(HF_ENDPOINT="$HF_ENDPOINT" HF_HOME="$HF_HOME")
else
    extra_inputs=()
    for kv in ${PERF_EXTRA_INPUTS:-}; do extra_inputs+=(--extra-inputs "$kv"); done
    cmd=("$AIPERF_BIN" profile
        --model "$SERVED_MODEL_NAME"
        --tokenizer "$MODEL" --tokenizer-trust-remote-code
        --url "$url" --endpoint-type chat --streaming
        --isl "$isl" --osl "$osl" --isl-stddev 0 --osl-stddev 0
        --concurrency "$concurrency" --request-count "$requests"
        --warmup-request-count "$WARMUP_REQUESTS"
        --extra-inputs ignore_eos:true
        --extra-inputs return_spec_tokens_details:true
        ${extra_inputs[@]+"${extra_inputs[@]}"}
        --random-seed "$RANDOM_SEED"
        --no-gpu-telemetry
        --ui simple
        --wait-for-model-timeout 300
        --output-artifact-dir "$out")
fi

quoted=$(printf '%q ' "${envs[@]+"${envs[@]}"}" "${cmd[@]}")
printf 'mode=%s tag=%s\n%s\n' "$mode" "$tag" "$quoted" | tee "$out/cmd.txt"
(( dry_run )) && exit 0

url_healthy() { curl -sf -m 10 "${1%/}/health" >/dev/null 2>&1; }
if [[ "$scenario" != agentx && "$scenario" != agentic ]]; then
    ok=0
    for _ in 1 2 3; do
        url_healthy "$url" && { ok=1; break; }
        sleep 2
    done
    (( ok )) || die "no server at $url (start it with serve.sh start <mode>)"
fi

log "running $scenario benchmark for $mode -> $out"
start=$(date +%s)
env "${envs[@]+"${envs[@]}"}" "${cmd[@]}" >"$out/run.log" 2>&1
rc=$?
elapsed=$(( $(date +%s) - start ))
log "exit=$rc elapsed=${elapsed}s"
printf 'mode=%s tag=%s scenario=%s exit=%s elapsed_s=%s\n' \
    "$mode" "$tag" "$scenario" "$rc" "$elapsed" >"$out/status.txt"
exit "$rc"
