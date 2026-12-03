#!/usr/bin/env bash
# Optional model-quality gate: run one aiperf accuracy benchmark against the
# live server. Slower and far less sensitive than bench_accuracy.py; use it as
# an end-to-end sanity check, not as the numerical regression gate.
#
#   bench_quality.sh --mode NAME --out DIR [options]
#
# Options
#   --benchmark mmlu          aiperf --accuracy-benchmark (default $QUALITY_BENCHMARK)
#   --tasks a,b,c             --accuracy-tasks; empty means all tasks
#   --n-shots N               default $QUALITY_N_SHOTS
#   --requests N              cap problems sent (default $QUALITY_MAX_PROBLEMS)
#   --url URL                 default http://$HOST:$PORT
#   --dry-run                 print the command only
#
# Artifacts: <out>/accuracy_results.csv, <out>/accuracy_export.jsonl
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib/common.sh
source "$HERE/lib/common.sh"
load_config

mode="" out="" benchmark="$QUALITY_BENCHMARK" tasks="$QUALITY_TASKS"
nshots="$QUALITY_N_SHOTS" requests="$QUALITY_MAX_PROBLEMS" url="" cot="$QUALITY_COT" dry_run=0

while (( $# )); do
    case "$1" in
    --mode) mode=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    --benchmark) benchmark=$2; shift 2 ;;
    --tasks) tasks=$2; shift 2 ;;
    --n-shots) nshots=$2; shift 2 ;;
    --requests) requests=$2; shift 2 ;;
    --cot) cot=1; shift ;;
    --url) url=$2; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    -h | --help) sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
    esac
done

[[ -n "$mode" ]] || die "--mode is required"
[[ -n "$out" ]] || die "--out is required"
[[ -n "$url" ]] || url=$(server_url)
mkdir -p "$out"

cmd=("$AIPERF_BIN" profile
    --model "$SERVED_MODEL_NAME"
    --tokenizer "$MODEL" --tokenizer-trust-remote-code
    --url "$url" --endpoint-type chat
    --accuracy-benchmark "$benchmark"
    --accuracy-n-shots "$nshots"
    --request-count "$requests"
    --concurrency 1
    --random-seed "$RANDOM_SEED"
    # Greedy keeps two modes pairable problem by problem.
    --extra-inputs temperature:0
    --extra-inputs top_k:1
    --no-gpu-telemetry
    --ui simple
    --wait-for-model-timeout 300
    --output-artifact-dir "$out")
[[ -n "$tasks" ]] && cmd+=(--accuracy-tasks "$tasks")
(( cot )) && cmd+=(--accuracy-enable-cot)

quoted=$(printf '%q ' "${cmd[@]}")
printf 'mode=%s benchmark=%s tasks=%s n_shots=%s requests=%s\n%s\n' \
    "$mode" "$benchmark" "${tasks:-all}" "$nshots" "$requests" "$quoted" | tee "$out/cmd.txt"
(( dry_run )) && exit 0

url_healthy() { curl -sf -m 10 "${1%/}/health" >/dev/null 2>&1; }
ok=0
for _ in 1 2 3; do
    url_healthy "$url" && { ok=1; break; }
    sleep 2
done
(( ok )) || die "no server at $url (start it with serve.sh start <mode>)"

log "running $benchmark accuracy for $mode -> $out"
start=$(date +%s)
HF_ENDPOINT="$HF_ENDPOINT" HF_HOME="$HF_HOME" "${cmd[@]}" >"$out/run.log" 2>&1
rc=$?
elapsed=$(( $(date +%s) - start ))
log "exit=$rc elapsed=${elapsed}s"
printf 'mode=%s benchmark=%s exit=%s elapsed_s=%s\n' \
    "$mode" "$benchmark" "$rc" "$elapsed" >"$out/status.txt"
exit "$rc"
