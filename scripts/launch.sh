#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?Set MODEL to the GLM-5.2 ModelSlim checkpoint}"
mode=${1:-native}
if (( $# )); then shift; fi
export SCHEDULING_MODE="${SCHEDULING_MODE:-static}"
export SGLANG_NPU_FUSE_DRAFT_DECODE=0
export SGLANG_ENABLE_NPU_MEGAKERNEL_PLUGIN=0
export SGLANG_ENABLE_EMBED_REPLICATION=1 SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
plugin=()
spec=()
case "$mode" in
  off|off_target) ;;
  target) plugin+=(--enable-npu-megakernel) ;;
  native|decode_loop)
    plugin+=(--enable-npu-megakernel)
    if [[ "$mode" == decode_loop ]]; then export SGLANG_NPU_FUSE_DRAFT_DECODE=1; fi ;;
  *) echo "Expected off, off_target, target, native or decode_loop" >&2; exit 2 ;;
esac
if [[ "$mode" != target && "$mode" != off_target ]]; then
  n=${STEPS:-7}
  spec+=(--speculative-algorithm NEXTN --speculative-eagle-topk 1
    --speculative-num-steps "$n" --speculative-num-draft-tokens "$((n+1))"
    --speculative-draft-model-quantization modelslim --speculative-draft-kv-cache-dtype fp8_e4m3)
fi
if (( ${#plugin[@]} )); then
  : "${MEGA_KERNEL_HOME:?Set MEGA_KERNEL_HOME to the native build output}"
  export LD_LIBRARY_PATH="$MEGA_KERNEL_HOME/lib:$MEGA_KERNEL_HOME:${LD_LIBRARY_PATH:-}"
fi
exec "${PYTHON:-python3}" -m sglang.launch_server --model-path "$MODEL" --trust-remote-code \
  --device npu --tp-size 8 --pp-size 1 --attention-backend ascend --quantization modelslim \
  --kv-cache-dtype fp8_e4m3 --page-size 128 --context-length 16384 --max-running-requests 1 \
  --chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static "${MEM:-0.67}" \
  --cuda-graph-config '{"decode":{"backend":"full","bs":[1]}}' \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-18333}" ${plugin[@]+"${plugin[@]}"} ${spec[@]+"${spec[@]}"} "$@"
