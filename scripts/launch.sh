#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?Set MODEL to the GLM-5.2 ModelSlim checkpoint}"
mode=${1:-decode_loop}
if (( $# )); then shift; fi
unset SGLANG_ENABLE_NPU_MEGAKERNEL_PLUGIN
export SGLANG_ENABLE_EMBED_REPLICATION=1 SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
plugin=()
spec=()
case "$mode" in
  off|off_target) ;;
  target) plugin+=(--enable-npu-megakernel) ;;
  native) plugin+=(--enable-npu-megakernel --disable-npu-megakernel-draft-decode) ;;
  decode_loop) plugin+=(--enable-npu-megakernel) ;;
  *) echo "Expected off, off_target, target, native or decode_loop" >&2; exit 2 ;;
esac
if [[ "$mode" != target && "$mode" != off_target ]]; then
  n=${STEPS:-7}
  spec+=(--speculative-algorithm NEXTN --speculative-eagle-topk 1
    --speculative-num-steps "$n" --speculative-num-draft-tokens "$((n+1))"
    --speculative-draft-model-quantization modelslim --speculative-draft-kv-cache-dtype fp8_e4m3)
fi
if (( ${#plugin[@]} )); then
  eval "$("${PYTHON:-python3}" -c '
import os, shlex
from sgl_npu_mega.paths import ensure_operator_home
ensure_operator_home()
for key in ("MK_OPERATOR_HOME",):
    val = os.environ.get(key, "")
    if val:
        print(f"export {key}={shlex.quote(val)}")
')"
fi
exec "${PYTHON:-python3}" -m sglang.launch_server --model-path "$MODEL" --trust-remote-code \
  --device npu --tp-size 8 --pp-size 1 --attention-backend ascend --quantization modelslim \
  --kv-cache-dtype fp8_e4m3 --page-size 128 --context-length 16384 --max-running-requests 1 \
  --chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static "${MEM:-0.67}" \
  --cuda-graph-config '{"decode":{"backend":"full","bs":[1]}}' \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-18333}" ${plugin[@]+"${plugin[@]}"} ${spec[@]+"${spec[@]}"} "$@"
