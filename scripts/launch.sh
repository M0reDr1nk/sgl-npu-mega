#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?Set MODEL to the GLM-5.2 ModelSlim checkpoint}"

usage() {
  cat <<'EOF'
Usage: scripts/launch.sh [MODE] [SGLANG ARGS...]
       scripts/launch.sh --print-config [MODE]
       scripts/launch.sh --help

A MODE names two INDEPENDENT things:
  (1) which implementation runs target and draft model compute (sglang|mega)
  (2) whether the recurrent draft steps are fused into one MK graph (fused|unfused)

Fusing is only meaningful when the draft model also runs on MK. "MK target +
SGLang draft" and "MK target + MK draft, unfused" are different modes, not aliases.

  sglang_nospec            target=sglang, spec=off, draft=none
  sglang_spec              target=sglang, spec=on,  draft=sglang (host EAGLE, stepwise)
  mega_nospec              target=mega,   spec=off, draft=none
  mega_spec_sglang_draft   target=mega,   spec=on,  draft=sglang (host EAGLE, stepwise)
  mega_spec_fused_draft    target=mega,   spec=on,  draft=mega,   fused (N-1 steps in one graph). DEFAULT
  mega_spec_no_fuse_draft  target=mega,   spec=on,  draft=mega,   stepwise (one MK graph per step)

The two draft dimensions are separate switches:
  SGLANG_NPU_MK_DRAFT_DECODE=1   MK executes the draft model
  SGLANG_NPU_FUSE_DRAFT_DECODE=1 the recurrent steps are fused into one graph
Fusing requires MK to own the draft model. In the stepwise mode SGLang keeps
driving the loop and its full sampler (top-k / top-p / temperature); the fused
mode only supports top-1.

Accepted aliases (mapped with a warning):
  mega_spec               -> mega_spec_fused_draft
  mega_spec_fuse_draft    -> mega_spec_fused_draft
  off                     -> sglang_spec
  off_target              -> sglang_nospec
  target                  -> mega_nospec
  native                  -> mega_spec_sglang_draft
  decode_loop             -> mega_spec_fused_draft

--print-config  Print resolved flags and exit without starting the server.
                Fields: target_impl, draft_impl, draft_fused, supported.

Environment: MODEL (required), STEPS, MEM, CONTEXT_LENGTH, HOST, PORT, PYTHON,
             MAX_RUNNING_REQUESTS (default 1), CUDA_GRAPH_BS (default 1).
The internal draft mode (integration/policy.py) is independent of these names:
SGLANG_NPU_FUSE_DRAFT_DECODE=1 yields "decode_loop", 0 yields "native".
EOF
}

normalize_mode() {
  case "$1" in
    sglang_nospec|sglang_spec|mega_nospec|mega_spec_sglang_draft|\
    mega_spec_fused_draft|mega_spec_no_fuse_draft) printf '%s\n' "$1" ;;
    mega_spec|mega_spec_fuse_draft|decode_loop) printf 'mega_spec_fused_draft\n' ;;
    native)      printf 'mega_spec_sglang_draft\n' ;;
    off_target)  printf 'sglang_nospec\n' ;;
    off)         printf 'sglang_spec\n' ;;
    target)      printf 'mega_nospec\n' ;;
    *) return 1 ;;
  esac
}

print_config=0
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --print-config) print_config=1; shift ;;
esac
mode=${1:-mega_spec_fused_draft}
if (( $# )); then shift; fi

legacy=""
case "$mode" in
  off|off_target|target|native|decode_loop|mega_spec|mega_spec_fuse_draft)
    legacy=$mode ;;
esac
canonical=$(normalize_mode "$mode") || {
  echo "Unknown launch mode: $mode" >&2
  usage >&2
  exit 2
}
if [[ -n "$legacy" ]]; then
  echo "[launch.sh] mode '$mode' is an alias; use '$canonical'" >&2
fi

# Two independent dimensions: who executes the models, and whether the
# recurrent draft steps are fused. `supported` marks what the serving path
# can actually run today.
supported=1
case "$canonical" in
  sglang_nospec)            use_plugin=0; use_spec=0; mk_draft=0; fuse_draft=0
                            target_impl=sglang; draft_impl=none;   draft_fused=0 ;;
  sglang_spec)              use_plugin=0; use_spec=1; mk_draft=0; fuse_draft=0
                            target_impl=sglang; draft_impl=sglang; draft_fused=0 ;;
  mega_nospec)              use_plugin=1; use_spec=0; mk_draft=0; fuse_draft=0
                            target_impl=mega;    draft_impl=none;   draft_fused=0 ;;
  mega_spec_sglang_draft)   use_plugin=1; use_spec=1; mk_draft=0; fuse_draft=0
                            target_impl=mega;    draft_impl=sglang; draft_fused=0 ;;
  mega_spec_fused_draft)    use_plugin=1; use_spec=1; mk_draft=1; fuse_draft=1
                            target_impl=mega;    draft_impl=mega;   draft_fused=1 ;;
  mega_spec_no_fuse_draft)  use_plugin=1; use_spec=1; mk_draft=1; fuse_draft=0
                            target_impl=mega;    draft_impl=mega;   draft_fused=0 ;;
esac

if (( print_config )); then
  printf 'mode=%s plugin=%s spec=%s mk_draft=%s fuse_draft=%s target_impl=%s draft_impl=%s draft_fused=%s supported=%s\n' \
    "$canonical" "$use_plugin" "$use_spec" "$mk_draft" "$fuse_draft" \
    "$target_impl" "$draft_impl" "$draft_fused" "$supported"
  exit 0
fi

export SCHEDULING_MODE="${SCHEDULING_MODE:-static}"
export SGLANG_NPU_MK_DRAFT_DECODE=$mk_draft
export SGLANG_NPU_FUSE_DRAFT_DECODE=$fuse_draft
export SGLANG_ENABLE_EMBED_REPLICATION=1 SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
plugin=()
spec=()
if (( use_plugin )); then
  export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
  plugin+=(--enable-npu-megakernel)
fi
if (( use_spec )); then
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
# Concurrency and the captured batch sizes travel together: a batch size that
# is served but never captured runs eager, which is an order of magnitude
# slower and not comparable to the captured lane.
max_running=${MAX_RUNNING_REQUESTS:-1}
graph_bs=${CUDA_GRAPH_BS:-1}
exec "${PYTHON:-python3}" -m sglang.launch_server --model-path "$MODEL" --trust-remote-code \
  --device npu --tp-size 8 --pp-size 1 --attention-backend ascend --quantization modelslim \
  --kv-cache-dtype fp8_e4m3 --page-size 128 --context-length "${CONTEXT_LENGTH:-16384}" \
  --max-running-requests "$max_running" \
  --chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static "${MEM:-0.67}" \
  --cuda-graph-config "{\"decode\":{\"backend\":\"full\",\"bs\":[${graph_bs}]}}" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-18333}" ${plugin[@]+"${plugin[@]}"} ${spec[@]+"${spec[@]}"} "$@"
