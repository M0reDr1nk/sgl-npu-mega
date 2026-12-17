#!/usr/bin/env bash
set -euo pipefail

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

--print-config  Print resolved flags and exit without starting the server.
                Fields: target_impl, draft_impl, draft_fused, supported, model_profile.

Environment: MODEL (required), STEPS, MEM, CONTEXT_LENGTH, HOST, PORT, PYTHON,
             MAX_RUNNING_REQUESTS (default 1), CUDA_GRAPH_BS (default 1),
             MODEL_PROFILE (auto, glm53, or glm53_flash).
Flash only:  TP_SIZE (default 8), CHUNKED_PREFILL_SIZE (default 8192),
             SGLANG_OPT_FUSE_MHC_POST_PRE (must be 0). Watchdog timeout is 600s.
The internal draft mode (integration/policy.py) is selected by
SGLANG_NPU_FUSE_DRAFT_DECODE and is not a launch mode alias.
EOF
}

canonical_mode() {
  case "$1" in
    sglang_nospec|sglang_spec|mega_nospec|mega_spec_sglang_draft|\
    mega_spec_fused_draft|mega_spec_no_fuse_draft) printf '%s\n' "$1" ;;
    *) return 1 ;;
  esac
}

detect_model_profile() {
  local req=${MODEL_PROFILE:-auto}
  case "$req" in
    glm53|glm53_flash) printf '%s\n' "$req"; return 0 ;;
    auto|"") ;;
    *) echo "Unknown MODEL_PROFILE: $req (expected auto|glm53|glm53_flash)" >&2; exit 2 ;;
  esac
  if [[ -n "${MODEL:-}" && -f "$MODEL/config.json" ]]; then
    if grep -qE 'Glm5NextForConditionalGeneration|"model_type"[[:space:]]*:[[:space:]]*"glm5_next"' "$MODEL/config.json" 2>/dev/null; then
      printf 'glm53_flash\n'
      return 0
    fi
  fi
  printf 'glm53\n'
}

print_config=0
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --print-config) print_config=1; shift ;;
esac
mode=${1:-mega_spec_fused_draft}
if (( $# )); then shift; fi

canonical=$(canonical_mode "$mode") || {
  echo "Unknown launch mode: $mode" >&2
  usage >&2
  exit 2
}

model_profile=$(detect_model_profile)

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

if [[ "$model_profile" == "glm53_flash" && "${SGLANG_OPT_FUSE_MHC_POST_PRE-0}" != "0" ]]; then
  echo "GLM-5.3-Flash on NPU requires SGLANG_OPT_FUSE_MHC_POST_PRE=0" >&2
  exit 2
fi

if (( print_config )); then
  printf 'mode=%s plugin=%s spec=%s mk_draft=%s fuse_draft=%s target_impl=%s draft_impl=%s draft_fused=%s supported=%s model_profile=%s\n' \
    "$canonical" "$use_plugin" "$use_spec" "$mk_draft" "$fuse_draft" \
    "$target_impl" "$draft_impl" "$draft_fused" "$supported" "$model_profile"
  exit 0
fi

: "${MODEL:?Set MODEL to the ModelSlim checkpoint}"

export SCHEDULING_MODE="${SCHEDULING_MODE:-static}"
export SGLANG_NPU_MK_DRAFT_DECODE=$mk_draft
export SGLANG_NPU_FUSE_DRAFT_DECODE=$fuse_draft
export SGLANG_ENABLE_EMBED_REPLICATION=1 SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
plugin=()
spec=()

if [[ "$model_profile" == "glm53_flash" ]]; then
  # The upstream TileLang mHC fusion is unavailable on NPU.
  export SGLANG_OPT_FUSE_MHC_POST_PRE=0
  tp_size=${TP_SIZE:-8}
  chunk_size=${CHUNKED_PREFILL_SIZE:-8192}
  context_length=${CONTEXT_LENGTH:-131072}
  mem=${MEM:-0.65}
  cache_args=(--dtype bfloat16 --kv-cache-dtype bfloat16 --page-size 512 --mamba-track-interval 512)
  draft_args=(--speculative-draft-kv-cache-dtype bfloat16)
  watchdog=(--watchdog-timeout 600)
else
  tp_size=8
  chunk_size=8192
  context_length=${CONTEXT_LENGTH:-16384}
  mem=${MEM:-0.67}
  cache_args=(--kv-cache-dtype fp8_e4m3 --page-size 128)
  draft_args=(--speculative-draft-model-quantization modelslim --speculative-draft-kv-cache-dtype fp8_e4m3)
  watchdog=()
fi

if (( use_plugin )); then
  plugin+=(--enable-npu-megakernel)
fi
if (( use_spec )); then
  n=${STEPS:-7}
  spec+=(--speculative-algorithm NEXTN --speculative-eagle-topk 1
    --speculative-num-steps "$n" --speculative-num-draft-tokens "$((n+1))" "${draft_args[@]}")
fi

# Concurrency and the captured batch sizes travel together: a batch size that
# is served but never captured runs eager, which is an order of magnitude
# slower and not comparable to the captured lane.
max_running=${MAX_RUNNING_REQUESTS:-1}
graph_bs=${CUDA_GRAPH_BS:-1}
radix=()
if [[ "${ENABLE_RADIX_CACHE:-0}" != "1" ]]; then
  radix+=(--disable-radix-cache)
fi
exec "${PYTHON:-python3}" -m sglang.launch_server --model-path "$MODEL" --trust-remote-code \
  --device npu --tp-size "$tp_size" --pp-size 1 --attention-backend ascend --quantization modelslim \
  "${cache_args[@]}" --context-length "$context_length" --max-running-requests "$max_running" \
  --chunked-prefill-size "$chunk_size" ${radix[@]+"${radix[@]}"} --mem-fraction-static "$mem" \
  --cuda-graph-config "{\"decode\":{\"backend\":\"full\",\"bs\":[${graph_bs}]}}" \
  ${watchdog[@]+"${watchdog[@]}"} --host "${HOST:-127.0.0.1}" --port "${PORT:-18333}" \
  ${plugin[@]+"${plugin[@]}"} ${spec[@]+"${spec[@]}"} "$@"
