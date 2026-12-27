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
                Fields: target_impl, draft_impl, draft_fused, supported, model_profile,
                speculative_algorithm, dspark_block_size.

Environment: MODEL (required), STEPS, MEM, CONTEXT_LENGTH, HOST, PORT, PYTHON,
             MAX_RUNNING_REQUESTS (default 1), CUDA_GRAPH_BS (default 1),
             MODEL_PROFILE (auto, glm53, glm53_flash, or dsv41_flash),
             SPECULATIVE_ALGORITHM (NEXTN|EAGLE|DSPARK; dsv41_flash defaults to DSPARK),
             DSPARK_BLOCK_SIZE (DSPARK gamma, default 5).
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
    glm53|glm53_flash|dsv41_flash) printf '%s\n' "$req"; return 0 ;;
    auto|"") ;;
    *) echo "Unknown MODEL_PROFILE: $req (expected auto|glm53|glm53_flash|dsv41_flash)" >&2; exit 2 ;;
  esac
  if [[ -n "${MODEL:-}" && -f "$MODEL/config.json" ]]; then
    if grep -qE 'Glm5NextForConditionalGeneration|"model_type"[[:space:]]*:[[:space:]]*"glm5_next"' "$MODEL/config.json" 2>/dev/null; then
      printf 'glm53_flash\n'
      return 0
    fi
    if grep -qE 'DeepseekV41ForCausalLM|DeepseekV4ForCausalLM|"model_type"[[:space:]]*:[[:space:]]*"deepseek_v41"|"model_type"[[:space:]]*:[[:space:]]*"deepseek_v4"' "$MODEL/config.json" 2>/dev/null; then
      printf 'dsv41_flash\n'
      return 0
    fi
  fi
  printf 'glm53\n'
}

resolve_speculative_algorithm() {
  local req=${SPECULATIVE_ALGORITHM:-}
  if [[ -n "$req" ]]; then
    case "$req" in
      NEXTN|EAGLE|DSPARK) printf '%s\n' "$req"; return 0 ;;
      *) echo "Unknown SPECULATIVE_ALGORITHM: $req (expected NEXTN|EAGLE|DSPARK)" >&2; exit 2 ;;
    esac
  fi
  if [[ "$model_profile" == "dsv41_flash" ]]; then
    printf 'DSPARK\n'
  else
    printf 'NEXTN\n'
  fi
}

resolve_dspark_block_size() {
  if [[ -n "${DSPARK_BLOCK_SIZE:-}" ]]; then
    printf '%s\n' "$DSPARK_BLOCK_SIZE"
    return 0
  fi
  if [[ -n "${MODEL:-}" && -f "$MODEL/config.json" ]]; then
    python3 - "$MODEL/config.json" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
for obj in (cfg, cfg.get("text_config") or {}):
    value = obj.get("dspark_block_size")
    if value:
        print(int(value))
        raise SystemExit
print(5)
PY
    return 0
  fi
  printf '5\n'
}

enable_dsv41_runtime_env() {
  # Mega modes need the installed plugin and TPOT41 kernels. Keep these out of
  # YAML so including the model config is enough to serve DSV4.1 Flash.
  export SGLANG_PLUGINS="${SGLANG_PLUGINS:-npu_megakernel}"
  export MK_DSV41_TPOT41="${MK_DSV41_TPOT41:-1}"
  export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
  if [[ -z "${MK_TPOT41_BUILD_DIR:-}" ]]; then
    local default_build
    default_build=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/sgl_npu_mega/operators/ascendc/tpot41_csrc/build
    if [[ -d "$default_build" ]]; then
      export MK_TPOT41_BUILD_DIR="$default_build"
    fi
  fi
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
speculative_algorithm=$(resolve_speculative_algorithm)
dspark_block_size=$(resolve_dspark_block_size)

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

if (( use_spec )) && [[ "$speculative_algorithm" == "DSPARK" ]]; then
  [[ "$dspark_block_size" =~ ^[1-9][0-9]*$ ]] || {
    echo "Invalid DSPARK_BLOCK_SIZE: $dspark_block_size" >&2
    exit 2
  }
fi

if (( print_config )); then
  printf 'mode=%s plugin=%s spec=%s mk_draft=%s fuse_draft=%s target_impl=%s draft_impl=%s draft_fused=%s supported=%s model_profile=%s speculative_algorithm=%s dspark_block_size=%s\n' \
    "$canonical" "$use_plugin" "$use_spec" "$mk_draft" "$fuse_draft" \
    "$target_impl" "$draft_impl" "$draft_fused" "$supported" "$model_profile" \
    "$speculative_algorithm" "$dspark_block_size"
  exit 0
fi

: "${MODEL:?Set MODEL to the ModelSlim checkpoint}"

export SCHEDULING_MODE="${SCHEDULING_MODE:-static}"
export SGLANG_NPU_MK_DRAFT_DECODE=$mk_draft
export SGLANG_NPU_FUSE_DRAFT_DECODE=$fuse_draft
export SGLANG_ENABLE_EMBED_REPLICATION=1 SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
if [[ "$model_profile" == "dsv41_flash" ]] && (( use_plugin )); then
  enable_dsv41_runtime_env
fi
plugin=()
spec=()
quant_args=(--quantization modelslim)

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
elif [[ "$model_profile" == "dsv41_flash" ]]; then
  # Reduce fragmentation during MXFP4 padding and format conversion before KV sizing.
  export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
  # Packed TP8 weights are ~36 GiB/rank; keep the cache off a small container /tmp.
  if [[ -z "${MK_TPOT41_PACK_CACHE:-}" && -n "${MODEL:-}" ]]; then
    export MK_TPOT41_PACK_CACHE="$(dirname "$MODEL")/.tpot41_pack_cache"
  fi
  # Native FP8/FP4 checkpoint: leave quantization, KV dtype and page size to SGLang.
  tp_size=${TP_SIZE:-8}
  chunk_size=${CHUNKED_PREFILL_SIZE:-8192}
  context_length=${CONTEXT_LENGTH:-8192}
  mem=${MEM:-0.80}
  cache_args=()
  draft_args=()
  watchdog=()
  quant_args=()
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
  if [[ "$speculative_algorithm" == "DSPARK" ]]; then
    spec+=(--speculative-algorithm DSPARK
      --speculative-dspark-block-size "$dspark_block_size"
      --speculative-num-steps 1
      --speculative-num-draft-tokens "$((dspark_block_size + 1))")
    if (( ${#draft_args[@]} )); then
      spec+=("${draft_args[@]}")
    fi
  else
    n=${STEPS:-7}
    spec+=(--speculative-algorithm "$speculative_algorithm" --speculative-eagle-topk 1
      --speculative-num-steps "$n" --speculative-num-draft-tokens "$((n+1))")
    if (( ${#draft_args[@]} )); then
      spec+=("${draft_args[@]}")
    fi
  fi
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
  --device npu --tp-size "$tp_size" --pp-size 1 --attention-backend ascend \
  ${quant_args[@]+"${quant_args[@]}"} \
  ${cache_args[@]+"${cache_args[@]}"} --context-length "$context_length" --max-running-requests "$max_running" \
  --chunked-prefill-size "$chunk_size" ${radix[@]+"${radix[@]}"} --mem-fraction-static "$mem" \
  --cuda-graph-config "{\"decode\":{\"backend\":\"full\",\"bs\":[${graph_bs}]}}" \
  ${watchdog[@]+"${watchdog[@]}"} --host "${HOST:-127.0.0.1}" --port "${PORT:-18333}" \
  ${plugin[@]+"${plugin[@]}"} ${spec[@]+"${spec[@]}"} "$@"
