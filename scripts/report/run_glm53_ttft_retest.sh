#!/usr/bin/env bash
# Re-test of the MTP 5 mega_spec_fused_draft points whose TTFT is an outlier in
# report/glm53-megakernel-test-report.md section 4 (BS 4 1024/1024, BS 8
# 1024/1024 and BS 8 16384/1024 read 1708.5 / 1877.0 / 1926.8 ms against a
# 828 ms median).
#
# Same protocol as the report's perf stage: configs/runs/glm53_report_perf.yml
# with ENABLE_RADIX_CACHE=1 and BENCH_SHARED_PREFIX=1, so the server keeps the
# Radix Cache and every prompt is a shared prefix of isl - 1 tokens plus one
# unique token. sglang_spec is left out with --only.
#
# SGLANG_ENABLE_OVERLAP_PLAN_STREAM is left to scripts/launch.sh, which defaults
# it to 1 for the SGLang modes and 0 for the MK modes; export it to override.
#
# Usage (repository root):
#   bash scripts/report/run_glm53_ttft_retest.sh
#
# Environment:
#   PYTHON   interpreter for ./bench (default python3)
#   MODEL    checkpoint (default the GLM-5.3 W4A8 weights)
#   RUN_ID   run id, also the results directory suffix
#   ONLY     --only substring, default mega_spec_fused_draft__mtp5
#   RESUME   1 passes --resume, so a cut-off run continues instead of restarting
set -uo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"

PY=${PYTHON:-python3}
MODEL=${MODEL:-/data/x00983868/weights/GLM-5.3-W4A8C8-from-MXFP8}
RUN_ID=${RUN_ID:-glm53_ttft_retest_mega_mtp5}
ONLY=${ONLY:-mega_spec_fused_draft__mtp5}
CANN_ENV=${CANN_ENV:-/usr/local/Ascend/cann-9.2.0/set_env.sh}

export MODEL
export ENABLE_RADIX_CACHE=1
export BENCH_SHARED_PREFIX=1

if [ -f "$CANN_ENV" ]; then
    # shellcheck disable=SC1091
    source "$CANN_ENV"
fi

resume=()
if [ "${RESUME:-0}" = "1" ]; then
    resume=(--resume)
fi

mkdir -p report/glm53_state/logs
log="report/glm53_state/logs/ttft_retest_${RUN_ID}.log"

(
    cd benchmark
    PYTHON="$PY" ./bench run -c configs/runs/glm53_report_perf.yml \
        --only "$ONLY" --run-id "$RUN_ID" "${resume[@]}"
) >"$log" 2>&1
rc=$?

run_dir=$(ls -1dt "$root"/benchmark/results/*/*_"$RUN_ID" "$root"/benchmark/results/*_"$RUN_ID" 2>/dev/null | head -1)
printf 'exit %s; run dir %s; log %s\n' "$rc" "${run_dir:-none}" "$log"
exit "$rc"
