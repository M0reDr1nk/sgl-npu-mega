#!/usr/bin/env bash
# Run one MTP step of the sglang_spec GSM8K baseline (200 questions) with
# SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 (the scripts/launch.sh default for the
# SGLang paths). Every batch size of the step shares the MTP's BS 8 server, so
# one run pays one server start.
#
# Usage (repository root):
#   ONLY=sglang_spec__mtp3 RUN_ID=glm53_sglang_quality_mtp3_overlap1 \
#       bash scripts/report/run_glm53_sglang_quality.sh
set -uo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"

PY=${PYTHON:-python3}
MODEL=${MODEL:-/data/x00983868/weights/GLM-5.3-W4A8C8-from-MXFP8}
ONLY=${ONLY:?set ONLY, e.g. sglang_spec__mtp3}
RUN_ID=${RUN_ID:-glm53_sglang_quality_baseline}
CANN_ENV=${CANN_ENV:-/usr/local/Ascend/cann-9.2.0/set_env.sh}

export MODEL
export ENABLE_RADIX_CACHE=1

if [ -f "$CANN_ENV" ]; then
    # shellcheck disable=SC1091
    source "$CANN_ENV"
fi

mkdir -p report/glm53_state/logs
log="report/glm53_state/logs/sglang_quality_${RUN_ID}.log"

(
    cd benchmark
    PYTHON="$PY" ./bench run -c configs/runs/glm53_sglang_quality_baseline.yml \
        --only "$ONLY" --run-id "$RUN_ID"
) >"$log" 2>&1
rc=$?

run_dir=$(ls -1dt "$root"/benchmark/results/*/*_"$RUN_ID" "$root"/benchmark/results/*_"$RUN_ID" 2>/dev/null | head -1)
printf 'exit %s; run dir %s; log %s\n' "$rc" "${run_dir:-none}" "$log"
exit "$rc"
