#!/usr/bin/env bash
# One-off validation: run the same AISBench perf point twice with a fixed
# synthetic seed against one SGLang server, then compare prompts and accept
# length.  Run from benchmark/; it starts and stops its own server.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$HERE"

CONFIG=${CONFIG:-configs/runs/smoke_external.yml}
MODE=${MODE:-sglang_spec}
SEED=${BENCH_SYNTHETIC_SEED:-42}
ISL=${ISL:-512}
OSL=${OSL:-1024}
REQUESTS=${REQUESTS:-4}
WARMUPS=${WARMUPS:-2}
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=${OUT:-results/seed_validation_$STAMP}
mkdir -p "$OUT"

MODEL=${MODEL:-$(python3 - <<'PY'
import yaml
with open('configs/defaults.yml') as f:
    print(yaml.safe_load(f)['model']['path'])
PY
)}
SERVED=${SERVED_MODEL_NAME:-$MODEL}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-18333}

RUN_DIR=""
cleanup() {
    if [[ -n "$RUN_DIR" && -f "$RUN_DIR/server.pid" ]]; then
        ./bench serve stop --run-dir "$RUN_DIR" -c "$CONFIG" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

if ! SERVER_OUT=$(./bench serve start "$MODE" -c "$CONFIG" 2>&1); then
    echo "$SERVER_OUT"
    echo "server start failed" >&2
    exit 1
fi
echo "$SERVER_OUT"
RUN_DIR=$(echo "$SERVER_OUT" | tail -1)
[[ -d "$RUN_DIR" ]] || { echo "cannot resolve server run dir" >&2; exit 1; }

COMMON=(
    "$HERE/configs/aisbench/perf_sglang.py"
    -m perf
    --path "$MODEL"
    --model-name "$SERVED"
    --host-ip "$HOST"
    --host-port "$PORT"
    --retry 2
    --model-abbr sglang-perf
    --dataset-abbr synthetic
    --batch-size 1
    --request-count "$REQUESTS"
    --tokenid-config-request-size "$ISL"
    --tokenid-config-prefix-len 0
    --max-out-len "$OSL"
    --generation-kwargs '{"temperature":0,"ignore_eos":true,"return_spec_tokens_details":true,"top_k":1}'
    --trust-remote-code
    --num-warmups "$WARMUPS"
)
if [[ "$WARMUPS" -eq 0 ]]; then
    COMMON=("${COMMON[@]:0:${#COMMON[@]}-2}")
fi

for run in 1 2; do
    echo ">>> run $run"
    BENCH_SYNTHETIC_SEED="$SEED" BENCH_MODEL_PATH="$MODEL" AIS_BENCH_DATASETS_CACHE="$HERE" \
        PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" \
        ais_bench "${COMMON[@]}" --work-dir "$OUT/run$run" \
        >"$OUT/run$run.log" 2>&1
done

python3 experiments/compare_aisbench_seed.py \
    "$OUT/run1" "$OUT/run2" --report "$OUT/comparison.json"

echo "artifacts: $OUT"
