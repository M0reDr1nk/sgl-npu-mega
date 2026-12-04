#!/usr/bin/env bash
# KI-001 experiment: does the 16K window come only from the fixed page-table
# width? Runs the patched tree with SGLANG_NPU_MK_PAGE_SLOTS >= 256 and
# measures the same points the baseline sweep covers.
#
#   tools/ki_relax.sh [slots ...]        default: 256 512 1024
# Each slots value is one server start; points are chosen to sit above the
# default 128-page (16K) window but inside slots*128 tokens.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$HERE" || exit 1
source ./lib/common.sh
load_config

slots_list=("$@")
(( ${#slots_list[@]} )) || slots_list=(256 512 1024)
out_root="results/ki_relax_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out_root"

for slots in "${slots_list[@]}"; do
    limit=$((slots * 128))
    case "$slots" in
        256)  points="2048 8192 32768" ;;
        512)  points="32768 65536" ;;
        1024) points="65536 131072" ;;
        *)    points="8192 $((limit - 1024))" ;;
    esac
    mode_dir="$out_root/slots${slots}"
    mkdir -p "$mode_dir"
    echo "=== PAGE_SLOTS=$slots (limit ${limit} tokens) points: $points" | tee -a "$out_root/log.txt"
    SGLANG_NPU_MK_PAGE_SLOTS=$slots ./serve.sh start mega_spec_fused_draft \
        --run-dir "$mode_dir/server" >>"$out_root/log.txt" 2>&1
    rc=$?
    if (( rc != 0 )); then
        echo "PAGE_SLOTS=$slots: server did not come up (rc=$rc)" | tee -a "$out_root/log.txt"
        sed -n '$p' "$mode_dir/server/logs/server.log" >>"$out_root/log.txt" 2>/dev/null
        continue
    fi
    for isl in $points; do
        ./bench_perf.sh --mode mega_spec_fused_draft --scenario synthetic \
            --isl "$isl" --osl 1024 --requests 4 \
            --out "$mode_dir/perf/sweep_isl${isl}_osl1024" >>"$out_root/log.txt" 2>&1
    done
    "$PYTHON" bench_accuracy.py --url "$(server_url)" --tag "slots${slots}" \
        --prompts prompts/accuracy_prompts.jsonl \
        --out "$mode_dir/accuracy.json" >>"$out_root/log.txt" 2>&1
    grep "Ascend MK dispatch=" "$mode_dir/server/logs/server.log" | tail -20 \
        >"$mode_dir/dispatch.txt" 2>/dev/null
    ./serve.sh stop --run-dir "$mode_dir/server" >>"$out_root/log.txt" 2>&1
done
echo "done: $out_root"
