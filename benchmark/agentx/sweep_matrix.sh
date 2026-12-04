#!/usr/bin/env bash
# sweep_matrix.sh — 一次跑完 DESIGN §7.4 全部 BS × MTP 3–7 长度扫描点。
#
# 核心思路：服务配置只由 (CONTEXT_LENGTH, MEM, MTP steps, 模式) 决定，BS 只是客户端
# 并发。因此按上下文分组，每组每个 (steps, 模式) 只启动一次服务，组内切换 BS 不重启。
#
# 启动次数 = MTP 档数 × 14（6（BS=1，256K，六模式）+ 2 模式 × 4 组）。
# MTP 3–7 全跑 = 70 次启动、约 30h；用 --steps-list / --bs / --modes 取子集。
#
# 分组（§7.4 每行按 CONTEXT_LENGTH 归并，MEM 取组内最大值）：
#   262144 / 0.75   BS=1            （MK 结论区，六模式）→ 默认取 1
#   131072 / 0.80   BS=2,3          （2 个 sglang 模式）→ 默认取 2
#   65536  / 0.80   BS=4,5,6                          → 默认取 4
#   32768  / 0.80   BS=7,8,9,10,11,12                 → 默认取 8
#   16384  / 0.75   BS=13,14,15,16                    → 默认取 16
#   默认 --bs 1,2,4,8,16 即每组的代表点；--bs 1,2,3,4 等仍可回到完整分组。
#
# 用法：
#   ./sweep_matrix.sh --dry-run                 # 只打印计划
#   ./sweep_matrix.sh                           # 全量 MTP 3–7（约 30h+，可中断续跑）
#   ./sweep_matrix.sh --steps-list 3            # 只跑 MTP=3（约 6h+）
#   ./sweep_matrix.sh --bs 1,2,4                # 只跑部分 BS
#   ./sweep_matrix.sh --modes sglang_spec       # 只跑指定模式
#   ./sweep_matrix.sh --run-root results/x_bs   # 指定结果目录
#   ./sweep_matrix.sh --force                   # 重跑已有结果
#
# 选项：
#   --dry-run       只打印启动与 bench 命令
#   --run-root DIR  结果根目录（默认 results/<时间戳>_bs_matrix）
#   --bs LIST       只跑这些 BS，逗号分隔（默认 1,2,4,8,16；每个 BS 落在它所属容量组）
#   --modes LIST    只跑这些模式（默认 sglang_spec,mega_spec_fused_draft；
#                   "all"/"mk-all" = 六模式）。每组都允许六模式：服务端以
#                   MAX_RUNNING_REQUESTS=<组 BS> 起，MK 按 batch shape 建图。
#   --osl N         输出长度（单值，兼容写法），默认 1024
#   --osl-list LIST 输出长度列表，逗号分隔，默认 1024,4096；
#                   isl+osl+128 超过该组上下文时跳过该组合
#   --osl-scope S   all（默认，每个 ISL 都跑完整 OSL 列表）| longest（每个组只把
#                   额外 OSL 跑在该组"能跑得下的最长 ISL"上，其余 ISL 只跑第一个 OSL）
#   --steps-list L  MTP steps 列表，逗号分隔，默认 3,4,5,6,7（draft tokens = N+1）
#   --steps N       兼容写法，等价于 --steps-list N
#   --force         已存在 profile_export_aiperf.json 也重跑
#   --start-timeout N  单次服务启动的上限秒数，默认 1800；超时按 launch_failed 记录
#   --launch-retries N 启动失败（含被邻居容器抢占导致的 NPU OOM）时重试几次，默认 1
#   --extra LIST    额外检查，逗号分隔，默认空：decode（每组的 BS 各一点）、
#                   quality（每个 (mode, MTP) 一次，默认只在 --quality-ctx 档跑）、
#                   agentx（真实轨迹，默认覆盖 BS 1/2/4/8/16）。
#   --quality-requests N  quality 题数，默认 100（全量 200 更慢）
#   --quality-scope S     ctx（默认，只在 --quality-ctx 那一档跑一次）| group（每组各跑一次）
#   --quality-ctx N       quality 跑在哪个上下文档，默认最大档（262144）
#   --agentx-bs LIST      agentx 覆盖的 BS，默认 1,2,4,8,16
#   --isl-profile P     长度扫描点：standard（默认，5–8 点：1024/4096/
#                      16384/32768/65536/131072/262144 按容量裁剪 + 末点 ctx-OSL-1024）、
#                      full（512 起每个 2 的幂）、
#                      lean（1024/4096 + 末点，每档 3–4 点，最省）。
#   --graph-bs-mode M     捕获的 batch size 策略：hybrid（默认，1..8 逐个 + 10/12/
#                         14/16）、dense（1..max 全录）、ceil（只录 1,max）。
#                         服务端 batch 会落在 1..max 任意值，SGLang 补齐到下一个
#                         已录尺寸，所以越密越准、图也越多。
#   --agentx-min-ctx N    只有 ctx >= N 的组跑真实轨迹，默认 262144（数据集
#                         ISL p50 ~181k，小上下文过滤后没有 trace）
#   --extra agentic       用 aiperf synthesize agentic-code 按每个 ctx 档生成
#                         Mooncake 数据集（--max-isl ctx-2048）再回放，可在
#                         各组的 BS 上跑；--agentic-sessions / --agentic-duration
#                         控制会话数与时长（默认 50 / 300 s）
#   --short-ctx     额外跑短上下文档：8192/4096/2048/512，每组 BS=16、MEM=0.75
#   --mem-check     容量校验：每个 (ctx, MEM, MTP) 只起服务 + 打容量末点，验证
#                   DESIGN 的 fraction 建议是否够用；--mem-list / --mem-check-mtp
#                   控制维度（默认 0.75,0.80 × MTP 3,7）。
#
# 失败隔离：任一 (ctx, MTP, 模式, BS, ISL) 失败只写 manifest，不影响后续组合。
# 服务中途死掉时，该 (ctx, MTP, 模式) 余下的点记为 server_down 后立即换下一个，
# 不会用客户端的 model timeout 逐点重试。
#   --no-stop       结束时保留最后一个服务，便于手工复测
#
# 产物：<run-root>/manifest.csv、summary.csv/.md、pivot.md、matrix_itl_*.png
#       + <mode>/bs<BS>/mtp<MTP>/sweep_isl<ISL>_osl<N>/
#       mega 模式的 dispatch 摘要：
#       <mode>/mtp<MTP>/ctx<CTX>/bs<BS>/mk_dispatch.txt
#       一个服务覆盖该 ctx 组里选中的全部 BS；多 BS 用下划线连接（bs2_3）。
#       路径必须带 ctx 和 BS，否则同一 MTP 的各组会互相覆盖。
# 续跑：同一 --run-root 重跑会跳过已完成点（有 profile_export_aiperf.json）。
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$HERE" || exit 1

ALL_MODES=(sglang_nospec sglang_spec mega_nospec mega_spec_sglang_draft mega_spec_no_fuse_draft mega_spec_fused_draft)
SGLANG_MODES=(sglang_nospec sglang_spec)
# 默认只跑核心对比：原生 spec 基线 + MK 主结论模式。其余靠 --modes all 打开。
DEFAULT_MODES=(sglang_spec mega_spec_fused_draft)

# 上下文分组：CONTEXT_LENGTH / MEM / 该组覆盖的 BS
CTXS=(262144 131072 65536 32768 16384)
MEMS=(0.75 0.80 0.80 0.80 0.75)
BSS=("1" "2 3" "4 5 6" "7 8 9 10 11 12" "13 14 15 16")

dry_run=0 force=0 no_stop=0
osl=1024 osl_list="1024,4096" steps_list="3,4,5,6,7"
# all     : 每个组都跑完整 --osl-list
# longest : 额外 OSL 只在每组"能跑得下的最长 ISL"上跑，其余 ISL 只跑第一个 OSL
osl_scope=all
extra_list=""
quality_requests=100
# ctx  : quality 只在 --quality-ctx 指定的档位跑一次（默认最大档，即 256K）
# group: 每个 ctx/BS 组各跑一次（逐组排除 MEM/上下文差异时才用）
quality_scope=ctx
quality_ctx=""
agentx_bs="1 2 4 8 16"
# The real AgentX corpus (ISL p50 ~181k, p90 ~526k) only replays on the 256K
# tier; smaller contexts filter every trace away.
agentx_min_ctx=262144
agentic_sessions=50
agentic_duration=300
# Captured batch sizes: small batches dense, large ones on a coarser grid.
# SGLang pads a running batch up to the next captured size, so the gap costs
# accuracy: {1,2,4,8,16} turns a batch of 9 into a 16-batch run.
graph_bs_mode=hybrid
# A launch can lose the card race to a neighbour container (NPU OOM mid-load).
# Retrying is cheap: nothing was measured yet, and serve.sh re-waits for cards.
launch_retries=1
# ISL ladder. full = every power of two (12 points on the 256K tier); standard
# keeps the decision points (MK sweet spot, index_topk boundary, chunked-prefill
# boundary, one long-context point) and drops the rest; lean trims further.
isl_profile=standard
include_short_ctx=0
mem_check=0 mem_list="0.75,0.80" mem_check_mtp="3,7" mem_check_mode="mega_spec_fused_draft"
run_root=""
bs_filter="1 2 4 8 16"
mode_filter=""
# "all" 在解析完参数后展开成 ALL_MODES。

while (( $# )); do
    case $1 in
    --dry-run) dry_run=1; shift ;;
    --force) force=1; shift ;;
    --no-stop) no_stop=1; shift ;;
    --osl) osl=$2; shift 2 ;;
    --osl-list) osl_list=$2; shift 2 ;;
    --osl-scope) osl_scope=$2; shift 2 ;;
    --steps) steps_list=$2; shift 2 ;;
    --steps-list) steps_list=$2; shift 2 ;;
    --run-root) run_root=$2; shift 2 ;;
    --start-timeout) START_TIMEOUT=$2; shift 2 ;;
    --extra) extra_list=${2//,/ }; shift 2 ;;
    --quality-requests) quality_requests=$2; shift 2 ;;
    --quality-scope) quality_scope=$2; shift 2 ;;
    --quality-ctx) quality_ctx=$2; shift 2 ;;
    --agentx-bs) agentx_bs=${2//,/ }; shift 2 ;;
    --agentx-min-ctx) agentx_min_ctx=$2; shift 2 ;;
    --agentic-sessions) agentic_sessions=$2; shift 2 ;;
    --agentic-duration) agentic_duration=$2; shift 2 ;;
    --graph-bs-mode) graph_bs_mode=$2; shift 2 ;;
    --launch-retries) launch_retries=$2; shift 2 ;;
    --isl-profile) isl_profile=$2; shift 2 ;;
    --short-ctx) include_short_ctx=1; shift ;;
    --mem-check) mem_check=1; shift ;;
    --mem-list) mem_list=$2; shift 2 ;;
    --mem-check-mtp) mem_check_mtp=$2; shift 2 ;;
    --mem-check-mode) mem_check_mode=$2; shift 2 ;;
    --bs) bs_filter=${2//,/ }; shift 2 ;;
    --modes) mode_filter=${2//,/ }; shift 2 ;;
    -h | --help) sed -n '2,63p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if (( include_short_ctx )); then
    CTXS+=(8192 4096 2048 512)
    MEMS+=(0.75 0.75 0.75 0.75)
    BSS+=("16" "16" "16" "16")
fi

[[ "$quality_scope" == "bs1" ]] && quality_scope=ctx
if [[ -z "$quality_ctx" ]]; then
    quality_ctx=${CTXS[0]}
fi
if [[ "$quality_scope" == "ctx" ]]; then
    found=0
    for _c in "${CTXS[@]}"; do [[ "$_c" == "$quality_ctx" ]] && found=1; done
    (( found )) || { echo "--quality-ctx $quality_ctx is not one of: ${CTXS[*]}" >&2; exit 2; }
fi

if [[ "$mode_filter" == "mk-all" ]]; then
    mode_filter="${ALL_MODES[*]}"
elif [[ "$mode_filter" == "all" ]]; then
    mode_filter="${ALL_MODES[*]}"
elif [[ -z "$mode_filter" ]]; then
    mode_filter="${DEFAULT_MODES[*]}"
fi

IFS=',' read -r -a steps_arr <<<"$steps_list"
(( ${#steps_arr[@]} )) || { echo "--steps-list is empty" >&2; exit 2; }
for st in "${steps_arr[@]}"; do
    [[ "$st" =~ ^[0-9]+$ ]] || { echo "--steps-list wants positive integers, got '$st'" >&2; exit 2; }
done

[[ -n "$run_root" ]] || run_root="$HERE/results/$(date +%Y%m%d_%H%M%S)_bs_matrix"
mkdir -p "$run_root"
manifest="$run_root/manifest.csv"
[[ -f "$manifest" ]] || echo "mode,bs,ctx,mem,steps,isl,osl,requests,status,artifact,serve_dir" >"$manifest"

url="http://${HOST:-127.0.0.1}:${PORT:-18333}"

# 2 的幂从 512 起，到小于 ctx 的最大幂，末点补 ctx-OSL-1024（ISL 必须小于上下文）
sweep_points() {
    local ctx=$1 margin=1024
    (( ctx <= osl + 2048 )) && margin=128
    local last=$((ctx - osl - margin)) pts=() p
    if (( last < 512 )); then
        echo "[skip] ctx=$ctx cannot fit OSL=$osl plus template margin" >&2
        return 1
    fi
    case "$isl_profile" in
    full)
        p=512
        while (( p < ctx && p <= last )); do
            pts+=("$p")
            p=$((p * 2))
        done
        ;;
    lean)
        for p in 1024 4096; do (( p < ctx && p <= last )) && pts+=("$p"); done
        ;;
    *|standard)
        for p in 1024 4096 16384 32768 65536 131072 262144; do
            (( p < ctx && p <= last )) && pts+=("$p")
        done
        ;;
    esac
    (( ${#pts[@]} )) || pts=(512)
    (( last > ${pts[-1]} )) && pts+=("$last")
    local IFS=,
    echo "${pts[*]}"
}

# graph_bs_list <max> <ceil|dense|hybrid>
#   ceil   : 1,max            -- cheapest, worst padding
#   dense  : 1..max           -- exact batch sizes, most graphs
#   hybrid : 1..8 then step 2 -- dense where batches are small, coarse above
graph_bs_list() {
    local max=$1 mode=$2 i out=""
    case $mode in
    ceil)
        out="1"
        (( max > 1 )) && out="1,$max"
        ;;
    dense)
        for ((i = 1; i <= max; i++)); do out="${out:+$out,}$i"; done
        ;;
    *)
        for ((i = 1; i <= max; i++)); do
            if (( i <= 8 )) || (( i % 2 == 0 )); then out="${out:+$out,}$i"; fi
        done
        ;;
    esac
    [[ ",$out," == *",$max,"* ]] || out="${out:+$out,}$max"
    printf '%s' "$out"
}

selected_bs() {
    local b
    for b in $bs_filter; do [[ "$b" == "$1" ]] && return 0; done
    return 1
}

selected_mode() {
    [[ -z "$mode_filter" || " $mode_filter " == *" $1 "* ]]
}

serving=""
stop_server() {
    [[ -n "$serving" ]] || return 0
    if (( no_stop )); then
        echo "[keep] server left running: $serve_dir"
        serving=""
        return 0
    fi
    bash "$HERE/serve.sh" stop >/dev/null 2>&1
    serving=""
}
summarize() {
    (( dry_run )) && return 0
    "${PYTHON:-python3}" "$HERE/summarize_matrix.py" --run-root "$run_root" >/dev/null 2>&1 || true
    [[ -f "$run_root/summary.md" ]] && echo "summary: $run_root/summary.md"
}

trap 'stop_server; summarize' EXIT
trap 'stop_server; summarize; exit 130' INT TERM

# Optional per-(mode, MTP) checks that need the same server as the BS=1 sweep.
# agentic_dataset <ctx> <max-isl> -- reuse AGENTIC_DATASET or synthesize a tier.
agentic_dataset() {
    local ctx=$1 cap=$2 root="$run_root/datasets/agentic_${ctx}"
    if [[ -n "${AGENTIC_DATASET:-}" ]]; then
        printf '%s' "$AGENTIC_DATASET"
        return 0
    fi
    local found
    found=$(find "$root" -name dataset.jsonl 2>/dev/null | head -1)
    if [[ -n "$found" ]]; then
        printf '%s' "$found"
        return 0
    fi
    echo "[dataset] synthesizing agentic traces for ctx=$ctx (max-isl=$cap, sessions=$agentic_sessions)" >&2
    mkdir -p "$root"
    "${AGENTX_BIN:-agentx}" synthesize agentic-code \
        --config "/usr/local/python3.12.15/lib/python3.12/site-packages/aiperf/dataset/agentic_code_gen/datasets/1k_sessions_200k_ctx/manifest.json" \
        --max-isl "$cap" --num-sessions "$agentic_sessions" --output "$root" >&2 \
        || { printf ''; return 1; }
    find "$root" -name dataset.jsonl 2>/dev/null | head -1
}

run_extras() { # <mode> <steps> <ctx> <bs-list>
    local mode=$1 steps=$2 ctx=$3 bss=$4 base="$run_root/$mode/mtp${steps}"
    local bs
    [[ -n "$extra_list" ]] || return 0
    if (( dry_run )); then
        for what in $extra_list; do
            case $what in
            quality) if [[ "$quality_scope" == "group" ]]; then
                         echo "  [extra] $mode mtp=$steps quality ctx=$ctx -> $base/ctx$ctx/quality"
                     elif [[ "$ctx" == "$quality_ctx" ]]; then
                         echo "  [extra] $mode mtp=$steps quality ctx=$ctx -> $base/quality"
                     fi ;;
            agentx) if (( ctx < agentx_min_ctx )); then
                        echo "  [skip] $mode mtp=$steps agentx: ctx=$ctx < ${agentx_min_ctx}"
                    else
                        for bs in $bss; do
                            [[ " $agentx_bs " == *" $bs "* ]] || continue
                            echo "  [extra] $mode mtp=$steps bs=$bs agentx -> $base/bs$bs/agentx"
                        done
                    fi ;;
            agentic) echo "  [extra] $mode mtp=$steps agentic (max-isl=$((ctx - 2048))) -> $base/bs<BS>/agentic" ;;
            *)      echo "  [extra] $mode mtp=$steps $what -> $base" ;;
            esac
        done
        return 0
    fi
    curl -sf -m 2 "$url/health" >/dev/null 2>&1 \
        || { echo "[skip] extras for $mode mtp=$steps: server down" >&2; return 1; }
    # decode: one point per group (the group's BS is the client concurrency).
    if [[ " $extra_list " == *" decode "* ]]; then
        PERF_EXTRA_INPUTS="temperature:0 top_k:1" bash "$HERE/bench_perf.sh" \
            --mode "$mode" --scenario synthetic --tag decode_isl${DECODE_ISL}_osl${DECODE_OSL} \
            --isl "$DECODE_ISL" --osl "$DECODE_OSL" --requests "$DECODE_REQUEST_COUNT" \
            --out "$base/perf/decode_isl${DECODE_ISL}_osl${DECODE_OSL}" >/dev/null 2>&1 \
            && echo "  [ok] $mode mtp=$steps decode" \
            || { echo "  [fail] $mode mtp=$steps decode" >&2; failed=$((failed + 1)); }
    fi
    # quality: model output does not depend on client concurrency, so once per
    # (mode, MTP) on the BS=1 server is enough; --quality-requests keeps it short.
    if [[ " $extra_list " == *" quality "* ]]; then
        local qout=""
        if [[ "$quality_scope" == "group" ]]; then
            qout="$base/ctx${ctx}/quality"
        elif [[ "$ctx" == "$quality_ctx" ]]; then
            qout="$base/quality"
        fi
        if [[ -n "$qout" ]]; then
            bash "$HERE/bench_quality.sh" --mode "$mode" --url "$url" \
                --requests "$quality_requests" --out "$qout" >/dev/null 2>&1 \
                && echo "  [ok] $mode mtp=$steps quality ctx=$ctx (${quality_requests} 题)" \
                || { echo "  [fail] $mode mtp=$steps quality ctx=$ctx" >&2; failed=$((failed + 1)); }
        fi
    fi
    # agentic: synthesized multi-turn coding traces, length capped per tier.
    if [[ " $extra_list " == *" agentic "* ]]; then
        local cap=$((ctx - 2048)) ds
        ds=$(agentic_dataset "$ctx" "$cap")
        if [[ -z "$ds" ]]; then
            echo "  [skip] $mode mtp=$steps agentic: dataset unavailable" >&2
        else
            for bs in $bss; do
                [[ " $agentx_bs " == *" $bs "* ]] || continue
                AGENTIC_DATASET=$ds AGENTIC_DURATION=$agentic_duration \
                    PERF_EXTRA_INPUTS="temperature:0 top_k:1" bash "$HERE/bench_perf.sh" \
                    --mode "$mode" --scenario agentic --tag agentic --concurrency "$bs" \
                    --duration "$agentic_duration" --out "$base/bs$bs/agentic" >/dev/null 2>&1 \
                    && echo "  [ok] $mode mtp=$steps bs=$bs agentic" \
                    || { echo "  [fail] $mode mtp=$steps bs=$bs agentic" >&2; failed=$((failed + 1)); }
            done
        fi
    fi

    # agentx: real traces under each selected BS, not just the BS=1 lane.
    if [[ " $extra_list " == *" agentx "* ]]; then
        if (( ctx < agentx_min_ctx )); then
            echo "  [skip] $mode mtp=$steps agentx: ctx=$ctx < ${agentx_min_ctx} (traces filtered out)" >&2
        else
            for bs in $bss; do
                [[ " $agentx_bs " == *" $bs "* ]] || continue
                AGENTX_MAX_CONTEXT=$((ctx - 2048)) PERF_EXTRA_INPUTS="temperature:0 top_k:1" \
                    bash "$HERE/bench_perf.sh" \
                    --mode "$mode" --scenario agentx --tag agentx --concurrency "$bs" \
                    --out "$base/bs$bs/agentx" >/dev/null 2>&1 \
                    && echo "  [ok] $mode mtp=$steps bs=$bs agentx" \
                    || { echo "  [fail] $mode mtp=$steps bs=$bs agentx" >&2; failed=$((failed + 1)); }
            done
        fi
    fi
    return 0
}

launches=0 ran=0 skipped=0 failed=0
serve_dir=""


# ---- capacity check: does each (ctx, MEM, MTP) actually hold the top point? ---
if (( mem_check )) && selected_mode "$mem_check_mode"; then
    IFS=',' read -r -a mem_arr <<<"$mem_list"
    IFS=',' read -r -a mem_steps <<<"$mem_check_mtp"
    for ctx in "${CTXS[@]}"; do
        top=$((ctx - osl - 1024))
        for mem in "${mem_arr[@]}"; do
            for st in "${mem_steps[@]}"; do
                dir="$run_root/$mem_check_mode/bs1/mtp${st}"
                out="$dir/sweep_isl${top}_osl${osl}"
                serve_dir="$run_root/serve/memcheck_${ctx}_mem${mem}_mtp${st}"
                if [[ -f "$out/profile_export_aiperf.json" ]] && (( !force )); then
                    skipped=$((skipped + 1))
                    echo "  [skip] mem-check ctx=$ctx mem=$mem mtp=$st"
                    continue
                fi
                if (( dry_run )); then
                    echo "[memcheck] STEPS=$st MEM=$mem CONTEXT_LENGTH=$ctx bash serve.sh start $mem_check_mode --run-dir $serve_dir"
                    echo "  bench_perf --mode $mem_check_mode --mtp $st --isl $top --osl ${osl} --requests 2 --out $out"
                    launches=$((launches + 1))
                    ran=$((ran + 1))
                    continue
                fi
                if ! STEPS=$st MEM=$mem CONTEXT_LENGTH=$ctx timeout "${START_TIMEOUT:-1800}" \
                    bash "$HERE/serve.sh" start "$mem_check_mode" --run-dir "$serve_dir" >/dev/null 2>&1; then
                    echo "[fail] mem-check launch ctx=$ctx mem=$mem mtp=$st" >&2
                    printf '%s,%s,%s,%s,%s,%s,%s,2,launch_failed,-,%s\n' \
                        "$mem_check_mode" 1 "$ctx" "$mem" "$st" "$top" "$osl" "$serve_dir" >>"$manifest"
                    failed=$((failed + 1))
                    continue
                fi
                serving=1
                launches=$((launches + 1))
                st_ok=0
                if PERF_EXTRA_INPUTS="temperature:0 top_k:1" bash "$HERE/bench_perf.sh" \
                    --mode "$mem_check_mode" --scenario synthetic --isl "$top" --osl "$osl" \
                    --requests 2 --out "$out" >/dev/null 2>&1; then
                    st_ok=1; ran=$((ran + 1)); echo "  [ok] mem-check ctx=$ctx mem=$mem mtp=$st"
                else
                    failed=$((failed + 1)); echo "  [fail] mem-check ctx=$ctx mem=$mem mtp=$st" >&2
                fi
                printf '%s,%s,%s,%s,%s,%s,%s,2,%s,%s,%s\n' \
                    "$mem_check_mode" 1 "$ctx" "$mem" "$st" "$top" "$osl" \
                    "$( (( st_ok )) && echo ok || echo failed )" "$out" "$serve_dir" >>"$manifest"
                stop_server
            done
        done
    done
fi

for gi in "${!CTXS[@]}"; do
    ctx=${CTXS[$gi]}
    mem=${MEMS[$gi]}
    bss=()
    for b in ${BSS[$gi]}; do selected_bs "$b" && bss+=("$b"); done
    (( ${#bss[@]} )) || continue

    # MK builds a graph per batch shape, so every group can run every mode.
    modes=("${ALL_MODES[@]}")
    group_max_bs=0
    for b in "${bss[@]}"; do (( b > group_max_bs )) && group_max_bs=$b; done
    graph_bs=$(graph_bs_list "$group_max_bs" "$graph_bs_mode")
    run_modes=()
    for m in "${modes[@]}"; do selected_mode "$m" && run_modes+=("$m"); done
    (( ${#run_modes[@]} )) || continue

    if ! isl_csv=$(sweep_points "$ctx"); then
        continue
    fi
    IFS=, read -r -a isl_arr <<<"$isl_csv"
    echo "[group] ctx=$ctx mem=$mem bs=${bss[*]} points=${#isl_arr[@]} mtp=${steps_arr[*]} modes=${run_modes[*]}"

    for steps in "${steps_arr[@]}"; do
    for mode in "${run_modes[@]}"; do
        serve_dir="$run_root/serve/${ctx}_mtp${steps}_${mode}"
        # A finished block leaves a marker; relaunching it just to skip every
        # point costs a full server start plus the quality run.
        if [[ -f "$run_root/$mode/mtp$steps/ctx$ctx/.done" ]] && (( !force )); then
            echo "[skip] block $mode mtp=$steps ctx=$ctx already complete"
            skipped=$((skipped + 1))
            continue
        fi
        if (( dry_run )); then
            echo "[launch] STEPS=$steps MEM=$mem CONTEXT_LENGTH=$ctx MAX_RUNNING_REQUESTS=$group_max_bs CUDA_GRAPH_BS=$graph_bs bash serve.sh start $mode --run-dir $serve_dir"
            launches=$((launches + 1))
        else
            echo "[launch] mode=$mode ctx=$ctx mem=$mem"
            launched=0
            for attempt in $(seq 0 "$launch_retries"); do
                if STEPS=$steps MEM=$mem CONTEXT_LENGTH=$ctx \
                    MAX_RUNNING_REQUESTS=$group_max_bs CUDA_GRAPH_BS=$graph_bs \
                    timeout "${START_TIMEOUT:-1800}" \
                    bash "$HERE/serve.sh" start "$mode" --run-dir "$serve_dir"; then
                    launched=1
                    break
                fi
                reason="launch failed"
                grep -q "OutOfMemory" "$serve_dir/logs/server.log" 2>/dev/null && reason="NPU OOM (card race)"
                if (( attempt < launch_retries )); then
                    echo "[retry] $mode ctx=$ctx steps=$steps: $reason, attempt $((attempt + 1))/$((launch_retries + 1))" >&2
                    bash "$HERE/serve.sh" stop --run-dir "$serve_dir" >/dev/null 2>&1 || true
                    sleep 30
                else
                    echo "[fail] launch mode=$mode ctx=$ctx: $reason (or timed out after ${START_TIMEOUT:-1800}s)" >&2
                fi
            done
            if (( ! launched )); then
                for bs in "${bss[@]}"; do
                    printf '%s,%s,%s,%s,%s,-,%s,-,launch_failed,-,%s\n' \
                        "$mode" "$bs" "$ctx" "$mem" "$steps" "$osl" "$serve_dir" >>"$manifest"
                done
                failed=$((failed + ${#bss[@]}))
                continue
            fi
            serving=1
            launches=$((launches + 1))
            healthy=0
            for _ in $(seq 1 60); do
                curl -sf -m 2 "$url/health" >/dev/null 2>&1 && { healthy=1; break; }
                sleep 2
            done
            if (( !healthy )); then
                echo "[fail] $url/health not ready, skip mode=$mode ctx=$ctx" >&2
                for bs in "${bss[@]}"; do
                    printf '%s,%s,%s,%s,%s,-,%s,-,unhealthy,-,%s\n' \
                        "$mode" "$bs" "$ctx" "$mem" "$steps" "$osl" "$serve_dir" >>"$manifest"
                done
                failed=$((failed + ${#bss[@]}))
                stop_server
                continue
            fi
        fi

        block_down=0
        block_failed=0
        IFS=',' read -r -a osl_arr <<<"$osl_list"
        extra_128=0
        if [[ ",$osl_list," != *",128,"* ]]; then
            osl_arr+=("128")
            extra_128=1
        fi
        for bs in "${bss[@]}"; do
            # One wave: request count equals concurrency, so a finished request
            # is not replaced by a new prefill while peers are still decoding.
            # Spec disables mixed chunk and prefers prefill, so that replacement
            # inflates ITL and the late request's TTFT. BS=1 is serial; keep 4
            # requests there for samples. Add samples by repeating the wave or
            # raising OSL, not by setting request-count above concurrency.
            req=$bs
            (( bs <= 1 )) && req=4
            for osl in "${osl_arr[@]}"; do
            isl_run=("${isl_arr[@]}")
            if (( extra_128 )) && [[ "$osl" == "128" ]]; then
                isl_run=()
                for isl in "${isl_arr[@]}"; do
                    [[ "$isl" == "1024" ]] && isl_run=("1024")
                done
            elif [[ "$osl_scope" == "longest" && "$osl" != "${osl_arr[0]}" ]]; then
                # Only the longest ISL this OSL still fits, per group.
                longest=""
                for isl in "${isl_arr[@]}"; do
                    (( isl + osl + 128 <= ctx )) && longest=$isl
                done
                isl_run=()
                [[ -n "$longest" ]] && isl_run=("$longest")
            fi
            for isl in "${isl_run[@]}"; do
                if (( isl + osl + 128 > ctx )); then
                    continue
                fi
                out="$run_root/$mode/bs${bs}/mtp${steps}/sweep_isl${isl}_osl${osl}"
                if [[ -f "$out/profile_export_aiperf.json" ]] && (( !force )); then
                    skipped=$((skipped + 1))
                    echo "  [skip] $mode mtp=$steps bs=$bs isl=$isl"
                    continue
                fi
                if (( dry_run )); then
                    echo "  bench_perf --mode $mode --mtp $steps --isl $isl --osl $osl --requests $req --concurrency $bs --out $out"
                    ran=$((ran + 1))
                    continue
                fi
                # A dead server must not burn the wait-for-model timeout on every
                # remaining point: record them and move to the next (steps, mode).
                if (( block_down )) || ! curl -sf -m 2 "$url/health" >/dev/null 2>&1; then
                    if (( !block_down )); then
                        block_down=1
                        echo "[fail] server down, skipping the rest of mode=$mode mtp=$steps ctx=$ctx" >&2
                    fi
                    printf '%s,%s,%s,%s,%s,%s,%s,%s,server_down,-,%s\n' \
                        "$mode" "$bs" "$ctx" "$mem" "$steps" "$isl" "$osl" "$req" "$serve_dir" >>"$manifest"
                    failed=$((failed + 1))
                    continue
                fi
                if PERF_EXTRA_INPUTS="temperature:0 top_k:1" \
                    bash "$HERE/bench_perf.sh" --mode "$mode" --scenario synthetic \
                        --isl "$isl" --osl "$osl" --requests "$req" --concurrency "$bs" \
                        --out "$out" >/dev/null 2>&1; then
                    st=ok
                    ran=$((ran + 1))
                    echo "  [ok] $mode mtp=$steps bs=$bs isl=$isl"
                else
                    st=failed
                    failed=$((failed + 1))
                    block_failed=1
                    echo "  [fail] $mode mtp=$steps bs=$bs isl=$isl (log: $out/run.log)" >&2
                fi
                printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
                    "$mode" "$bs" "$ctx" "$mem" "$steps" "$isl" "$osl" "$req" "$st" "$out" "$serve_dir" >>"$manifest"
            done
            done
        done
        run_extras "$mode" "$steps" "$ctx" "${bss[*]}"
        if (( !block_failed )); then
            mkdir -p "$run_root/$mode/mtp$steps/ctx$ctx" 2>/dev/null || true
            : >"$run_root/$mode/mtp$steps/ctx$ctx/.done" 2>/dev/null || true
        fi
        # One server covers every selected BS in this ctx group, so the summary
        # belongs to the group, not to a single MTP directory shared by all groups.
        bs_tag=$(IFS=_; echo "${bss[*]}")
        block_dir="$run_root/$mode/mtp$steps/ctx$ctx/bs${bs_tag}"
        if [[ "$mode" == mega* && -f "$serve_dir/logs/server.log" ]]; then
            mkdir -p "$block_dir"
            grep -oE "dispatch=[a-z_]+" "$serve_dir/logs/server.log" 2>/dev/null |
                sort | uniq -c >"$block_dir/mk_dispatch.txt"
            if [[ -s "$block_dir/mk_dispatch.txt" ]] && ! grep -q "replay_" "$block_dir/mk_dispatch.txt"; then
                echo "  [warn] $mode mtp=$steps ctx=$ctx bs=${bss[*]}: no MK replay (host fallback?) see $block_dir/mk_dispatch.txt" >&2
            fi
        fi
        stop_server
    done
    done
done

echo
echo "done: launches=$launches ran=$ran skipped=$skipped failed=$failed"
echo "manifest: $manifest"
(( failed == 0 )) || exit 1
