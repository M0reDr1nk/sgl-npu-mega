#!/usr/bin/env bash
# Verify the MIX-child gate: BS=4 target verify must now build MK sessions.
#
#   validate_mix_gate.sh [--out DIR] [--wheel PATH] [--no-install] [--max-wait HOURS]
#
# Waits for idle NPUs, installs the rebuilt blade wheel, starts
# mega_spec_fused_draft at ctx=65536 / BS=4 / MTP=5, runs one ISL=4096 point,
# then repeats the point on sglang_spec for an accept-length baseline.
#
# Pass criteria:
#   * no "uses the original graph" line in the MK server log;
#   * MK dispatch counters show replay_target_verify > 0;
#   * MK accept length within 0.2 of the sglang baseline.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
AGENTX=$(cd "$HERE/.." && pwd)
# shellcheck source=../lib/common.sh
source "$AGENTX/lib/common.sh"
load_config

wheel=/home/l00586294/mega_oss/megakernel/dist/blade-0.3.1-cp312-cp312-linux_aarch64.whl
sgl_wheel=/home/l00586294/mega_oss/sgl-npu-mega/dist/sgl_npu_mega-0.3.1-py3-none-any.whl
out="$AGENTX/results/mix_gate_validate_$(date +%Y%m%d_%H%M%S)"
install=1
max_wait_h=6
while (( $# )); do
    case "$1" in
    --out) out=$2; shift 2 ;;
    --wheel) wheel=$2; shift 2 ;;
    --no-install) install=0; shift ;;
    --max-wait) max_wait_h=$2; shift 2 ;;
    -h | --help) sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
    esac
done
mkdir -p "$out"
log_file="$out/validate.log"

say() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$log_file"; }

# ---- 1. wait for idle cards ------------------------------------------------
idle_samples=3
interval=60
deadline=$(( $(date +%s) + max_wait_h * 3600 ))
idle=0
say "waiting for idle NPUs (need ${idle_samples} samples under 10% util, up to ${max_wait_h}h)"
while (( $(date +%s) < deadline )); do
    avg=$(npu-smi info 2>/dev/null | awk -F'|' '/ NA / {split($5, a, " "); u=a[1]+0; s+=u; n++} END {if (n) printf "%d", s/n; else print 100}')
    say "avg npu util=${avg:-?}%"
    if [[ "${avg:-100}" -lt 10 ]]; then
        idle=$((idle + 1))
        (( idle >= idle_samples )) && break
    else
        idle=0
    fi
    sleep "$interval"
done
(( idle >= idle_samples )) || { say "cards stayed busy; giving up"; exit 3; }
say "cards idle"

# ---- 2. install the rebuilt blade -----------------------------------------
if (( install )); then
    if [[ ! -f "$wheel" ]]; then
        say "wheel missing: $wheel"
        exit 2
    fi
    for item in "$wheel" "$sgl_wheel"; do
        [[ -f "$item" ]] || { say "wheel missing: $item"; exit 2; }
        say "installing $item"
        pip install --force-reinstall --no-deps "$item" >>"$log_file" 2>&1 || {
            say "wheel install failed: $item"; exit 2; }
    done
fi

ctx=65536
steps=5
mem=0.75
bs=4
graph_bs="1,2,3,4"
isl=4096
osl=1024
requests=8
concurrency=4

start_mode() {
    local mode=$1 dir=$2
    # The neighbour container keeps ~78 GB HBM resident even when idle, so
    # serve.sh's HBM-based gate would never open; our own util gate above is
    # the real admission check. Keep procs=0 in serve.sh but ignore HBM.
    STEPS=$steps MEM=$mem CONTEXT_LENGTH=$ctx MAX_RUNNING_REQUESTS=$bs \
        CUDA_GRAPH_BS=$graph_bs SGLANG_ASCEND_DISPATCH_LOG_EVERY=100 \
        IDLE_HBM_MB=90000 WAIT_CARDS_TIMEOUT=600 LOAD_TIMEOUT=7200 \
        timeout 7200 bash "$AGENTX/serve.sh" start "$mode" --run-dir "$dir" \
        >>"$log_file" 2>&1
}

stop_mode() {
    local dir=$1
    bash "$AGENTX/serve.sh" stop --run-dir "$dir" >>"$log_file" 2>&1 || true
}

run_point() {
    local mode=$1 dir=$2
    bash "$AGENTX/bench_perf.sh" --mode "$mode" --out "$dir" \
        --isl "$isl" --osl "$osl" --requests "$requests" --concurrency "$concurrency" \
        >>"$log_file" 2>&1
}

accept_len() {
    python3 - "$1" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1]) / "profile_export_aiperf.json"
try:
    doc = json.loads(p.read_text())
except Exception:
    print(""); raise SystemExit(0)
print(doc.get("spec_decode_token_weighted_acceptance_length", {}).get("avg", ""))
PY
}

# ---- 3. mega run -----------------------------------------------------------
mk_dir="$out/serve_mega"
mk_started=0
for attempt in 1 2 3; do
    # The neighbour can grab the cards between our idle sample and the launch,
    # which shows up as an unexplained SIGKILL of the launcher; retry.
    n=0
    for _ in 1 2 3; do
        u=$(npu-smi info 2>/dev/null | awk -F'|' '/ NA / {split($5, a, " "); s+=a[1]; n++} END {if (n) printf "%d", s/n; else print 100}')
        if [[ "${u:-100}" -lt 10 ]]; then n=$((n + 1)); else n=0; fi
        (( n >= 2 )) && break
        sleep 30
    done
    if (( n < 2 )); then
        say "cards busy before attempt $attempt; waiting"
        sleep 120
        continue
    fi
    say "starting mega_spec_fused_draft ctx=$ctx bs=$bs mtp=$steps (attempt $attempt)"
    if start_mode mega_spec_fused_draft "$mk_dir"; then
        mk_started=1
        break
    fi
    say "MK server failed to start (attempt $attempt)"
    tail -5 "$mk_dir/logs/server.log" 2>/dev/null | tee -a "$log_file"
    stop_mode "$mk_dir"
    sleep 60
done
if (( ! mk_started )); then
    say "MK server failed to start after retries"
    exit 4
fi
say "MK ready; running isl=$isl osl=$osl concurrency=$concurrency"
run_point mega_spec_fused_draft "$out/mk_isl$isl"
mk_accept=$(accept_len "$out/mk_isl$isl")
say "MK accept=${mk_accept:-?}"

grep -q "Unverified MIX child" "$mk_dir/logs/server.log" && say "WARN: MIX gate still rejecting"
fallback=$(grep -c "uses the original graph" "$mk_dir/logs/server.log" 2>/dev/null || true)
# hit() logs each route once per rank; the periodic counter line only appears
# every N dispatches, which a single short point may never reach.
replay_hits=$(grep -cE "dispatch=replay_target_verify(_short)? " "$mk_dir/logs/server.log" 2>/dev/null || true)
replay_counts=$(grep -oE "Ascend MK dispatch counts.*" "$mk_dir/logs/server.log" 2>/dev/null | tail -1)
say "fallback_lines=${fallback:-0} replay_hits=${replay_hits:-0} counters=${replay_counts:-none}"
stop_mode "$mk_dir"

# ---- 4. baseline -----------------------------------------------------------
base_dir="$out/serve_sglang"
say "starting sglang_spec baseline"
if start_mode sglang_spec "$base_dir" || { sleep 30; start_mode sglang_spec "$base_dir"; }; then
    run_point sglang_spec "$out/base_isl$isl"
    base_accept=$(accept_len "$out/base_isl$isl")
    say "baseline accept=${base_accept:-?}"
    stop_mode "$base_dir"
else
    base_accept=""
    say "baseline failed to start"
fi

# ---- 5. verdict ------------------------------------------------------------
verdict=FAIL
reason=""
if [[ "${fallback:-0}" -ne 0 ]]; then
    reason="MK log still has ${fallback} fallback line(s)"
elif [[ "${replay_hits:-0}" -eq 0 ]]; then
    reason="no replay_target_verify route in MK log"
elif [[ -n "$mk_accept" && -n "$base_accept" ]]; then
    delta=$(python3 -c "print(f'{float('$mk_accept')-float('$base_accept'):.3f}')" 2>/dev/null || echo "")
    if [[ -n "$delta" ]] && python3 -c "import sys; sys.exit(0 if abs(float('$delta'))<=0.2 else 1)"; then
        verdict=PASS
    else
        reason="accept delta ${delta:-?} exceeds 0.2"
    fi
else
    reason="missing accept length"
fi

{
    echo "# MIX gate validation"
    echo
    echo "- when: $(date -u '+%Y-%m-%d %H:%M UTC')"
    echo "- wheels: $wheel ; $sgl_wheel"
    echo "- config: ctx=$ctx steps=$steps mem=$mem bs=$bs graph_bs=$graph_bs"
    echo "- point: isl=$isl osl=$osl requests=$requests concurrency=$concurrency"
    echo "- MK accept: ${mk_accept:-?}"
    echo "- baseline accept: ${base_accept:-?}"
    echo "- fallback lines: ${fallback:-0}"
    echo "- replay route hits: ${replay_hits:-0}"
    echo "- replay counters: ${replay_counts:-none}"
    echo "- verdict: **$verdict** ${reason}"
} > "$out/summary.md"
say "verdict=$verdict ${reason}"
(( verdict == PASS )) && exit 0 || exit 1
