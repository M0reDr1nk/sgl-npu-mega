#!/usr/bin/env bash
# Run the megakernel comparison matrix: one launch mode at a time, same workload.
#
#   run_suite.sh [options]
#
#   --modes "a,b,c"     launch.sh modes (default: CORE_MODES =
#                       sglang_spec,mega_spec_fused_draft; "all" = every mode,
#                       always full)
#   --tests "perf,accuracy"   which phases to run (default both)
#   --scenarios "sweep,decode"  perf points (default sweep,decode;
#                       "all" = sweep,short,long,decode,agentx,agentic)
#   --run-dir DIR       results directory (default results/<timestamp>)
#   --attach URL        benchmark an already-running server; no launch/stop
#   --mode-label NAME   label for --attach (default attached)
#   --baseline-mode M   reference mode for deltas (default sglang_spec)
#   --full              run the full selected tests for every listed mode
#                       (by default only the core modes get the full tests;
#                        others get a quick subset: short perf + accuracy)
#   --no-stop           leave the last server running
#   --dry-run           print the plan without launching
#
# Exit status: 0 when every requested phase succeeded, 1 otherwise.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib/common.sh
source "$HERE/lib/common.sh"
load_config

ALL_MODES="sglang_nospec sglang_spec mega_nospec mega_spec_sglang_draft mega_spec_fused_draft mega_spec_no_fuse_draft"
modes="${CORE_MODES:-sglang_spec,mega_spec_fused_draft}"
modes_all=0
full=0
tests="perf,accuracy"
scenarios="sweep,decode"
run_dir=""
attach_url=""
mode_label="attached"
baseline_mode="sglang_spec"
no_stop=0
dry_run=0
HOST_URL=""

while (( $# )); do
    case "$1" in
    --modes) modes=$2; shift 2 ;;
    --tests) tests=$2; shift 2 ;;
    --scenarios) scenarios=$2; shift 2 ;;
    --run-dir) run_dir=$2; shift 2 ;;
    --attach) attach_url=$2; shift 2 ;;
    --mode-label) mode_label=$2; shift 2 ;;
    --baseline-mode) baseline_mode=$2; shift 2 ;;
    --no-stop) no_stop=1; shift ;;
    --full) full=1; shift ;;
    --dry-run) dry_run=1; shift ;;
    -h | --help) sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
    esac
done

if [[ "$modes" == all ]]; then
    modes_all=1
    modes=$(printf '%s' "$ALL_MODES" | tr ' ' ',')
fi
[[ "$scenarios" == all ]] && scenarios="sweep,short,long,decode,agentx,agentic"
[[ -n "$run_dir" ]] || run_dir="$RESULTS_ROOT/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run_dir"
IFS=',' read -r -a mode_list <<<"$modes"
IFS=',' read -r -a test_list <<<"$tests"
IFS=',' read -r -a scenario_list <<<"$scenarios"

DRY_ARG=()
(( dry_run )) && DRY_ARG=(--dry-run)

has_test() { local t; IFS=',' read -r -a _list <<<"$1"; for t in "${_list[@]}"; do [[ "$t" == "$2" ]] && return 0; done; return 1; }
is_core_mode() { local m; IFS=',' read -r -a _core <<<"${CORE_MODES:-}"; for m in "${_core[@]}"; do [[ "$m" == "$1" ]] && return 0; done; return 1; }
mode_full() { [[ -n "$attach_url" ]] && return 0; (( full )) || (( modes_all )) || is_core_mode "$1"; }
want_test() { has_test "$tests" "$1"; }
want_mode() { [[ -n "$attach_url" ]] && return 0; local m; for m in "${mode_list[@]}"; do [[ "$m" == "$1" ]] && return 0; done; return 1; }

if [[ -n "$attach_url" ]]; then
    modes="$mode_label"
    mode_list=("$mode_label")
    HOST_URL=$attach_url
    log "attach mode: $attach_url as '$mode_label'; no server is started or stopped"
fi

suite_json() {
    RUN_DIR="$run_dir" MODES="$modes" TESTS="$tests" SCENARIOS="$scenarios" \
    BASELINE="$baseline_mode" ATTACH="$attach_url" \
    CORE_MODES_ENV="${CORE_MODES:-}" ALL_REQ="$modes_all" FULL_REQ="$full" \
    "$PYTHON" - "$run_dir/suite.json" <<'PY'
import json, os, sys, datetime
doc = {
    "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "modes": os.environ["MODES"].split(","),
    "tests": os.environ["TESTS"].split(","),
    "scenarios": os.environ["SCENARIOS"].split(","),
    "baseline_mode": os.environ["BASELINE"],
    "attach_url": os.environ["ATTACH"] or None,
    "core_modes": os.environ["CORE_MODES_ENV"].split(","),
    "all_requested": os.environ["ALL_REQ"] == "1",
    "full_requested": os.environ["FULL_REQ"] == "1",
    "model": os.environ.get("MODEL"),
    "steps": os.environ.get("STEPS"),
    "concurrency": os.environ.get("CONCURRENCY"),
    "extra_launch_args": os.environ.get("EXTRA_LAUNCH_ARGS", ""),
}
with open(sys.argv[1], "w") as f:
    json.dump(doc, f, indent=2)
    f.write("\n")
PY
}
export MODEL STEPS CONCURRENCY EXTRA_LAUNCH_ARGS
suite_json

FAILED=0

# Whatever happens — clean finish, failed mode, Ctrl-C — the artifacts already
# on disk are turned into report.md exactly once.
_finalized=0
finalize_rerun() {
    (( _finalized )) && return 0
    _finalized=1
    [[ -n "${run_dir:-}" && -d "$run_dir" ]] || return 0
    [[ -z "${attach_url:-}" ]] || return 0
    "$PYTHON" "$HERE/report.py" --run-dir "$run_dir" --baseline-mode "$baseline_mode" >/dev/null 2>&1 || true
    [[ -f "$run_dir/report.md" ]] && log "report: $run_dir/report.md"
}
trap finalize_rerun EXIT
trap 'exit 130' INT TERM

server_up() {
    curl -sf -m 2 "${HOST_URL:-http://${HOST:-127.0.0.1}:${PORT:-18333}}/health" >/dev/null 2>&1
}

run_perf() { # <mode> <mode_dir> <scenarios>
    local mode=$1 dir=$2
    local sc tag sc_list
    IFS=',' read -r -a sc_list <<<"$3"
    for sc in "${sc_list[@]}"; do
        # A dead server would otherwise spend the client's model timeout on
        # every remaining point; record the skip and move on to the next mode.
        if (( ! dry_run )) && ! server_up; then
            log "server is down, skipping perf scenario=$sc for $mode"
            echo "perf $sc skipped: server down" >>"$dir/FAILED"
            FAILED=1
            return 1
        fi
        case "$sc" in
        short)
            tag="short_isl${ISL}_osl${OSL}"
            bash "$HERE/bench_perf.sh" --mode "$mode" --scenario synthetic \
                --isl "$ISL" --osl "$OSL" --requests "$REQUEST_COUNT" \
                --tag "$tag" --out "$dir/perf/$tag" \
                ${HOST_URL:+--url "$HOST_URL"} ${DRY_ARG[@]+"${DRY_ARG[@]}"}
            ;;
        long)
            tag="long_isl${LONG_ISL}_osl${LONG_OSL}"
            bash "$HERE/bench_perf.sh" --mode "$mode" --scenario synthetic \
                --isl "$LONG_ISL" --osl "$LONG_OSL" --requests "$LONG_REQUEST_COUNT" \
                --tag "$tag" --out "$dir/perf/$tag" \
                ${HOST_URL:+--url "$HOST_URL"} ${DRY_ARG[@]+"${DRY_ARG[@]}"}
            ;;
        sweep)
            local isl tag
            IFS=',' read -r -a sweep_isl <<<"$PERF_SWEEP_ISL"
            for isl in "${sweep_isl[@]}"; do
                if (( ! dry_run )) && ! server_up; then
                    log "server is down, skipping sweep isl=$isl for $mode"
                    echo "perf sweep isl=$isl skipped: server down" >>"$dir/FAILED"
                    FAILED=1
                    continue
                fi
                tag="sweep_isl${isl}_osl${PERF_SWEEP_OSL}"
                bash "$HERE/bench_perf.sh" --mode "$mode" --scenario synthetic \
                    --isl "$isl" --osl "$PERF_SWEEP_OSL" --requests "$SWEEP_REQUESTS" \
                    --tag "$tag" --out "$dir/perf/$tag" \
                    ${HOST_URL:+--url "$HOST_URL"} ${DRY_ARG[@]+"${DRY_ARG[@]}"}
                local rc_point=$?
                if (( rc_point != 0 )); then
                    log "sweep point isl=$isl failed for $mode (exit $rc_point)"
                    echo "perf sweep isl=$isl rc=$rc_point" >>"$dir/FAILED"
                    FAILED=1
                fi
                # 1K ISL with 1K OSL is already a >1K workload; add a 1K/128
                # point so the short-length tier keeps its nominal total length.
                if (( isl == 1024 )) && [[ "$PERF_SWEEP_OSL" != "128" ]]; then
                    local extra_tag="sweep_isl1024_osl128"
                    bash "$HERE/bench_perf.sh" --mode "$mode" --scenario synthetic \
                        --isl 1024 --osl 128 --requests "$SWEEP_REQUESTS" \
                        --tag "$extra_tag" --out "$dir/perf/$extra_tag" \
                        ${HOST_URL:+--url "$HOST_URL"} ${DRY_ARG[@]+"${DRY_ARG[@]}"}
                    local rc_extra=$?
                    if (( rc_extra != 0 )); then
                        log "sweep point isl=1024 osl=128 failed for $mode (exit $rc_extra)"
                        echo "perf sweep isl=1024 osl=128 rc=$rc_extra" >>"$dir/FAILED"
                        FAILED=1
                    fi
                fi
            done
            rc=0
            ;;
        decode)
            tag="decode_isl${DECODE_ISL}_osl${DECODE_OSL}"
            bash "$HERE/bench_perf.sh" --mode "$mode" --scenario synthetic \
                --isl "$DECODE_ISL" --osl "$DECODE_OSL" --requests "$DECODE_REQUEST_COUNT" \
                --tag "$tag" --out "$dir/perf/$tag" \
                ${HOST_URL:+--url "$HOST_URL"} ${DRY_ARG[@]+"${DRY_ARG[@]}"}
            ;;
        agentx)
            bash "$HERE/bench_perf.sh" --mode "$mode" --scenario agentx \
                --tag agentx --out "$dir/perf/agentx" \
                ${HOST_URL:+--url "$HOST_URL"} ${DRY_ARG[@]+"${DRY_ARG[@]}"}
            ;;
        agentic)
            bash "$HERE/bench_perf.sh" --mode "$mode" --scenario agentic \
                --tag agentic --out "$dir/perf/agentic" \
                ${HOST_URL:+--url "$HOST_URL"} ${DRY_ARG[@]+"${DRY_ARG[@]}"}
            ;;
        *) log "unknown scenario: $sc"; return 1 ;;
        esac
        local rc=$?
        if (( rc != 0 )); then
            log "perf point $sc failed for $mode (exit $rc)"
            echo "perf $sc rc=$rc" >>"$dir/FAILED"
            FAILED=1
        fi
    done
}

run_accuracy() { # <mode> <mode_dir>
    if (( ! dry_run )) && ! server_up; then
        log "server is down, skipping accuracy for $1"
        echo "accuracy skipped: server down" >>"$2/FAILED"
        FAILED=1
        return 1
    fi
    local mode=$1 dir=$2
    local url=${HOST_URL:-$(server_url)}
    local prompt_path="$ACC_PROMPTS"
    [[ "$prompt_path" != /* ]] && prompt_path="$HERE/$prompt_path"
    local args=(--url "$url" --model "$SERVED_MODEL_NAME" --tag "$mode"
        --prompts "$prompt_path"
        --max-new-tokens "$ACC_MAX_NEW_TOKENS" --endpoint "${ACC_ENDPOINT:-generate}" \
        --out "$dir/accuracy.json")
    if (( dry_run )); then
        log "DRY-RUN: $PYTHON bench_accuracy.py ${args[*]}"
        return 0
    fi
    "$PYTHON" "$HERE/bench_accuracy.py" "${args[@]}"
    local rc=$?
    (( rc != 0 )) && { echo "accuracy rc=$rc" >>"$dir/FAILED"; FAILED=1; }
    return 0
}

run_quality() { # <mode> <mode_dir>
    if (( ! dry_run )) && ! server_up; then
        log "server is down, skipping quality for $1"
        echo "quality skipped: server down" >>"$2/FAILED"
        FAILED=1
        return 1
    fi
    local mode=$1 dir=$2
    local args=(--mode "$mode" --out "$dir/quality"
        --benchmark "$QUALITY_BENCHMARK" --tasks "$QUALITY_TASKS"
        --n-shots "$QUALITY_N_SHOTS" --requests "$QUALITY_MAX_PROBLEMS")
    [[ -n "$HOST_URL" ]] && args+=(--url "$HOST_URL")
    if (( dry_run )); then
        bash "$HERE/bench_quality.sh" "${args[@]}" --dry-run
        return 0
    fi
    bash "$HERE/bench_quality.sh" "${args[@]}"
    local rc=$?
    (( rc != 0 )) && { echo "quality rc=$rc" >>"$dir/FAILED"; FAILED=1; }
    return 0
}

for mode in "${mode_list[@]}"; do
    dir="$run_dir/$mode"
    mkdir -p "$dir"
    if [[ -n "$attach_url" && ! -f "$dir/server.json" ]]; then
        "$PYTHON" - "$dir/server.json" "$mode" "$attach_url" <<'PY'
import datetime, json, sys
with open(sys.argv[1], "w") as f:
    json.dump({
        "mode": sys.argv[2],
        "resolved": "attached",
        "status": "attached",
        "url": sys.argv[3],
        "started_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }, f, indent=2)
    f.write("\n")
PY
    fi
    log "=== mode $mode ==="
    if [[ -z "$attach_url" ]]; then
        if (( dry_run )); then
            cfg=$(resolve_mode "$mode") && log "DRY-RUN start $mode: $cfg"
        else
            bash "$HERE/serve.sh" start "$mode" --run-dir "$dir"
            rc=$?
            if (( rc != 0 )); then
                log "mode $mode did not come up (exit $rc); skipping"
                echo "server start rc=$rc" >"$dir/FAILED"
                FAILED=1
                continue
            fi
        fi
    fi

    mode_tests="$tests"
    mode_scenarios="$scenarios"
    if ! mode_full "$mode"; then
        mode_scenarios="short"
        mode_tests=""
        has_test "$tests" perf && mode_tests="perf"
        has_test "$tests" accuracy && mode_tests="${mode_tests:+$mode_tests,}accuracy"
        [[ -z "$mode_tests" ]] && mode_tests="perf"
        log "mode $mode: quick subset (scenarios=$mode_scenarios tests=$mode_tests)"
    fi
    has_test "$mode_tests" perf && run_perf "$mode" "$dir" "$mode_scenarios"
    has_test "$mode_tests" accuracy && run_accuracy "$mode" "$dir"
    has_test "$mode_tests" quality && run_quality "$mode" "$dir"

    if [[ -z "$attach_url" && "$mode" == mega* && -f "$dir/logs/server.log" ]]; then
        if mk_dispatch_summary "$dir/logs/server.log" "$dir/mk_dispatch.txt"; then
            log "MK dispatch: $(tr '\n' ' ' <"$dir/mk_dispatch.txt")"
        else
            log "WARNING: no 'Ascend MK dispatch' line for $mode; MK may have fallen back to host"
            echo "no MK dispatch marker" >>"$dir/FAILED"
            FAILED=1
        fi
    fi

    if [[ -z "$attach_url" ]] && (( ! no_stop )) && (( ! dry_run )); then
        bash "$HERE/serve.sh" stop --run-dir "$dir" || { FAILED=1; }
    fi
    log "=== mode $mode done ==="
done

if (( ! dry_run )); then
    mkdir -p "$run_dir/accuracy"
    base_file="$run_dir/$baseline_mode/accuracy.json"
    if [[ -f "$base_file" ]]; then
        for mode in "${mode_list[@]}"; do
            [[ "$mode" == "$baseline_mode" ]] && continue
            cand="$run_dir/$mode/accuracy.json"
            [[ -f "$cand" ]] || continue
            "$PYTHON" "$HERE/compare_accuracy.py" \
                --baseline "$base_file" --candidate "$cand" \
                --baseline-tag "$baseline_mode" --candidate-tag "$mode" \
                --out "$run_dir/accuracy" >/dev/null
            mv "$run_dir/accuracy/accuracy_compare.md" \
                "$run_dir/accuracy/${mode}_vs_${baseline_mode}.md"
            mv "$run_dir/accuracy/accuracy_compare.json" \
                "$run_dir/accuracy/${mode}_vs_${baseline_mode}.json"
        done
    else
        log "no baseline accuracy ($base_file); skipping diffs"
    fi
    mkdir -p "$run_dir/quality"
    base_q="$run_dir/$baseline_mode/quality/accuracy_export.jsonl"
    if [[ -f "$base_q" ]]; then
        for mode in "${mode_list[@]}"; do
            [[ "$mode" == "$baseline_mode" ]] && continue
            cand_q="$run_dir/$mode/quality/accuracy_export.jsonl"
            [[ -f "$cand_q" ]] || continue
            "$PYTHON" "$HERE/compare_quality.py" \
                --baseline "$base_q" --candidate "$cand_q" \
                --baseline-tag "$baseline_mode" --candidate-tag "$mode" \
                --out "$run_dir/quality" >/dev/null
            mv "$run_dir/quality/quality_compare.md" \
                "$run_dir/quality/${mode}_vs_${baseline_mode}.md"
            mv "$run_dir/quality/quality_compare.json" \
                "$run_dir/quality/${mode}_vs_${baseline_mode}.json"
        done
    fi
    finalize_rerun
fi

(( FAILED )) && exit 1
exit 0
