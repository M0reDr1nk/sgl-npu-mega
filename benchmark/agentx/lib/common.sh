#!/usr/bin/env bash
# Shared helpers for the megakernel benchmark suite.
#
# Sourced by serve.sh / run_suite.sh / bench_perf.sh. Call load_config first.

AGENTX_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export AGENTX_ROOT

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

load_config() {
    local cfg="${AGENTX_CONFIG:-$AGENTX_ROOT/config.env}"
    # shellcheck disable=SC1090
    [[ -f "$cfg" ]] && source "$cfg"
    : "${SGL_NPU_MEGA:?set SGL_NPU_MEGA}"
    : "${MODEL:?set MODEL}"
    : "${PYTHON:?set PYTHON}"
    : "${RESULTS_ROOT:=$AGENTX_ROOT/results}"
    mkdir -p "$RESULTS_ROOT"
    export AIPERF_BIN AGENTX_BIN
}

server_url() { printf 'http://%s:%s' "${HOST:-127.0.0.1}" "${PORT:-18333}"; }

# ---- card hygiene -----------------------------------------------------------
# The eight cards are shared with other containers, and a server that is still
# draining keeps ~57 GB per device. Every launch therefore waits for a clean
# device first, after killing only *our* leftovers (cwd under SGL_NPU_MEGA and
# our port) so a neighbour's server is never touched.

_card_devices() {
    local list=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
    local n=0
    local IFS=,
    for _ in $list; do n=$((n + 1)); done
    printf '%s' "$n"
}

_cards_max_hbm() {
    npu-smi info 2>/dev/null | grep -oE '[0-9]+[[:space:]]*/[[:space:]]*98304' |
        awk '{print $1}' | sort -n | tail -1
}

# Only processes that actually hold the device count: a neighbour container's
# 300 MB helper must not block us, while its 50 GB server must.
_cards_proc_count() {
    local n=0 i threshold=${IDLE_PROC_MB:-2048}
    for ((i = 0; i < $(_card_devices); i++)); do
        n=$((n + $(npu-smi info -t proc-mem -i "$i" 2>/dev/null |
            awk -F'Process memory\\(MB\\):' -v t="$threshold" '
                /Process memory\\(MB\\):/ { gsub(/[^0-9]/, "", $2); if (($2 + 0) >= t) c++ }
                END { print c + 0 }')))
    done
    printf '%s' "$n"
}

# PIDs of this workspace's leftover servers: same checkout, same port.
stale_service_pids() {
    local want_cwd=$SGL_NPU_MEGA pid cwd cmd
    for pid in $(pgrep -f '[s]glang[.]launch_server' 2>/dev/null); do
        cwd=$(readlink -f "/proc/$pid/cwd" 2>/dev/null) || continue
        [[ "$cwd" == "$want_cwd" || "$cwd" == "$want_cwd"/* ]] || continue
        cmd=$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null) || continue
        [[ "$cmd" == *"--port $PORT"* ]] || continue
        printf '%s\n' "$pid"
    done
}

kill_stale_services() {
    local pids pid waited
    pids=$(stale_service_pids)
    [[ -n "$pids" ]] || return 0
    log "killing leftover servers of this workspace: $(echo $pids)"
    for pid in $pids; do
        kill -TERM "$pid" 2>/dev/null || true
    done
    waited=0
    while (( waited < ${KILL_GRACE:-60} )); do
        pids=$(stale_service_pids)
        [[ -z "$pids" ]] && return 0
        sleep 2
        waited=$((waited + 2))
    done
    for pid in $pids; do
        kill -KILL "$pid" 2>/dev/null || true
    done
    sleep 3
    [[ -z "$(stale_service_pids)" ]]
}

# wait_cards_idle [timeout_s] -- block until the devices show no process and
# little HBM for IDLE_SAMPLES consecutive samples.
wait_cards_idle() {
    local budget=${1:-${WAIT_CARDS_TIMEOUT:-1800}}
    local hbm_limit=${IDLE_HBM_MB:-12000}
    local need=${IDLE_SAMPLES:-2}
    local deadline=$((SECONDS + budget)) ok=0 h p
    while (( SECONDS < deadline )); do
        h=$(_cards_max_hbm)
        p=$(_cards_proc_count)
        if [[ -n $h ]] && (( h < hbm_limit )) && (( p == 0 )); then
            ok=$((ok + 1))
            (( ok >= need )) && return 0
        else
            ok=0
            log "cards busy: max_hbm=${h:-?}MB procs=$p (waiting up to $((deadline - SECONDS))s)"
        fi
        sleep 5
    done
    return 1
}

server_healthy() {
    curl -sf -m 3 "$(server_url)/health" >/dev/null 2>&1
}

# launch.sh --print-config resolves a mode into its runtime switches. It
# requires MODEL even for printing, so call it only after load_config.
resolve_mode() {
    local line
    line=$(MODEL="$MODEL" bash "$SGL_NPU_MEGA/scripts/launch.sh" --print-config "$1" 2>/dev/null) || return 1
    printf '%s\n' "$line"
}

mode_field() { # <config-line> <field>
    printf '%s\n' "$1" | tr ' ' '\n' | sed -n "s/^$2=//p"
}

# JSON sidecar describing what was actually run. Written once per server start.
write_server_json() { # <run_dir> <mode> <config-line> <pid> <status>
    local run_dir=$1 mode=$2 cfg=$3 pid=$4 status=$5
    local npu_smi=""
    command -v npu-smi >/dev/null 2>&1 && npu_smi=$(npu-smi info 2>/dev/null | tr '\n' ' ')
    RUN_DIR="$run_dir" MODE="$mode" CFG="$cfg" PID="$pid" STATUS="$status" \
    NPU_SMI="$npu_smi" \
    SGL_REV="$(git -C "$SGL_NPU_MEGA" rev-parse --short HEAD 2>/dev/null || true)" \
    SGLANG_REV="$(git -C "${SGLANG_SRC:-$SGL_NPU_MEGA}" rev-parse --short HEAD 2>/dev/null || true)" \
    MK_REV="$(git -C "${MEGAKERNEL_SRC:-$SGL_NPU_MEGA}" rev-parse --short HEAD 2>/dev/null || true)" \
    HOST="${HOST}" PORT="${PORT}" MODEL="${MODEL}" STEPS="${STEPS}" MEM="${MEM}" \
    CONTEXT_LENGTH="${CONTEXT_LENGTH:-16384}" \
    EXTRA_ARGS="${EXTRA_LAUNCH_ARGS:-}" CONCURRENCY="${CONCURRENCY:-1}" \
    "$PYTHON" - "$run_dir/server.json" <<'PY'
import json, os, sys, datetime
out = sys.argv[1]
fields = {
    "mode": os.environ["MODE"],
    "resolved": os.environ["CFG"],
    "pid": int(os.environ["PID"]),
    "status": os.environ["STATUS"],
    "started_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "host": os.environ["HOST"],
    "port": int(os.environ["PORT"]),
    "model": os.environ["MODEL"],
    "steps": int(os.environ["STEPS"]),
    "mem_fraction_static": float(os.environ["MEM"]),
    "context_length": int(os.environ.get("CONTEXT_LENGTH", "16384")),
    "extra_launch_args": os.environ.get("EXTRA_ARGS", "").split(),
    "concurrency": int(os.environ.get("CONCURRENCY", "1")),
    "git": {
        "sgl_npu_mega": os.environ.get("SGL_REV", ""),
        "sglang": os.environ.get("SGLANG_REV", ""),
        "megakernel": os.environ.get("MK_REV", ""),
    },
    "npu_smi": os.environ.get("NPU_SMI", ""),
}
with open(out, "w") as f:
    json.dump(fields, f, indent=2)
    f.write("\n")
PY
}

# start_server <mode> <run_dir> [extra launch args...]
# Returns 0 when /health answers, 2 when the port is already taken, 1 otherwise.
start_server() {
    local mode=$1 run_dir=$2
    shift 2 || true
    mkdir -p "$run_dir/logs"
    run_dir=$(cd "$run_dir" && pwd)
    local cfg log pidfile pid
    cfg=$(resolve_mode "$mode") || { log "unknown launch mode: $mode"; return 1; }
    log "mode=$mode -> $cfg"

    if server_healthy; then
        log "a server already answers on $(server_url); not starting another"
        return 2
    fi

    if [[ "${KILL_STALE:-1}" != "0" ]]; then
        kill_stale_services || log "leftover servers still present; continuing"
    fi
    if ! wait_cards_idle; then
        log "cards did not become idle within ${WAIT_CARDS_TIMEOUT:-1800}s; not launching $mode"
        return 1
    fi

    log="$run_dir/logs/server.log"
    pidfile="$run_dir/server.pid"
    : >"$log"

    # A session leader owns the whole scheduler process group, so stop can
    # signal every TP rank at once.
    export MODEL PYTHON STEPS MEM CONTEXT_LENGTH HOST PORT ASCEND_RT_VISIBLE_DEVICES CANN_ENV
    export SGL_NPU_MEGA
    export _MK_PIDFILE="$pidfile" _MK_LOG_RUN_DIR="$run_dir" _MK_MODE="$mode"
    setsid bash -c '
        echo $$ > "$_MK_PIDFILE"
        cd "$SGL_NPU_MEGA" || exit 1
        [[ -f "$CANN_ENV" ]] && source "$CANN_ENV" >/dev/null 2>&1
        eval "$("$PYTHON" -m blade.env 2>/dev/null)" || true
        exec bash scripts/launch.sh "$_MK_MODE" "$@"
    ' bench "$@" >"$log" 2>&1 &
    local launcher=$!

    # The pid file is written by the session leader itself.
    for _ in $(seq 1 20); do
        [[ -s "$pidfile" ]] && break
        sleep 0.5
    done
    pid=$(cat "$pidfile" 2>/dev/null || printf '%s' "$launcher")
    log "launcher pid=$pid, log=$log"

    local waited=0
    while (( waited < LOAD_TIMEOUT )); do
        if server_healthy; then
            log "server ready after $((waited))s"
            write_server_json "$run_dir" "$mode" "$cfg" "$pid" ready
            return 0
        fi
        if ! kill -0 -- "-$pid" 2>/dev/null && ! kill -0 "$pid" 2>/dev/null; then
            log "server process exited before becoming ready; last log lines:"
            tail -n 25 "$log" >&2
            write_server_json "$run_dir" "$mode" "$cfg" "$pid" failed
            return 1
        fi
        sleep 5
        waited=$((waited + 5))
    done
    log "timeout after ${LOAD_TIMEOUT}s waiting for $(server_url)/health"
    tail -n 25 "$log" >&2
    write_server_json "$run_dir" "$mode" "$cfg" "$pid" timeout
    stop_server "$run_dir" || true
    return 1
}

stop_server() {
    local run_dir=$1
    local pidfile="$run_dir/server.pid"
    [[ -f "$pidfile" ]] || { log "no pid file in $run_dir"; return 0; }
    local pid; pid=$(cat "$pidfile")
    [[ -n "$pid" ]] || return 0
    log "stopping process group $pid"
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    local waited=0
    while (( waited < STOP_TIMEOUT )); do
        kill -0 -- "-$pid" 2>/dev/null || break
        sleep 2
        waited=$((waited + 2))
    done
    if kill -0 -- "-$pid" 2>/dev/null; then
        log "group $pid still alive after ${STOP_TIMEOUT}s, sending SIGKILL"
        kill -KILL -- "-$pid" 2>/dev/null || true
        sleep 3
    fi
    if server_healthy; then
        log "WARNING: $(server_url) still answers after stop"
        return 1
    fi
    log "stopped after ${waited}s"
    return 0
}

server_status() {
    local run_dir=${1:-}
    if server_healthy; then
        log "UP   $(server_url)"
        curl -s -m 5 "$(server_url)/v1/models" | head -c 400; echo
    else
        log "DOWN $(server_url)"
    fi
    if [[ -n "$run_dir" && -f "$run_dir/server.json" ]]; then
        "$PYTHON" -c 'import json,sys;d=json.load(open(sys.argv[1]));print(json.dumps({k:d[k] for k in ("mode","resolved","status","pid","started_at")},indent=2))' \
            "$run_dir/server.json"
    fi
}

# Pick the last run dir under RESULTS_ROOT, or an explicit one.
latest_run_dir() {
    local d
    d=$(ls -1d "$RESULTS_ROOT"/*/ 2>/dev/null | sort | tail -1)
    [[ -n "$d" ]] && printf '%s\n' "${d%/}"
}

# The plugin logs one "Ascend MK dispatch=<route>" line per route on first
# hit. No such line after a decode-heavy run means MK never took the batch.
mk_dispatch_summary() { # <server.log> <out_file>
    grep -o 'Ascend MK dispatch=[a-z_]*' "$1" 2>/dev/null | sort | uniq -c >"$2" || true
    grep -q . "$2"
}
