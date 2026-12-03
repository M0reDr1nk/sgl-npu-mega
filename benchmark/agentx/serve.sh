#!/usr/bin/env bash
# Start / stop / inspect one SGLang+NPU server for a launch.sh mode.
#
#   serve.sh start <mode> [--run-dir DIR] [--no-wait] [sglang args...]
#   serve.sh stop [--run-dir DIR]
#   serve.sh status [--run-dir DIR]
#   serve.sh chat "prompt"
#   serve.sh modes
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib/common.sh
source "$HERE/lib/common.sh"
load_config

CURRENT="$RESULTS_ROOT/serve/current"

usage() {
    sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

cmd=${1:-}
[[ -n "$cmd" ]] || usage 1
shift || true

case "$cmd" in
start)
    mode=${1:-}
    [[ -n "$mode" ]] || usage 1
    shift || true
    run_dir=""
    no_wait=0
    extra=()
    while (( $# )); do
        case "$1" in
        --run-dir) run_dir=$2; shift 2 ;;
        --no-wait) no_wait=1; shift ;;
        *) extra+=("$1"); shift ;;
        esac
    done
    if [[ -z "$run_dir" ]]; then
        run_dir="$RESULTS_ROOT/serve/${mode}_$(date +%Y%m%d_%H%M%S)"
    fi
    mkdir -p "$run_dir" "$(dirname "$CURRENT")"
    run_dir=$(cd "$run_dir" && pwd)
    printf '%s\n' "$run_dir" >"$CURRENT"
    # shellcheck disable=SC2086
    start_server "$mode" "$run_dir" ${EXTRA_LAUNCH_ARGS:-} "${extra[@]+"${extra[@]}"}"
    rc=$?
    if (( rc == 0 )); then
        log "ready: $(server_url)  run_dir=$run_dir"
    fi
    exit "$rc"
    ;;
stop)
    run_dir=${1:-}
    [[ "$run_dir" == "--run-dir" ]] && { run_dir=${2:-}; }
    if [[ -z "$run_dir" ]]; then
        run_dir=$(cat "$CURRENT" 2>/dev/null || latest_run_dir)
    fi
    [[ -n "$run_dir" ]] || die "no run dir; pass --run-dir"
    stop_server "$run_dir"
    ;;
status)
    run_dir=${1:-}
    [[ "$run_dir" == "--run-dir" ]] && { run_dir=${2:-}; }
    [[ -z "$run_dir" ]] && run_dir=$(cat "$CURRENT" 2>/dev/null || true)
    [[ -z "$run_dir" ]] && run_dir=$(latest_run_dir || true)
    server_status "${run_dir:-}"
    ;;
chat)
    prompt=${1:-"用一句话解释 speculative decoding。"}
    "$PYTHON" - "$(server_url)" "$SERVED_MODEL_NAME" "$prompt" <<'PY'
import json, sys, time, urllib.request
url, model, prompt = sys.argv[1], sys.argv[2], sys.argv[3]
body = {
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "temperature": 0.0,
    "max_tokens": 128,
    "stream": False,
}
req = urllib.request.Request(
    url + "/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
t0 = time.monotonic()
with urllib.request.urlopen(req, timeout=1800) as r:
    out = json.load(r)
dt = time.monotonic() - t0
msg = out["choices"][0]["message"]
print(msg.get("content", ""))
print(f"\n[{dt:.2f}s] usage={out.get('usage')}")
PY
    ;;
modes)
    for m in sglang_nospec sglang_spec mega_nospec mega_spec_sglang_draft \
        mega_spec_fused_draft mega_spec_no_fuse_draft; do
        cfg=$(resolve_mode "$m") || { echo "$m: unresolved"; continue; }
        printf '%-24s %s\n' "$m" "$cfg"
    done
    ;;
-h | --help | help) usage 0 ;;
*) usage 1 ;;
esac
