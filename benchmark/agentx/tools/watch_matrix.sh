#!/usr/bin/env bash
# Hang watchdog for a running sweep_matrix run.
#
#   watch_matrix.sh <run-root> <task-output-file> [--hang-seconds N] [--dry]
#
# Progress is the union of: the runner's stdout log, the newest server.log,
# manifest.csv rows, and finished profile exports. If none of them moved for
# --hang-seconds (default 600 = 10 min), the run is treated as hung: the entry
# is appended to <run-root>/HANG.csv and ISSUES.md, the current server is
# stopped (only this workspace's), and any in-flight aiperf is terminated so
# the driver records the point and moves on. Remaining ISL points of that
# (mode, MTP, ctx, BS) block and its quality run are then skipped by the
# matrix's own health gate.
#
# Exit codes: 0 progress, 10 stalled but below the threshold, 20 handled a hang.

set -uo pipefail

run_root=${1:?usage: watch_matrix.sh <run-root> <task-output> [--hang-seconds N] [--dry]}
task_log=${2:?missing task output file}
shift 2 || true
hang_seconds=600
dry=0
while (( $# )); do
    case $1 in
    --hang-seconds) hang_seconds=$2; shift 2 ;;
    --dry) dry=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
state="$run_root/.watchdog_state"

[[ -d "$run_root" ]] || { echo "no run root: $run_root"; exit 0; }

sig() {
    local log_size log_mtime manifest_n json_n server_log newest
    log_size=$(stat -c %s "$task_log" 2>/dev/null || echo 0)
    log_mtime=$(stat -c %Y "$task_log" 2>/dev/null || echo 0)
    if [[ -f "$run_root/manifest.csv" ]]; then
        manifest_n=$(wc -l <"$run_root/manifest.csv")
    else
        manifest_n=0
    fi
    json_n=$(find "$run_root" -name profile_export_aiperf.json -not -path '*/phases/*' 2>/dev/null | wc -l)
    newest=$(find "$run_root/serve" -name server.log -printf '%T@ %s\n' 2>/dev/null | sort -n | tail -1)
    printf '%s|%s|%s|%s|%s' "$log_size" "$log_mtime" "$manifest_n" "$json_n" "${newest:-0}"
}

now=$(date +%s)
cur=$(sig)
last_sig=""
last_change=$now
if [[ -f "$state" ]]; then
    IFS='|' read -r last_sign last_time < <(sed -n '1p' "$state")
    last_sig=${last_sign:-}
    last_change=${last_time:-$now}
fi

if [[ "$cur" != "$last_sig" ]]; then
    printf '%s|%s\n' "$cur" "$now" >"$state"
    echo "progress"
    exit 0
fi

stalled=$((now - last_change))
if (( stalled < hang_seconds )); then
    echo "idle ${stalled}s (limit ${hang_seconds}s)"
    exit 10
fi

# ---- hang -------------------------------------------------------------------
current_comb=$(grep -oE '\[launch\] mode=[^ ]+ ctx=[0-9]+ mem=[0-9.]+' "$task_log" 2>/dev/null |
    tail -1 | sed -E 's/\[launch\] //')
current_steps=$(grep -oE 'STEPS=[0-9]+' "$task_log" 2>/dev/null | tail -1 | cut -d= -f2)
ts=$(date '+%Y-%m-%d %H:%M:%S')
entry="${ts} | ${current_comb:-unknown} steps=${current_steps:-?} | no output/manifest/log movement for ${stalled}s | killed, remaining ISL + quality of this combination skipped"
echo "$entry"

if (( dry )); then
    echo "[dry] would stop the server and record the entry"
    exit 20
fi

printf '%s\n' "$entry" >>"$run_root/HANG.csv"
{
    printf '\n| %s |\n' "$entry"
} >>"$run_root/ISSUES.md"

bash "$HERE/serve.sh" stop >/dev/null 2>&1 || true
for pid in $(pgrep -f '[a]iperf' 2>/dev/null); do
    kill -TERM "$pid" 2>/dev/null || true
done
printf '%s|%s\n' "$cur" "$now" >"$state"
echo "hang handled"
exit 20
