#!/usr/bin/env bash
# Stages of the GLM-5.3 initial-commit test report.
#
# Usage (repository root):
#   bash scripts/report/run_glm53_report.sh gate        # build + CPU unit gate + lint, no cards
#   bash scripts/report/run_glm53_report.sh lint        # pylint only, updates gate.json
#   bash scripts/report/run_glm53_report.sh operators   # native operator cases, needs cards
#   bash scripts/report/run_glm53_report.sh e2e         # server smoke, needs cards and a checkpoint
#   bash scripts/report/run_glm53_report.sh quality     # GSM8K accuracy, both stacks, needs cards
#   bash scripts/report/run_glm53_report.sh perf        # controlled-ISL speed, both stacks, needs cards
#   bash scripts/report/run_glm53_report.sh fill        # rewrite the report tables
#   bash scripts/report/run_glm53_report.sh commit      # commit the report, plan, runner and configs
#   bash scripts/report/run_glm53_report.sh all         # every stage above, in order
#
# Several stage names may be given in order, for example
#   SKIP_GREEN=1 bash scripts/report/run_glm53_report.sh operators e2e quality perf fill commit
# With SKIP_GREEN=1 the operators and e2e stages are skipped when their last run exited 0.
# With RESUME=1 the quality and perf stages pass --resume to bench run, which keeps the
# groups a cut-off run finished and runs the rest again.
#
# Each stage writes report/glm53_state/<stage>.json and a log under
# report/glm53_state/logs/. A failing stage is recorded and does not stop the
# following stages; rerun it after fixing the cause.
set -uo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
state="$root/report/glm53_state"
logs="$state/logs"
mkdir -p "$logs"

PY=${PYTHON:-python3}
MODEL=${MODEL:-/data/x00983868/weights/GLM-5.3-W4A8C8-from-MXFP8}
QUALITY_RUN_ID=glm53_report_quality
PERF_RUN_ID=glm53_report_perf

say() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

LINT_VENV=${LINT_VENV:-/tmp/glm53-lint-venv}
LINT_PIP_INDEX=${LINT_PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}

run_lint() {
    # The CI lint job installs pylint and nothing else. Run next to an installed
    # device stack, astroid resolves bladert and reports no-name-in-module for
    # names it re-exports at runtime (bladert.graph.capture.UnsupportedNativeCapture
    # imports fine), which the job never reports, so lint runs from a venv that
    # holds pylint only.
    if [ ! -x "$LINT_VENV/bin/python" ] || ! "$LINT_VENV/bin/python" -c 'import pylint' >/dev/null 2>&1; then
        rm -rf "$LINT_VENV"
        "$PY" -m venv "$LINT_VENV" || { echo "cannot create $LINT_VENV" >&2; return 127; }
        "$LINT_VENV/bin/python" -m pip install -q pylint -i "$LINT_PIP_INDEX" \
            || { echo "cannot install pylint into $LINT_VENV" >&2; return 127; }
    fi
    "$LINT_VENV/bin/python" -m pylint --version | head -1
    "$LINT_VENV/bin/python" -m pylint --rcfile=.pylintrc --disable=all --enable=E \
        --disable=import-error sgl_npu_mega scripts/ci/unit_tests.py scripts/ci/scope.py tests/e2e
}

stage_gate() {
    say "gate: build"
    bash scripts/ci/ci.sh build >"$logs/build.log" 2>&1
    local build_rc=$?
    say "gate: unit"
    "$PY" scripts/ci/unit_tests.py >"$logs/unit.log" 2>&1
    local unit_rc=$?
    say "gate: lint"
    run_lint >"$logs/lint.log" 2>&1
    local lint_rc=$?
    "$PY" - "$state/gate.json" "$build_rc" "$unit_rc" "$lint_rc" "$logs" <<'PY'
import json
import re
import sys
import time
from pathlib import Path

out, build_rc, unit_rc, lint_rc, logs = sys.argv[1:6]
logs = Path(logs)


def tail(path):
    try:
        lines = [line.strip() for line in path.read_text(errors="ignore").splitlines() if line.strip()]
    except OSError:
        return ""
    return lines[-1] if lines else ""


def build():
    code = int(build_rc)
    text = (logs / "build.log").read_text(errors="ignore") if (logs / "build.log").exists() else ""
    wheel = re.findall(r"sgl_npu_mega-[^\s]+\.whl", text)
    if code == 0:
        return {"exit": 0, "summary": f"pass (wheel {wheel[-1]})" if wheel else "pass"}
    return {"exit": code, "summary": f"fail (exit {code}): {tail(logs / 'build.log')}"}


def unit():
    """Summarise both suites of the gate: tests/unit and benchmark/benchlib/tests."""
    code = int(unit_rc)
    path = logs / "unit.log"
    text = path.read_text(errors="ignore") if path.exists() else ""
    target = None
    parts = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("+ ") and " pytest " in stripped:
            tokens = stripped.split()
            try:
                target = tokens[tokens.index("pytest") + 1]
            except (ValueError, IndexError):
                target = None
            continue
        if re.match(r"^=*\s*\d+ (?:passed|failed|error)", stripped):
            summary = re.sub(r"\s+in\s+[\d.]+s.*$", "", stripped)
            parts.append(f"{target or 'suite'}: {summary}")
    if parts:
        return {"exit": code, "summary": "; ".join(parts)}
    return {"exit": code, "summary": f"fail (exit {code}): {tail(logs / 'unit.log')}"}


def lint():
    code = int(lint_rc)
    text = (logs / "lint.log").read_text(errors="ignore") if (logs / "lint.log").exists() else ""
    errors = re.findall(r"^[^\s:]+\.py:\d+:\d+: E\d+[^\n]*$", text, re.M)
    version = re.search(r"^pylint [\d.]+", text, re.M)
    suffix = f" ({version.group(0)})" if version else ""
    if code == 127:
        return {"exit": 127, "summary": "not run: the lint environment could not be prepared"}
    if not errors and code == 0:
        return {"exit": 0, "summary": f"0 errors{suffix}"}
    if not errors:
        return {"exit": code, "summary": f"fail (exit {code}): {tail(logs / 'lint.log')}"}
    return {"exit": code, "summary": f"{len(errors)} error(s): {errors[0].strip()}"}


data = {
    "build": build(),
    "unit": unit(),
    "lint": lint(),
    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
Path(out).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(data, ensure_ascii=False))
PY
}

stage_operators() {
    say "operators: native cases"
    bash scripts/ci/ci.sh operators >"$logs/operators.log" 2>&1
    local rc=$?
    "$PY" - "$state/operators.json" "$rc" "$logs/operators.log" <<'PY'
import json
import re
import sys
import time
from pathlib import Path

out, rc, log = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
text = log.read_text(errors="ignore") if log.exists() else ""
ran = re.findall(r"Ran (\d+) tests? in ([\d.]+)s", text)
verdict = "OK" if re.search(r"^OK\b", text, re.M) else ""
failed = re.findall(r"^(FAILED|ERROR)[^\n]*$", text, re.M)
if ran:
    summary = f"Ran {ran[-1][0]} tests in {ran[-1][1]}s: {verdict or (failed[-1] if failed else 'no verdict')}"
else:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    summary = f"fail (exit {rc}): {lines[-1] if lines else 'no output'}"
data = {"exit": rc, "summary": summary, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
Path(out).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(data, ensure_ascii=False))
PY
}

stage_e2e() {
    say "e2e: server smoke"
    (
        # shellcheck disable=SC1091
        source scripts/ci/env.sh
        ci_bootstrap_wheel_test_env || exit 1
        MODEL="$MODEL" "$PY" -m pytest tests/e2e/test_glm53_server.py -v
    ) >"$logs/e2e.log" 2>&1
    local rc=$?
    "$PY" - "$state/e2e.json" "$rc" "$logs/e2e.log" <<'PY'
import json
import re
import sys
import time
from pathlib import Path

out, rc, log = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
text = log.read_text(errors="ignore") if log.exists() else ""
found = re.findall(r"^=*\s*(\d+ (?:passed|failed|skipped|error)[^\n]*?)\s*=*$", text, re.M)
dispatch = sorted(set(re.findall(r"Ascend MK dispatch=([a-z_]+)", text)))
if found:
    summary = re.sub(r"\s+in\s+[\d.]+s.*$", "", found[-1].strip())
    if dispatch:
        summary += f"; Ascend MK dispatch={','.join(dispatch)}"
else:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    summary = f"fail (exit {rc}): {lines[-1] if lines else 'no output'}"
data = {"exit": rc, "summary": summary, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
Path(out).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(data, ensure_ascii=False))
PY
}

stage_bench() {  # stage_bench <state-name> <run-id> <config>
    local name=$1 run_id=$2 config=$3
    say "$name: bench run -c $config"
    local resume=()
    if [ "${RESUME:-0}" = "1" ]; then
        resume=(--resume)
    fi
    (
        cd benchmark
        PYTHON="$PY" ./bench run -c "$config" "${resume[@]}"
    ) >"$logs/$name.log" 2>&1
    local rc=$?
    local run_dir
    # Run artifacts are grouped per model: benchmark/results/<model>/<stamp>_<run-id>.
    # The flat layout is kept in the glob so runs from before that change stay findable.
    run_dir=$(ls -1dt "$root"/benchmark/results/*/*_"$run_id" "$root"/benchmark/results/*_"$run_id" 2>/dev/null | head -1)
    "$PY" - "$state/$name.json" "$rc" "$run_dir" "$logs/$name.log" <<'PY'
import json
import sys
import time
from pathlib import Path

out, rc, run_dir, log = sys.argv[1], int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
text = log.read_text(errors="ignore") if log.exists() else ""
lines = [line.strip() for line in text.splitlines() if line.strip()]
data = {
    "exit": rc,
    "run_dir": run_dir or None,
    "summary": f"exit {rc}; run dir {run_dir or 'none'}",
    "last_line": lines[-1] if lines else "",
    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
Path(out).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(data, ensure_ascii=False))
PY
}

stage_quality() { stage_bench quality "$QUALITY_RUN_ID" configs/runs/glm53_report_quality.yml; }
stage_perf() { stage_bench perf "$PERF_RUN_ID" configs/runs/glm53_report_perf.yml; }

stage_lint() {
    say "lint: pylint in a venv without the device stack"
    run_lint >"$logs/lint.log" 2>&1
    local rc=$?
    "$PY" - "$state/gate.json" "$rc" "$logs/lint.log" <<'PY'
import json
import re
import sys
import time
from pathlib import Path

out, rc, log = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
text = log.read_text(errors="ignore") if log.exists() else ""
lines = [line.strip() for line in text.splitlines() if line.strip()]
errors = re.findall(r"^[^\s:]+\.py:\d+:\d+: E\d+[^\n]*$", text, re.M)
version = re.search(r"^pylint [\d.]+", text, re.M)
suffix = f" ({version.group(0)})" if version else ""
if rc == 127:
    summary = "not run: the lint environment could not be prepared"
elif not errors and rc == 0:
    summary = f"0 errors{suffix}"
elif not errors:
    summary = f"fail (exit {rc}): {lines[-1] if lines else 'no output'}"
else:
    summary = f"{len(errors)} error(s): {errors[0].strip()}"
path = Path(out)
data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
data["lint"] = {"exit": rc, "summary": summary}
data["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(data["lint"], ensure_ascii=False))
PY
}

stage_fill() {
    say "fill: rewriting the report"
    "$PY" scripts/report/fill_glm53_report.py
}

stage_commit() {
    say "commit: report, plan, runner and run configurations"
    git add .gitignore \
        report/glm53-megakernel-test-report.md \
        report/glm53-megakernel-test-plan.md \
        scripts/report \
        benchmark/configs/runs/glm53_report_quality.yml \
        benchmark/configs/runs/glm53_report_perf.yml
    if git diff --cached --quiet; then
        say "commit: nothing to commit"
        return 0
    fi
    git commit -q -F - <<'MSG'
test: add the GLM-5.3 report, its plan, its runner and the run configurations

The report holds the tables named in the initial commit message: the gate CI
runs, the native operator cases, the server smoke and the host contract, GSM8K
accuracy and accept length per MTP step, and accept length, TTFT, TPOT and TPS at
controlled input lengths per MTP step. SGLang and the megakernel sit in two
adjacent cells of every metric.

run_glm53_report.sh runs those stages in order, records each one under
report/glm53_state/ and never stops on a failure, so a partial run still fills
the tables it has. fill_glm53_report.py rewrites the tables from that state and
the run directories: an empty cell means the point has not run, pending means
the run exists but the point has no result and failed means it ran without
metrics.

The two run configurations hold exactly the report's rows for both stacks: batch
sizes 1, 2, 4 and 8 at MTP 3, 5 and 7 for GSM8K, and at MTP 3, 5 and 7 with
1024/1024, 4096/2048 and 16384/1024 for the speed runs. They are separate from the existing
matrices because every matrix entry produces both a perf point and a quality
point, and because --only matches a substring of the point id and cannot tell
bs1 from bs16. report/ is otherwise ignored, so .gitignore keeps the report and
its plan.
MSG
    git --no-pager log --oneline -1
}

state_is_green() {
    "$PY" - "$state/$1.json" <<'PY'
import json
import sys
from pathlib import Path

try:
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError):
    raise SystemExit(1)
raise SystemExit(0 if data.get("exit") == 0 else 1)
PY
}

# The short device stages are skipped when SKIP_GREEN=1 and their last run exited 0,
# so a chain can repeat them without paying for them twice. The long stages
# (quality, perf) always run.
run_stage() {
    if [ "${SKIP_GREEN:-0}" = "1" ] && state_is_green "$1"; then
        say "$1: already green, skipping"
        return 0
    fi
    "$2"
}

stages=("$@")
if [ ${#stages[@]} -eq 0 ]; then
    stages=(all)
fi
for stage in "${stages[@]}"; do
    case "$stage" in
        gate) stage_gate ;;
        lint) stage_lint ;;
        operators) run_stage operators stage_operators ;;
        e2e) run_stage e2e stage_e2e ;;
        quality) stage_quality ;;
        perf) stage_perf ;;
        fill) stage_fill ;;
        commit) stage_commit ;;
        all)
            stage_gate
            run_stage operators stage_operators
            run_stage e2e stage_e2e
            stage_quality
            stage_perf
            stage_fill
            ;;
        *)
            echo "unknown stage: $stage" >&2
            sed -n '3,17p' "$0" >&2
            exit 2
            ;;
    esac
done
