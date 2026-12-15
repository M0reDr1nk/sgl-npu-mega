#!/usr/bin/env bash
# Unified CI entry: package build, CPU unit tests, native operator tests, then
# GLM forward + MTP.
#
# Usage (from the repository root):
#   bash scripts/ci/ci.sh                                      # build, unit, operators, forward
#   bash scripts/ci/ci.sh -c                                   # clean package build, then the tests
#   bash scripts/ci/ci.sh build                                # scripts/build.sh only
#   bash scripts/ci/ci.sh unit                                 # CPU unit gate only (no NPU needed)
#   bash scripts/ci/ci.sh operators                            # native operator tests only (needs cards)
#   bash scripts/ci/ci.sh ops                                  # unit + operators
#   bash scripts/ci/ci.sh forward model=/path/to/GLM 0 1       # whole-model forward + MTP only
#   bash scripts/ci/ci.sh forward weights=synthetic            # constructed weights, no checkpoint
#   bash scripts/ci/ci.sh build ops forward model=/path tp=2 deviceid=0,1
#   bash scripts/ci/ci.sh --devices 3,4 operators forward       # pin cards, skip the idle wait
#
# With no stage name, build, unit, operators, and forward all run.
# unit runs scripts/ci/unit_tests.py (pytest) and never touches an NPU.
# weights=real (the default when MODEL is set) requires model= or exported MODEL.
# With no MODEL and no weights=, forward uses weights=synthetic.
# -c / --clean is passed to scripts/build.sh.
# scripts/build.sh installs the wheel before returning.
# Other extra arguments are passed to `python3 -m unittest <args> -v` for the
# operator stage.
# Device and model arguments are passed to scripts/ci/run_glm52.sh.
set -euo pipefail
export PIP_DISABLE_PIP_VERSION_CHECK=${PIP_DISABLE_PIP_VERSION_CHECK:-1}

ci_dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$ci_dir/../.." && pwd)
# shellcheck disable=SC1091
source "$ci_dir/env.sh"

usage() {
    sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
}

run_build=0
run_unit=0
run_operators=0
run_forward=0
saw_stage=0
pinned_devices=""
build_args=()
ops_args=()
fwd_args=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        build)
            run_build=1
            saw_stage=1
            shift
            ;;
        unit)
            run_unit=1
            saw_stage=1
            shift
            ;;
        operators)
            run_operators=1
            saw_stage=1
            shift
            ;;
        ops)
            run_unit=1
            run_operators=1
            saw_stage=1
            shift
            ;;
        forward)
            run_forward=1
            saw_stage=1
            shift
            ;;
        all)
            run_build=1
            run_unit=1
            run_operators=1
            run_forward=1
            saw_stage=1
            shift
            ;;
        -c|--clean)
            build_args+=(--clean)
            shift
            ;;
        --devices)
            if [[ -z "${2:-}" ]]; then
                echo "--devices requires a comma separated list, e.g. --devices 3,4" >&2
                exit 2
            fi
            pinned_devices=$2
            shift 2
            ;;
        model=*|--model-path=*|tp=*|deviceid=*|weights=*|--weights=*)
            fwd_args+=("$1")
            shift
            ;;
        --weights)
            if [[ -z "${2:-}" ]]; then
                echo "--weights requires synthetic or real" >&2
                exit 2
            fi
            fwd_args+=("$1" "$2")
            shift 2
            ;;
        --model-path)
            if [[ -z "${2:-}" ]]; then
                echo "--model-path requires a directory" >&2
                exit 2
            fi
            fwd_args+=("$1" "$2")
            shift 2
            ;;
        [0-9]*)
            fwd_args+=("$1")
            shift
            ;;
        *)
            ops_args+=("$1")
            shift
            ;;
    esac
done

if [[ "$saw_stage" -eq 0 ]]; then
    run_build=1
    run_unit=1
    run_operators=1
    run_forward=1
fi

echo "CI stages: build=${run_build} unit=${run_unit} operators=${run_operators} forward=${run_forward}"

rc=0
if [[ "$run_build" -eq 1 ]]; then
    echo "=== build ==="
    build_python=$(ci_resolve_python) || {
        echo "python3 with bladert installed is required" >&2
        rc=1
    }
    if [[ "$rc" -eq 0 ]]; then
        if [[ ${#build_args[@]} -eq 0 ]]; then
            PYTHON="$build_python" bash "$root/scripts/build.sh" || rc=1
        else
            PYTHON="$build_python" bash "$root/scripts/build.sh" "${build_args[@]}" || rc=1
        fi
    fi
fi

if [[ "$rc" -eq 0 && "$run_unit" -eq 1 ]]; then
    echo "=== unit tests (CPU) ==="
    python3 "$ci_dir/unit_tests.py" || rc=1
elif [[ "$rc" -ne 0 && "$run_unit" -eq 1 ]]; then
    echo "package build failed; skipping unit tests" >&2
fi

if [[ "$rc" -eq 0 && "$run_operators" -eq 1 ]]; then
    ci_bootstrap_operator_test_env
    if [[ -n "$pinned_devices" ]]; then
        # --devices pins the cards; the idle wait (which needs every NPU free)
        # is skipped on purpose.
        ci_pin_devices "$pinned_devices" || rc=1
    else
        ci_wait_devices_idle
    fi
fi

if [[ "$rc" -eq 0 && "$run_operators" -eq 1 ]]; then
    echo "=== native operator tests ==="
    if [[ ${#ops_args[@]} -eq 0 ]]; then
        python3 -m unittest discover -s "$root/tests/operators" -p "test_native_*.py" -v || rc=1
    else
        python3 -m unittest "${ops_args[@]}" -v || rc=1
    fi
elif [[ "$rc" -ne 0 && "$run_operators" -eq 1 ]]; then
    echo "earlier CI stage failed; skipping operator tests" >&2
fi

if [[ "$rc" -eq 0 && "$run_forward" -eq 1 ]]; then
    echo "=== forward ==="
    ci_bootstrap_wheel_test_env
    pin_args=()
    if [[ -n "$pinned_devices" ]]; then
        pin_args+=(--no-preflight)
        case " ${fwd_args[*]-} " in
            *" deviceid="*) ;;
            *) pin_args+=("deviceid=${CI_DEVICE_IDS:-$pinned_devices}") ;;
        esac
    fi
    if [[ ${#fwd_args[@]} -eq 0 ]]; then
        bash "$ci_dir/run_glm52.sh" ${pin_args[@]+"${pin_args[@]}"} || rc=1
    else
        bash "$ci_dir/run_glm52.sh" "${fwd_args[@]}" ${pin_args[@]+"${pin_args[@]}"} || rc=1
    fi
elif [[ "$rc" -ne 0 && "$run_forward" -eq 1 ]]; then
    echo "earlier CI stage failed; skipping forward" >&2
fi

if [[ "$rc" -eq 0 ]]; then
    echo "CI passed"
else
    echo "CI failed" >&2
    exit 1
fi
