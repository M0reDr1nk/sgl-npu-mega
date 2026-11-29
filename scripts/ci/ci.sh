#!/usr/bin/env bash
# Unified CI entry: package build, single-operator tests, then GLM forward + MTP.
#
# Usage (from the repository root):
#   bash scripts/ci/ci.sh                                      # build, operators, forward
#   bash scripts/ci/ci.sh -c                                   # clean package build, then both tests
#   bash scripts/ci/ci.sh build                                # scripts/build.sh only
#   bash scripts/ci/ci.sh ops                                  # single-operator tests only
#   bash scripts/ci/ci.sh forward model=/path/to/GLM 0 1       # whole-model forward + MTP only
#   bash scripts/ci/ci.sh forward weights=synthetic            # constructed weights, no checkpoint
#   bash scripts/ci/ci.sh build ops forward model=/path tp=2 deviceid=0,1
#   bash scripts/ci/ci.sh --devices 3,4 ops forward   # pin cards, skip the idle wait
#
# With no stage name, build, ops, and forward all run.
# weights=real (the default when MODEL is set) requires model= or exported MODEL.
# With no MODEL and no weights=, forward uses weights=synthetic.
# -c / --clean is passed to scripts/build.sh.
# After packaging, the wheel in dist/ is force-reinstalled before tests.
# Other extra arguments are passed to scripts/ci/run_operator_tests.sh.
# Device and model arguments are passed to scripts/ci/run_glm52.sh.
set -euo pipefail
export PIP_DISABLE_PIP_VERSION_CHECK=${PIP_DISABLE_PIP_VERSION_CHECK:-1}

ci_dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$ci_dir/../.." && pwd)
# shellcheck disable=SC1091
source "$ci_dir/env.sh"

usage() {
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
}

run_build=0
run_ops=0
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
        ops)
            run_ops=1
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
            run_ops=1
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
    run_ops=1
    run_forward=1
fi

echo "CI stages: build=${run_build} ops=${run_ops} forward=${run_forward}"

rc=0
if [[ "$run_build" -eq 1 ]]; then
    echo "=== build ==="
    if [[ ${#build_args[@]} -eq 0 ]]; then
        bash "$root/scripts/build.sh" || rc=1
    else
        bash "$root/scripts/build.sh" "${build_args[@]}" || rc=1
    fi
fi

if [[ "$rc" -eq 0 && "$run_build" -eq 1 ]]; then
    echo "=== reinstall ==="
    shopt -s nullglob
    built_wheels=("$root"/dist/sgl_npu_mega-*.whl "$root"/dist/sgl-npu-mega-*.whl)
    shopt -u nullglob
    if [[ ${#built_wheels[@]} -eq 0 ]]; then
        echo "no sgl-npu-mega wheel under $root/dist after package build" >&2
        rc=1
    else
        newest="${built_wheels[0]}"
        for wheel in "${built_wheels[@]}"; do
            if [[ "$wheel" -nt "$newest" ]]; then
                newest="$wheel"
            fi
        done
        python=${PYTHON:-python3}
        echo "force-reinstall ${newest}"
        "$python" -m pip install --force-reinstall --no-deps "$newest" || rc=1
    fi
fi

if [[ "$rc" -eq 0 && ( "$run_ops" -eq 1 || "$run_forward" -eq 1 ) ]]; then
    ci_bootstrap_operator_test_env
    if [[ -n "$pinned_devices" ]]; then
        # --devices pins the cards; the idle wait (which needs every NPU free)
        # is skipped on purpose.
        ci_pin_devices "$pinned_devices" || rc=1
    else
        ci_wait_devices_idle
    fi
fi

if [[ "$rc" -eq 0 && "$run_ops" -eq 1 ]]; then
    echo "=== operators ==="
    # Wheel builds leave BUILD_OPERATOR_EXAMPLES=OFF. Rebuild the example
    # executables against the kernels just produced, then run them.
    if [[ ${#ops_args[@]} -eq 0 ]]; then
        bash "$ci_dir/run_operator_tests.sh" --build || rc=1
    else
        bash "$ci_dir/run_operator_tests.sh" --build "${ops_args[@]}" || rc=1
    fi
elif [[ "$rc" -ne 0 && "$run_ops" -eq 1 ]]; then
    echo "package build failed; skipping operator tests" >&2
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
