#!/usr/bin/env bash
# One-click single-operator example tests for CI or local runs.
#
# Required (auto-discovered when unset):
#   CANN   — CANN_DIR or /usr/local/Ascend/cann (sourced via set_env.sh)
#   SHMEM  — SHMEM_HOME_PATH or ../shmem/install relative to this repo
#
# Everything else (PYTHON/blockrt, MEGA_KERNEL_HOME, callback .so links,
# multi-rank device count, stall timeouts) is set by this script.
#
# Usage:
#   scripts/ci/run_operator_tests.sh              # run all build/examples/operators/*_exe
#   scripts/ci/run_operator_tests.sh --build      # rebuild exes first (needs kernels from scripts/build.sh)
#   scripts/ci/run_operator_tests.sh matmul_rope masked_fill      # subset
#   scripts/ci/run_operator_tests.sh -o report/custom.tsv   # optional TSV
#
# Markdown summary is always written under report/ (override with OP_TEST_REPORT_DIR).
set -euo pipefail

ci_dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$ci_dir/../.." && pwd)
# shellcheck disable=SC1091
source "$ci_dir/env.sh"

BUILD=0
OUT=""
OPS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --build) BUILD=1; shift ;;
        -h|--help)
            sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        -o|--output)
            OUT="${2:-}"
            shift 2
            ;;
        --) shift; OPS+=("$@"); break ;;
        -*) echo "Unknown option: $1" >&2; exit 2 ;;
        *) OPS+=("$1"); shift ;;
    esac
done

ci_bootstrap_operator_test_env
ci_link_callback_libs "$root"

kernels_ok=1
if ! compgen -G "${MEGA_KERNEL_HOME}/kernels/*.o" >/dev/null 2>&1; then
    kernels_ok=0
    echo "warning: no kernels under ${MEGA_KERNEL_HOME}/kernels; run scripts/build.sh first" >&2
fi

exe_count=0
if [[ -d "$root/build/examples/operators" ]]; then
    exe_count=$(find "$root/build/examples/operators" -maxdepth 1 -name '*_exe' | wc -l)
fi

if [[ "$BUILD" -eq 1 || "$exe_count" -eq 0 ]]; then
    if [[ "$kernels_ok" -eq 0 ]]; then
        echo "error: cannot --build examples without kernel .o files; run scripts/build.sh" >&2
        exit 1
    fi
    echo "Building single-operator executables (JOBS=${JOBS})"
    bash "$root/scripts/build_tests.sh" "${OPS[@]}"
fi

if [[ ! -d "$root/build/examples/operators" ]]; then
    echo "error: missing $root/build/examples/operators; use --build after scripts/build.sh" >&2
    exit 1
fi

report_dir="${OP_TEST_REPORT_DIR:-$root/report}"
mkdir -p "$report_dir"
stamp=$(date +%Y%m%d_%H%M%S)
report_md="${OP_TEST_REPORT_MD:-${report_dir}/operator_tests_${stamp}.md}"
report_tsv="${OUT:-${report_dir}/operator_tests_${stamp}.tsv}"

# Example binaries the default CI set does not run. layer_norm_v4 is the
# non-A5 capture variant (layer_norm_v4.py dispatches capture to
# mega_layer_norm_v4_a5, covered by layer_norm_v4_a5_exe); its eager host
# wrapper therefore has no default-CI example, which is a known coverage gap.
# matmulA5_fp8 have no GLM-5.2 caller at all.
GLM52_UNUSED_OPS=(
    layer_norm_v4
    matmulA5_fp8
)
if [[ ${#OPS[@]} -eq 0 ]]; then
    shopt -s nullglob
    for exe in "$root"/build/examples/operators/*_exe; do
        name=$(basename "$exe" _exe)
        skip=0
        for unused in "${GLM52_UNUSED_OPS[@]}"; do
            if [[ "$name" == "$unused" ]]; then
                skip=1
                break
            fi
        done
        if [[ "$skip" -eq 0 ]]; then
            OPS+=("$name")
        else
            echo "skip $name (not used by the GLM-5.2 graph)"
        fi
    done
    shopt -u nullglob
fi

set +e
if [[ ${#OPS[@]} -eq 0 ]]; then
    "$PYTHON" "$root/tests/operators/operator_tests.py" | tee "$report_md"
else
    "$PYTHON" "$root/tests/operators/operator_tests.py" "${OPS[@]}" | tee "$report_md"
fi
rc=${PIPESTATUS[0]}
set -e

echo "Wrote ${report_md}"

awk -F'|' '/^\| [a-zA-Z0-9_]+ \|/ && $2 !~ /^ ---/ {
    gsub(/^[ \t]+|[ \t]+$/, "", $2)
    gsub(/^[ \t]+|[ \t]+$/, "", $3)
    gsub(/^[ \t]+|[ \t]+$/, "", $4)
    gsub(/^[ \t]+|[ \t]+$/, "", $5)
    print $2"\t"$3"\t"$4"\t"$5
}' "$report_md" >"$report_tsv"
echo "Wrote ${report_tsv}"

exit "$rc"