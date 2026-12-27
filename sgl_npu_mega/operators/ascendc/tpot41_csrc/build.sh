#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$DIR/build"
mkdir -p "$OUT"

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    if [[ -n "${ASCEND_TOOLKIT_HOME:-}" && -x "${ASCEND_TOOLKIT_HOME}/bin/bisheng" ]]; then
        export ASCEND_HOME_PATH="$(cd "${ASCEND_TOOLKIT_HOME}" && pwd)"
    elif command -v bisheng >/dev/null 2>&1; then
        export ASCEND_HOME_PATH="$(cd "$(dirname "$(command -v bisheng)")/.." && pwd)"
    else
        for cand in \
            "/usr/local/Ascend/cann" \
            /usr/local/Ascend/cann-* \
            "/usr/local/Ascend/ascend-toolkit/latest"
        do
            if [[ -x "$cand/bin/bisheng" ]]; then
                export ASCEND_HOME_PATH="$(cd "$cand" && pwd)"
                break
            fi
        done
    fi
fi

ASC="${ASCEND_HOME_PATH:?ASCEND_HOME_PATH not found; please source set_env.sh or set ASCEND_HOME_PATH}"
CC="${BISHENG:-$ASC/bin/bisheng}"

ASC_INC=(-I"$DIR" -I"$ASC/include" -I"$ASC/include/hccl" -I"$ASC/include/ascendc")
for sub in \
    "$ASC/asc/include" \
    "$ASC/asc" \
    "$ASC/aarch64-linux/asc/include" \
    "$ASC/aarch64-linux/asc" \
    "$ASC/aarch64-linux/include" \
    "$ASC/x86_64-linux/asc/include" \
    "$ASC/x86_64-linux/asc" \
    "$ASC/x86_64-linux/include"
do
    [[ -d "$sub" ]] && ASC_INC+=(-I"$sub")
done

COMMON_FLAGS=(-std=c++17 -O3 -fomit-frame-pointer -fno-exceptions -fno-math-errno -fPIC -shared --npu-arch=dav-3510 -DASCENDC_DUMP=0)
MTE_FLAGS=(-DV41_MTE_BLOCKS=16 -DV41_MTE_BANKS=2 -DV41_MTE_POLL_LIMIT=8388608)
HCCL_LIBS=(-L"$ASC/lib64" -lhccl -lascendcl)
[[ -e "$ASC/lib64/libhcomm.so" ]] && HCCL_LIBS+=(-lhcomm)
[[ -e "$ASC/lib64/libc_sec.so" ]] && HCCL_LIBS+=(-lc_sec)
ACL_LIBS=(-L"$ASC/lib64" -lascendcl)

build_one() {
    local name="$1"; shift
    local so="$OUT/lib${name}.so"
    local log="$OUT/${name}.log"
    if "$CC" "${COMMON_FLAGS[@]}" "${ASC_INC[@]}" "$@" -o "$so.tmp" >"$log" 2>&1 && [[ -s "$so.tmp" ]]; then
        mv "$so.tmp" "$so"
        echo "  [OK] lib${name}.so ($(wc -c < "$so") bytes)"
    else
        echo "  [FAIL] lib${name}.so (see $log)" >&2
        head -n 40 "$log" >&2
        rm -f "$so.tmp"
        return 1
    fi
}

pids=()
build_one moe          "${MTE_FLAGS[@]}" "$DIR/moe_host.cpp" "$DIR/moe.asc" "${HCCL_LIBS[@]}" & pids+=($!)
build_one moe_mb       "${MTE_FLAGS[@]}" "$DIR/moe_mb.asc" "${ACL_LIBS[@]}" & pids+=($!)
build_one draft_ffn    "${MTE_FLAGS[@]}" "$DIR/draft_ffn_host.cpp" "$DIR/draft_ffn.asc" "${HCCL_LIBS[@]}" & pids+=($!)
build_one input        "${MTE_FLAGS[@]}" "$DIR/input_host.cpp" "$DIR/input.asc" "${HCCL_LIBS[@]}" & pids+=($!)
build_one attn_normal  "$DIR/attn_normal.asc"  "${ACL_LIBS[@]}" & pids+=($!)
build_one attn_normal_mb "${MTE_FLAGS[@]}" "$DIR/attn_normal_mb.asc" "${ACL_LIBS[@]}" & pids+=($!)
build_one attn_indexed "$DIR/attn_indexed.asc" "${ACL_LIBS[@]}" & pids+=($!)
build_one draft_attn   "$DIR/draft_attn.asc"   "${ACL_LIBS[@]}" & pids+=($!)
build_one epilogue     "$DIR/epilogue.asc"     "${ACL_LIBS[@]}" & pids+=($!)
build_one hc           "$DIR/hc.asc"           "${ACL_LIBS[@]}" & pids+=($!)
build_one spec         "$DIR/spec.asc"         "${ACL_LIBS[@]}" & pids+=($!)
build_one vocab        "$DIR/vocab.asc"        "${ACL_LIBS[@]}" & pids+=($!)
build_one comm         "${MTE_FLAGS[@]}" "$DIR/comm.asc" "${ACL_LIBS[@]}" & pids+=($!)
build_one pa_kv_bridge "$DIR/pa_kv_bridge.asc" "${ACL_LIBS[@]}" & pids+=($!)
build_one low_ratio_k_mb "$DIR/low_ratio_k_mb.asc" "${ACL_LIBS[@]}" & pids+=($!)

if [[ -f "$DIR/tpot41_opcmd.cpp" ]] && command -v python3 >/dev/null 2>&1; then
    (
        TORCH_DIR="$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')"
        NPU_DIR="$(python3 -c 'import os, torch_npu; print(os.path.dirname(torch_npu.__file__))')"
        ABI="$(python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
        g++ -std=c++17 -O3 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI="$ABI" \
            -I"$ASC/include" -I"$TORCH_DIR/include" -I"$TORCH_DIR/include/torch/csrc/api/include" -I"$NPU_DIR/include" \
            "$DIR/tpot41_opcmd.cpp" \
            -L"$ASC/lib64" -L"$TORCH_DIR/lib" -L"$NPU_DIR/lib" \
            -Wl,-rpath,"$NPU_DIR/lib" -Wl,-rpath,"$TORCH_DIR/lib" \
            -ltorch_npu -lc10 -lascendcl \
            -o "$OUT/libtpot41_opcmd.so.tmp" >"$OUT/tpot41_opcmd.log" 2>&1 \
            && mv "$OUT/libtpot41_opcmd.so.tmp" "$OUT/libtpot41_opcmd.so" \
            && echo "  [OK] libtpot41_opcmd.so ($(wc -c < "$OUT/libtpot41_opcmd.so") bytes)"
    ) & pids+=($!)
fi

rc=0
for p in "${pids[@]}"; do
    wait "$p" || rc=1
done
exit "$rc"
