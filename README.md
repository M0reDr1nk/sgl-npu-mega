# Ascend NPU MegaKernel for SGLang

A map of this tree onto the execution contract below is in [docs/architecture.md](docs/architecture.md). CI layout and commands are in [docs/ci.md](docs/ci.md).

SGLang discovers the GLM-5.2 target and NextN draft specs through architecture
entry points in `sglang.srt.npu_megakernels`. With `--enable-npu-megakernel`
on NPU, it loads the matching spec after weight processing and KV allocation.
A TP-wide preflight precedes runtime initialization.

## Build on Ascend A5

Supported platform is Atlas A5 only (`ENABLE_PLATFORM_A5=ON`, `AICORE_ARCH=c310`).

Use the matching community SGLang checkout, CANN 9.2.0 or newer, and Ascend HDK 25.6.rc3.1 or newer. Install the A5 `blade==0.3.1` wheel in the same Python environment as SGLang and torch_npu.

For native GLM Verify and Draft, run `python -m pip wheel --no-deps .` in a clean plugin checkout. The Python wheel contains the operator contracts and SGLang entry point. Blade uses the installed CANN toolkit to compile the native operators.

Use the following build for standalone EP tests, C++ examples and other callers that still use handwritten AscendC operators. It requires the SHMEM source tree, the A5 Catlass submodule, CMake and pybind11.

```bash
export SG=/path/to/sglang PLUGIN=/path/to/sgl-npu-mega
# 出包与安装见下文「构建出包并安装」第 3 节
export MODEL=/path/to/GLM-5.2-ModelSlim
bash "$PLUGIN/scripts/launch.sh" sglang_spec
# Stop the preceding service before each comparison:
bash "$PLUGIN/scripts/launch.sh" mega_spec_sglang_draft
bash "$PLUGIN/scripts/launch.sh" mega_spec_fused_draft
```

`SCHEDULING_MODE=static` does not register or load the AICPU package. Dynamic scheduling registers it when `ASCEND_HOME_PATH` is set; `mk-install-cann` remains the explicit installation entry.
Native GLM serving needs the matching Blade wheel and Python-only plugin wheel;
its CANN children are compiled and cached on the serving machine. It does not
require Catlass, SHMEM or `blockrt_ops.so`. The optional legacy platform build
packages handwritten objects under `sgl_npu_mega/operators/runtime/` and sources
under `sgl_npu_mega/operators/ascendc/`; only its callers resolve
`MK_OPERATOR_HOME` and `MK_OPERATOR_SOURCE_DIR` from those directories.
Rebuild and reinstall the plugin wheel on all TP ranks when upgrading to the
matching SGLang version with NPU provider entry-point discovery.

Build, package layout, environment variables, and the boundary between the
two wheels: [docs/packaging_and_wheel_build.md](docs/packaging_and_wheel_build.md).

`bash scripts/ci/ci.sh` builds the wheel, runs operator tests, then GLM forward and MTP. With no `MODEL`, forward uses `weights=synthetic` and constructs weights in process. A checkpoint selects `weights=real`. See [docs/ci.md](docs/ci.md).

## 构建出包并安装（配套 A5 三仓）

配套仓库按 **sglang → megakernel（blade）→ sgl-npu-mega** 的顺序出包安装。
先装 sglang，是因为 SGLang 通过 general plugin entry point 发现本仓 provider；先装 `blade`，
是因为本仓 `pyproject.toml` 依赖 `blade==0.3.1`。三仓必须使用同一
Python 解释器、同一 CANN；不要混用 cp311/cp312 或不同 CANN 编出的 whl。完整顺序也见
[../megakernel/README.md](../megakernel/README.md)。

公共环境（按实际路径替换）：

```bash
export ROOT=/path/to/mega_oss
export PY=/path/to/python3          # 需带 pip、torch、torch_npu、pybind11、setuptools、wheel、build
export CANN_DIR=/usr/local/Ascend/cann-9.2.0
export SHMEM_HOME_PATH=/path/to/shmem   # 目录里应有 include/shmem.h
source "$CANN_DIR/set_env.sh"
export PATH="$(dirname "$PY"):$PATH"
unset PYTHONPATH MEGA_KERNEL_HOME MEGA_KERNEL_DIR MK_OPERATOR_HOME MK_SOURCE_DIR MK_WHEEL_ARTIFACTS
```

### 1. sglang

NPU 出包使用 `python/pyproject_npu.toml`。下面步骤临时替换 `pyproject.toml`
并补 `README.md` / `LICENSE` 软链，构建后恢复：

```bash
cd "$ROOT/sglang"
cp -p python/pyproject.toml /tmp/sglang-pyproject.toml.bak
cp python/pyproject_npu.toml python/pyproject.toml
ln -s ../README.md python/README.md
ln -s ../LICENSE python/LICENSE

export SGLANG_BUILD_RUST_EXTS=none
export SETUPTOOLS_SCM_PRETEND_VERSION="0.5.24.dev0+g$(git rev-parse --short=12 HEAD)"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="$SETUPTOOLS_SCM_PRETEND_VERSION"
(cd python && "$PY" -m build --wheel --outdir "$ROOT/sglang/dist")
"$PY" -m pip install --force-reinstall --no-deps "$ROOT"/sglang/dist/sglang-*.whl

cp -p /tmp/sglang-pyproject.toml.bak python/pyproject.toml
rm -f python/README.md python/LICENSE python/sglang/_version.py
rm -rf python/build python/*.egg-info
```

产物：`sglang/dist/sglang-*.whl`。`--no-deps` 避免拉取 CUDA 侧依赖；全新环境
需先按 SGLang NPU 文档装好 torch/torch_npu 等依赖。仓库有 release tag 时可省略
`SETUPTOOLS_SCM_PRETEND_VERSION`。

### 2. megakernel（blade）

```bash
cd "$ROOT/megakernel"
PYTHON="$PY" bash scripts/build.sh -c -j 32 --install
"$PY" tests/wheel/run_smoke.py --installed
"$PY" tests/wheel/run_smoke.py --wheel dist/blade-0.3.1-*.whl
```

`-c` 清理旧 CMake/output/dist，`--install` 把 `dist/blade-0.3.1-*.whl`
以 `--force-reinstall --no-deps` 装入当前 Python；已有 `output/lib` 时可改用
`--wheel-only`。`import blade` 在 `ASCEND_HOME_PATH` 已设置时会按设计注册 AICPU
包；若设备启用了自定义算子签名校验，先在宿主机执行
`bash "$ROOT/megakernel/scripts/host/disable_custom_op_secverify.sh"`，
否则 `torch_npu` 初始化设备会报 `E30009`。服务启动前执行
`eval "$("$PY" -m blade.env)"`。

### 3. sgl-npu-mega

```bash
cd "$ROOT/sgl-npu-mega"
"$PY" -m pip wheel --no-deps -w dist .
"$PY" -m pip install --force-reinstall --no-deps dist/sgl_npu_mega-*.whl
```

本仓是纯 Python wheel，包含算子契约和 SGLang general plugin 入口；原生 CANN
算子由已安装的 `blade` 在服务机上按需编译，不需要 Catlass、SHMEM 或 CMake。
产物：`dist/sgl_npu_mega-0.3.1-*.whl`。若设置 `SGLANG_PLUGINS`，需包含
`npu_megakernel`。

### 部署与验证

把三个 whl 拷到目标机后，仍按上述顺序安装；部署机只需 CANN 环境，不要 source
两个仓库自己的 `set_env.sh`：

```bash
source "$CANN_DIR/set_env.sh"
"$PY" -m pip install --force-reinstall --no-deps \
  sglang-*.whl blade-*.whl sgl_npu_mega-*.whl
eval "$("$PY" -m blade.env)"

cd /tmp
"$PY" - <<'PY'
import importlib.metadata as m
import sglang, blade, sgl_npu_mega
from sgl_npu_mega import operators
from sgl_npu_mega.integration.graph_backend import MegaGraphBackend
print(m.version("sglang"), m.version("blade"), m.version("sgl-npu-mega"))
print([e.name for e in m.entry_points(group="sglang.srt.plugins")])
PY
```

Profile 窗口内每个 scheduler 进程写到自己那次 SGLang capture 目录下的
`A5-10_<pid>_<ts>_ascend_pt/bladert/`，转换后的 trace 是
`bladert/bladert_trace_view.json.gz`；转换中间 JSON 会删除，只留压缩 trace
与原始 `.data` / metadata。`bladert/bladert_status.json` 是每 rank 的窗口状态：start 后为 `running`，stop 后为 `succeeded`、`partial` 或 `failed`，包含 trace 路径、错误、capture/raw 计数和 graph_id；`partial` 表示 trace 已写出但 profile 来源有错误。多 rank 汇总检查暂不内置。`MK_PROFILE_MAX_STEPS` 默认 `2`，按图分配额度，限制单次窗口内每个图 AICore 静态 launch 采集步数；显式 `0` 表示不限步数。非法值会在写环境变量前拒绝本次 MK 跟随开窗，只记录错误，不影响 SGLang 原生 profile 或推理服务。`PROFILE_FILTER_LEVEL` 默认 `0`，静态服务不需要设成 `3`。`/start_profile` 也可用 SGLang 的 `num_steps` 提前结束窗口。
关窗时会把兼容用的 `dag_nodes_target.txt` / `dag_nodes_draft.txt` 拷进 `bladert/`，并把本进程内存里的 graph registry 写成 `graph_registry_<pid>.jsonl` 及其引用的独立算子表。建图时只在内存记录，每个 `(target|draft, graph_id)` 保留最近一次构建，最多 64 个 graph；因此 profile 关闭时建图路径没有文件 IO，窗口开始前已建的图也会在 stop 时一并写出。固定 DAG 只保留给旧工具。
target 与 draft 靠事件上的 `graph_id` 区分（各自一张图）；`T_` / `D_` 前缀只在缺少
per-capture 算子表（`static_ops_*.txt`）时才出现，服务路径通常有该表，它会覆盖前缀。

运行期环境变量与两个 whl 的边界见
[docs/packaging_and_wheel_build.md](docs/packaging_and_wheel_build.md)。

## 运行期环境变量

服务进程会读的变量、默认值，以及两个 whl 的边界，以 [docs/packaging_and_wheel_build.md](docs/packaging_and_wheel_build.md) 第 4 节为准。下面是同一份清单，方便在本页查阅。部署只需要 CANN 自己的环境，再 `eval "$(python -m blade.env)"`。`SCHEDULING_MODE` 默认 `static`，`MK_SOURCE_DIR` 默认从已安装的 `blade` 包解析，都不必再 export。

`ensure_operator_home()` 不修改 `LD_LIBRARY_PATH`。glibc 在进程启动时读这个变量，进程内再改对当前进程无效。`SCHEDULING_MODE` 在 `import blade.graph.compile.scheduling` 时读一次，之后再改无效。

### 进程启动前必须已有

这些来自 CANN 的 `set_env.sh`，不在两个 whl 里。

`import blade` 会按设计把 AICPU 包注册进 CANN。若设备启用了自定义算子签名校验，
先在宿主机执行 `bash ../megakernel/scripts/host/disable_custom_op_secverify.sh`；
否则 `torch_npu` 初始化设备会报 `E30009`。容器内的 `npu-smi set` 不可用，脚本会
拒绝在容器内执行。

| 变量 | 谁读取 | 不设置时 |
| --- | --- | --- |
| `LD_LIBRARY_PATH`（CANN `lib64`） | 动态链接器；`ctypes.CDLL("libascendcl.so")` | `libascendcl.so` 找不到 |
| `ASCEND_HOME_PATH` | `dynamic` 模式下 `import blade` 的 AICPU 注册（`blade/graph/install.py`）；torch_npu | 跳过注册，import 继续。注册失败时再执行 `mk-install-cann` |
| `ASCEND_TOOLKIT_HOME` | 构建期必需。运行期 `SCHEDULING_MODE=dynamic` 的融合编译读本机这个变量；没有则依次用 `ASCEND_INSTALL_PATH`、`ASCEND_HOME_PATH`、`/usr/local/Ascend/ascend-toolkit/latest` | 都没有时动态融合报错。默认 `static` 不走这条路径。部署仍要先 source CANN 的 `set_env.sh`，与 SGLang 相同 |
| `ASCEND_RT_VISIBLE_DEVICES` | CANN runtime（`pk_launch.cpp` 把可见 ID 转成物理 ID） | 未设置时使用全部可见设备 |

### 安装后自动生效，部署不要 export

| 变量 | 默认 | 谁读取 | 覆盖方式 |
| --- | --- | --- | --- |
| `SCHEDULING_MODE` | `static` | `blade/graph/compile/scheduling.py`（import 一次） | 进程启动前设为 `dynamic` 才启用 AICPU 调度和运行期跨算子融合 |
| `MK_OPERATOR_HOME` | 初始化运行时时指向 `sgl_npu_mega/operators/runtime` | `paths.py`；`blade/graph/constants.py`；`graph.cpp` | 该目录或其中的 `lib/` 已有 `blockrt_ops.so`，且和 wheel 不同时，预先 export 的值会盖住 wheel，并发出 `RuntimeWarning` |
| `MK_OPERATOR_SOURCE_DIR` | 初始化运行时时指向包内 `operators/ascendc` | 运行期融合 `kernel_fusion.cpp`（环境变量优先于编译期宏） | 显式 export 指向另一份算子源码 |
| `MK_SOURCE_DIR` | 不导出。`libmk_system_builder.so` 位于 `blade/lib` 或 `output/lib` 时，上溯到包含 `blade/` 的目录；`import blade` 且包内有 `blade/` 时写入同一路径 | `project_path.h` | 显式 export 优先，用于布局不符合上述两种目录的情况 |

### 可选开关（不设即用默认）

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `SGLANG_NPU_FUSE_DRAFT_DECODE` | `0` | `1` 开启 fused draft decode。只接受 `0` 或 `1` |
| `MK_FUSED_DRAFT` | 未设置 | **已废弃**。只要出现在环境里，`draft_mode()` 直接报错 |
| `SGLANG_ASCEND_DRAFT_MODE` | 未设置 | **已废弃**。只要出现在环境里，`draft_mode()` 直接报错 |
| `MK_FUSED_DRAFT_STEP_OPT` | `0` | 融合 MTP proposer 还要它和 `MK_FUSED_DRAFT` 都是 `1` / `true` / `yes` / `on`。`MK_FUSED_DRAFT` 出现即报错，所以服务启动检查之后到不了这条 |
| `MK_TRITON_SUPPORT_ENABLE` | `0` | `1` 时注册 Triton 算子，并让 GLM-5.2 attention 走 Triton indexer RoPE |
| `MK_GLM52_FUSED_ROPE_QUANT` | `1` | `1` 开启 fused RoPE quant |
| `MK_GLM52_FUSED_GATEUP_SWIGLU` | `1` | `0` / `false` / `off` 关闭。值为其他内容时，还要没有 expert parallel，且 routed expert 不是 MXFP8，融合才打开 |
| `MK_GLM52_FUSED_DOWN_FINALIZE` | `1` | 仅值为 `1`，并且同样没有 expert parallel、routed expert 不是 MXFP8 时开启 |
| `MK_GLM52_FUSED_GATEUP_UB` | `1` | `1` 开启 gate-up UB fusion |
| `MK_GLM52_DOWN_N_SPLIT` | `0` | `1` 且非 gate-up 时拆 N |
| `MK_MATMUL_ROPE_CAST_IN_PREV` | `0` | 非 `0` 时 matmul+RoPE 在前序算子里做 cast |
| `MK_ALLREDUCE_RSAG` | `1` | `0` 关闭 world size 8、bf16 的 RSAG allreduce |
| `MK_ALLREDUCE_ONEHOT` | `1` | `0` 关闭小 batch one-hot allreduce |
| `MK_ALL_GATHER_ONEHOT` | `1` | `0` 关闭小 batch one-hot all-gather |
| `MK_PREWARM_BATCH_SIZES` | 空 | 非空时按列出的 batch 预热图 |
| `MK_PREWARM_MIN_FREE_MB` | `4096` | 预热前要求的空闲显存（MB） |
| `MK_PREWARM_KV_UPPER` | `128` | 预热用的 KV 上界 |
| `MK_PREWARM_MTP` | 空 | 非空时按规格预热 MTP 图 |
| `MK_MTP_GRAPH_CAPACITY` | 空 | MTP 图容量 |
| `MK_MTP_VALUE_HASH` | `0` | `1` 时把 paged/indexer 字段值折进 MTP 图哈希 |
| `MK_MTP_VALUE_HASH_FIELDS` | 空 | 参与哈希的字段子集 |
| `MK_MTP_DEBUG` | 空 | 非空开启 MTP 调试日志 |
| `MK_DUMP_ENABLE` | 空 | `1` / `true` / `yes` / `on` 要求 tensor dump。加载的 `blade_runtime` 必须是 Dump 构建 |
| `MK_DUMP_MODE` | `semantic` | `semantic` / `ops` / `both` |
| `MK_DUMP_LAYERS` | 空 | 层过滤 |
| `MK_DUMP_NAME_REGEX` | 空 | 算子名正则 |
| `MK_DUMP_INPUTS` | `1` | `0` / `false` / `no` / `off` 不 dump 输入 |
| `MK_DUMP_WEIGHTS` | `0` | `1` / `true` / `yes` / `on` dump 权重 |
| `MK_DISABLE_MEMORY_REUSE` | 未设置 | 值为 `1` 时关闭显存复用。其他取值保持复用 |
| `MK_LOG_PATH` | 未设置 | builder 日志落盘路径；按 PID 拆成独立文件追加写入，不重定向 stdout |
| `MK_PROFILE_DIR` | 未设置 | 兼容 DAG（`dag_nodes_*.txt`）的建图目录。graph registry 改为进程内存记录，stop 时写入本次 capture 的 `bladert/` |
| `MK_PROFILE_STRICT` | 未设置 | `1` 时 device profile 导出/校验失败向上返回，供 CI fail-fast；默认只记录错误和 `partial` 状态 |
| `ENABLE_PROFILE` | 未设置 | `on` / `true` / `yes` / `1` 打开 host profiling。运行中可以改 |
| `ENABLE_PROFILE_AICORE` | 未设置 | 同上，打开 AICore profiling。依赖 `ENABLE_PROFILE` |
| `PROFILE_FILTER_LEVEL` | 未设置 | profiling 过滤级别 |
| `MK_HOST_PROFILE_MAX_MB` | `1024` | host buffer 总上限（MiB），分块动态增长；硬上限 `16384`，超过后停止本次窗口 MK profiling 并 warning |
| `MEGA_PROFILE_OUTPUT_DIR` | 未设置时用 `mega_profile/` | profiling 输出根 |
| `MEGA_PROFILE_HOST_OUTPUT_DIR` | 未设置时落在上面的 `host/worker_<pid>` | host profiling 输出目录 |
| `SHMEM_HOME_PATH` | 未设置 | 仅旧手写通信算子需要；Native HCCL 路径不依赖 SHMEM。编译期指向 shmem 源码仓（目录里有 `include/shmem.h`，或安装前缀下的 `shmem/include/shmem.h`）。未设置时带通信的算子编不过。动态融合同样读这个变量。不用 pip 包 `cann-shmem`：1.8.0 的 wheel 缺少 `src/host_device`，设备侧 `#include "shmem.h"` 会在算子代码之前失败。不要 source shmem 自己的 `scripts/set_env.sh`，它会改写这个变量 |
| `MK_CATLASS_ROOT` | 未设置。从 `MK_OPERATOR_SOURCE_DIR` 上溯：whl 用包内 `third_party/`，源码树用仓库 `3rdparty/` | 动态融合的 Catlass 根，下面应有 `catlass/include`。显式设置时优先于自动查找 |
| `SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE` | `0` | `1` 时图更新走严格检查 |
| `SGLANG_ASCEND_AUDIT_DIR` | 未设置 | 非空则写 audit |
| `SGLANG_ASCEND_AUDIT_ROUNDS` | `4` | audit 轮数上限 |
| `GLM52_WEIGHT_DEBUG` | `0` | `1` 打印权重加载调试信息 |

### 部署不要设置

| 变量 | 原因 |
| --- | --- |
| `MEGA_KERNEL_HOME` | megakernel 的构建输出，不是算子根。blade 不读它来找算子。插件仅在该目录已有 `blockrt_ops.so` 时把它当作覆盖并告警 |
| `MEGA_KERNEL_DIR` | 已弃用。未设 `MK_PROFILE_DIR` 时使用 `$MEGA_KERNEL_DIR/tools/profile`。这个变量也没有时，改用当前工作目录下的 `tools/profile`，不需要手写算子载荷 |

### 服务进程不读取

服务进程不读 `CANN_DIR`、`ARCH_PREFIX`、`ENABLE_PRE_DISPATCH`、`MK_WHEEL_ARTIFACTS`、开发树 `PYTHONPATH`、`SG`、`DEVICE_ID`、`NPU_ID`、`DEVICE_IP`、`MK_DEVICE_OS_PASS`、`MK_TRITON_ASCEND_WHEEL`。`operators/ascendc` 下的独立脚本还会读 `DEVICE_ID` 和 `GEN_DATA_QUANT_BACKEND`，那不是服务路径。

## Dispatch

`scripts/launch.sh` 的模式名区分**两个独立维度**：谁执行 target / draft 的模型计算
（`sglang` / `mega`），以及 draft 的多步是否被融合成一次 MK 图（`fused` / `no_fuse`）。
「换 draft 模型实现」和「关掉多步融合」不是一回事，不能互相当别名。是否开 NextN
由 `spec` / `nospec` 表示。

| 模式 | target 实现 | NextN | draft 实现 | 多步融合 | `MK_DRAFT` / `FUSE` | 可运行 |
| --- | --- | --- | --- | --- | --- | --- |
| `sglang_nospec` | SGLang | 关 | — | — | `0` / `0` | 是 |
| `sglang_spec` | SGLang | 开 | SGLang host EAGLE | — | `0` / `0` | 是 |
| `mega_nospec` | MK | 关 | — | — | `0` / `0` | 是 |
| `mega_spec_sglang_draft` | MK | 开 | SGLang host EAGLE | — | `0` / `0` | 是 |
| `mega_spec_fused_draft` | MK | 开 | MK | 是（N−1 步一次图） | `1` / `1`（默认） | 是 |
| `mega_spec_no_fuse_draft` | MK | 开 | MK | 否（每步一次图） | `1` / `0` | 是 |

两个维度由两个独立开关控制，对应 `docs/SGLang接入.md` §3.2 的方案 5 双模式：

- `SGLANG_NPU_MK_DRAFT_DECODE=1`：MK 执行 draft 模型（切模型实现）。
- `SGLANG_NPU_FUSE_DRAFT_DECODE=1`：把递推的 N−1 步融合成一次 MK 图（切 loop 归属）。

融合要求 MK 先接管 draft 模型，所以 `FUSE=1` 且 `MK_DRAFT=0` 会直接报错。
`MK_DRAFT` 未设置时跟随 `FUSE`，只设旧变量的部署行为不变。

`mega_spec_no_fuse_draft`（场景 B / 方案 3 的 decode 路径）由
`integration/draft_step.py` 接线：`EAGLEDraftCudaGraphRunner.can_run_graph` 被置为
false，SGLang 继续用 `draft_forward` 逐步驱动；`ModelRunner.forward` 上的 AROUND 钩子
把符合条件的单个 draft decode step 换成 MK 单步执行，返回 logits 交回 SGLang。
因此 **sampler 留在 SGLang，支持 top-k / top-p / temperature**；融合模式只支持 top-1。
两个钩子都走 `HookRegistry`，不改 SGLang 源码。draft extend 仍由 SGLang 执行。

旧名 `off` / `off_target` / `target` / `native` / `decode_loop` 仍可用，会打印别名提示；
`mega_spec` / `mega_spec_fuse_draft` 是 `mega_spec_fused_draft` 的简写。
`--print-config` 打印 `target_impl` / `draft_impl` / `draft_fused` / `supported`，不启动服务；
`--help` 列出完整清单。启动模式名和 `integration/policy.py` 内部的 `draft_mode()` 取值
（`native` / `decode_loop`）是两套东西，不要混用。不要设置 `MK_FUSED_DRAFT` 或
`SGLANG_ASCEND_DRAFT_MODE`，这两个是 retired 开关。

`sglang_nospec` / `mega_nospec` compare decode without NextN;
`sglang_spec` / `mega_spec_sglang_draft` / `mega_spec_fused_draft` compare stock, MK target
with SGLang host draft, and MK target with MK fused draft decode. All keep overlap;
prefill and draft extend always use SGLang.

The GLM plugin uses the KV pool owned by SGLang. The default path keeps
SGLang's interleaved RoPE layout and records the native pool's FP8 writes in
the MK graph. If SGLang enables MLA preprocessing, the plugin selects
MlaPrologV3 with the corresponding split-half layout.

The plugin subclasses NPUCudaGraphBackend only for GLM target decode/verify
and NextN draft-decode runners. The host capture loop builds native fallback graphs
and separate BlockRT sessions for each supported fixed-query batch bucket. Only the native
forward is captured inside NPUGraph. BlockRT records on initialized template
buffers with the actual KV pools; it does not replay speculative tokens at capture.
Target capture entry and Session availability are committed across TP ranks once,
before publication. Target replay selects from committed sessions using SGLang's
replicated batch metadata; it does not repeat a CPU readiness vote. Draft retains
its per-step admission vote because its decode-loop and PD handoff are dynamic.
A miss uses the existing native graph or eager path; replay failures propagate.
The backend owns sessions until cleanup.
With N=7 the independent native extend provides d1 and hidden; one session computes
six suffix steps and EAGLE verifies eight rows. No fused extend or cross-round
candidate lease. Look for `capture_target_verify` / `replay_target_verify` and
`capture_draft_decode` / `replay_draft_decode` on all eight ranks. Unsupported sampling
should produce host_verify or host_decode and no draft replay on that request
(the dispatch log records first occurrences, not a per-request trace).
