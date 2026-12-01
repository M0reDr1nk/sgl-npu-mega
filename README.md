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
export SHMEM_HOME_PATH=/path/to/shmem
export SG=/path/to/sglang PLUGIN=/path/to/sgl-npu-mega
source "$PLUGIN/scripts/set_env.sh"
bash "$PLUGIN/scripts/build.sh"
export MODEL=/path/to/GLM-5.2-ModelSlim
bash "$PLUGIN/scripts/launch.sh" off
# Stop the preceding service before each comparison:
bash "$PLUGIN/scripts/launch.sh" native
bash "$PLUGIN/scripts/launch.sh" decode_loop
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

## 运行期环境变量

服务进程会读的变量、默认值，以及两个 whl 的边界，以 [docs/packaging_and_wheel_build.md](docs/packaging_and_wheel_build.md) 第 4 节为准。下面是同一份清单，方便在本页查阅。部署只需要 CANN 自己的环境，再 `eval "$(python -m blade.env)"`。`SCHEDULING_MODE` 默认 `static`，`MK_SOURCE_DIR` 默认从已安装的 `blade` 包解析，都不必再 export。

`ensure_operator_home()` 不修改 `LD_LIBRARY_PATH`。glibc 在进程启动时读这个变量，进程内再改对当前进程无效。`SCHEDULING_MODE` 在 `import blade.graph.compile.scheduling` 时读一次，之后再改无效。

### 进程启动前必须已有

这些来自 CANN 的 `set_env.sh`，不在两个 whl 里。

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
| `MK_DUMP_ENABLE` | 空 | `1` / `true` / `yes` / `on` 要求 tensor dump。加载的 `ascendmk_rt` 必须是 Dump 构建 |
| `MK_DUMP_MODE` | `semantic` | `semantic` / `ops` / `both` |
| `MK_DUMP_LAYERS` | 空 | 层过滤 |
| `MK_DUMP_NAME_REGEX` | 空 | 算子名正则 |
| `MK_DUMP_INPUTS` | `1` | `0` / `false` / `no` / `off` 不 dump 输入 |
| `MK_DUMP_WEIGHTS` | `0` | `1` / `true` / `yes` / `on` dump 权重 |
| `MK_DISABLE_MEMORY_REUSE` | 未设置 | 值为 `1` 时关闭显存复用。其他取值保持复用 |
| `MK_LOG_PATH` | 未设置 | builder 日志落盘路径；同时把 stdout 重定向到该文件 |
| `MK_PROFILE_DIR` | 未设置 | 插件 profiling 输出目录 |
| `ENABLE_PROFILE` | 未设置 | `on` / `true` / `yes` / `1` 打开 host profiling。运行中可以改 |
| `ENABLE_PROFILE_AICORE` | 未设置 | 同上，打开 AICore profiling。依赖 `ENABLE_PROFILE` |
| `PROFILE_FILTER_LEVEL` | 未设置 | profiling 过滤级别 |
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

`scripts/build.sh` 固定 `ENABLE_PLATFORM_A5=ON`、`ENABLE_PLATFORM_A3=OFF`。服务进程不读这两个开关，也不读 `CANN_DIR`、`ARCH_PREFIX`、`ENABLE_PRE_DISPATCH`、`MK_WHEEL_ARTIFACTS`、开发树 `PYTHONPATH`、`SG`、`DEVICE_ID`、`NPU_ID`、`DEVICE_IP`、`MK_DEVICE_OS_PASS`、`MK_TRITON_ASCEND_WHEEL`。`operators/ascendc` 下的独立脚本还会读 `DEVICE_ID` 和 `GEN_DATA_QUANT_BACKEND`，那不是服务路径。

## Dispatch

Enable the target with `--enable-npu-megakernel`. Draft decode fusion is independently
opt-in via `SGLANG_NPU_FUSE_DRAFT_DECODE=1`. Do not set `MK_FUSED_DRAFT` or
`SGLANG_ASCEND_DRAFT_MODE`. `off_target` / `target` compare decode without NextN;
`off` / `native` / `decode_loop` compare stock, MK target only, and MK target plus
fused draft decode. All keep overlap; prefill and draft extend always use SGLang.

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
