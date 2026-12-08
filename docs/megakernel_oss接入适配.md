> **⚠️ 本文已被取代（2026-11-26）。**
> runtime 底座已从 `for-sgl-npu-mega` 换成 `oss-sgl-npu-mega` 并把
> `mega_rebuild_open_source` 的 24 笔重构回合进来（`mk` → `blade`/`pk_runtime`、
> 对外公开头 9 → 5）。当前权威文档是 megakernel 仓里的
> `docs/megakernel_oss_sync_adaptation.md`（含回合分析、冲突决议、本仓的迁移
> 步骤与本轮已落地的改动）。本文保留作为历史对照：其中的
> `namespace mk` / `pk_static.h` / `native_system_args.h` / `operator_sync.h` 等
> 路径均已不再适用。
>
> **📌 2026-12-07 补充：** 现行统一口径见 [megakernel-plugin-design.md](megakernel-plugin-design.md)。
> 本文描述的「子模块 + `blockrt==0.1.1`」形态已再次变化——现在是 pip 依赖 `blade==0.3.2`，`3rdparty/` 里没有 megakernel 子模块（统一设计 §1.1、§12）。
> 本文 §7 提到的 `SGLANG_ENABLE_NPU_MEGAKERNEL_PLUGIN`、`SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE`、`plugin.py` 装 AROUND 钩子，在当前代码里都不存在。

# 基于 megakernel_oss 接入 SGLang 与 sgl-npu-mega

本文按 2026-11-24 工作区里的实际检出重写。`./megakernel` 的分支是 `for-sgl-npu-mega`。模型和算子的服务副本已经在 `sgl-npu-mega`；runtime 底座用 `./megakernel_oss`。

| 目录 | 分支 | HEAD | 时间 |
| --- | --- | --- | --- |
| `./megakernel` | `for-sgl-npu-mega` | `6f13c4936` | 2026-11-23 17:27 |
| `./megakernel_oss` | `mega_rebuild_open_source` | `ba69d3715` | 2026-11-24 10:20 |
| `./sgl-npu-mega` | `develop` | `164ec89` | 2026-11-24 19:26 |
| `./sgl-npu-mega/3rdparty/megakernel` | 脱离 HEAD，`.gitmodules` 写 `codex/npu-graph-runtime` | `2ee541b69` | 2026-11-24 15:42 |
| `./sglang` | `codex/ascend-glm52-megakernel` | `3321cbac13` | 2026-11-24 11:52 |

`docs/architecture.md` 写子模块跟踪 `for-sgl-npu-mega`。当前 `.gitmodules` 和子模块 HEAD 是 `codex/npu-graph-runtime` 的 `2ee541b69`。`2ee541b69` 包含 `for-sgl-npu-mega`，并在其后多 12 笔提交。插件源码依赖这 12 笔里的接口。

两边的 merge-base：

```
7c2dca633cef1e60fc704e5e5ddaacce2813ae9b
2026-11-17 10:29:40 +0800   （提交时间；作者时间是 2026-11-16 10:14:48）
merge br_personal/c00959233/mtp_staging_direct into mega_rebuild
```

`git log --date=short` 看到的是作者时间 `2026-11-16`，`git log --format=%ad` 与 `%cd` 会差一天。按哈希对，不要按日期对。

此后 `for-sgl-npu-mega` 15 笔，`mega_rebuild_open_source` 28 笔。两边都不是对方的祖先。

`mega_rebuild_matmul_3ops_rebase_1022`（`d2bb1c441`）上的 `matmul_v3`、`quant_batch_matmul_v3`、`quant_batch_matmul_v4`、`batch_matmul_v3`、`transpose_batch_mat_mul` 不在这五个检出里。本文不把它们列入搬迁清单。

## 1. 接入之后各仓留什么

| 层 | 仓库 | 留下 | 不留 |
| --- | --- | --- | --- |
| L1 | `sglang` | `install_megakernels` 的三个时点、bucket、NPU graph、TP 投票 | 新的 megakernel 钩子 |
| L2 + L3 | `sgl-npu-mega` | `integration/`、`models/glm52/`、`layers/`、`operators/` | 从 `blockrt.models` 再维护一份 GLM |
| L4 | 以 `megakernel_oss` 为底，合入 `for-sgl-npu-mega` 的插件接缝，再合入子模块多出的 12 笔 | `blade/`、`aclrtLaunchMega`、`aclrtLaunchMegaStatic`、`GraphUnit`、`MegaCapture`、`blade/callbacks` | `examples/`、仓内 Catlass、`aclrtLaunchMegaWithGraphId` |

算子 C++ 已经在 `sgl_npu_mega/operators/ascendc`。`for-sgl-npu-mega` 的 `00330445b` 就是把 `examples/` 和仓内 Catlass 从 runtime 仓删掉。不要把算子拷回 megakernel。开源分支仍带着 `examples/operators`，那些文件是 `pk_runtime` 改名的对照，不是第二份服务实现。

## 2. `for-sgl-npu-mega` 在 `7c2dca633` 之后的 15 笔

提交从旧到新：

| 提交 | 说明 |
| --- | --- |
| `090a3c13d` | 适配文档说明 |
| `00330445b` | 去掉 `examples/` 和 thirdparty 里的 Catlass，本仓只留 runtime。callback 从 `examples/callbacks` 原样挪到 `blade/callbacks` |
| `f0ed64acd` | 图缓存终态由上层持有，实施计划单独成文 |
| `4c1de2964` | 增加单张 `GraphUnit`，插件捕获时不自带缓存 |
| `8911fe742`、`97f02dd48`、`3e1926d1f`、`b0cda07e4`、`d1c4bcf96` | 五笔文档：SGLang 插桩，以及方案 1 的 warmup |
| `213468a44` | 文档。补方案 3 的 backend 替换点。它在 `e464709fd` 之前，不在下面四笔代码说明里 |
| `e464709fd` | 文档。记下方案 3 的四项决定 |
| `fe39dd254`、`59bdab9eb`、`8a5500265`、`6f13c4936` | 混图收成一张 Session；warmup 和记录走访拆开，避免 `ModelCache` 再建一张图 |

`00330445b` 的 diff 是 708 个路径变更（约 700 个删除 + 7 个重命名 + 31 行新增，−130733 行）。重命名是 callback：

- `examples/callbacks/print_callback/` → `blade/callbacks/print_callback/`
- `examples/callbacks/skip_inactive_callback/` → `blade/callbacks/skip_inactive_callback/`
- `examples/callbacks/swizzle_callback/` → `blade/callbacks/swizzle_callback/`
- `examples/callbacks/CMakeLists.txt` → `blade/callbacks/CMakeLists.txt`

删掉的树包括 `examples/operators/`（全部算子）、`examples/models/`（`glm_5_2`、`qwen3-30B`、`ffn`）、`examples/demo/`、`examples/ops/`。Python 模型封装和算子封装没有删，仍在：

- `python/blockrt/models/glm_5_2/`
- `python/blockrt/models/deepseek_v3_2/model_args.py`
- `python/blockrt/models/model_cache.py`
- `python/blockrt/ops/ascendc/*.py`
- `python/blockrt/ops/triton/`

除删除和文档外，真正改过的代码是：

| 路径 | 变化 |
| --- | --- |
| `CMakeLists.txt` | 不再编 examples |
| `blade/builder/python/CMakeLists.txt` | include 改为 `blade/callbacks` |
| `blade/builder/src/CMakeLists.txt` | callback 源文件改到 `blade/callbacks` |
| `blade/builder/src/fusion/kernel_fusion.cpp` | +19。`resolveKernelSourcePath` 在 `MK_OPERATOR_SOURCE_DIR` 下查找，并剥掉 `examples/operators/`、`operators/` 前缀。插件算子不在 runtime 仓里时靠这段找到源文件 |
| `blade/builder/src/launch_plan/skip_inactive_prepare.cpp` | 只改注释，把 callback 路径写成 `blade/callbacks` |
| `python/blockrt/models/model_cache.py` | +6 / −31。注释改成方案 3 的过渡容器，淘汰逻辑还在 |
| `python/blockrt/runtime/graph_unit.py` | 新增。`GraphUnit`、`capture_units` |
| `python/blockrt/runtime/model_cache.py` | 新增。再导出 `blockrt.models.model_cache` |
| `tests/runtime/host/test_graph_unit.py` | 新增 |

这条分支没有 `namespace pk_runtime`，也没有 `blade/runtime/include/pk_kernel_args.h`。捕获上下文仍在 `blockrt/ops/registry.py`，还没有 `MegaCapture`，也没有 `blockrt/runtime/registry.py`。

当前 HEAD 的顶层没有 `examples/`、没有 `3rdparty/`。`python/`、`blade/`、`docs/`、`tests/`、`skills/` 还在。

## 3. `megakernel_oss` 在 `7c2dca633` 之后的 28 笔

相对 merge-base：218 个路径，+2994 / −4420。主体是 builder 和 runtime 头文件搬迁，不是新算子。

按时间分成四段：

1. **builder 整理**（`b68cc2345` 至 `cf54996b5`，2026-11-18）。按模块重排文件，拆分 graph builder，查询设备核数并挪动图缓存，删掉一批 native binding 和过时测试。
2. **runtime 公开面**（`df4e37b5e` 至 `edc5550a3`，2026-11-19 至 11-20）。删掉 ko。删掉 `aclrtLaunchMegaWithGraphId`，graphId 留在 `aclrtLaunchMega` 上，`graphId == 0` 走单次上下文。runtime 头文件约束。builder 不再包含 runtime 私有头，算子注册按构图需要激活。整数类型改成固定宽度。AICore trap watchdog 和动态环 parity。除 `aclrtLaunchMega` 与 `aclrtLaunchMegaStatic` 外，runtime 类型和函数进入 `namespace pk_runtime`。
3. **样例跟着改名**（`a610abb6c`、`466ffcc34`）。`examples/` 里算子 kernel 对 runtime 类型的引用改成 `pk_runtime`。声明和调用点补齐。
4. **builder 合入与 A3**（`ec83060ef` 至 `ba69d3715`，2026-11-23 至 11-24）。八笔「合入 builder 整改」，其中两笔标明 A3 异常，最后一笔把 `mega_rebuild_open_source_runtime` 合入 `mega_rebuild_open_source`。

公开头在 `blade/runtime/include/`：`pk_launch.h`、`pk_kernel_args.h`、`pk_types.h`、`pk_static.h`、`pk_scheduler.h`、`operator_sync.h`、`operator_args.h`、`native_system_args.h`、`atomic.h`。

开源树上已经不在旧路径的头：

| 旧路径 | 开源树 |
| --- | --- |
| `blade/runtime/src/inc/device/operator_args.h` | 无。公开头是 `blade/runtime/include/operator_args.h`，设备 kernel 改 include `pk_kernel_args.h` |
| `blade/runtime/src/inc/device/mk_sync.h` | 无。同步在 `operator_sync.h` |
| `blade/runtime/src/inc/common/native_block_context.h` | 无 |
| `blade/runtime/include/pk_kernel_args.h` | 有 |

`examples/operators` 仍在，59 个算子目录与插件 `operators/ascendc` 同名（两边都另有 `common/`、`operator_common/`）。开源分支没有把 examples 删掉。callback 仍在 `examples/callbacks/`，不在 `blade/callbacks/`。相对 merge-base，callback 有实质增量：`skip_inactive_callback.cpp` +69 行，另外四个头/源各改 1 至 2 行。

算子 kernel 的机械改法，以 `zeros_like` 为准，每个算子同一套：

```cpp
#include "pk_kernel_args.h"
const pk_runtime::NativeSystemArgs *sysArgs
pk_runtime::OperatorTiling(sysArgs)
pk_runtime::OperatorWait(sysArgs)
const pk_runtime::OperatorCall invocation(...)
```

算子目录根上的 host 可执行文件把 `#include "megakernel.h"` 换成 `#include "pk_launch.h"`。`register/` 里的 `namespace mk`、`mk::operators`、`mk::SchemaBuilder` 保持不动。

`examples/models` 只动了三处：删 `examples/models/ffn/test_forward.py`，以及 `qwen3-30B` 的 `CMakeLists.txt` 和 `qwen3_model.cpp`。GLM Python 模型没有在这 28 笔里改动。

### 底座前提：换子模块之前必须知道的三件事

这三条决定「换了底座还能不能跑」，与第 5 节的算子搬迁无关。

| 能力 | oss 现状 | 证据 | 本方案是否需要 |
| --- | --- | --- | --- |
| `ascendmk_rt` / `ascendmk_dp` | 仍构建 | `pybind11_add_module` 在 `blade/builder/python/CMakeLists.txt:50`、`:96`；`install(TARGETS ...)` 在 `:117-118`，装到 `${MK_OUTPUT_DIR}/lib` | **需要**。`python/blockrt/__init__.py:107-108` 只加载这两个模块 |
| `libmk_capture.so`（launch 观测） | 仍构建 | `add_library(mk_capture SHARED ...)` 在 `blade/runtime/CMakeLists.txt:209`；源文件 `blade/runtime/src/host/native_launch_capture.cpp` 两边都还在 | **服务捕获会碰到**。`MegaCapture` 无论 DAGGraph 还是 Eager 都会进 `ObserveLaunches`，后者 import `megakernel._launch_capture`。库路径在 `_launch_capture.py:39` |
| `native_torch_rt`（native capture） | oss 自己的 CMake **已删** | `examples/operators/CMakeLists.txt:926-930` 写明 target 已删。`native_compiler.cpp`、`native_capture.cpp`、`native_collective.cpp`、`native_replay.h` 在 oss 上不存在。`native_bind.cpp` 还在，447 行，但已经不是 for-sgl 那份：include 改成 `pk_static.h`，调用改成 `pk_runtime::detail::*`，并且仍 include 已删除的 `native_replay.h` | **服务路径不调用**。`python/megakernel/_runtime.py:41` 只有 `megakernel-native` / `capture_fixed` 会走到。插件 `operators/ascendc/CMakeLists.txt:941-956` 在 `ENABLE_PLATFORM_A3` 或 `A5` 为 ON 时仍编这个 target。不恢复源文件的话 target 会断。阶段 A 第 3 步按 `cf54996b5` 的删除清单先恢复，再改成 `pk_runtime` |

由此三条操作约束：

1. **`libmk_capture.so` 要在进程起来之前就位。** `_launch_capture.py:39` 只认 `${MEGA_KERNEL_HOME}/lib/libmk_capture.so`。文件不存在时 `:41` 抛；文件在、但没在 CANN 之前加载时 `:47` 抛。`ObserveLaunches` 会接住这两种异常，把这次 launch 记成 opaque。`set_env.sh:59-65` 已经在文件存在时把它放进 `LD_LIBRARY_PATH` 和 `LD_PRELOAD`。阶段 A 验收保留 `ls ${MEGA_KERNEL_HOME}/lib/libmk_capture.so`。
2. **`cf54996b5` 删掉的 native 文件先恢复，留不留以后再定。** 该提交共 9 个删除、2 个 CMake 修改，不是整棵 `examples/`。恢复原路径：`blade/builder/include/native_replay.h`、`shared_device_binary.h`，`blade/builder/python/pybind/` 下的 `native_bind.cpp`、`native_capture.cpp`（797 行）、`native_collective.cpp`、`native_compiler.cpp`，以及 `examples/models/ffn/test_forward.py`、两份 `test_shared_device_binary`，并把 `examples/operators/CMakeLists.txt`、`tests/CMakeLists.txt` 里被删的 target 片段加回去。然后把这些源里的 `mk::` / `static_runtime.h` 改成 `pk_runtime` / `pk_static.h`。插件 `operators/ascendc/CMakeLists.txt` 引用的是 `blade/builder/python/native_{bind,capture,collective,compiler}.cpp`，不是 `pybind/` 下那四份。当前 oss 上 `blade/builder/python/native_bind.cpp` 是另一份、已经改过 `pk_runtime` 的文件，仍 include 被删的 `native_replay.h`。恢复之后要让插件 target 指到恢复出来的源，或把源放到插件正在引用的路径。
3. **换底座后整仓重编，不能复用旧产物。** `pk_runtime` 改名改了 mangled name。`aclrtLaunchMega` 的第 10 个参数是带默认值的 `graphId`（`blade/runtime/include/pk_launch.h:108-111`）。用这份新头重编的 9 参调用会得到 `graphId=0`。旧的目标文件仍按 9 参 ABI 去链新的 `libmega.so` 时，被调方会从栈上读到垃圾 graphId。`output/examples/operators/<op>/<op>.o` 和旧 `libmega.so` 都要重出。

另外两条与打包/日志有关：

- `pyproject.toml:9` 写 `dependencies = ["blockrt==0.1.0"]`。合成前后的两个构建版本号都是 `0.1.0`，装错不报错，只静默行为异常。已对齐：runtime 升到 `0.1.1`，依赖改成 `blockrt==0.1.1`，并记下阶段 A 的 commit，安装时两样都核对。
- `python/blockrt/__init__.py:29` 在 import 时 `logger = init_logging()`，内部 `logging.basicConfig(level=DEBUG)` 会抢先占根 logger。第 7 节末尾已要求合入时把 `init_logging` 从 import 路径拿掉。

## 4. 子模块比 `for-sgl-npu-mega` 多出的 12 笔

`2ee541b69` 相对 `6f13c4936` 多 12 笔，`for-sgl-npu-mega` 没有反向提交。插件现在编的是这一版，不是 `6f13c4936` 本身。

代码文件（文档改动另计）：

| 路径 | 变化 |
| --- | --- |
| `blade/builder/include/launch_plan/session.h` | +18 |
| `blade/builder/src/launch_plan/session.cpp` | +150 / −2。`buildGraph` 能找到 `common/utils.h`；一次设备 launch 收成一个 `OpNode` |
| `blade/builder/python/rt_bind.cpp` | +10。把捕获上下文和外部建好的 runtime 交给 graph provider |
| `blade/builder/python/CMakeLists.txt` | +1 |
| `python/blockrt/runtime/registry.py` | 新增。`MegaCapture`，`_get_capture_context` 从 `blockrt.ops.registry` 挪来 |
| `python/blockrt/runtime/capture_aux.py` | 新增 |
| `python/blockrt/runtime/graph_unit.py` | 在 `for-sgl` 的版本上再改 |
| `python/blockrt/runtime/tracer.py` | +99 / −2。认不出输出或观测失败时，这次 launch 不记成节点 |
| `python/blockrt/opnode/opnode.py` | +27 / −0 |
| `python/blockrt/ops/registry.py` | 变薄，符号挪到 `runtime/registry.py` |
| `python/blockrt/__init__.py`、`runtime/__init__.py`、`ops/__init__.py`、`setup.py` | 导出调整 |
| `python/megakernel/ops/tensor_{arithmetic,copy,index}.py` | 捕获相关 |
| `tests/capture/host/test_mega_capture.py` | 新增 |

这 12 笔和开源 28 笔一起改过、并且两边都还留着的文件只有三个：`session.h`、`session.cpp`、`blade/builder/python/CMakeLists.txt`。

`for-sgl` 相对 merge-base 的路径和开源 28 笔的路径也有交集。合完后两边都还在的只有 `blade/builder/python/CMakeLists.txt` 和 `blade/builder/src/CMakeLists.txt`。其余交集全在 `examples/`：开源侧改了这些 kernel、模型和 demo，`for-sgl` 把它们删了。直接 merge 会在这些路径上产生删除/修改冲突，解决办法是保留删除，算子以插件为准。callback 对不上路径：`for-sgl` 把 `examples/callbacks` 重命名到 `blade/callbacks`，开源侧改的仍是旧路径，要按阶段 A 把增量补进新路径。`kernel_fusion.cpp`、`skip_inactive_prepare.cpp`、`python/blockrt/models/model_cache.py` 只有 `for-sgl` 改过，开源 28 笔没动它们。

插件 Python 已经在用 `blockrt.runtime.registry` 和 `blockrt.runtime.graph_unit`。只把子模块换成 `6f13c4936` 或只换成 `ba69d3715`，这些 import 都会断。开源分支上 `graph_unit.py` 不存在，`_get_capture_context` 仍在 `blockrt/ops/registry.py`。

## 5. 算子：插件副本和开源样例

`operators/ascendc` 与 `megakernel_oss/examples/operators` 的算子目录集合相同，59 个，另加两边都有的 `common/`、`operator_common/`。同名相对路径 636 个：490 个字节相同，146 个不同。146 个里有 110 个在把开源侧的 `pk_runtime::` 换回 `mk::`、`pk_kernel_args.h` 换回 `operator_args.h`、`pk_launch.h` 换回 `megakernel.h` 之后与插件一致。剩下 36 个见 5.2。插件多出来的 `__pycache__` 不计入。不一致的分成三类。

### 5.1 机械替换

绝大多数 `register/op_kernel/*.cpp` 和 `<op>/<op>.cpp` 只差第 3 节那两处：设备侧 `operator_args.h` / `mk::` runtime 类型，host 侧 `megakernel.h`。用开源样例整文件覆盖会把插件自己的逻辑盖掉，所以只对确认属于这一类的文件做替换。`namespace mk` 的 host 注册文件不在这一类里。

### 5.2 不能整文件覆盖

这些文件在去掉头文件名和 `pk_runtime::` 之后仍对不上，要人工合并。数字是插件相对开源样例、忽略纯命名空间替换后的增删行量级：

| 文件 | 量级 | 处理 |
| --- | --- | --- |
| `kv_quant_sparse_flash_attention/kv_quant_sparse_flash_attention.cpp` | 约 850 行差 | 以插件为准，只补 `pk_runtime` 调用点 |
| `all_reduce/register/register_all_reduce.cpp` | 约 360 | 插件是 one-shot / RSAG，开源样例仍是 ring。留插件算法，改 runtime 类型 |
| `all_reduce/register/op_kernel/allreduce.h` | 约 300 | 同上 |
| `all_reduce/all_reduce.cpp`、`register/op_kernel/all_reduce.cpp`、`register_all_reduce.h`、`op_host/allreduce_tiling.h` | 数十到一百 | 同上 |
| `all_gather/register/op_kernel/allgather.h` | 约 270 | 留插件 |
| `all_gather/register/register_all_gather.cpp`、`all_gather.cpp`、`op_kernel/all_gather.cpp`、`run_all_gather.sh`、`register_all_gather.h` | 数十到一百八十 | 留插件 |
| `moe_init_routing_v3/` 下 cpp、tiling、`moe_v3_gather_mxfp8_quant.h` | 16 至 140 | 留插件，补 runtime 类型 |
| `grouped_matmul_w4a8/register/op_kernel/grouped_matmul_fused.hpp` | 约 100 | 留插件 |
| `grouped_matmul_w8a8` 的 kernel、register、`weight_quant_a8w8_grouped_mx_matmul.hpp` | 46 至 75 | 留插件 |
| `kv_quant_sparse_flash_attention` 的 register 与 `arch35` 两个头 | 6 至 49 | 留插件 |
| `moe_sort_expertidx_and_token_count` 的 kernel、`moe_finalize_routing_v2` 的 register | 约 13 | 对着 diff 看，不要整文件替换 |
| `matmulA5/matmulA5.cpp` | 2 | 插件 `aclrtLaunchMega` 的 `aicpuBlockDim` 是 4，include 仍是 `megakernel.h`。开源样例是 `pk_launch.h`，`aicpuBlockDim` 是 1。留插件的 launch 参数，只换 include |
| `add_rms_norm/CMakeLists.txt` | 2 | 插件 include `blade/callbacks`，开源样例是 `examples/callbacks`。留插件 |
| `matmulA5_fp8/README.md`、`matmulA5_w4a8/README.md` | 各 2 行说明 | 只改了样例数据目录的路径。留插件 |
| `kv_quant_sparse_flash_attention/register/op_kernel/common/util_regbase.h` | 1 | 插件多 `megakernelContiguousIndices`。留插件 |
| `grouped_matmul_w8a8/register/register_grouped_matmul_w8a8.h` | 1 | 插件多 `MK_DECLARE_OP(tiled_grouped_matmul_w8a8_nd)`。对应 cpp 里的 nd schema 已经算在上一行的 46 至 75 里。留插件 |

`operators/ascendc/CMakeLists.txt` 和开源 `examples/operators/CMakeLists.txt` 不是同一个构建入口。插件这份继续负责编 `sgl_npu_mega/operators/ascendc`，并把 `.o` 装到 `output/examples/operators/<op>/<op>.o`。不要用开源 examples 的 CMake 换掉它。插件 CMake 已经包含 `blade/runtime/include` 和 `blade/callbacks`。kernel 目标的 `DEPENDS` 仍写死 `blade/runtime/src/inc/device/operator_args.h`、`mk_sync.h`、`blade/runtime/src/inc/common/native_block_context.h`，这三份在开源树上不存在，改成 `blade/runtime/include` 里的公开头。同一文件后部的 `configure_file` 还把 `native_block_context.h` 拷到 `output/include`，这份也要换掉。紧挨着的 `native_sync.h` 拷贝在开源树上还在，保留。

### 5.3 只在插件里、开源样例没有

保留，不要因为开源树没有就删：

- `operators/ascendc/common/mk_collective_peer_flag.h`
- `operators/ascendc/common/mk_collective_sync_layout.h`
- `operators/ascendc/all_reduce/register/op_kernel/allreduce_rsag.h`
- `operators/ascendc/moe_init_routing_v3/register/op_kernel/moe_v3_token_scatter.h`
- `operators/ascendc/kv_quant_sparse_flash_attention/tests/` 下 `case_plan.h`、`reference/task.hpp`、`reference/tiling_data.h`

## 6. Python 模型和封装

服务路径以 `sgl-npu-mega` 为准。`for-sgl-npu-mega` 里的 `python/blockrt/models/glm_5_2` 是还没删的第二份，不是更新的那份。

### 6.1 与 `for-sgl` 字节级相同的层

下表是插件路径。`for-sgl` 没有 `layers/` 子目录，对应文件平放在 `python/blockrt/models/glm_5_2/` 根上，文件名相同，内容字节级相同。不用从 runtime 仓再搬一次：

- `layers/linear.py`
- `layers/quant_linear.py`
- `layers/moe.py`
- `layers/layernorm.py`
- `layers/activation.py`
- `layers/elementwise.py`
- `layers/communicator.py`
- `models/glm52/parallel.py`

### 6.2 插件已经分叉、继续留在插件的模型文件

行数是插件文件相对 `for-sgl` 的 diff。`glm5_2_attention.py`、`glm5_2_mtp.py`、`glm5_2_mtp_graph.py` 在 `for-sgl` 上位于 `python/blockrt/models/glm_5_2/modules/`，不在该目录根上。

| 插件文件 | 相对 for-sgl |
| --- | --- |
| `models/glm52/glm5_2.py` | +231 / −160 |
| `models/glm52/glm5_2_mtp_graph.py` | +171 / −116 |
| `models/glm52/prewarm.py` | +96 / −97 |
| `models/glm52/glm5_2_layer.py` | +73 / −59 |
| `models/glm52/glm5_2_attention.py` | +69 / −14 |
| `models/glm52/glm5_2_model.py` | +25 / −35 |
| `models/glm52/glm5_2_mtp.py` | +19 / −8 |
| `models/glm52/weight_loader.py` | +2 / −2 |
| `models/glm52/model_args.py` | +3 / −0 |

后两个是路径级小改。前七个是服务侧已经改过的 GLM 构图、attention、MTP 和 prewarm。合 runtime 时不要用 `blockrt/models/glm_5_2` 覆盖它们。

插件另外还有 `models/glm52/` 下 for-sgl 模型目录里没有的服务文件：`adapter.py`、`build.py`、`spec.py`、`handoff.py`、`execute_only.py`、`vllm_debug.py`、`vllm_handoff.py`。这些留在插件。

### 6.3 算子 Python 封装

`operators/python/` 与 `for-sgl` 的 `blockrt/ops/ascendc/` 文件名对齐，插件多一个 `grouped_matmul_mxfp8.py`。54 个同名文件里，`moe_tiling.py` 字节相同。46 个只改了 import。多数是下面两行，`for-sgl` 仍写 `blockrt.ops.registry` 和 `blockrt.ops.ascendc.blockrt_ops`：

```python
from blockrt.runtime.registry import _get_capture_context
from sgl_npu_mega.operators.python import blockrt_ops
```

`batchmatmul.py`、`grouped_matmul_w4a8.py`、`grouped_matmul_w4a8_finalize.py`、`grouped_matmul_w4a8_swiglu_quant.py`、`indexer_rope.py`、`matmulA5_f32_bf16.py`、`moe_ep.py` 本来就没有 `blockrt_ops` 这行，只换 capture context 的 import。不要给它们补上第二行。`blockrt.runtime.registry` 来自第 4 节那 12 笔，开源分支和 `for-sgl` HEAD 都还没有这个模块。

去掉 import 替换之后仍然不同的封装：

| 文件 | 剩余 diff | 处理 |
| --- | --- | --- |
| `__init__.py` | +2 / −2 | 找不到 `blockrt_ops.so` 的报错文案，以及 `kv_quant_sparse_flash_attention` 的 schema 多了 `contiguous_indices=False`。留插件，和 `util_regbase.h` 的新字段是一对 |
| `allreduce.py` | +121 / −29 | 插件是 one-shot，并在宽度和 token 数满足时走 RSAG。留插件 |
| `all_gather.py` | +75 / −43 | 留插件 |
| `kv_quant_sparse_flash_attention.py` | +4 | 增加 `contiguous_indices`，捕获之外会抛 `NotImplementedError`。留插件 |
| `concat_D.py`、`argmax_v2.py` | 各 1 行 | docstring 里的算子路径改到了 `sgl_npu_mega/operators/ascendc`。留插件 |
| `matmul.py` | 插件少 2 行 | 去掉了一行 shape 打印和一行 `assert`。留插件 |

`kernel_object_path` 仍拼 `MEGA_KERNEL_HOME/examples/operators/<op>/<op>.o`。这一轮不改查找函数。构建继续把 `.o` 装到该路径。

## 7. SGLang 保持的三个时点

`sglang` 分支 `codex/ascend-glm52-megakernel` 已经有这三处。换 runtime 不改时点和返回值。

| 次序 | 位置 | 行为 |
| --- | --- | --- |
| 进程启动 | `load_plugins()` → `sgl_npu_mega.plugin:register` | 登记 `GlmMoeDsaForCausalLM` → `sgl_npu_mega.models.glm52.spec:TARGET`，`GlmMoeDsaForCausalLMNextN` → `NEXTN`。同一函数给 `resolve_decode_backend` 装上已有的 AROUND 钩子，在 NPU 且 binding 接受该 runner 时换成 `MegaGraphBackend`。这一轮不新增钩子 |
| attention backend 之后 | `ModelRunner.init_attention_backends` → `install_megakernels` | 仅 `device == "npu"`，且 `enable_npu_megakernel` 或 `SGLANG_ENABLE_NPU_MEGAKERNEL_PLUGIN`。`prepare` 的异常先记在本 rank，`all_gather_object` 之后任一 rank 有异常就一起 `RuntimeError`。任一 rank 没有 binding 则大家都返回 `None`，之后走原来的 `model.forward` |
| 图回放 | `MegaGraphBackend.replay`；draft 侧 `init_eagle_draft_runtime` | `EagerRunner.execute` 不读 binding，直接 `model.forward`。target 的 Session 在 `replay` 里：`target_supported` 为真才 `_replay_target`，否则回放 NPU graph。`unit.update` 抛 `RuntimeError` 时，除非 `SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE=1`，否则记警告并回放 NPU graph。draft 在 `init_eagle_draft_runtime` 里要求 `binding.role == "nextn"`，之后由 `NpuEagleDraftRuntime.propose_chain` 用 `supports_decode` 准入，再调 `execute_draft_graph` |

`prepare` 的返回值是契约的一部分，不是「有就返回、没有就 `None`」。宿主侧类型是 `NpuBinding | Decline | None`（`sglang/python/sglang/kernels/plugin_kernels/npu/spec.py`）。`Decline(reason, expected)` 里 `expected=True` 表示主动关闭（例如 draft 融合开关没开），宿主按 info 记；其余拒绝按 warning 记，并带原因汇总到 TP 预检里。返回裸 `None` 一律按「意外拒绝」处理。换 runtime 不改这个签名。

图仍是方案 3：`integration/graph_backend.py` 的 `MegaGraphBackend`。同一个 `shape_key` 上 `_graphs` 是 NPU graph，`_sessions` 是 Session。`capture_units` 不在模型里再写一份服务缓存。

`blockrt` 在 import 时调用 `logging.basicConfig`。合入第 4 节时把 `init_logging` 从 import 路径拿掉，日志继续进 SGLang 的 `configure_logger`。

## 8. 实施顺序

### 阶段 A — runtime 合成

底是 `megakernel_oss` 的 `ba69d3715`。不要把 `for-sgl-npu-mega` 直接 merge 上来：`examples/` 下是删除对修改，会成批冲突。顺序固定：

1. 先落 `blade/callbacks` 这 7 个重命名。再把开源分支上 `examples/callbacks/skip_inactive_callback.cpp` 的 +69 行，以及 `print_callback.h`、`skip_inactive_callback.h`、`swizzle_barrier.cpp`、`swizzle_barrier.h` 各约 2 行，补到 `blade/callbacks` 的对应文件。开源分支没有 `blade/callbacks` 这个目录。
2. 带上 `for-sgl` 相对 `7c2dca633` 的这些非删除改动：`graph_unit.py`、`runtime/model_cache.py`、`tests/runtime/host/test_graph_unit.py`、改过的 `python/blockrt/models/model_cache.py`、根 CMake 和两个 builder CMake 里去掉 examples 的部分、`kernel_fusion.cpp` 里按 `MK_OPERATOR_SOURCE_DIR` 解析算子源文件的那段。`skip_inactive_prepare.cpp` 只改了注释。
3. 按 `cf54996b5` 把删掉的 9 个文件和两处 CMake 片段恢复到原路径，再把这些 native 源里的 `mk::` / `static_runtime.h` 改成 `pk_runtime` / `pk_static.h`。插件 CMake 引用 `blade/builder/python/native_*.cpp`，被删文件在 `pybind/` 下，恢复后让 target 指到恢复出来的源。这些文件先留着，编过再决定去留。
4. 删掉算子第二份和仓内 Catlass：`examples/demo`、`examples/ops`、`examples/operators` 里的算子目录、仓内 Catlass。第 1 步已经放进 `blade/callbacks` 的文件留着。第 3 步恢复的路径不要删，包括 `examples/models/ffn/test_forward.py`、`examples/operators/CMakeLists.txt` 里加回的 native target，以及两份 `test_shared_device_binary`。算子和 GLM 服务副本留在 `sgl-npu-mega`。

   删算子样例之前，先把三份只在 `examples/models/glm_5_2/` 里的知识沉淀到 `sgl-npu-mega/docs/`：

   | 文件 | 行数 | 怎么沉淀 |
   | --- | --- | --- |
   | `MOE_TILING.md` | 52 | 两套都留下。现行是插件 `operators/python/moe_tiling.py` 的 `min(num_experts, aicore_count)`，并且 `SessionDesc.moeExpertsPerTile` 是全图一个常量。原文 `ceil(min(E, bs*topk)/32)` 标成已废弃，混批设备验证之后再删。改这个常量要重建 ABI |
   | `README_layer0_post_attention_alignment.md` | 199 | 原样搬到 `sgl-npu-mega/docs/`，文首注明还没按今天的算子重跑。设备重跑留到阶段 E |
   | `README_moe_layer_alignment.md` | 161 | 同上 |
5. `6f13c4936..2ee541b69` 的 12 笔代码。`session.h`、`session.cpp`、`blade/builder/python/CMakeLists.txt` 与开源整改重叠，合并结果要同时满足：`pk_runtime` 公开头、`buildGraph` 找得到 `common/utils.h`、捕获上下文从 pybind 交出去。这 12 笔改的是 `blade/builder/python/rt_bind.cpp`；oss 已经把该文件挪到 `blade/builder/python/pybind/rt_bind.cpp`。oss 的 `SessionOpDesc` 现在只有 `op_type`、`op_name`、indices、shapes、`attrs`，没有 `provider` 等 9 个字段，也没有 `prepareCaptured`。已对齐：字段和 `prepare_captured` 补到 oss 的 `session.h` 和 `pybind/rt_bind.cpp`。设备上的 `capture_target_verify` / `replay_target_verify` 留到阶段 E，不挡这一步的写法。

`aclrtLaunchMegaWithGraphId` 不恢复。只做第 2 步、不删算子样例，runtime 仓里仍会留下第二份算子。第 4 步不要删掉第 3 步刚恢复的文件。

验收：

```bash
python -c "from blockrt.runtime.graph_unit import GraphUnit, capture_units"
python -c "from blockrt.runtime.registry import MegaCapture, _get_capture_context"
```

第 5 步的 9 个字段要单独验。`python/blockrt/opnode/opnode.py` 用 `hasattr` 判断这些字段。漏加不会在 import 期报错，`build()` 会跳过它们，captured launch 不带这些槽位：

```bash
python - <<'PY'
import ascendmk_rt as rt
fields = ("provider", "blocks", "kernelType", "argumentPacket", "functionHandle",
          "placeholderOffsets", "placeholderData", "addressSlotOffsets", "addressSlotTensors")
missing = [f for f in fields if not hasattr(rt.SessionOpDesc, f)]
assert not missing, f"SessionOpDesc 缺字段: {missing}"
assert hasattr(rt.Session, "prepare_captured"), "Session 缺 prepare_captured"
print("captured slots ok")
PY
ls -l "${MEGA_KERNEL_HOME}/lib/libmk_capture.so"
```

`nm` 能看到 `aclrtLaunchMega`、`aclrtLaunchMegaStatic`，看不到 `aclrtLaunchMegaWithGraphId`。`blade/callbacks/skip_inactive_callback/skip_inactive_callback.cpp` 含开源分支那 69 行。

### 阶段 B — 切换子模块

`sgl-npu-mega/.gitmodules` 的 megakernel 分支改成阶段 A 的分支。`MK_SOURCE_DIR` 仍是 `3rdparty/megakernel`，`MK_OPERATOR_SOURCE_DIR` 仍是 `sgl_npu_mega/operators/ascendc`。Catlass 仍用本仓 `3rdparty/catlass` 和 `3rdparty/catlass_a5`。

先不改算子算法。把 `operators/ascendc/CMakeLists.txt` 里三份已经不存在的私有头，以及 `configure_file` 对 `native_block_context.h` 的拷贝，换成公开头。`native_sync.h` 的拷贝保留。确认 `blade/callbacks` 的 include 仍指向子模块。

同时收掉 `blockrt` 的版本歧义。已对齐：合成后的 runtime `setup.py` 升到 `0.1.1`，`pyproject.toml` 改成 `dependencies = ["blockrt==0.1.1"]`，并在该依赖旁边记下阶段 A 的 commit。安装时版本号和 commit 都要对上。改完再装一次，别让环境里留着旧的 `blockrt`。

### 阶段 C — 算子接上 `pk_runtime`

按第 5.1 节对机械差异文件做替换。第 5.2 节的集合通信、MLA、MoE routing、grouped matmul 只改 runtime 类型和 include，算法留插件。第 5.3 节的插件独有头保留。

这一步开始前把旧的编译产物清掉。`pk_runtime` 改名改了 mangled name。用新头重编时，9 参的 `aclrtLaunchMega` 会带上默认 `graphId=0`（`blade/runtime/include/pk_launch.h:108-111`）。旧目标文件按 9 参 ABI 去链新 `libmega.so` 才会读到垃圾 graphId。要重出的是 `output/examples/operators/<op>/<op>.o`、`libmega.so`、`buildGraph`、`ascendmk_rt`、`ascendmk_dp`，以及 `output/lib/libmk_capture.so`。不要混用换底座之前留下的任何 `.o` / `.so`。

Python 封装保持第 6.3 节的 import，以及 `allreduce.py`、`all_gather.py`、`__init__.py` 的插件实现。没有 `blockrt_ops` import 的那 7 个文件不要补第二行。

验收：`zeros_like` 产出 `output/examples/operators/zeros_like/zeros_like.o`。`all_reduce` 仍编出带 RSAG 的 kernel。`python -c "import sgl_npu_mega"` 能加载 `blockrt_ops.so`。

### 阶段 D — 模型保持插件副本

不从 `blockrt/models/glm_5_2` 覆盖 `models/glm52` 和 `layers/`。阶段 A 之后 runtime 仓若还留着 `python/blockrt/models`，服务路径不 import 它。`blockrt.runtime.model_cache` 只作为现有 import 的再导出；SGLang 的多图在 `_graphs` / `_sessions`。

验收：`models/glm52/glm5_2.py` 的 diff 相对今天的插件文件为空。`layers/linear.py` 与今天相同。

### 阶段 E — SGLang 回归

使用现有 `codex/ascend-glm52-megakernel`，不改 `resolve_decode_backend`。

1. `sglang/test/registered/unit/kernel_plugins/npu/test_install.py`
2. `sgl-npu-mega/tests/unit/` 里 `test_glm52_handoff.py`、`test_graph_ownership.py`、`test_rank_admission.py`、`test_capture_backend.py`、`test_resolve_backend.py`
3. 设备上 `scripts/launch.sh sglang_spec`，然后 `mega_spec_sglang_draft`，然后 `mega_spec_fused_draft`（旧名分别是 `off` / `native` / `decode_loop`）
4. 八个 rank 上都有 `capture_target_verify` / `replay_target_verify`。打开 draft 融合后再看 `capture_draft_decode` / `replay_draft_decode`

## 9. 风险

| 风险 | 现象 | 处理 |
| --- | --- | --- |
| 子模块直接改成 `ba69d3715` | `import blockrt.runtime.graph_unit` 失败；算子 `DEPENDS` 找不到 `mk_sync.h`；callback include 指向不存在的 `blade/callbacks` | 先做阶段 A |
| 子模块只改成 `6f13c4936` | 没有 `MegaCapture` 和 `blockrt.runtime.registry`；也没有 `pk_runtime` | 阶段 A 的第 5 步不能省 |
| 直接 merge `for-sgl` 进开源分支 | `examples/` 下删除/修改冲突；漏掉 `kernel_fusion.cpp` 时插件算子源文件解析不到 | 按阶段 A 的五步，不要整支 merge |
| 阶段 A 没带上 `kernel_fusion.cpp` | runtime 仍只在仓内 `examples/operators` 找源文件，插件目录里的算子编不进去 | 阶段 A 第 2 步 |
| 用开源 `examples/operators` 覆盖插件算子 | allreduce 从 one-shot/RSAG 退回 ring；插件独有头被删 | 只做第 5.1 节的机械替换 |
| 用 `blockrt/models/glm_5_2` 覆盖 `models/glm52` | attention、MTP、prewarm 回到 for-sgl 的旧副本 | 阶段 D |
| `session.cpp` 只保留一边 | 要么 `buildGraph` 找不到 `common/utils.h`，要么 runtime 类型和公开头不一致 | 阶段 A 第 5 步同时留下两边的行为 |
| 开源 callback 的 +69 行没补到 `blade/callbacks` | skip-inactive 在开源整改里的修复丢失 | 阶段 A 第 1 步 |

## 10. 不在这一轮

- 不引入 `mega_rebuild_matmul_3ops_rebase_1022` 的 matmul v3 / v4 目录
- 不把 Qwen 注册进 `plugin.py`
- 不恢复 `aclrtLaunchMegaWithGraphId`
- 服务路径不走 `capture_fixed`。`cf54996b5` 删掉的 native 源和两处 CMake 片段先按原路径恢复，再改成 `pk_runtime`，让插件在 A3/A5 打开时仍能编 `native_torch_rt`。这些文件最终留不留，恢复并编过之后再定
- 不把服务用的 `ModelCache` 查表或关图方案写回 runtime
- 不改 `kernel_object_path` 的 `examples/operators` 拼法
- 不在 SGLang 增加新钩子

## 11. 补写与核验记录

### 11.1 本轮补了什么

相对 2026-11-24 初版补过的内容如下。后面对齐过的决定以第 11.3 节为准。

| 位置 | 补的内容 | 为什么必须补 |
| --- | --- | --- |
| 第 3 节末「底座前提」 | `ascendmk_rt`/`ascendmk_dp` 与 `libmk_capture.so` 仍在；oss 自己的 `native_torch_rt` target 已删，阶段 A 第 3 步先把 `cf54996b5` 的文件恢复再改成 `pk_runtime` | 初版只写「搬什么」，没写换底座之后插件 CMake 还会不会编过 |
| 第 7 节 | `prepare` 返回值契约 `NpuBinding \| Decline \| None` | 初版按「有就返回、没有就 `None`」容易误读；插件实际用 `expected=True` 表示主动关闭 |
| 阶段 A 验收 | 9 个 `SessionOpDesc` 字段与 `prepare_captured` 的 `hasattr` 自检，以及 `libmk_capture.so` 的存在性检查 | `opnode.py` 用 `hasattr` 判断字段，漏加不会在 import 期报错，初版那两条验收会假通过 |
| 阶段 A 第 4 步 | 删算子样例之前先沉淀 3 份知识文档 | `MOE_TILING.md` 只在 `examples/models/glm_5_2/`。现行公式和已废弃公式都留下，见第 11.3 节 |
| 阶段 B / 阶段 C | `blockrt==0.1.1` 加 commit 核对、整仓重编禁混用旧产物 | 版本号相同会静默装错；旧 `.o` 按 9 参 ABI 去链新 `libmega.so` 会读到垃圾 graphId |

### 11.2 核验结果

对初版的事实做了机器核验（`comm` / `cmp` / 脚本化全量 diff），除下面两处口径外全部成立：

| 项 | 初版 | 实测 | 处理 |
| --- | --- | --- | --- |
| merge-base 时间 | `2026-11-17 10:29:40` | 这是提交时间；作者时间是 `2026-11-16 10:14:48` | 已在文首注明 |
| `00330445b` 规模 | 696 个删除 | 708 个路径变更（约 700 删除 + 7 个 R100 重命名 + 31 行新增，−130733 行） | 已改 |

通过的关键项（挑 8 条）：

- `2ee541b69` 包含 `for-sgl-npu-mega`，多 12 笔；两侧互不为祖先 —— 成立
- `kernel_fusion.cpp` +19，diff 含 `MK_OPERATOR_SOURCE_DIR` 与 `#ifndef MK_OPERATOR_SOURCE_DIR` —— 成立
- oss 公开头 9 个全在；`blade/runtime/src/inc/{device/operator_args.h,device/mk_sync.h,common/native_block_context.h}` 三份全不在 —— 成立
- 算子同名 636 / 字节相同 490 / 不同 146；把 `pk_runtime::`→`mk::`、`pk_kernel_args.h`→`operator_args.h`、`pk_launch.h`→`megakernel.h`、`operator_sync.h`→`mk_sync.h`、`native_system_args.h`→`native_block_context.h` 归一化之后，**110 个机械差异 + 36 个需人工** —— 与 5.1 / 5.2 一致
- 36 个人工文件逐条列出后全部被 5.2 的表覆盖，无遗漏
- 6.1 的 8 个文件 `cmp` 全部字节相同
- 6.3 的 54 个同名文件、插件独有的 `grouped_matmul_mxfp8.py`、字节相同的 `moe_tiling.py` —— 一致
- `python/blockrt/__init__.py:29` 在 import 期调 `init_logging()` —— 成立

### 11.3 已对齐

| 项 | 决定 |
| --- | --- |
| 捕获槽位 | 9 个字段和 `prepare_captured` 补到 oss 的 `session.h` 与 `pybind/rt_bind.cpp`。设备上的 `capture_target_verify` / `replay_target_verify` 留到阶段 E |
| `native_torch_rt` | `cf54996b5` 删掉的 9 个文件和两处 CMake 片段先按原路径恢复，再改成 `pk_runtime`。插件 target 要指到恢复出来的源。编过之后再决定留不留 |
| `blockrt` 版本 | runtime 升到 `0.1.1`，`pyproject.toml` 改为 `blockrt==0.1.1`，并记下阶段 A 的 commit。安装时版本号和 commit 都核对 |
| MoE tile | 现行公式是 `min(num_experts, aicore_count)`，全图一个常量。旧的 `ceil(min(E, bs*topk)/32)` 标成已废弃，混批设备验证之后再删 |
| 两份对齐 README | 原样搬到 `sgl-npu-mega/docs/`，文首注明还没按今天的算子重跑。设备重跑留到阶段 E |

### 11.4 与其他文档的关系

- `megakernel_oss/examples/models/glm_5_2/native_sglang.md` 描述的是**旧线**（`--model-execution-backend megakernel-native` + `capture_fixed` + 不建 NPUGraph），与本文的 `--enable-npu-megakernel` + `MegaGraphBackend` 不是同一套。native 源文件按第 3 节先恢复，服务入口仍不切到这条旧线。
- 对接文档已从插件原先钉的 `2ee541b69` 拷到本仓 `docs/`：`megakernel-plugin-layered-design.md`、`blockrt_backend_改造与混图.md`、`SGLang接入.md`、`接入实施计划.md`、`审核遗留.md`。这一版包含 `for-sgl-npu-mega` 的原文和其后 12 笔里的修订。新 runtime 分支不再带这五份。
- 当前 `docs/architecture.md:291` 说子模块跟踪 `for-sgl-npu-mega`，与 `.gitmodules` 实际写的 `codex/npu-graph-runtime` 不一致。阶段 B 改完 `.gitmodules` 后把那一行一起改掉。

### 11.5 文档状态

本文提交在 `sgl-npu-mega`。阶段 A 换子模块、阶段 B 改 `.gitmodules` 时以本文为准。
