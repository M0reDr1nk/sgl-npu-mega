# 双 whl 出包构建方案

"> **📌 现行（2026-12-07 按 `ba459b0` 与载荷改名后的代码重写）。** 出包与部署的流程口径也见 [megakernel-plugin-design.md](megakernel-plugin-design.md) §12；运行期开关的权威清单在仓库根 [README.md](../README.md) 的「运行期环境变量」，本文不再重复维护。
>
> 本轮变化的四件事：载荷库改名为 `ascendc_ops.so`（旧名 `blockrt_ops.so` 在探测链里继续兼容，`artifacts.json` 增加 `operator_so`）；SHMEM 与 Catlass 输入整体移除（构建与运行都不再需要）；`operators/python/` 已撤销，手写算子源码在 `operators/ascendc/` 并由 `_payload.py` 加载；插件版本 `0.3.2`、依赖 `blade==0.3.2`。

本文是 **megakernel**（PyPI 名 `blade`，当前 `0.3.2`）和 **sgl-npu-mega**（PyPI 名 `sgl-npu-mega`，导入名 `sgl_npu_mega`，当前 `0.3.2`）的出包、包边界、环境变量和加载约定。以当前代码为准。

`blade` 平台 wheel 包含图构建、设备运行时和 AICPU 载荷。GLM 原生 Verify 和 Draft 配套安装 `sgl_npu_mega` wheel：不需要手写算子时是纯 Python wheel（`python -m pip wheel --no-deps .`，见 §2.2），带载荷的平台 wheel（`scripts/build.sh`）额外包含手写算子源码、`ascendc_ops.so` 与 `kernels/*.o`；两个 whl 都不带也不需要 Catlass / SHMEM 头文件。启动前 source CANN 的 `set_env.sh`，并执行 `eval "$(python -m blade.env)"`。

---

## 1. 包边界

先讲两个 whl（`blade` 与 `sgl_npu_mega`）之间的边界；`sglang` 宿主与插件的边界见 §1.1。

| | `blade` | `sgl_npu_mega` |
| --- | --- | --- |
| 仓库 | `megakernel` | `sgl-npu-mega` |
| 拥有 | 图构建、`libmega.so`、`libmk_system_builder.so`、`blade_rt` / `blade_schema`、callback、AICPU tar、头文件、`megakernelConfig.cmake` | 插件入口、模型、Native 契约；带载荷的包另含手写源码、`ascendc_ops.so`、`kernels/*.o`、`artifacts.json`（含 `operator_so`） |
| 不拥有 | 算子 `.o`、`ascendc_ops.so`、SGLang 模型、Catlass / SHMEM（已整体移除） | Blade 运行库、CANN |
| 构建依赖 | CANN（`ASCEND_TOOLKIT_HOME`）、torch、torch_npu、pybind11 | 纯 Python 包只需 Python / setuptools；带载荷的包另需 `blade` 与 CANN |
| 运行依赖 | CANN 的 `libascendcl.so` 等在进程启动前的搜索路径里 | `blade==0.3.2`，以及进程启动前能找到 `blade/lib` |

交叉点只有这些：

- 编译插件时，`sgl-npu-mega/CMakeLists.txt` import 已安装的 `blade`，用其中的 `blade/cmake/megakernelConfig.cmake` 做 `find_package(megakernel)`。源码树 `python/` 没有这份 cmake，不能当构建用的 blade。
- 手写路径由 `sgl_npu_mega/operators/ascendc/_payload.py` 加载：把算子目录写成 `MK_OPERATOR_HOME`，把算子源码目录写成 `MK_OPERATOR_SOURCE_DIR`，并把每个 `.o` 的绝对路径交给 `blade.graph.artifacts.declare()`。
- `ascendc_ops.so` 的 `DT_NEEDED` 含 `libmk_system_builder.so`。这个库在 `blade` 包的 `blade/lib`，不在算子目录。所以进程启动前必须把 `blade/lib` 放进 `LD_LIBRARY_PATH`。
- `SCHEDULING_MODE` 由 blade 在 `import blade.graph.compile.scheduling` 时读一次。两边默认都是 `static`。

### 1.1 `sglang` 与 `sgl_npu_mega` 的边界

`sglang` 是宿主，`sgl_npu_mega` 是装在它旁边的插件。插件不改宿主的包结构，也不改宿主的 arg 字段定义；宿主只多出 NPU 契约 `sglang.kernels.plugin_kernels.npu.spec` 和一个调用点。

| | `sglang`（宿主） | `sgl_npu_mega`（插件） |
| --- | --- | --- |
| 仓库 / 分支 | `sglang`。使用 fork 分支 `sgl_mega_npu_dev`（部署基线；NPU 契约不计划合入 `origin/main`） | `sgl-npu-mega`。`pyproject.toml:9` 只声明 `dependencies = ["blade==0.3.2"]`，**不声明 `sglang`** |
| 拥有 | 进程与服务框架、模型定义与权重加载、KV 池与页表、attention backend、NPU graph runner、投机 worker（`eagle_worker_v2` / `eagle_draft_cuda_graph_runner`）、采样与 logits、server args 及其 resolution 步骤、插件发现与 hook registry；契约本身（`register` / `find_spec` / `MegakernelSpec` / `PreparationView` / `Decline` / `NpuBinding`）与 `install_npu_megakernel` 调用点 | 架构 spec（`GlmMoeDsaForCausalLM` target、`GlmMoeDsaForCausalLMNextN` draft）、`prepare()` 返回的 binding（`build` / `graph_backend` / `draft_runtime`）、分步 draft 的执行槽、arg-time 配置门禁、profile 跟随、audit 与 PD decode 钩子、blade 载荷与手写算子 |
| 不拥有 | blade 运行库、算子载荷、megakernel 内部实现 | 宿主的服务循环与调度、采样尾段、KV 分配器、权重文件、server args 的字段定义（只通过 `register_resolution_hook` 观察，不改结构） |
| 构建依赖 | — | 纯 Python 包只需 Python / setuptools（`python -m pip wheel --no-deps .`）；带载荷的包另需 `blade` 与 CANN。不编译 sglang |
| 运行依赖 | 进程里要有已安装的 `sgl_npu_mega` 才会有 spec。`--enable-npu-megakernel` 打开而没有任何 provider 时，`find_spec` 抛 `No NPU megakernel provider registered` | **源码级**依赖宿主的 NPU 契约与内部模块（见下方 import 面），因此必须装带 `plugin_kernels/npu` 的 sglang；`blade==0.3.2`；进程启动前 CANN 与 `blade/lib` |

交叉点只有这些：

- 发现：插件用 entry point 组 `sglang.srt.plugins`、名字 `npu_megakernel` 暴露 `sgl_npu_mega:register`（`pyproject.toml:11-12`）。宿主在每个进程早期调 `sglang.srt.plugins.load_plugins()`（`launch_server.py:64`、`cli/serve.py:216`、`entrypoints/engine.py:297` 与 `:1208`、`managers/data_parallel_controller.py:1042`）。`SGLANG_PLUGINS` 是按 **entry point 名** 的白名单，不含 `npu_megakernel` 时插件整体不加载；单个插件加载或执行失败只 `logger.exception`，不阻断启动。
- `register()` 只登记 provider 路径（`register_spec(architecture=..., path="sgl_npu_mega.models.glm52.spec:TARGET")` 与 `...:NEXTN`），并装 profile 跟随与 arg-time 门禁；不 import 模型、不分配设备资源。模型与设备栈到宿主 `find_spec()` 解析路径时才 import。
- 安装时点：宿主在权重与 KV 就绪、attention backend 建好之后调 `install_npu_megakernel(self)`（`model_runner.py:1261`）。它在 `device == "npu"` 且 `enable_npu_megakernel` 为真时才继续（`srt/kernel_plugins/npu/__init__.py:4-10`），否则直接返回。开关默认 `False`（`arg_groups/fields/exec_.py:279`）。
- `prepare()` 的输入全部来自宿主：`PreparationView`（`model` / `token_to_kv_pool` / `physical_slots`）与 `resolved_view(server_args)`，返回 `NpuBinding` 或 `Decline`。`install_megakernels` 在 TP 组内 `all_gather_object` 汇总：任一 rank 报错 → `RuntimeError`；任一 rank decline → 全体不打 binding，按 `Decline.expected` 选 info / warning 后返回 `None`，宿主继续走原生 NPU 路径；各 rank 签名不一致同样 `RuntimeError`。
- arg-time：插件用 `register_resolution_hook("handle_other_validations")` 包住宿主自己的解析步骤（先调 `previous`，宿主自己的步骤和它声明的 NPU 默认值照常生效）。配置不合门禁时只 `logger.warning`（同一原因集每进程一次），不 fail-fast、不写 env、不抛异常；`prepare` 仍按原样 decline（`integration/arg_gate.py`）。
- import 面（插件 → 宿主，全部源码级，不是声明式依赖）：`sglang.kernels.plugin_kernels.npu.spec`、`sglang.srt.plugins.hook_registry`、`sglang.srt.arg_groups.{resolution_hooks, model_override_base.resolved_view}`、`sglang.srt.speculative.{eagle_megakernel, eagle_draft_cuda_graph_runner, eagle_utils}`、`sglang.srt.model_executor.{forward_context, runner.decode_cuda_graph_runner, runner_utils.capture_mode}`、`sglang.srt.hardware_backend.npu.{graph_runner.npu_cudagraph_backend, attention.mla_preprocess, memory_pool_npu}`、`sglang.srt.layers.logits_processor`、`sglang.srt.runtime_context`、`sglang.srt.environ.envs`、`sglang.srt.disaggregation.decode`。所以 `pyproject.toml` 不写 `sglang` 依赖（宿主版本由部署方决定），但**必须**装带这套契约的 sglang；换宿主版本等于换契约，插件单测要跟着重跑。
- 产物与顺序：sglang 是纯 Python wheel（本次构建 `sglang-0.5.24.dev0+g0d4e51bd4698-py3-none-any.whl`），`blade` 与插件是 aarch64 平台 wheel。安装顺序 sglang → blade → 插件，同一解释器、同一 CANN、`AICORE_ARCH=c310`。

---

## 2. 出包

先构建并安装 `blade`。兼容平台 wheel 使用同一 CANN 和 `AICORE_ARCH` 构建，部署时使用配套版本。

### 2.1 blade

入口是 `megakernel/scripts/build.sh`。它调用根目录 `build.sh` 做 CMake 安装，再 `setup.py bdist_wheel`。

```bash
cd megakernel
# 只需 ASCEND_TOOLKIT_HOME。不必 source 仓库的 set_env.sh。
bash scripts/build.sh -p A5 -c --install
# --wheel-only  已有 output/lib 时只重打 whl
# --smoke       打完跑 tests/wheel/run_smoke.py
```

`-p A5` 设 `ENABLE_PLATFORM_A5=ON`、`AICORE_ARCH=c310`。`-p A3` 为 `c220`。两者互斥。不传 `-p` 时用 `npu-smi` 判断，认到 Ascend950 则是 A5。

`setup.py` 的载荷目录按这个顺序找，**不读** `MEGA_KERNEL_HOME`：

1. `bdist_wheel --artifact-home`
2. `MK_WHEEL_ARTIFACTS`
3. `<repo>/output`

打进 whl 的对应关系：

| 来源 | whl 内 |
| --- | --- |
| `output/lib/*.so` | `blade/lib/` |
| `output/*_callback.so` | `blade/lib/` |
| `blade/builder/include`、`blade/runtime/include`、`blade/callbacks` | 同名相对路径 |
| `blade/cmake`、`blade/cann` | `blade/cmake`、`blade/cann` |
| `output/share/Ascend-aicpu_pk.tar.gz` | `blade/cann/` |

控制台入口：`mk-env`（`python -m blade.env`）、`mk-install-cann`。`python_requires` 是 `>=3.8`。

`blade/lib` 里的库带 `$ORIGIN` RUNPATH，只解析同目录的兄弟库。`libmega.so` 由自定义链接命令生成；`$ORIGIN` 必须经 CMake `VERBATIM` 传给链接器，否则二进制里会变成字面量 `RIGIN`。

### 2.2 sgl_npu_mega

带载荷的平台包用 `sgl-npu-mega/scripts/build.sh` 构建：它跑 CMake、断言产物，再打 wheel、安装并做干净环境校验（不再需要 `SHMEM_HOME_PATH` 或任何 Catlass 树）。不需要手写算子的构建可直接 `python -m pip wheel --no-deps .`（不含载荷，见统一设计 §12.3 路径 A）。

```bash
cd sgl-npu-mega
bash scripts/build.sh                    # -c 会清 build/、output/、dist/
```

CMake 固定 `ENABLE_PLATFORM_A5=ON`、`AICORE_ARCH=c310`、`BUILD_OPERATOR_EXAMPLES=OFF`。产物在 `<repo>/output/ascendc/`：`ascendc_ops.so`、`kernels/*.o`、`artifacts.json`。`pyproject.toml` 依赖 `blade==0.3.2`，`python_requires` 是 `>=3.10`。

`setup.py` 打进 whl 的内容：

| 来源 | whl 内 |
| --- | --- |
| `sgl_npu_mega/operators/ascendc/` 源码 | `operators/ascendc/`（去掉 `.o`、`.so`、字节码） |
| `output/ascendc/ascendc_ops.so` 与 `kernels/*.o` | `operators/runtime/`，并写 `artifacts.json`（`operator_so: "ascendc_ops"` + 相对路径的 `kernels/<name>.o`） |

`ascendc_ops` 的 `INSTALL_RPATH` 只有 `$ORIGIN`，并显式关闭 `INSTALL_RPATH_USE_LINK_PATH`。whl 里不写构建机的 CANN 或 libtorch 绝对路径。它依赖的 `libmk_system_builder.so`、`libascendcl.so`、torch 库靠进程启动前的搜索路径，或靠更早已经载入进程的同名库。

### 2.3 部署机

```bash
source "$CANN_DIR/set_env.sh"
# 顺序：宿主 → blade → 插件。宿主必须带 plugin_kernels/npu（见 §1.1）
pip install sglang-*.whl                      # dist 里有多个构建时只装一个
pip install blade-0.3.2-*.whl sgl_npu_mega-0.3.2-*.whl
eval "$(python -m blade.env)"
# 然后启动服务。static 不注册 AICPU；仅 dynamic 模式按 ASCEND_HOME_PATH 自动注册。
```

`scripts/build.sh` 打出的是带载荷的平台 wheel：`blade-0.3.2-cp312-cp312-linux_aarch64.whl` 与 `sgl_npu_mega-0.3.2-cp312-cp312-linux_aarch64.whl`。不带载荷的 `sgl_npu_mega-0.3.2-py3-none-any.whl`（`python -m pip wheel --no-deps .`）只用于不需要手写算子的部署，见 §2.2。

静态 Native 不需要 AICPU 包。动态模式自动注册失败只打警告，需要补装时再跑 `mk-install-cann`。不要 source `megakernel/set_env.sh` 或 `sgl-npu-mega/scripts/set_env.sh`。

---

## 3. 安装后的目录

```text
site-packages/blade/
├── env.py cann.py native.py artifacts.py constants.py scheduling.py
└── blade/
    ├── lib/          # libmega.so libmk_system_builder.so libbuildGraph.so
    │                 # blade_rt*.so blade_schema*.so callback .so
    ├── builder/include  runtime/include  callbacks
    ├── cmake/megakernelConfig.cmake
    └── cann/         # install.sh 与 Ascend-aicpu_pk.tar.gz

site-packages/sgl_npu_mega/
├── __init__.py            # register()：登记 spec 路径 + 装 profile / draft 钩子
├── paths.py               # 载荷解析（MK_OPERATOR_HOME / wheel payload / output/ascendc）
├── _runtime_env.py        # paths 的兼容导入路径
├── parallel.py integration/ layers/ models/glm52/   # L2/L3
└── operators/
    ├── native/            # 原生算子契约 TiledOperator，两个 wheel 均包含
    ├── ascendc/           # 带载荷的 wheel 才有：_payload.py + moe_init_routing.py + src/
    ├── triton/            # 预留，随后加入 Triton 算子
    └── runtime/           # MK_OPERATOR_HOME（wheel 载荷）
        ├── ascendc_ops.so       # 旧名 blockrt_ops.so 仍兼容
        ├── artifacts.json       # operator_so + kernels/<name>.o（相对路径）
        └── kernels/*.o
```

开发机构建的算子目录是 `<sgl-npu-mega>/output/ascendc/`，内容和 whl 的 `operators/runtime/` 相同。`<sgl-npu-mega>/output/lib/` 是中间静态库，不进 whl。

---

## 4. 环境变量

分四段。后一段不会改前一段已经生效的动态链接器搜索路径。`LD_LIBRARY_PATH` 只在进程启动前有效。`SCHEDULING_MODE` 在 `import blade.graph.compile.scheduling` 时读一次。`MK_KERNEL_MANIFEST` 在 C++ 第一次解析算子对象时读一次。

### 4.1 进程启动前必须已有

这些不在两个 whl 里。和 SGLang 的 NPU 启动方式相同：先 source CANN 的 `set_env.sh`。

| 变量 | 谁读 | 未设置时 |
| --- | --- | --- |
| `LD_LIBRARY_PATH` 中的 CANN `lib64` | 动态链接器 | `libascendcl.so` 找不到 |
| `LD_LIBRARY_PATH` 中的 `blade/lib` | 动态链接器加载 `ascendc_ops.so` 的 `DT_NEEDED` | `libmk_system_builder.so` 找不到。`python -m blade.env` 负责把这段接到前面。已在本机验证：去掉之后载荷模块导入失败，加回去通过（验证时的模块名是 `sgl_npu_mega.operators.python`，该目录已撤销，现在对应 `operators/ascendc/_payload.py`） |
| `ASCEND_HOME_PATH` | `dynamic` 模式下 `import blade` 的 AICPU 注册；torch_npu | 跳过自动注册 |
| `ASCEND_TOOLKIT_HOME` | 构建期必需。`SCHEDULING_MODE=dynamic` 的融合编译按这个顺序找本机目录：该变量、`ASCEND_INSTALL_PATH`、`ASCEND_HOME_PATH`、`/usr/local/Ascend/ascend-toolkit/latest`，最后才用编译 blade 时的路径（仅当该目录仍存在） | 都没有时动态融合报错。默认 `static` 不走融合 |
| `ASCEND_RT_VISIBLE_DEVICES` | CANN runtime | 未设置时使用全部可见设备 |

`ascendc_ops.so` 还 `DT_NEEDED` `libtorch_cpu.so`、`libtorch_npu.so`、`libtorch_python.so`、`libc10.so`。`operators/ascendc/_payload.py` 在 `dlopen` 之前会 `import torch`。已验证的加载命令额外把 torch 与 torch_npu 的 `lib` 放进了 `LD_LIBRARY_PATH`。

### 4.2 import 时写入，部署不要预先 export

| 变量 | 默认 | 谁写 | 覆盖 |
| --- | --- | --- | --- |
| `SCHEDULING_MODE` | `static` | 不写。`blade/graph/compile/scheduling.py` 在 import 时读 | 进程启动前设为 `dynamic` 才启用 AICPU 调度和运行期融合 |
| `MK_SOURCE_DIR` | `import blade` 且包内有 `blade/` 时 `setdefault` 为包根。C++ 未设置时用 `dladdr` 从 `libmk_system_builder.so` 上溯（`blade/lib` → 包根，`output/lib` → 仓库根） | `blade/__init__.py` | 显式 export 优先。与 whl 路径不同时发 `RuntimeWarning` |
| `MK_OPERATOR_HOME` | 解析后**写入** `operators/runtime` | `paths.ensure_operator_home()` | 仅当 `MK_OPERATOR_HOME` 或 `MEGA_KERNEL_HOME` 指向的目录，或其 `lib/`，已经有 `ascendc_ops.so`（或旧名 `blockrt_ops.so`）时采用该目录，并在与 whl 路径不同时发 `RuntimeWarning` |
| `MK_OPERATOR_SOURCE_DIR` | `setdefault` 为包内 `operators/ascendc` | 同上 | 显式 export 优先，给动态融合找算子源码。与 whl 内目录不同时发 `RuntimeWarning` |
| `MK_KERNEL_MANIFEST` | `declare()` 写一个临时文件 `名字<TAB>绝对路径` | `blade.graph.artifacts.declare()` | 用户不设。C++ 第一次构图前必须已经 declare |

`paths.resolve_operator_home()` 的顺序：目录或 `lib/` 里已有载荷库（`ascendc_ops.so` 优先、旧名 `blockrt_ops.so` 兜底）的 `MK_OPERATOR_HOME`，然后同样条件的 `MEGA_KERNEL_HOME`，然后 whl 内 `operators/runtime`，然后开发树 `output/ascendc`。`blade.graph.constants.operator_home()` 和 `graph.cpp` 只读 `MK_OPERATOR_HOME`。服务路径由插件先把解析结果写进 `MK_OPERATOR_HOME`。

`import blade` 不加载设备扩展。只有 `SCHEDULING_MODE=dynamic`、`ASCEND_HOME_PATH` 已设置、whl 里有 AICPU tar、且 CANN 里还没有同名同大小的包时，它调用 `blade/cann/install.sh`。失败只警告。`ASCEND_HOME_PATH` 未设置时跳过，因此 `mk-env` 在没 source CANN 时仍能 import。

### 4.3 显式加载

`blade.load_native()` 按绝对路径打开 `blade/lib` 里的 `lib*.so`（`RTLD_GLOBAL`），再加载 `blade_rt` 和 `blade_schema`。同目录兄弟库靠 `$ORIGIN`。这一步**不会**先于 `sgl_npu_mega.operators.ascendc._payload` 的加载发生。载荷模块自己用绝对路径打开 `ascendc_ops.so`。

### 4.4 运行期开关

运行期环境变量的权威清单在仓库根 README 的「运行期环境变量」一节（本仓读取、已废弃、已移除、blade 侧四张表）。这里只列与打包和加载直接相关的：

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `MK_CACHE_DIR` | `${XDG_CACHE_HOME:-~/.cache}/megakernel` | L4 编译缓存根 |
| `MK_OPERATOR_HOME` / `MEGA_KERNEL_HOME` | 见 §4.2 的解析顺序 | 指向含载荷库（`ascendc_ops.so` 或旧名 `blockrt_ops.so`）的目录时覆盖 wheel 内载荷并告警 |
| `MK_OPERATOR_SO` / `MK_OPERATOR_SO_NAME` | 未设置 | blade 侧直接指定载荷库的绝对路径 / 库名 |
| `MK_KERNEL_MANIFEST` | `declare()` 维护 | C++ 第一次构图前必须已经 declare |
| `SCHEDULING_MODE` | `static` | 必须 `static`：`dynamic` 会让 `open_native_capture()` 抛 `UnsupportedNativeCapture`，服务静默全量回退宿主 NPU graph |

插件侧的模式开关（`SGLANG_NPU_MK_DRAFT_DECODE`、`SGLANG_NPU_FUSE_DRAFT_DECODE`）、投票（`SGLANG_ASCEND_TP_VOTE`）、页表宽度（`SGLANG_NPU_MK_PAGE_SLOTS`）、profile、audit、dump 等变量见 README 与统一设计 §8.2，这里不再重复。

**已退役 / 已移除**：`MK_FUSED_DRAFT`、`SGLANG_ASCEND_DRAFT_MODE` 出现即 `draft_mode()` 报错；`MK_TRITON_SUPPORT_ENABLE`、`MK_GLM52_FUSED_*`、`MK_MATMUL_ROPE_CAST_IN_PREV`、`MK_ALLREDUCE_*`、`MK_ALL_GATHER_ONEHOT`、`MK_PREWARM_*`、`SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE` 已从两个仓移除，设置不再有任何效果。

### 4.5 部署不要设置

| 变量 | 原因 |
| --- | --- |
| `MEGA_KERNEL_HOME` | megakernel 的构建输出目录，给 `install.sh` 和开发机的库搜索路径用。blade 不再把它当成算子根。插件 `paths.py` 仅在该目录里已经有 `ascendc_ops.so`（或旧名 `blockrt_ops.so`）时仍会把它当作覆盖，并告警 |
| `MEGA_KERNEL_DIR` | 已弃用。未设 `MK_PROFILE_DIR` 时使用 `$MEGA_KERNEL_DIR/tools/profile`。这个变量也没有时，改用算子目录下的 `tools/profile` |

开发脚本才会读、服务进程不读的变量：`CANN_DIR`、`ARCH_PREFIX`、`ENABLE_PLATFORM_A3`、`ENABLE_PLATFORM_A5`、`ENABLE_PRE_DISPATCH`、`MK_WHEEL_ARTIFACTS`、开发树 `PYTHONPATH`、`SG`、`DEVICE_ID`、`NPU_ID`、`DEVICE_IP`、`MK_DEVICE_OS_PASS`、`MK_TRITON_ASCEND_WHEEL`。`megakernel/set_env.sh` 不再写死设备和口令；需要时在 source 之前自行 export。`ci/run_profile.sh` 在口令未设置时直接退出。

---

## 5. 一次服务进程里的顺序

```text
进程启动前
  source CANN set_env.sh          → LD_LIBRARY_PATH、ASCEND_HOME_PATH、ASCEND_TOOLKIT_HOME
  eval "$(python -m blade.env)" → LD_LIBRARY_PATH 前插 blade/lib
  不设置 MK_OPERATOR_HOME / MEGA_KERNEL_HOME / MK_SOURCE_DIR / SCHEDULING_MODE

import blade
  setdefault MK_SOURCE_DIR
  仅 dynamic 模式按条件注册 AICPU

import sgl_npu_mega
  解析算子目录，写入 MK_OPERATOR_HOME
  setdefault MK_OPERATOR_SOURCE_DIR
  declare() 绝对 .o 路径，写入 MK_KERNEL_MANIFEST

import sgl_npu_mega.operators.ascendc._payload   (首次命中 direct-route 时)
  import torch
  按绝对路径 dlopen ascendc_ops.so
  其 NEEDED 的 libmk_system_builder.so 靠启动前的 blade/lib

之后构图
  C++ 读 MK_KERNEL_MANIFEST（只读一次）
  未声明的名字回退 kernels/，再回退 examples/operators/
  SCHEDULING_MODE=dynamic 时融合编译只读本机 CANN
```

---

## 6. SHMEM 与 Catlass

两者都已从构建与运行路径移除：插件唯一的手写算子 `moe_init_routing` 不 include `shmem.h`，也不 include 任何 Catlass 头；`SHMEM_HOME_PATH`、`MK_CATLASS_ROOT`、`3rdparty/catlass*` 与 `blade.graph.compile.shmem` 都不再存在。构建只需 CANN 与已安装的 `blade`。

dynamic 融合同样只解析 CANN toolkit；将来若有算子要 include Catlass 或 shmem 头，会直接以「找不到头文件」的编译错误失败，而不是再回退到某个 vendored 树。

---

## 7. 问题状态

| ID | 问题 | 状态 |
| --- | --- | --- |
| P1 | 运行期环境变量没有列全 | **已修复**。全集在本文第 4 节。README 里还有一份便于查阅的清单，以本文为准 |
| P2 | 无源码部署仍要 `MK_SOURCE_DIR`，whl 不含算子源码 | **已修复**。源码在 `operators/ascendc/`。`MK_SOURCE_DIR` 可选，`mk-env` 不导出 |
| P3 | 两仓 `SCHEDULING_MODE` 默认不一致 | **已修复**。都是 `static` |
| P4 | `ensure_operator_home()` 在进程内改 `LD_LIBRARY_PATH` | **已修复**。函数不再写它。`launch.sh` 只把 `MK_OPERATOR_HOME` 交给下一个进程 |
| P5 | `mk-env` 把 `blade/lib` 接到 `LD_LIBRARY_PATH` | **已验证，必须保留**。`blockrt_ops.so` 的 `$ORIGIN` 找不到另一个 whl 里的 `libmk_system_builder.so` |
| P6 | 部署必须 source CANN 的 `set_env.sh` | **保持，与 SGLang 一致**。两个 whl 都不带 `libascendcl.so` |
| P7 | `megakernel/set_env.sh` 把源码 `python/` 插到 `PYTHONPATH` 最前，并把 `MEGA_KERNEL_HOME` 当算子根 | **已修复**。`set_env.sh` 不再把 `python/` 放进 `PYTHONPATH`。`MEGA_KERNEL_HOME` 仍是构建输出。`operator_home()` 和 `graph.cpp` 只读 `MK_OPERATOR_HOME`。CMake 编 blade 和插件都不依赖那条 `PYTHONPATH` |
| P8 | `set_env.sh` 写死设备和口令 | **已修复**。不指定设备，口令无默认值，汇总不打印口令 |
| P9 | 插件 `scripts/set_env.sh` 把 `MK_OPERATOR_HOME` 固定成源码树 `output/ascendc` | **已修复**。`set_env.sh` 不再设置它，也不再把它接到 `LD_LIBRARY_PATH`。`build.sh` 只用局部变量检查 `output/ascendc`，不 export。`setup.py` 在变量未设置时本来就用这个目录 |
| P10 | `blockrt_ops` 把构建机 CANN/libtorch 绝对路径写进 RPATH | **已修复**。只留 `$ORIGIN`，关掉 `INSTALL_RPATH_USE_LINK_PATH`。旧 whl 要重编才丢掉构建机路径 |
| P11 | 动态融合把 CANN 和 Catlass 路径烧进 `libmk_system_builder.so` | **已修复**。按执行机和 whl 解析。Catlass 与 SHMEM 输入已整体移除，融合只读本机 CANN。要重装 blade 后才在运行时生效 |
| P12 | 预先 export 的算子目录会盖住 whl | **保留覆盖，已加 warning**。目录里有 `blockrt_ops.so` 且与 whl 不同时，`RuntimeWarning` 写出被盖住的路径 |
| P13 | 换 CANN 或换 blade 后要手跑 `mk-install-cann` | **已修复**。动态模式下 `import blade` 自动注册；静态模式不需要此包；已登记且归档大小一致则跳过。失败只警告 |
| P14 | 算子 `.o` 布局写死在 blade | **已修复**。上层 `declare()` 绝对路径。未声明的名字仍回退 `kernels/` 和 `examples/operators/` |

---

## 8. 与代码对照后的审核

> **历史记录（2026-12-07 前的一轮）。** 下面提到的 `operators/python/__init__.py` 已撤销，`blockrt_ops` 已改名为 `ascendc_ops`；结论中仍成立的部分已并入 §1–§5。

这一轮对照的是 `scripts/build.sh`、两个 `setup.py`、`paths.py`、`blade/__init__.py`、`env.py`、`cann.py`、`constants.py`、`native.py`、`operators/python/__init__.py` 和 `blockrt_ops` 的 CMake RPATH。

和代码一致、设计也成立的部分：双 whl 分工、先装 blade 再编插件、`mk-env` 只导出 `blade/lib`、`MK_SOURCE_DIR` 自定位、算子路径由插件 `declare`、CANN 搜索路径留在进程启动前、P5 保留 `blade/lib`。

还没对齐或仍然别扭的地方：

| 项 | 代码事实 | 判断 |
| --- | --- | --- |
| P7 | 已按上面的方式改完。编译不读这条 `PYTHONPATH`：megakernel 的 CMake 直接编源码，插件 CMake 只接受带 `blade/cmake` 的已安装 blade | 保留。要跑源码树里的 blade 时，调用方自己把 `python/` 加到 `PYTHONPATH` |
| P9 | 已从 `set_env.sh` 去掉。source 它不再选择算子目录。要用刚编出来的 `output/ascendc`，自己 export `MK_OPERATOR_HOME`，import 时 P12 仍会告警 | 保留 |
| 两套算子根 | `paths.resolve_operator_home()` 在 `MEGA_KERNEL_HOME` 目录里已有 `blockrt_ops.so` 时仍会采用它并告警。blade 自己的 `operator_home()` 和 `graph.cpp` 已经不读这个变量 | 插件这条覆盖是 P12。blade 侧已经不再把构建输出当成算子目录 |
| 未声明的 `.o` | C++ 和 Python 对未 `declare` 的名字仍回退 `kernels/` 和 `examples/operators/` | 旧 whl 还能跑。新调用方都应 declare。回退可以留到旧布局消失再删 |
| `MK_KERNEL_MANIFEST` | C++ 第一次解析时读入，之后 `declare()` 不再更新 | `import sgl_npu_mega` 必须发生在第一次构图之前。当前插件 import 顺序满足这一点 |

P5、P6 按验证和与 SGLang 的对齐保留。P12 的覆盖是开发机换本地产物的口子，告警已经够用。`set_env.sh` 不再自动走进这个口子。
