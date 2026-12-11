# 双 whl 出包构建方案

本文是 **megakernel**（PyPI 名 `blade`，当前 `0.3.2`）和 **sgl-npu-mega**（PyPI 名 `sgl-npu-mega`，导入名 `sgl_npu_mega`，当前 `0.3.2`）的出包、包边界、环境变量和加载约定。以当前代码为准。

当前载荷库名为 `ascendc_ops.so`；旧名 `blockrt_ops.so` 仍在探测链里兼容。`artifacts.json` 的 `operator_so` 字段由插件 `setup.py` 生成。手写算子源码在 `operators/ascendc/`。

`blade` 平台 wheel 包含图构建、设备运行时和 AICPU 载荷。GLM 原生 Verify 和 Draft 配套安装 `sgl_npu_mega` wheel：不需要手写算子时是纯 Python wheel（`python -m pip wheel --no-deps .`，见 §2.2），带载荷的平台 wheel（`scripts/build.sh`）额外包含手写算子源码、`ascendc_ops.so` 与 `kernels/*.o`。启动前 source CANN 的 `set_env.sh`，并执行 `eval "$(python -m blade.env)"`。

---

## 1. 包边界

先讲两个 whl（`blade` 与 `sgl_npu_mega`）之间的边界；`sglang` 宿主与插件的边界见 §1.1。

| | `blade` | `sgl_npu_mega` |
| --- | --- | --- |
| 仓库 | `megakernel` | `sgl-npu-mega` |
| 拥有 | 图构建、`libpkruntime.so`、`libbuildGraph.so`、`libmk_system_builder.so`、`blade_rt` / `blade_schema`、callback、AICPU tar、头文件、`megakernelConfig.cmake`、trace 转换工具 | 插件入口、模型、Native 契约；带载荷的包另含手写算子 Python 入口、`ascendc_ops.so`、`kernels/*.o`、`artifacts.json`（含 `operator_so`） |
| 不拥有 | 算子 `.o`、`ascendc_ops.so`、SGLang 模型 | Blade 运行库、CANN |
| 构建依赖 | CANN（`ASCEND_TOOLKIT_HOME`）、torch、torch_npu、pybind11 | 纯 Python 包只需 Python / setuptools；带载荷的包另需 `blade` 与 CANN |
| 运行依赖 | CANN 的 `libascendcl.so` 等在进程启动前的搜索路径里 | `blade==0.3.2`，以及进程启动前能找到 `blade/lib` |

交叉点只有这些：

- 编译插件时，`sgl-npu-mega/CMakeLists.txt` import 已安装的 `blade`，用其中的 `blade/cmake/megakernelConfig.cmake` 做 `find_package(megakernel)`。源码树 `python/` 没有这份 cmake，不能当构建用的 blade。
- 手写路径由 `sgl_npu_mega/operators/ascendc/_payload.py` 加载：把算子目录通过 `blade.graph.constants.set_operator_home()` 交给 blade，并把每个 `.o` 的绝对路径交给 `blade.graph.artifacts.declare()`。
- `ascendc_ops.so` 的 `DT_NEEDED` 含 `libmk_system_builder.so`。这个库在 `blade` 包的 `blade/lib`，不在算子目录。所以进程启动前必须把 `blade/lib` 放进 `LD_LIBRARY_PATH`。
- `SCHEDULING_MODE` 由 blade 在 `import blade.graph.compile.scheduling` 时读一次。两边默认都是 `static`。

### 1.1 `sglang` 与 `sgl_npu_mega` 的边界

`sglang` 是宿主，`sgl_npu_mega` 是装在它旁边的插件。插件不改宿主的包结构，也不改宿主的 arg 字段定义；宿主多出 NPU 契约 `sglang.kernels.plugin_kernels.npu.spec`、`install_npu_megakernel` 调用点、`graph_backend` / `draft_runtime` 消费点以及两个 capture hook 列表。

| | `sglang`（宿主） | `sgl_npu_mega`（插件） |
| --- | --- | --- |
| 仓库 / 分支 | `sglang`。使用 fork 分支 `sgl_mega_npu_dev`（部署基线；NPU 契约不计划合入 `origin/main`） | `sgl-npu-mega`。`pyproject.toml:10` 只声明 `dependencies = ["blade==0.3.2"]`，**不声明 `sglang`** |
| 拥有 | 进程与服务框架、模型定义与权重加载、KV 池与页表、attention backend、NPU graph runner、投机 worker（`eagle_worker_v2` / `eagle_draft_cuda_graph_runner`）、采样与 logits、server args 及其 resolution 步骤、插件发现与 hook registry；契约本身（`register` / `find_spec` / `MegakernelSpec` / `PreparationView` / `Decline` / `NpuBinding`）与 `install_npu_megakernel` 调用点 | 架构 spec（`GlmMoeDsaForCausalLM` target、`GlmMoeDsaForCausalLMNextN` draft）、`prepare()` 返回的 binding（`build` / `graph_backend` / `draft_runtime`）、分步 draft 的执行槽、arg-time 配置门禁、profile 跟随、audit 与 PD decode 钩子、blade 载荷与手写算子 |
| 不拥有 | blade 运行库、算子载荷、megakernel 内部实现 | 宿主的服务循环与调度、采样尾段、KV 分配器、权重文件、server args 的字段定义（只通过 `register_resolution_hook` 观察，不改结构） |
| 构建依赖 | — | 纯 Python 包只需 Python / setuptools（`python -m pip wheel --no-deps .`）；带载荷的包另需 `blade` 与 CANN。不编译 sglang |
| 运行依赖 | 进程里要有已安装的 `sgl_npu_mega` 才会有 spec。`--enable-npu-megakernel` 打开而没有任何 provider 时，`find_spec` 抛 `No NPU megakernel provider registered` | **源码级**依赖宿主的 NPU 契约与内部模块（见下方 import 面），因此必须装带 `plugin_kernels/npu` 的 sglang；`blade==0.3.2`；进程启动前 CANN 与 `blade/lib` |

交叉点只有这些：

- 发现：插件用 entry point 组 `sglang.srt.plugins`、名字 `npu_megakernel` 暴露 `sgl_npu_mega:register`（`pyproject.toml:12-13`）。宿主在每个进程早期调 `sglang.srt.plugins.load_plugins()`（`launch_server.py:64`、`cli/serve.py:216`、`entrypoints/engine.py:297` 与 `:1208`、`managers/data_parallel_controller.py:1042`）。`SGLANG_PLUGINS` 是按 **entry point 名** 的白名单，不含 `npu_megakernel` 时插件整体不加载；单个插件加载或执行失败只 `logger.exception`，不阻断启动。
- `register()` 只登记 provider 路径（`register_spec(architecture=..., path="sgl_npu_mega.models.glm52.spec:TARGET")` 与 `...:NEXTN`），并装 profile 跟随与 arg-time 门禁；不 import 模型、不分配设备资源。模型与设备栈到宿主 `find_spec()` 解析路径时才 import。
- 安装时点：宿主在权重与 KV 就绪、attention backend 建好之后调 `install_npu_megakernel(self)`（`model_runner.py:1261`）。它在 `device == "npu"` 且 `enable_npu_megakernel` 为真时才继续（`srt/kernel_plugins/npu/__init__.py:4-10`），否则直接返回。开关默认 `False`（`arg_groups/fields/exec_.py:279`）。
- `prepare()` 的输入全部来自宿主：`PreparationView`（`model` / `token_to_kv_pool` / `physical_slots`）与 `resolved_view(server_args)`，返回 `NpuBinding` 或 `Decline`。`install_megakernels` 在 TP 组内 `all_gather_object` 汇总：任一 rank 报错 → `RuntimeError`；任一 rank decline → 全体不打 binding，按 `Decline.expected` 选 info / warning 后返回 `None`，宿主继续走原生 NPU 路径；各 rank 签名不一致同样 `RuntimeError`。
- arg-time：插件用 `register_resolution_hook("handle_other_validations")` 包住宿主自己的解析步骤（先调 `previous`，宿主自己的步骤和它声明的 NPU 默认值照常生效）。配置不合门禁时只 `logger.warning`（同一原因集每进程一次），不 fail-fast、不写 env、不抛异常；`prepare` 仍按原样 decline（`integration/arg_gate.py`）。
- import 面（插件 → 宿主，全部源码级，不是声明式依赖）：`sglang.kernels.plugin_kernels.npu.spec`、`sglang.srt.plugins.hook_registry`、`sglang.srt.arg_groups.{resolution_hooks, model_override_base.resolved_view}`、`sglang.srt.speculative.{eagle_megakernel, eagle_draft_cuda_graph_runner, eagle_utils}`、`sglang.srt.model_executor.{forward_context, runner.decode_cuda_graph_runner, runner_utils.capture_mode}`、`sglang.srt.hardware_backend.npu.{graph_runner.npu_cudagraph_backend, attention.mla_preprocess, memory_pool_npu}`、`sglang.srt.layers.logits_processor`、`sglang.srt.runtime_context`、`sglang.srt.environ.envs`、`sglang.srt.disaggregation.decode`。所以 `pyproject.toml` 不写 `sglang` 依赖（宿主版本由部署方决定），但**必须**装带这套契约的 sglang；换宿主版本等于换契约，插件单测要跟着重跑。
- 产物与顺序：sglang 是纯 Python wheel（本机当前为 `sglang-0.5.24.dev0+g9f95e1bb3286-py3-none-any.whl`，以实际安装版本为准），`blade` 与插件是 aarch64 平台 wheel。安装顺序 sglang → blade → 插件，同一解释器、同一 CANN、`AICORE_ARCH=c310`。

---

## 2. 出包

先构建并安装 `blade`。兼容平台 wheel 使用同一 CANN 和 `AICORE_ARCH` 构建，部署时使用配套版本。

### 2.1 blade

入口是 `megakernel/scripts/build.sh`。它调用根目录 `build.sh` 做 CMake 安装，再 `setup.py bdist_wheel`。

```bash
cd megakernel
# 只需 ASCEND_TOOLKIT_HOME。不必 source 仓库的 set_env.sh。
bash scripts/build.sh -c --install
# --wheel-only  已有 output/lib 时只重打 whl
# --smoke       打完跑 tests/wheel/run_smoke.py
# --sign        打包前签名 Ascend-aicpu_pk.tar.gz
```

平台固定为 A5（Ascend950 / dav-c310）；`scripts/build.sh` 只接受 `-c`、`-j`、`-t` 等构建参数。`-c` 清理 CMake 构建目录和 `output/`，`-j` 指定并行编译数，`-t Release|Debug|Dump` 传给 CMake。

`setup.py` 的载荷目录按这个顺序找，**不读** `MEGA_KERNEL_HOME`：

1. `bdist_wheel --artifact-home`
2. `<repo>/output`

打进 whl 的对应关系：

| 来源 | whl 内 |
| --- | --- |
| `output/lib/*.so` | `blade/lib/` |
| `output/*_callback.so` | `blade/lib/` |
| `blade/builder/include`、`blade/runtime/include`、`blade/runtime/src/inc` | 同名相对路径 |
| `blade/cmake` | `blade/cmake` |
| `tools/profile/to_json.py`、`host_to_json.py`、`get_opname.py`、`tile_events.py` | `tools/profile/` |
| `output/share/Ascend-aicpu_pk.tar.gz` | `blade/cann/` |
| `scripts/cann/install.sh` | `blade/cann/install.sh` |

`blade/lib/` 还会带上 `native_runtime/static_aic.o`、`static_aiv.o`（若构建输出里有）。运行期从 blade 自身的库目录（`blade.graph.paths.native_library_search_dirs()`）定位这两个对象，不再查算子载荷根；找不到时抛 `NotImplementedError`。控制台入口：`mk-env`（`python -m blade.env`）、`mk-install-cann`。`blade` 的 `python_requires` 是 `>=3.8`，运行依赖 `torch`。

`blade/lib` 里的库带 `$ORIGIN` RUNPATH，只解析同目录的兄弟库。`$ORIGIN` 必须经 CMake `VERBATIM` 传给链接器，否则二进制里会变成字面量 `RIGIN`。

### 2.2 sgl_npu_mega

带载荷的平台包用 `sgl-npu-mega/scripts/build.sh` 构建：它跑 CMake、断言产物，再打 wheel、安装并做干净环境校验。不需要手写算子的构建可直接 `python -m pip wheel --no-deps .`（不含载荷，见统一设计 §12.3 路径 A）。

```bash
cd sgl-npu-mega
bash scripts/build.sh                    # -c 会清 build/、output/、dist/
```

CMake 固定 `ENABLE_PLATFORM_A5=ON`、`AICORE_ARCH=c310`、`BUILD_OPERATOR_EXAMPLES=OFF`，`ENABLE_PRE_DISPATCH` 默认 `ON`。构建脚本只接受 `-c|--clean` 和 `-h|--help`。产物在 `<repo>/output/ascendc/`：`ascendc_ops.so` 和 `kernels/*.o`。`pyproject.toml` 依赖 `blade==0.3.2`，`python_requires` 是 `>=3.10`。

`setup.py` 打入 whl 的内容：

| 来源 | whl 内 |
| --- | --- |
| `sgl_npu_mega/` Python 包（含 `operators/ascendc/*.py`） | `sgl_npu_mega/` 对应路径；C++ `operators/ascendc/src/` 不进 whl |
| `output/ascendc/ascendc_ops.so` 与 `kernels/*.o` | `operators/runtime/` |
| `setup.py` 生成的 manifest | `operators/runtime/artifacts.json`（`operator_so: "ascendc_ops"` + 相对路径的 `kernels/<name>.o`） |

`setup.py` 查找载荷时优先读构建环境里的 `MEGA_KERNEL_HOME`，否则用 `<repo>/output/ascendc`；这是构建期路径，不是服务运行期配置。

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

`scripts/build.sh` 打出的是带载荷的平台 wheel：`blade-0.3.2-cp312-cp312-linux_aarch64.whl` 与 `sgl_npu_mega-0.3.2-cp312-cp312-linux_aarch64.whl`。不带载荷的 `sgl_npu_mega-0.3.2-py3-none-any.whl`（`python -m pip wheel --no-deps .`）只用于不需要手写算子的部署，见 §2.2。Python 版本或平台变化时 wheel tag 随之变化。

静态 Native 不需要 AICPU 包。动态模式自动注册失败只打警告，需要补装时再跑 `mk-install-cann`。不要 source `megakernel/set_env.sh` 或 `sgl-npu-mega/scripts/set_env.sh`。

### 2.4 开发模式：可编辑安装

```bash
cd sgl-npu-mega
python -m pip install -e . --no-build-isolation --no-deps
```

- `import sgl_npu_mega` 直接指向仓库，entry point 仍是 `npu_megakernel = "sgl_npu_mega:register"`。
- 可编辑安装**不带 wheel 载荷**，`resolve_operator_home()` 回退到 `<repo>/output/ascendc`；
  需要先跑一次 `scripts/build.sh`（或保证该目录里有 `ascendc_ops.so` 与 `kernels/`）。
- 若之前装过 wheel 且旧安装的 `RECORD` 缺失，`pip uninstall sgl-npu-mega` 会报
  `No files were found to uninstall`，`site-packages/sgl_npu_mega/` 会遮蔽 editable 的 finder。
  先手动删除 `site-packages/sgl_npu_mega/`、`sgl_npu_mega-0.3.2.dist-info/`、
  `__editable__.sgl_npu_mega-0.3.2.pth`、`__editable___sgl_npu_mega_0_3_2_finder.py`，再重装。
- 验证：`sgl_npu_mega.__file__` 指向仓库；`load_native()` + `ensure_operator_home()` 能解析到
  `output/ascendc/ascendc_ops.so`；`pytest tests/unit -q` 全部通过（当前 237 passed）。
- 可编辑安装只用于开发；部署仍用 `scripts/build.sh` 打出的带载荷 wheel，区别只是载荷位置
  （源码树 `output/ascendc` vs wheel 内 `operators/runtime`）。

---

## 3. 安装后的目录

```text
site-packages/blade/
├── __init__.py  __version__.py  env.py
├── graph/                 # Python：capture / compile / artifacts / constants / profiling ...
├── lib/                   # libpkruntime.so libbuildGraph.so libmk_system_builder.so
│                          # blade_rt*.so blade_schema*.so ascendmk_*.so
│                          # lib*_callback.so native_runtime/static_a*.o
├── builder/include/       # C++ 头文件
├── runtime/include/       # C++ 头文件
├── runtime/src/inc/       # C++ 头文件
├── callbacks/
├── cmake/megakernelConfig.cmake
└── cann/                  # install.sh 与 Ascend-aicpu_pk.tar.gz

site-packages/tools/profile/   # to_json.py host_to_json.py get_opname.py tile_events.py

site-packages/sgl_npu_mega/
├── __init__.py            # register()：登记 spec 路径 + 装 profile / arg-time 钩子
├── paths.py               # 载荷解析（wheel payload / output/ascendc；经 set_operator_home 注入）
├── _runtime_env.py        # paths 的兼容导入路径
├── parallel.py integration/ layers/ models/glm52/   # L2/L3
└── operators/
    ├── native/            # 原生算子契约 TiledOperator，两个 wheel 均包含
    ├── ascendc/           # _payload.py + moe_init_routing.py；src/ 只在源码树
    └── runtime/           # set_operator_home() 注入的 wheel 载荷
        ├── ascendc_ops.so       # 旧包可能带 blockrt_ops.so，仍在探测链里兼容
        ├── artifacts.json       # operator_so + kernels/<name>.o（相对路径）
        └── kernels/*.o
```

开发机构建的算子目录是 `<sgl-npu-mega>/output/ascendc/`，内容和 whl 的 `operators/runtime/` 相同。`<sgl-npu-mega>/output/lib/` 是中间静态库，不进 whl。

---

## 4. 环境变量

分四段。后一段不会改前一段已经生效的动态链接器搜索路径。`LD_LIBRARY_PATH` 只在进程启动前有效。`SCHEDULING_MODE` 在 `import blade.graph.compile.scheduling` 时读一次。算子对象绑定经 `SessionDesc.declaredObjects` 传给 C++，每次构图时读取。

### 4.1 进程启动前必须已有

这些不在两个 whl 里。和 SGLang 的 NPU 启动方式相同：先 source CANN 的 `set_env.sh`。

| 变量 | 谁读 | 未设置时 |
| --- | --- | --- |
| `LD_LIBRARY_PATH` 中的 CANN `lib64` | 动态链接器 | `libascendcl.so` 找不到 |
| `LD_LIBRARY_PATH` 中的 `blade/lib` | 动态链接器加载 `ascendc_ops.so` 的 `DT_NEEDED` | `libmk_system_builder.so` 找不到。`python -m blade.env` 负责把这段接到前面。载荷入口是 `operators/ascendc/_payload.py` |
| `ASCEND_HOME_PATH` | `dynamic` 模式下 `import blade` 的 AICPU 注册；torch_npu | 跳过自动注册 |
| `ASCEND_TOOLKIT_HOME` | 构建期必需。`SCHEDULING_MODE=dynamic` 的融合编译按这个顺序找本机目录：该变量、`ASCEND_INSTALL_PATH`、`ASCEND_HOME_PATH`、`/usr/local/Ascend/ascend-toolkit/latest`，最后才用编译 blade 时的路径（仅当该目录仍存在） | 都没有时动态融合报错。默认 `static` 不走融合 |
| `ASCEND_RT_VISIBLE_DEVICES` | CANN runtime | 未设置时使用全部可见设备 |

`ascendc_ops.so` 还 `DT_NEEDED` `libtorch_cpu.so`、`libtorch_npu.so`、`libtorch_python.so`、`libc10.so`。`operators/ascendc/_payload.py` 在 `dlopen` 之前会 `import torch`。已验证的加载命令额外把 torch 与 torch_npu 的 `lib` 放进了 `LD_LIBRARY_PATH`。

### 4.2 import 时写入，部署不要预先 export

| 变量 | 默认 | 谁写 | 覆盖 |
| --- | --- | --- | --- |
| `SCHEDULING_MODE` | `static` | 不写。`blade/graph/compile/scheduling.py` 在 import 时读 | 进程启动前设为 `dynamic` 才启用 AICPU 调度和运行期融合 |
| `MK_SOURCE_DIR` | `import blade` 且包内有 `blade/` 时 `setdefault` 为包根。C++ 未设置时用 `dladdr` 从 `libmk_system_builder.so` 上溯（`blade/lib` → 包根，`output/lib` → 仓库根） | `blade/graph/paths.py` 的 `publish_installed_source_dir()` | 显式 export 优先。与 whl 路径不同时发 `RuntimeWarning` |

`paths.resolve_operator_home()` 的顺序：whl 内 `operators/runtime`，然后开发树 `output/ascendc`。不提供 `MK_OPERATOR_HOME` 环境变量覆盖。服务路径由插件调用 `blade.graph.constants.set_operator_home()` 注入解析结果；Python 侧 `operator_home()` 读这个配置，C++ 侧从 `SessionDesc.megaKernelHome` 读取。`set_operator_home()` 要求目录已存在（否则抛 `OperatorHomeNotFound`）；未注入且当前目录的 `output/ascendc`、`output` 都不带载荷时，`operator_home()` 抛同一个异常。

`import blade` 不加载设备扩展。只有 `SCHEDULING_MODE=dynamic`、`ASCEND_HOME_PATH` 已设置、whl 里有 AICPU tar、且 CANN 里还没有同名同大小的包时，它调用 `blade/cann/install.sh`。失败只警告。`ASCEND_HOME_PATH` 未设置时跳过，因此 `mk-env` 在没 source CANN 时仍能 import。

### 4.3 显式加载

`blade.load_native()` 按绝对路径打开 `blade/lib` 里的 `lib*.so`（`RTLD_GLOBAL`），再加载 `blade_rt` 和 `blade_schema`。同目录兄弟库靠 `$ORIGIN`。这一步**不会**先于 `sgl_npu_mega.operators.ascendc._payload` 的加载发生。载荷模块自己用绝对路径打开 `ascendc_ops.so`。

### 4.4 运行期开关

运行期环境变量的权威清单在 [envs_list.md](envs_list.zh.md)。这里只列与打包和加载直接相关的：

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `MK_CACHE_DIR` | `${XDG_CACHE_HOME:-~/.cache}/megakernel` | L4 编译缓存根 |
| `SCHEDULING_MODE` | `static` | 当前只支持 `static`：`dynamic` 下 `open_native_capture()` 抛 `UnsupportedNativeCapture`，每个 Session 打 warning 后回退宿主 NPU graph（arg-time 门也会 warning） |

插件侧的模式开关（`SGLANG_NPU_MK_DRAFT_DECODE`、`SGLANG_NPU_FUSE_DRAFT_DECODE`）、投票（`SGLANG_NPU_MK_TP_VOTE`）、profile、audit 等变量见 README 与统一设计 §8.2，这里不再重复。dump 与调试变量见 [debug](debug.zh.md)。

### 4.5 部署不要设置

| 变量 | 原因 |
| --- | --- |
| `MEGA_KERNEL_HOME` | megakernel 的构建输出目录，给 `install.sh` 和开发机的库搜索路径用；插件运行期不再把它当作载荷候选 |

开发脚本才会读、服务进程不读的变量：`CANN_DIR`、`ARCH_PREFIX`、`ENABLE_PLATFORM_A5`、`ENABLE_PRE_DISPATCH`、开发树 `PYTHONPATH`、`SG`。`megakernel/set_env.sh` 不再写死设备。

---

## 5. 一次服务进程里的顺序

```text
进程启动前
  source CANN set_env.sh          → LD_LIBRARY_PATH、ASCEND_HOME_PATH、ASCEND_TOOLKIT_HOME
  eval "$(python -m blade.env)" → LD_LIBRARY_PATH 前插 blade/lib
  不设置 MEGA_KERNEL_HOME / MK_SOURCE_DIR / SCHEDULING_MODE

import blade
  setdefault MK_SOURCE_DIR
  仅 dynamic 模式按条件注册 AICPU

宿主安装 / prepare -> build_runtime
  paths.ensure_operator_home()
    解析 wheel 载荷或开发树 output/ascendc
    调用 blade.graph.constants.set_operator_home()
  declare() 绝对 .o 路径，经 SessionDesc.declaredObjects 传给 C++

import sgl_npu_mega.operators.ascendc._payload   (首次命中 direct-route 时)
  import torch
  按绝对路径 dlopen ascendc_ops.so
  其 NEEDED 的 libmk_system_builder.so 靠启动前的 blade/lib

之后构图
  C++ 从 SessionDesc.declaredObjects 读绑定（每次构图）
  未声明的名字回退 kernels/，再回退 examples/operators/
  SCHEDULING_MODE=dynamic 时融合编译只读本机 CANN
```

---

## 6. 加载边界

- 算子对象绑定由 `blade.graph.artifacts.declare()` 维护，`SessionDesc.declaredObjects` 在每次构图时传给 C++。`declare()` 必须发生在第一次构图之前；当前插件在 `build_runtime` / `ensure_operator_home()` 阶段完成。
- 未 `declare` 的 `.o` 名字仍按 `<home>/kernels/<name>.o`、`<home>/examples/operators/<op>/<name>.o` 回退，供旧载荷使用；新载荷应显式 declare。
- Python 侧 `kernel_object_path()` 读取同一份绑定，`artifacts.json` 的 `kernels` 映射作为未声明名字的下一层来源。
