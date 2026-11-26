# 双 whl 出包构建方案

本文是 **megakernel**（PyPI 名 `blockrt`，当前 `0.2.0`）和 **sgl-npu-mega**（PyPI 名 `sgl-npu-mega`，导入名 `sgl_npu_mega`，当前 `0.3.0`）的出包、包边界、环境变量和加载约定。以当前代码为准。

两仓各打一个平台 whl。`blockrt` 装 Blade 运行时、图构建和 AICPU 载荷。`sgl_npu_mega` 装 SGLang 插件、算子源码、算子二进制和动态融合用的 Catlass 头文件。部署机安装这两个 whl。进程启动前 source CANN 的 `set_env.sh`，并执行 `eval "$(python -m blockrt.env)"`。SHMEM 只在编译通信算子时需要，不随 whl 部署。不要 source 两个仓库自己的 `set_env.sh` 来启动服务。

---

## 1. 包边界

| | `blockrt` | `sgl_npu_mega` |
| --- | --- | --- |
| 仓库 | `megakernel` | `sgl-npu-mega` |
| 拥有 | 图构建、`libmega.so`、`libmk_system_builder.so`、`ascendmk_rt` / `ascendmk_dp`、callback、AICPU tar、头文件、`megakernelConfig.cmake` | 插件入口、模型、算子源码、`blockrt_ops.so`、`kernels/*.o`、`artifacts.json`、Catlass 头文件 |
| 不拥有 | 算子 `.o`、`blockrt_ops.so`、SGLang 模型 | Blade 运行库、CANN、SHMEM 源码、Catlass 以外的第三方运行库 |
| 构建依赖 | CANN（`ASCEND_TOOLKIT_HOME`）、torch、torch_npu、pybind11 | 已安装的 `blockrt` whl、CANN、`SHMEM_HOME_PATH` 源码仓、Catlass 子模块 |
| 运行依赖 | CANN 的 `libascendcl.so` 等在进程启动前的搜索路径里 | `blockrt==0.2.0`，以及进程启动前能找到 `blade/lib` |

交叉点只有这些：

- 编译插件时，`sgl-npu-mega/CMakeLists.txt` import 已安装的 `blockrt`，用其中的 `blade/cmake/megakernelConfig.cmake` 做 `find_package(megakernel)`。源码树 `python/` 没有这份 cmake，不能当构建用的 blockrt。
- `import sgl_npu_mega` 把算子目录写成 `MK_OPERATOR_HOME`，把算子源码目录写成 `MK_OPERATOR_SOURCE_DIR`，并把每个 `.o` 的绝对路径交给 `blockrt.artifacts.declare()`。
- `blockrt_ops.so` 的 `DT_NEEDED` 含 `libmk_system_builder.so`。这个库在 `blockrt` 的 `blade/lib`，不在算子目录。所以进程启动前必须把 `blade/lib` 放进 `LD_LIBRARY_PATH`。
- `SCHEDULING_MODE` 由 blockrt 在 `import blockrt.scheduling` 时读一次。两边默认都是 `static`。

---

## 2. 出包

发版顺序固定：先构建并安装 `blockrt`，再在同一台、同一 CANN、同一 `AICORE_ARCH` 上构建 `sgl_npu_mega`。只升级其中一个，cmake 包、`declare()` 或 `artifacts.json` 可能对不上。

### 2.1 blockrt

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
| `output/lib/*.so` | `blockrt/blade/lib/` |
| `output/*_callback.so` | `blockrt/blade/lib/` |
| `blade/builder/include`、`blade/runtime/include`、`blade/callbacks` | 同名相对路径 |
| `blade/cmake`、`blade/cann` | `blockrt/blade/cmake`、`blockrt/blade/cann` |
| `output/share/Ascend-aicpu_pk.tar.gz` | `blockrt/blade/cann/` |

控制台入口：`mk-env`（`python -m blockrt.env`）、`mk-install-cann`。`python_requires` 是 `>=3.8`。

`blade/lib` 里的库带 `$ORIGIN` RUNPATH，只解析同目录的兄弟库。`libmega.so` 由自定义链接命令生成；`$ORIGIN` 必须经 CMake `VERBATIM` 传给链接器，否则二进制里会变成字面量 `RIGIN`。

### 2.2 sgl_npu_mega

入口是 `sgl-npu-mega/scripts/build.sh`。它会 source `scripts/set_env.sh`、检查 `SHMEM_HOME_PATH`、初始化 Catlass 子模块、CMake 构建、`pip wheel` 并安装。

```bash
cd sgl-npu-mega
export SHMEM_HOME_PATH=/path/to/shmem    # 含 include/shmem.h 的源码仓
bash scripts/build.sh                    # -c 会清 build/、output/、dist/
```

CMake 固定 `ENABLE_PLATFORM_A5=ON`、`AICORE_ARCH=c310`、`BUILD_OPERATOR_EXAMPLES=OFF`。产物在 `<repo>/output/ascendc/`（`blockrt_ops.so` 和 `kernels/*.o`）。`pyproject.toml` 依赖 `blockrt==0.2.0`，`python_requires` 是 `>=3.10`。

`setup.py` 打进 whl 的内容：

| 来源 | whl 内 |
| --- | --- |
| `sgl_npu_mega/operators/ascendc/` 源码 | `operators/ascendc/`（去掉 `.o`、`.so`、字节码） |
| `output/ascendc/blockrt_ops.so` 与 `kernels/*.o` | `operators/runtime/`，并写相对路径的 `artifacts.json` |
| `3rdparty/catlass/include`、`3rdparty/catlass_a5/include` | `sgl_npu_mega/third_party/` |

`blockrt_ops` 的 `INSTALL_RPATH` 只有 `$ORIGIN`，并显式关闭 `INSTALL_RPATH_USE_LINK_PATH`。whl 里不写构建机的 CANN 或 libtorch 绝对路径。它依赖的 `libmk_system_builder.so`、`libascendcl.so`、torch 库靠进程启动前的搜索路径，或靠更早已经载入进程的同名库。

### 2.3 部署机

```bash
source "$CANN_DIR/set_env.sh"
pip install blockrt-0.2.0-*.whl sgl_npu_mega-0.3.0-*-linux_aarch64.whl
eval "$(python -m blockrt.env)"
# 然后启动服务。import blockrt 会在 ASCEND_HOME_PATH 已设置时注册 AICPU。
```

`import blockrt` 注册失败只打警告。需要补装时再跑 `mk-install-cann`。不要 source `megakernel/set_env.sh` 或 `sgl-npu-mega/scripts/set_env.sh`。

---

## 3. 安装后的目录

```text
site-packages/blockrt/
├── env.py cann.py native.py artifacts.py constants.py scheduling.py
└── blade/
    ├── lib/          # libmega.so libmk_system_builder.so libbuildGraph.so
    │                 # ascendmk_rt*.so ascendmk_dp*.so callback .so
    ├── builder/include  runtime/include  callbacks
    ├── cmake/megakernelConfig.cmake
    └── cann/         # install.sh 与 Ascend-aicpu_pk.tar.gz

site-packages/sgl_npu_mega/
├── paths.py plugin.py
├── third_party/catlass/include  third_party/catlass_a5/include
└── operators/
    ├── ascendc/      # 算子源码
    ├── python/       # 按绝对路径加载 blockrt_ops.so
    └── runtime/      # MK_OPERATOR_HOME
        ├── blockrt_ops.so
        ├── artifacts.json    # kernels/<name>.o，相对路径
        └── kernels/*.o
```

开发机构建的算子目录是 `<sgl-npu-mega>/output/ascendc/`，内容和 whl 的 `operators/runtime/` 相同。`<sgl-npu-mega>/output/lib/` 是中间静态库，不进 whl。

---

## 4. 环境变量

分四段。后一段不会改前一段已经生效的动态链接器搜索路径。`LD_LIBRARY_PATH` 只在进程启动前有效。`SCHEDULING_MODE` 在 `import blockrt.scheduling` 时读一次。`MK_KERNEL_MANIFEST` 在 C++ 第一次解析算子对象时读一次。

### 4.1 进程启动前必须已有

这些不在两个 whl 里。和 SGLang 的 NPU 启动方式相同：先 source CANN 的 `set_env.sh`。

| 变量 | 谁读 | 未设置时 |
| --- | --- | --- |
| `LD_LIBRARY_PATH` 中的 CANN `lib64` | 动态链接器 | `libascendcl.so` 找不到 |
| `LD_LIBRARY_PATH` 中的 `blockrt/blade/lib` | 动态链接器加载 `blockrt_ops.so` 的 `DT_NEEDED` | `libmk_system_builder.so` 找不到。`python -m blockrt.env` 负责把这段接到前面。已在本机验证：去掉之后 `import sgl_npu_mega.operators` 失败，加回去通过 |
| `ASCEND_HOME_PATH` | `import blockrt` 的 AICPU 注册；torch_npu | 跳过自动注册 |
| `ASCEND_TOOLKIT_HOME` | 构建期必需。`SCHEDULING_MODE=dynamic` 的融合编译按这个顺序找本机目录：该变量、`ASCEND_INSTALL_PATH`、`ASCEND_HOME_PATH`、`/usr/local/Ascend/ascend-toolkit/latest`，最后才用编译 blockrt 时的路径（仅当该目录仍存在） | 都没有时动态融合报错。默认 `static` 不走融合 |
| `ASCEND_RT_VISIBLE_DEVICES` | CANN runtime | 未设置时使用全部可见设备 |

`blockrt_ops.so` 还 `DT_NEEDED` `libtorch_cpu.so`、`libtorch_npu.so`、`libtorch_python.so`、`libc10.so`。`operators/python/__init__.py` 在 `dlopen` 之前会 `import torch`。已验证的加载命令额外把 torch 与 torch_npu 的 `lib` 放进了 `LD_LIBRARY_PATH`。

### 4.2 import 时写入，部署不要预先 export

| 变量 | 默认 | 谁写 | 覆盖 |
| --- | --- | --- | --- |
| `SCHEDULING_MODE` | `static` | 不写。`blockrt/scheduling.py` 在 import 时读 | 进程启动前设为 `dynamic` 才启用 AICPU 调度和运行期融合 |
| `MK_SOURCE_DIR` | `import blockrt` 且包内有 `blade/` 时 `setdefault` 为包根。C++ 未设置时用 `dladdr` 从 `libmk_system_builder.so` 上溯（`blade/lib` → 包根，`output/lib` → 仓库根） | `blockrt/__init__.py` | 显式 export 优先 |
| `MK_OPERATOR_HOME` | `import sgl_npu_mega` 解析后**写入** `operators/runtime` | `paths.ensure_operator_home()` | 仅当 `MK_OPERATOR_HOME` 或 `MEGA_KERNEL_HOME` 指向的目录里已经有 `blockrt_ops.so` 时采用该目录，并在与 whl 路径不同时发 `RuntimeWarning` |
| `MK_OPERATOR_SOURCE_DIR` | `setdefault` 为包内 `operators/ascendc` | 同上 | 显式 export 优先，给动态融合找算子源码 |
| `MK_KERNEL_MANIFEST` | `declare()` 写一个临时文件 `名字<TAB>绝对路径` | `blockrt.artifacts.declare()` | 用户不设。C++ 第一次构图前必须已经 declare |

`resolve_operator_home()` 的顺序：已有且含 `blockrt_ops.so` 的 `MK_OPERATOR_HOME`，然后同样条件的 `MEGA_KERNEL_HOME`，然后 whl 内 `operators/runtime`，然后开发树 `output/ascendc`。`blockrt.constants.operator_home()` 更松：`MK_OPERATOR_HOME` 非空就用，否则 `MEGA_KERNEL_HOME` 非空就用，不检查文件是否存在。服务路径以 `paths.py` 先写好的 `MK_OPERATOR_HOME` 为准。

`import blockrt` 不加载设备扩展。`ASCEND_HOME_PATH` 已设置、whl 里有 AICPU tar、且 CANN 里还没有同名同大小的包时，它调用 `blade/cann/install.sh`。失败只警告。`ASCEND_HOME_PATH` 未设置时跳过，因此 `mk-env` 在没 source CANN 时仍能 import。

### 4.3 显式加载

`blockrt.load_native()` 按绝对路径打开 `blade/lib` 里的 `lib*.so`（`RTLD_GLOBAL`），再加载 `ascendmk_rt`。同目录兄弟库靠 `$ORIGIN`。这一步**不会**先于 `import sgl_npu_mega.operators` 发生。算子模块自己用绝对路径打开 `blockrt_ops.so`。

### 4.4 运行期可选

不设就用默认。动态融合才读 SHMEM 和 Catlass。

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `SHMEM_HOME_PATH` | 未设置 | 编译通信算子，以及 `dynamic` 融合，都从这里取头文件。源码仓根（`include/shmem.h`）或安装前缀（`shmem/include/shmem.h`）。不用 pip 包 `cann-shmem`：1.8.0 的 wheel 缺少 `src/host_device`，设备侧 `#include "shmem.h"` 会在算子代码之前失败。不要 source shmem 自己的 `scripts/set_env.sh`，它会改写这个变量 |
| `MK_CATLASS_ROOT` | 未设置。从 `MK_OPERATOR_SOURCE_DIR` 上溯，whl 用 `third_party/`，源码树用 `3rdparty/` | 显式设置时优先。目录下应有 `catlass/include` |
| `SGLANG_NPU_FUSE_DRAFT_DECODE` | `0` | `1` 开启 fused draft decode |
| `MK_TRITON_SUPPORT_ENABLE` | `0` | `1` 时注册 Triton 算子 |
| `MK_GLM52_FUSED_ROPE_QUANT` | `1` | `1` 开启 fused RoPE quant |
| `MK_GLM52_FUSED_GATEUP_SWIGLU` | `1` | `0` / `false` / `off` 关闭 |
| `MK_GLM52_FUSED_DOWN_FINALIZE` | `1` | 仅 `1` 开启 |
| `MK_GLM52_FUSED_GATEUP_UB` | `1` | `1` 开启 gate-up UB fusion |
| `MK_GLM52_DOWN_N_SPLIT` | `0` | `1` 且非 gate-up 时拆 N |
| `MK_MATMUL_ROPE_CAST_IN_PREV` | `0` | 非 `0` 时在前序算子里做 cast |
| `MK_ALLREDUCE_RSAG` | `1` | `0` 关闭 world size 8、bf16 的 RSAG allreduce |
| `MK_ALLREDUCE_ONEHOT` | `1` | `0` 关闭小 batch one-hot allreduce |
| `MK_ALL_GATHER_ONEHOT` | `1` | `0` 关闭小 batch one-hot all-gather |
| `MK_PREWARM_BATCH_SIZES` | 空 | 非空时按列出的 batch 预热 |
| `MK_PREWARM_MIN_FREE_MB` | `4096` | 预热前要求的空闲显存（MB） |
| `MK_PREWARM_KV_UPPER` | `128` | 预热用的 KV 上界 |
| `MK_PREWARM_MTP` | 空 | 非空时按规格预热 MTP |
| `MK_MTP_GRAPH_CAPACITY` | 空 | MTP 图容量 |
| `MK_MTP_VALUE_HASH` | `0` | `1` 时把 paged/indexer 字段值折进 MTP 图哈希 |
| `MK_MTP_VALUE_HASH_FIELDS` | 空 | 参与哈希的字段子集 |
| `MK_MTP_DEBUG` | 空 | 非空开启 MTP 调试日志 |
| `MK_DUMP_ENABLE` | 空 | `1` / `true` / `yes` / `on` 要求 tensor dump |
| `MK_DUMP_MODE` | `semantic` | `semantic` / `ops` / `both` |
| `MK_DUMP_LAYERS` | 空 | 层过滤 |
| `MK_DUMP_NAME_REGEX` | 空 | 算子名正则 |
| `MK_DUMP_INPUTS` | `1` | `0` / `false` / `no` / `off` 不 dump 输入 |
| `MK_DUMP_WEIGHTS` | `0` | `1` / `true` / `yes` / `on` dump 权重 |
| `MK_DISABLE_MEMORY_REUSE` | 未设置 | 非空则关闭显存复用 |
| `MK_LOG_PATH` | 未设置 | builder 日志路径 |
| `MK_PROFILE_DIR` | 未设置 | 插件 profiling 输出目录 |
| `ENABLE_PROFILE` | 未设置 | `on` / `true` / `yes` / `1` 打开 host profiling |
| `ENABLE_PROFILE_AICORE` | 未设置 | 打开 AICore profiling，依赖上一项 |
| `PROFILE_FILTER_LEVEL` | 未设置 | profiling 过滤级别 |
| `MEGA_PROFILE_OUTPUT_DIR` | `mega_profile/` | profiling 输出根 |
| `MEGA_PROFILE_HOST_OUTPUT_DIR` | 上一项下的 `host/worker_<pid>` | host profiling 目录 |
| `SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE` | `0` | `1` 时图更新走严格检查 |
| `SGLANG_NPU_MK_SYNC_DEBUG` | `0` | `1` 时在异步故障路径上同步 |
| `SGLANG_ASCEND_AUDIT_DIR` | 未设置 | 非空则写 audit |
| `SGLANG_ASCEND_AUDIT_ROUNDS` | `4` | audit 轮数上限 |
| `GLM52_WEIGHT_DEBUG` | `0` | `1` 打印权重加载调试信息 |

`MK_FUSED_DRAFT` 和 `SGLANG_ASCEND_DRAFT_MODE` 只要出现在环境里，`draft_mode()` 就报错，应改用 `SGLANG_NPU_FUSE_DRAFT_DECODE`。`MK_FUSED_DRAFT_STEP_OPT` 默认 `0`；融合 MTP proposer 只在它和 `MK_FUSED_DRAFT` 都是 `1` / `true` / `yes` / `on` 时改 DAG。由于前一个变量出现即报错，这条开关在服务启动检查之后到不了。

### 4.5 部署不要设置

| 变量 | 原因 |
| --- | --- |
| `MEGA_KERNEL_HOME` | 已弃用。`blockrt.constants.operator_home()` 在没有 `MK_OPERATOR_HOME` 时把它当成算子根，而且不检查目录里有没有 `blockrt_ops.so`。`megakernel/set_env.sh` 把它指到 Blade 的 `output/` |
| `MEGA_KERNEL_DIR` | 已弃用。只在未设 `MK_PROFILE_DIR` 时当作 profiling 目录 |

开发脚本才会读、服务进程不读的变量：`CANN_DIR`、`ARCH_PREFIX`、`ENABLE_PLATFORM_A3`、`ENABLE_PLATFORM_A5`、`ENABLE_PRE_DISPATCH`、`MK_WHEEL_ARTIFACTS`、开发树 `PYTHONPATH`、`SG`、`DEVICE_ID`、`NPU_ID`、`DEVICE_IP`、`MK_DEVICE_OS_PASS`、`MK_TRITON_ASCEND_WHEEL`。`megakernel/set_env.sh` 不再写死设备和口令；需要时在 source 之前自行 export。`ci/run_profile.sh` 在口令未设置时直接退出。

---

## 5. 一次服务进程里的顺序

```text
进程启动前
  source CANN set_env.sh          → LD_LIBRARY_PATH、ASCEND_HOME_PATH、ASCEND_TOOLKIT_HOME
  eval "$(python -m blockrt.env)" → LD_LIBRARY_PATH 前插 blade/lib
  不设置 MK_OPERATOR_HOME / MEGA_KERNEL_HOME / MK_SOURCE_DIR / SCHEDULING_MODE

import blockrt
  setdefault MK_SOURCE_DIR
  条件满足则注册 AICPU

import sgl_npu_mega
  解析算子目录，写入 MK_OPERATOR_HOME
  setdefault MK_OPERATOR_SOURCE_DIR
  declare() 绝对 .o 路径，写入 MK_KERNEL_MANIFEST

import sgl_npu_mega.operators
  import torch
  按绝对路径 dlopen blockrt_ops.so
  其 NEEDED 的 libmk_system_builder.so 靠启动前的 blade/lib

之后构图
  C++ 读 MK_KERNEL_MANIFEST（只读一次）
  未声明的名字回退 kernels/，再回退 examples/operators/
  SCHEDULING_MODE=dynamic 时融合编译读本机 CANN、Catlass、SHMEM_HOME_PATH
```

---

## 6. SHMEM

通信算子和动态融合都从 `SHMEM_HOME_PATH` 取头文件。不使用 pip 包 `cann-shmem`，也不把 shmem 放进 `3rdparty`。

`cann-shmem` 1.8.0 的 wheel 有公开的 `include/shmem.h`，但设备实现还要包含 `src/host_device/shmemi_host_device_constant.h` 等内部头，wheel 里没有。受影响的是 `#include "shmem.h"` 的设备 kernel：`all_reduce`、`all_gather`、`moe_dispatch`、`moe_combine`、`moe_metadata_exchange` 和 `common/mk_collective_peer_flag.h`。上游 wheel 补齐这些头文件之前保持源码仓。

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
| P7 | `megakernel/set_env.sh` 把源码 `python/` 插到 `PYTHONPATH` 最前，并把 `MEGA_KERNEL_HOME` 指到 Blade 的 `output/` | **未修复**。服务不要 source 它。见第 8 节 |
| P8 | `set_env.sh` 写死设备和口令 | **已修复**。不指定设备，口令无默认值，汇总不打印口令 |
| P9 | 插件 `scripts/set_env.sh` 把 `MK_OPERATOR_HOME` 固定成源码树 `output/ascendc` | **未修复**。部署不要 source 它。见第 8 节 |
| P10 | `blockrt_ops` 把构建机 CANN/libtorch 绝对路径写进 RPATH | **已修复**。只留 `$ORIGIN`，关掉 `INSTALL_RPATH_USE_LINK_PATH`。旧 whl 要重编才丢掉构建机路径 |
| P11 | 动态融合把 CANN 和 Catlass 路径烧进 `libmk_system_builder.so` | **已修复**。按执行机和 whl 解析。SHMEM 仍是 `SHMEM_HOME_PATH`。要重装 blockrt 后才在运行时生效 |
| P12 | 预先 export 的算子目录会盖住 whl | **保留覆盖，已加 warning**。目录里有 `blockrt_ops.so` 且与 whl 不同时，`RuntimeWarning` 写出被盖住的路径 |
| P13 | 换 CANN 或换 blockrt 后要手跑 `mk-install-cann` | **已修复**。`import blockrt` 自动注册；已登记且归档大小一致则跳过。失败只警告 |
| P14 | 算子 `.o` 布局写死在 blockrt | **已修复**。上层 `declare()` 绝对路径。未声明的名字仍回退 `kernels/` 和 `examples/operators/` |

---

## 8. 与代码对照后的审核

这一轮对照的是 `scripts/build.sh`、两个 `setup.py`、`paths.py`、`blockrt/__init__.py`、`env.py`、`cann.py`、`constants.py`、`native.py`、`operators/python/__init__.py` 和 `blockrt_ops` 的 CMake RPATH。

和代码一致、设计也成立的部分：双 whl 分工、先装 blockrt 再编插件、`mk-env` 只导出 `blade/lib`、`MK_SOURCE_DIR` 自定位、算子路径由插件 `declare`、SHMEM 用源码仓、CANN 搜索路径留在进程启动前、P5 保留 `blade/lib`。

还没对齐或仍然别扭的地方：

| 项 | 代码事实 | 判断 |
| --- | --- | --- |
| P7 | `megakernel/set_env.sh` 把 `python/` 放在 `PYTHONPATH` 最前。那个目录能 `import blockrt`，但没有 `blade/cmake`。同时 `MEGA_KERNEL_HOME=<repo>/output`。`constants.operator_home()` 不检查这个目录里有没有 `blockrt_ops.so` | 开发脚本会挡住已安装的 whl。推荐：默认不要把 `python/` 放进 `PYTHONPATH`；blockrt 只认 `MK_OPERATOR_HOME` 作为算子根 |
| P9 | 插件 `scripts/set_env.sh` 总是 `export MK_OPERATOR_HOME=<repo>/output/ascendc`，并在进程启动前把它接到 `LD_LIBRARY_PATH` | 该目录里一旦有本地 `blockrt_ops.so` 就盖住 whl。推荐：仅当这个文件存在时才 export，并只在这时改 `LD_LIBRARY_PATH` |
| 两套算子根 | `paths.resolve_operator_home()` 要求目录里有 `blockrt_ops.so`。`constants.operator_home()` 只要变量非空 | 服务若先 import 插件，会先写成正确的 `MK_OPERATOR_HOME`。单独用 blockrt、又 source 了 megakernel 的 `set_env.sh` 时，会把 Blade 的 `output/` 当成算子目录。应收成 `paths.py` 这一套规则 |
| `megakernel/set_env.sh` 与 SHMEM | 插件脚本明确不要 source shmem 自己的 `set_env.sh`。megakernel 的脚本在 `SHMEM_HOME_PATH/set_env.sh` 存在时仍会 source，那个脚本会改写 `SHMEM_HOME_PATH` | 两个开发脚本行为不一致。megakernel 侧也应只追加 `shmem/lib`，不 source 那段脚本 |
| 未声明的 `.o` | C++ 和 Python 对未 `declare` 的名字仍回退 `kernels/` 和 `examples/operators/` | 旧 whl 还能跑。新调用方都应 declare。回退可以留到旧布局消失再删 |
| `MK_KERNEL_MANIFEST` | C++ 第一次解析时读入，之后 `declare()` 不再更新 | `import sgl_npu_mega` 必须发生在第一次构图之前。当前插件 import 顺序满足这一点 |

还开着、需要改代码的只有 P7 和 P9。P5、P6 按验证和与 SGLang 的对齐保留。P12 的覆盖是开发机换本地产物的口子，告警已经够用。
