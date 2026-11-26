# megakernel 与 sgl-npu-mega 出包与 whl 构建方案

本文梳理 **megakernel**（PyPI 包名 `blockrt`）与 **sgl-npu-mega**（`sgl_npu_mega`）的构建、打包与发版流程。两仓采用 **双平台 whl** 策略：Blade 运行时与图捕获栈在 `blockrt`；AscendC 算子二进制在 `sgl_npu_mega/operators/runtime/`。部署机只需 `pip install` 两个 whl + CANN/SHMEM，无需源码 checkout。

更细的包内路径见 [wheel_layout.md](wheel_layout.md)；运行期环境变量见 [wheel_only_environment.md](wheel_only_environment.md) 与 [megakernel/docs/env_vars.md](../../megakernel/docs/env_vars.md)。

---

## 1. 总览

```mermaid
flowchart LR
  subgraph mk [megakernel]
    A[scripts/build.sh] --> B[output/ 原生载荷]
    B --> C[blockrt whl]
    C --> D[blockrt-*.whl]
  end
  subgraph sgl [sgl-npu-mega]
    D --> E[find_package megakernel]
    E --> F[scripts/build.sh / CMake]
    F --> G[output/ascendc/ 算子载荷]
    G --> H[pip wheel / setup.py]
    H --> I[sgl_npu_mega-*-linux_*.whl]
  end
  subgraph deploy [部署机]
    D --> J[pip install]
    I --> J
    J --> K[CANN + mk-install-cann]
  end
```

| 维度 | megakernel → `blockrt` | sgl-npu-mega → `sgl_npu_mega` |
| --- | --- | --- |
| 当前版本 | `0.2.0`（`setup.py`） | `0.3.0`（`pyproject.toml`） |
| 包类型 | **平台 whl**（内嵌 AICore 设备码） | **平台 whl**（`.so` + `kernels/*.o`） |
| 构建后端 | `setuptools` + 自定义 `build_py` | `setuptools.build_meta`（`pyproject.toml`）+ 自定义 `build_py` |
| C++ 编译 | `scripts/build.sh` 调用根目录 `build.sh` | 本仓 CMake，**依赖已安装的 blockrt whl** |
| whl 命令 | 同一条 `scripts/build.sh`（内部 `setup.py bdist_wheel`） | `scripts/build.sh`（内部 `pip wheel`） |
| 运行时依赖 | `torch` | `blockrt==0.2.0` |

**发版顺序**：必须先构建并安装 **blockrt** whl，再在相同 CANN / `AICORE_ARCH` 机器上构建 **sgl_npu_mega** whl。两包应成对发布，只升级其一可能导致 `megakernelConfig.cmake`、载荷布局或 `artifacts.json` 不匹配。

---

## 2. megakernel（blockrt whl）

### 2.1 职责

- Blade 核心：图构建、`libmega.so`、pybind 扩展（`ascendmk_rt` / `ascendmk_dp` / `buildGraph`）、`mk_system_builder`。
- AICPU：`libaicpu_manager.so`、callback `.so`、`Ascend-aicpu_pk.tar.gz` 与 `mk-install-cann`。
- 向下游提供：`megakernelConfig.cmake`、头文件树、`blockrt.paths` / `load_native()`。
- **不含** SGLang 插件算子、模型代码（已迁至 sgl-npu-mega）。

设计说明：[megakernel/docs/runtime_wheel.md](../../megakernel/docs/runtime_wheel.md)。

### 2.2 前置条件

- 已 `source set_env.sh`（或等价 CANN）：`ASCEND_TOOLKIT_HOME` 必需。
- Python 3.8+，可 import `torch`、`torch_npu`、`pybind11`（CMake 配置阶段探测）。
- 平台：`build.sh -p A3`（`AICORE_ARCH=c220`）或 `-p A5`（`c310`）；与目标 NPU 一致。
- 打包阶段额外需要 `wheel` 包（`bdist_wheel`）。

### 2.3 阶段一：CMake 原生构建

这一步由根目录 `megakernel/build.sh` 完成（等价于手工 cmake）。出包不要停在这里：完整入口是 `megakernel/scripts/build.sh`，它会接着打 whl。

```bash
cd megakernel
source set_env.sh
bash build.sh -p A5 -c          # -c 清理 build/ 与 output/
# 可选：-j N、-t Release|Debug|Dump
```

`build.sh` 要点：

- 根据 `-p` 或 `npu-smi` 设置 `ENABLE_PLATFORM_A3` / `ENABLE_PLATFORM_A5`（互斥）。
- 清理 Triton / kernel 缓存后配置：`cmake -S . -B build -DAICORE_ARCH=...`。
- `cmake --build` + `cmake --install`，安装根为 **`megakernel/output/`**。

`output/` 布局（与 `setup.py` 打包约定一致）：

```text
output/
├── lib/                                    # 主运行库目录
│   ├── libmega.so
│   ├── libmk_system_builder.so
│   ├── libbuildGraph.so
│   ├── ascendmk_rt*.so
│   └── ascendmk_dp*.so
├── libaicpu_manager.so                     # output 根目录
├── libdefault_callback.so                  # AICPU callback，output 根
├── libprint_callback.so
├── libskip_inactive_callback.so
└── share/
    └── Ascend-aicpu_pk.tar.gz              # aicpu_pkg 目标产物
```

源码树中的 `blade/builder/include`、`blade/runtime/include`、`blade/callbacks`、`blade/cmake`、`blade/cann` 在 **打包阶段** 从仓库拷贝进 whl，而非 CMake install。

### 2.4 阶段二：Python whl 打包

**推荐一站式**（与 sgl-npu-mega 的 `scripts/build.sh` 对齐）：

```bash
cd megakernel
source set_env.sh
bash scripts/build.sh -p A5 -c              # CMake install + bdist_wheel → dist/
bash scripts/build.sh -p A5 -c --install     # 额外 pip 装入当前 Python
bash scripts/build.sh --wheel-only          # 仅重打 whl（已有 output/lib）
```

脚本会：调用根目录 `build.sh` → 清空 setuptools 用的 `build/`（与 `tests/wheel/run_smoke.py` 一致）→ `setup.py bdist_wheel --artifact-home <repo>/output`。

仅打包时也可直接调用 `setup.py`（无 `pyproject.toml`）：

```bash
python setup.py bdist_wheel
# 产物：dist/blockrt-0.2.0-cp312-cp312-linux_aarch64.whl（标签随 Python/架构变化）

# 指定 CMake 输出目录（优先级最高）：
python setup.py bdist_wheel --artifact-home /path/to/output
# 或环境变量：
export MK_WHEEL_ARTIFACTS=/path/to/output
python setup.py bdist_wheel
```

**载荷目录解析**（`_artifact_home()`，刻意 **不** 读取 `MEGA_KERNEL_HOME`）：

1. `bdist_wheel --artifact-home`
2. 环境变量 `MK_WHEEL_ARTIFACTS`
3. 默认 `<repo>/output`

**`BuildPyWithPayload` 行为**：

| 来源 | 目标（whl 内 `blockrt/blade/`） |
| --- | --- |
| `output/lib/` | `lib/`（过滤 `.o`/`.cpp` 等构建噪声） |
| `output/*_callback.so` | `lib/`（与主库同目录） |
| `blade/builder/include` 等源码路径 | 同名相对路径 |
| `blade/cann`、`blade/cmake` | `cann/`、`cmake/`（含 `megakernelConfig.cmake`） |
| `output/share/Ascend-aicpu_pk.tar.gz` | `cann/Ascend-aicpu_pk.tar.gz` |

**平台标签**：`BinaryDistribution` + 空 `Extension("blockrt._dummy")` 强制生成 **非 pure** whl。

**控制台入口**：`mk-env`、`mk-install-cann`。

### 2.5 验收

```bash
bash scripts/build.sh -p A5 -c --install
mk-install-cann

python -c "import blockrt; blockrt.load_native(); print('native OK')"
bash scripts/build.sh -p A5 -c --smoke           # 或 run_smoke.py --wheel dist/blockrt-*.whl
```

`run_smoke.py --build` 仍可用于「已有 output/、只测打包链」；全链路优先 `scripts/build.sh`。

---

## 3. sgl-npu-mega（sgl_npu_mega whl）

### 3.1 职责

- SGLang 插件：`sglang.srt.plugins` → `npu_megakernel`。
- 模型与集成层 Python 代码。
- AscendC 算子：**源码**打进 `sgl_npu_mega/operators/ascendc/`，供无源码部署时的运行期融合读取；**二进制**打进 `sgl_npu_mega/operators/runtime/`。

依赖声明：`pyproject.toml` 中 `blockrt==0.2.0`。

### 3.2 前置条件

- **已安装** 与目标平台匹配的 `blockrt` whl（CMake 通过 Python 查找带 `blade/cmake/megakernelConfig.cmake` 的 `blockrt` 包）。
- `source scripts/set_env.sh`：`ASCEND_TOOLKIT_HOME`。另设 `SHMEM_HOME_PATH` 指向 shmem 源码仓。
- A5 场景：`ENABLE_PLATFORM_A5=ON`（`build.sh` 已固定）。
- PyTorch / torch_npu / Triton / CMake；子模块 `3rdparty/catlass`、`3rdparty/catlass_a5`（`build.sh` 会 `submodule update` 并校验 revision）。

**注意**：若 `PYTHONPATH` 指向 megakernel 源码树，可能 shadow 已安装 whl；CMake 会优先选择 **带 cmake 载荷** 的 blockrt 安装路径（见根 `CMakeLists.txt` 注释）。

### 3.3 阶段一：CMake 算子构建

推荐一站式：`scripts/build.sh`（含 CMake + whl + 冒烟）。

手工等价步骤：

```bash
cd sgl-npu-mega
source scripts/set_env.sh
export ENABLE_PLATFORM_A5=ON ENABLE_PLATFORM_A3=OFF
export MK_OPERATOR_HOME="$PWD/output/ascendc"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAICORE_ARCH=c310 \
    -DBUILD_OPERATOR_EXAMPLES=OFF -DPython3_EXECUTABLE="$(which python3)"
cmake --build build --parallel 8
cmake --install build
```

CMake 通过 `find_package(megakernel CONFIG)` 使用 blockrt whl 中的 `MK_SOURCE_DIR`、`MK_HOST_INCLUDES`、`MK_DEVICE_INCLUDES`；**不在此仓编译** `libmega` 等 Blade 库。

算子 install 目标目录（`operators/ascendc/CMakeLists.txt`）：

```text
output/
├── ascendc/                    # MK_OPERATOR_HOME（开发机构建）
│   ├── blockrt_ops.so
│   ├── artifacts.json          # build.sh 在 install 后生成/刷新
│   └── kernels/
│       └── <op_name>.o         # 扁平命名，ccec 产物 install 时 RENAME
└── lib/
    └── libmk_operators.a         # 中间静态库，不进 whl
```

`BUILD_OPERATOR_EXAMPLES=OFF` 时仍构建插件所需算子目标（`blockrt_ops` + 各 kernel）。

### 3.4 阶段二：Python whl 打包

元数据：`pyproject.toml`（`version`、`dependencies`、`entry-points`）。

实现：`setup.py` 中 `BuildPyWithAscendc`：

- 拷贝 Python 包，并把 `operators/ascendc/` 源码树复制进 whl（去掉 `__pycache__`、`.pyc`、`.o`、`.so`）。
- 拷贝 `3rdparty/catlass/include` 与 `3rdparty/catlass_a5/include` 到 whl 内 `sgl_npu_mega/third_party/`，供动态融合在执行机上取头文件。
- 从 `_artifact_home()` 取 AscendC 载荷并安装到 `build_lib/.../operators/runtime/`：
  - 默认：`output/ascendc/`（与 `MK_OPERATOR_HOME` 开发默认值一致）。
  - 覆盖：`MK_OPERATOR_HOME` 或 `MEGA_KERNEL_HOME`（兼容旧变量）。
- 支持遗留布局探测（`lib/blockrt_ops.so`、`examples/operators` 层级等），但标准路径为扁平 `ascendc/`。
- 生成/覆盖 `artifacts.json`（`version` + `kernels` 映射）。

**平台标签**：与 blockrt 相同，通过 `_wheel_stub` 空扩展声明 binary wheel。

```bash
# 与 build.sh 一致：
pip wheel --no-build-isolation --no-deps -w /tmp/wheels .

# 或开发机直接安装：
pip install --force-reinstall --no-deps dist/sgl_npu_mega-*.whl
```

`scripts/build.sh` 在 CMake 之后会：

1. 校验 `blockrt_ops.so`、`kernels/add_rms_norm.o` 等非空；
2. 刷新 `output/ascendc/artifacts.json`；
3. `pip wheel` 到临时目录并 `pip install`；
4. 在无 `PYTHONPATH` 环境下 import 冒烟（`load_native`、`packaged_ascendc_root`、插件符号）。

### 3.5 验收

```bash
source scripts/set_env.sh
bash scripts/build.sh --clean

# 单独检查 whl 内容：
unzip -l dist/sgl_npu_mega-*.whl | rg 'operators/(runtime|ascendc)'
# operators/ascendc 下应有 .cpp/.h，不应有 .o/.so

env -u PYTHONPATH python3 -c "
from blockrt import load_native
load_native()
import sgl_npu_mega.paths as p
assert p.packaged_ascendc_root()
from blockrt.artifacts import kernel_object_path
print(kernel_object_path('add_rms_norm'))
"
```

---

## 4. 推荐发版流水线

在 **同架构、同 CANN、同 AICORE_ARCH** 的构建机上顺序执行：

```bash
# 1) blockrt
cd megakernel && source set_env.sh
bash scripts/build.sh -p A5 -c --install

# 2) 插件平台 whl（依赖上一步已装入当前 Python）
cd ../sgl-npu-mega && source scripts/set_env.sh
bash scripts/build.sh -c
# 产物通常在 pip wheel 临时目录；如需留存：
pip wheel --no-build-isolation --no-deps -w dist .

# 3) 部署机
source $CANN_DIR/set_env.sh
pip install blockrt-0.2.0-*.whl sgl_npu_mega-0.3.0-*-linux_aarch64.whl
mk-install-cann
# 不必再 export SCHEDULING_MODE（默认 static）或 MK_SOURCE_DIR（从安装路径解析）
```

| 检查项 | 说明 |
| --- | --- |
| F1 | megakernel C++ 变更后必须跑 `megakernel/scripts/build.sh` 并重装 **blockrt** whl；只跑根目录 `build.sh` 不会更新 whl |
| F2 | 插件算子变更后重跑 `sgl-npu-mega/scripts/build.sh` |
| F3 | `sgl_npu_mega` whl 同时含 `operators/runtime/` 二进制和 `operators/ascendc/` 源码 |
| 版本配对 | `pyproject.toml` 中 `blockrt==0.2.0` 与 megakernel `setup.py` version 一致 |

---

## 5. 构建期 vs 运行期环境变量

| 变量 | megakernel 构建 | sgl-npu-mega 构建 | 运行期（whl 部署） |
| --- | --- | --- | --- |
| `ASCEND_TOOLKIT_HOME` | 必需 | 必需 | 必需（CANN） |
| `MEGA_KERNEL_HOME` | `output/`（开发兜底加载） | 一般不用于打 whl | 不推荐；用 `blockrt.env` |
| `MK_WHEEL_ARTIFACTS` | 打 blockrt whl 时定位 CMake 产物 | — | 不用 |
| `MK_OPERATOR_HOME` | — | 开发默认 `output/ascendc`；`setup.py` 打包源 | `ensure_operator_home()` → whl 内 `operators/runtime` |
| `MK_SOURCE_DIR` | — | CMake 变量由 `megakernelConfig.cmake` 从包路径导出，与环境变量无关 | 不必设置。未设置时从 `libmk_system_builder.so` 的安装路径上溯 |
| `ARCH_PREFIX` / 平台开关 | `scripts/build.sh -p A3/A5` | `ENABLE_PLATFORM_A5` 等 | 与构建 whl 时一致 |

---

## 6. whl 内容对照（简表）

| 路径 | blockrt whl | sgl_npu_mega whl |
| --- | --- | --- |
| Python API | `blockrt/**` | `sgl_npu_mega/**` |
| 算子源码 | — | `operators/ascendc/`（`.cpp`/`.h`，无 `.o`/`.so`） |
| Catlass 头文件 | — | `third_party/catlass/include`、`third_party/catlass_a5/include` |
| Blade 原生库 | `blockrt/blade/lib/*.so` | — |
| 头文件 / CMake | `blockrt/blade/builder|runtime|callbacks|cmake` | — |
| CANN AICPU 包 | `blockrt/blade/cann/*.tar.gz` + 安装脚本 | — |
| 算子注册 SO | — | `operators/runtime/blockrt_ops.so` |
| 设备 kernel | — | `operators/runtime/kernels/*.o` + `artifacts.json` |

完整目录树：[wheel_layout.md](wheel_layout.md)。

---

## 7. 相关文档索引

| 文档 | 内容 |
| --- | --- |
| [megakernel/docs/runtime_wheel.md](../../megakernel/docs/runtime_wheel.md) | blockrt 重构背景、对接点、`find_package` 示例 |
| [megakernel/docs/env_vars.md](../../megakernel/docs/env_vars.md) | 环境变量与 `.so` 加载、`$ORIGIN` RUNPATH |
| [megakernel/tests/wheel/README.md](../../megakernel/tests/wheel/README.md) | wheel 契约测试说明 |
| [wheel_layout.md](wheel_layout.md) | 双 whl 路径与 `kernel_object_path` |
| [wheel_only_environment.md](wheel_only_environment.md) | 仅 whl 部署 gap 与验收标准 |

---

## 8. 已发现问题与修复状态

对照 2026-11-26 的环境变量审查。状态只描述本分支已经落地的改动；「未修复」留待后续提交关掉。

| ID | 问题 | 状态 |
| --- | --- | --- |
| P1 | 运行期环境变量没有在 README 里列全 | **已修复**。全集在 `sgl-npu-mega/README.md`「运行期环境变量」；blockrt 自身的表在 `megakernel/README.md` |
| P2 | 无源码部署仍要 export `MK_SOURCE_DIR`，且 whl 不含算子源码 | **已修复**。`sgl_npu_mega` whl 带上 `operators/ascendc/`；import 时 `setdefault MK_OPERATOR_SOURCE_DIR`。`MK_SOURCE_DIR` 改为可选：`installedPackageRoot()` 从 `libmk_system_builder.so`（`blade/lib` 或 `output/lib`）上溯，`import blockrt` 在包内有 `blade/` 时写入同一路径。`mk-env` 不再导出它 |
| P3 | 两仓 `SCHEDULING_MODE` 默认不一致（blockrt `dynamic`，插件 `static`） | **已修复**。`blockrt/scheduling.py`、`megakernel/set_env.sh`、`qwen3-30B/service.cpp` 与插件同为 `static`。`dynamic` 必须在进程启动前 export |
| P4 | `ensure_operator_home()` 在进程内改 `LD_LIBRARY_PATH`，动态链接器看不到 | **已修复**。函数不再写 `LD_LIBRARY_PATH`。`blockrt_ops.so` 按绝对路径加载，同目录依赖靠 `$ORIGIN`。CANN 的 `libascendcl.so` 仍依赖进程启动前的搜索路径（P6）。`launch.sh` 只把 `MK_OPERATOR_HOME` 交给下一个进程 |
| P5 | `mk-env` 仍把 `blade/lib` 接到 `LD_LIBRARY_PATH` | **未修复**。`$ORIGIN` 已加上，真机确认前保留这段兜底 |
| P6 | 部署仍必须 source CANN 的 `set_env.sh` | **保持，与 SGLang 一致**。SGLang 的 NPU 教程、`run_npu_testcase.sh` 都在进程启动前 source CANN（以及 `nnal/atb`）的 `set_env.sh`。`check_env.py` 只读已经存在的 `ASCEND_TOOLKIT_HOME` / `ASCEND_INSTALL_PATH`，不会自己找 `libascendcl.so`。两个 whl 同样不带 CANN 库 |
| P7 | `megakernel/set_env.sh` 把 `python/` 插到 `PYTHONPATH` 最前，并让 `MEGA_KERNEL_HOME` 指向 Blade 的 `output/` | **未修复**（开发脚本）。服务进程不要 source 它 |
| P8 | `megakernel/set_env.sh` 写死 `DEVICE_ID`/`NPU_ID`，并带默认设备口令 | **未修复**。服务进程不读这些变量 |
| P9 | 插件 `scripts/set_env.sh` 把 `MK_OPERATOR_HOME` 固定成源码树 `output/ascendc`，会盖住已安装 whl | **未修复**。这是开发构建行为；部署不要 source 该脚本 |
| P10 | `blockrt_ops` 打开了 `INSTALL_RPATH_USE_LINK_PATH`，whl 里会带上构建机的 CANN/libtorch 绝对路径 | **未修复** |
| P11 | `SCHEDULING_MODE=dynamic` 的融合编译仍使用编译 blockrt 时烧进二进制的 `ASCEND_TOOLKIT_HOME` 和 Catlass 路径 | **已修复**。融合编译读执行机的 `ASCEND_TOOLKIT_HOME`（其次 `ASCEND_INSTALL_PATH`、`ASCEND_HOME_PATH`、`/usr/local/Ascend/ascend-toolkit/latest`）。Catlass 从 whl 的 `sgl_npu_mega/third_party/`，或从 `MK_OPERATOR_SOURCE_DIR` 上溯到源码树 `3rdparty/`。`MK_CATLASS_ROOT` 可覆盖。编译期路径只在该目录仍存在于本机时作最后回退。SHMEM 仍是编译期 `SHMEM_HOME_PATH` |
| P12 | 若环境里已有 `MK_OPERATOR_HOME` 或 `MEGA_KERNEL_HOME`，且该目录含 `blockrt_ops.so`，会跳过 whl 内载荷 | **保留覆盖，已加 warning**。与 whl 内 `operators/runtime` 不是同一目录时，`resolve_operator_home()` 发 `RuntimeWarning`，并写出被盖住的 whl 路径 |
| P13 | 换 CANN 或换 blockrt whl 后仍要单独跑一次 `mk-install-cann` | **已修复**。`import blockrt` 时若载荷存在且 `ASCEND_HOME_PATH` 已设置，自动执行安装；已注册且归档大小一致则跳过 |
| P14 | 算子 `.o` 的目录约定写在 blockrt 里，两仓耦合 | **已修复**。上层 `declare_operator_objects()` 把绝对路径交给 `blockrt.artifacts.declare()`，并写入 `MK_KERNEL_MANIFEST`。C++ 优先用这份清单。未声明的名字仍回退到旧的 `kernels/` 与 `examples/operators/` 布局 |