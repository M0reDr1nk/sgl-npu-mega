# 双仓环境变量与「仅安装 whl」可用性分析

目标：**在新机器上只通过 pip 安装两个 whl（`blockrt` + `sgl-npu-mega`），再 source CANN/SHMEM 等 Ascend 自带环境**，即可跑通插件，无需 megakernel / sgl-npu-mega 源码树、无需手工 CMake。

本文对照当前代码梳理环境变量职责、设置链路与剩余缺口。布局详见 [`wheel_layout.md`](wheel_layout.md)；blockrt 变量表见 megakernel [`docs/env_vars.md`](../../megakernel/docs/env_vars.md)。

---

## 1. 三件东西，别混为一谈

| 产物 | 安装方式 | 里面有什么 | 里面没有什么 |
| --- | --- | --- | --- |
| **blockrt whl** | `pip install blockrt-*.whl` | Python、`blade/lib` 运行时 `.so`、头文件、`megakernelConfig.cmake`、AICPU 安装包 | 算子 `.o`、`blockrt_ops.so` |
| **sgl-npu-mega whl** | `pip install sgl_npu_mega-*-linux_*.whl` | Python + **`operators/runtime/`** | Blade 在 blockrt |
| **算子载荷根** | **`MK_OPERATOR_HOME`** | 开发：`output/ascendc`；部署：`.../operators/runtime` | 源码在 `operators/ascendc/`，不进 whl |

**构建机**仍需 CMake install 一次把产物打进 whl；**部署机**只需两个 whl + CANN，由 `ensure_operator_home()` 设置 `MK_OPERATOR_HOME`。

---

## 2. 环境设置的两条链路

### 2.1 开发 / 源码构建

```mermaid
flowchart TB
  subgraph external [外部 Ascend]
    CANN["CANN set_env.sh"]
    SHMEM["SHMEM set_env.sh"]
  end
  subgraph plugin [sgl-npu-mega/scripts/set_env.sh]
    MKH["MK_OPERATOR_HOME = repo/output/ascendc"]
    LD1["LD_LIBRARY_PATH += ascendc 目录"]
    DROP["去掉 shadowing 的 blockrt 源码 PYTHONPATH"]
    MENV["eval $(python -m blockrt.env)"]
  end
  CANN --> plugin
  SHMEM --> plugin
  MENV --> MKSD["MK_SOURCE_DIR = site-packages/blockrt"]
```

- **`python -m blockrt.env`** 导出 `MK_SOURCE_DIR` 与 `blade/lib` 的 `LD_LIBRARY_PATH`；**不**设置 `MK_OPERATOR_HOME`（由 sgl-npu-mega 负责）。
- 开发构建：`scripts/build.sh` 固定 `MK_OPERATOR_HOME=$root/output/ascendc`。

### 2.2 「仅 whl」运行（当前目标形态）

```mermaid
flowchart LR
  pip["pip install blockrt + sgl-npu-mega"]
  cann["source CANN set_env.sh"]
  mkenv["eval $(python -m blockrt.env)"]
  sched["export SCHEDULING_MODE=static"]
  imp["import sgl_npu_mega → ensure_operator_home()"]
  pip --> imp
  cann --> run
  mkenv --> run
  sched --> run
  imp --> run["SGLang + 插件"]
```

`import sgl_npu_mega` 会把 **`MK_OPERATOR_HOME`** 指向 `operators/runtime/`（若未显式覆盖）。

---

## 3. 环境变量清单（按职责）

### 3.1 外部 / Ascend

| 变量 | 说明 |
| --- | --- |
| `ASCEND_HOME_PATH` / `ASCEND_TOOLKIT_HOME` | source CANN 后必有 |
| `LD_LIBRARY_PATH`（CANN 段） | 加载 `libascendcl.so` 等 |
| `SHMEM_HOME_PATH` | **构建**带 SHMEM 的算子时必需 |

### 3.2 blockrt whl / `mk-env`

| 变量 | 含义 |
| --- | --- |
| `MK_SOURCE_DIR` | `<site-packages>/blockrt` |
| `LD_LIBRARY_PATH` | prepend `blockrt/blade/lib` |

### 3.3 算子载荷（sgl-npu-mega）

| 变量 | 含义 |
| --- | --- |
| **`MK_OPERATOR_HOME`** | `operators/runtime/` 或 dev 的 `output/ascendc` |
| `MEGA_KERNEL_HOME` | **已弃用**；blockrt 可读并告警，与上同义 |
| `LD_LIBRARY_PATH` | `ensure_operator_home()` prepend `MK_OPERATOR_HOME`（`blockrt_ops.so` 与 kernels 同级，无 `lib/`） |
| `SCHEDULING_MODE` | 建议 `static`（与 `set_env.sh` / launch 一致） |

开发覆盖：`export MK_OPERATOR_HOME=<repo>/output/ascendc`。

### 3.4 构建期专用

`ARCH_PREFIX`、`ENABLE_PLATFORM_A5`、`MK_WHEEL_ARTIFACTS`（打 blockrt whl）等；纯 whl 用户不应依赖。

---

## 4. 各组件对环境变量的依赖

### 4.1 `import blockrt` / `load_native()`

- 加载 `blade/lib`；CANN 须在 `LD_LIBRARY_PATH`。
- 可选：`MK_OPERATOR_HOME` 下的 `blockrt_ops.so` 由插件 `operators` 通过 `blockrt.artifacts.operator_blockrt_so()` 解析。

### 4.2 `import sgl_npu_mega`

- `ensure_operator_home()` 设置 `MK_OPERATOR_HOME` 为 packaged `ascendc/`。
- `operators` 加载 `blockrt_ops.so` 自该目录。

### 4.3 构图 / Session

| 依赖 | 解析顺序 |
| --- | --- |
| 预编译内核 | `artifacts.json` → `kernels/<name>.o` → legacy `examples/operators/...` |
| `blockrt_ops` | `<MK_OPERATOR_HOME>/blockrt_ops.so` |

---

## 5. Gap 矩阵（相对真·whl-only）

| ID | 问题 | 现状 |
| --- | --- | --- |
| G1 | whl 含原生载荷 | **已解决**：`setup.py` → `operators/runtime/` |
| G2 | 算子根无安装器 | **已解决**：`MK_OPERATOR_HOME` + `ensure_operator_home()` |
| G3 | 路径约定焊在 blockrt（D1） | **部分缓解**：新布局 + legacy 回退；长期 manifest / `declare` |
| G4 | `MK_SOURCE_DIR` + 静态融合要源码树 | **已修**：源码进 `sgl_npu_mega` whl；`MK_SOURCE_DIR` 从安装路径解析。动态融合的 CANN 与 Catlass 在执行机或 whl 的 `third_party/` 上解析，见 packaging 文档 P11 |
| G5 | megakernel vs 插件 `SCHEDULING_MODE` 默认 | **已修**：两边默认 `static` |
| G6 | PYTHONPATH shadow blockrt | 插件 `set_env.sh` 已剔除 |
| G7 | `launch.sh` 假定开发树 | 仍 source `set_env.sh`；纯 whl 可只 pip + CANN + `blockrt.env` |
| G8 | SGLang 不在 whl 依赖 | 预期 |
| G9–G10 | SHMEM 构建、Profiling 路径 | 低优先级 |

---

## 6. 新环境最小清单

### 6.1 安装

```bash
pip install blockrt-0.2.0-*.whl
pip install sgl_npu_mega-0.3.0-*-linux_aarch64.whl
```

### 6.2 仅 whl 部署（无需本地 CMake）

```bash
source "$CANN_DIR/set_env.sh"
python3 -c "
import sgl_npu_mega
from blockrt.artifacts import kernel_object_path, operator_blockrt_so
print(kernel_object_path('add_rms_norm'))
print(operator_blockrt_so())
"
```

### 6.3 开发机构建算子（与 whl 同布局）

```bash
source /path/to/sgl-npu-mega/scripts/set_env.sh
bash /path/to/sgl-npu-mega/scripts/build.sh
# MK_OPERATOR_HOME == .../output/ascendc
test -s "$MK_OPERATOR_HOME/blockrt_ops.so"
test -s "$MK_OPERATOR_HOME/kernels/add_rms_norm.o"
```

### 6.4 冒烟

```bash
env -u PYTHONPATH python3 -c "
from blockrt import load_native; load_native()
import sgl_npu_mega.operators
print('ok')
"
```

---

## 7. 真·whl-only 验收标准

1. 无源码 checkout，仅两个 whl + SGLang 栈。
2. CANN + `eval "$(python -m blockrt.env)"` + `SCHEDULING_MODE=static`；**无需**手工 `MK_OPERATOR_HOME`（除非覆盖 wheel）。
3. `kernel_object_path('add_rms_norm')` 指向 `.../operators/runtime/kernels/add_rms_norm.o`。
4. `mk-install-cann` 后 capture/replay 无缺失 `.o`。
5. 运行期无 megakernel 源码 `PYTHONPATH`。

当前：**1、2、3、5 在载荷已打进平台 whl 时可满足**；4 依赖 CANN/AICPU 与模型路径。

---

## 8. 推荐阅读

1. [`wheel_layout.md`](wheel_layout.md) — 包内目录  
2. megakernel [`docs/env_vars.md`](../../megakernel/docs/env_vars.md)  
3. megakernel [`docs/runtime_wheel.md`](../../megakernel/docs/runtime_wheel.md)