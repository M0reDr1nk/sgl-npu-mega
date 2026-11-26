# 双 whl 包内路径结构（当前约定）

算子与 blockrt **解耦**：Blade 在 `blockrt` whl；AscendC **二进制**在 **`sgl_npu_mega/operators/runtime/`**，**源码**在 **`sgl_npu_mega/operators/ascendc/`**（一并打进 whl）。`MK_OPERATOR_HOME` 指向 `operators/runtime`（或开发机的 `output/ascendc`）。

内核对象路径约定（blockrt 与 C++ 一致）：

1. `artifacts.json` 中的映射（若有）
2. `<MK_OPERATOR_HOME>/kernels/<object>.o`
3. 遗留：`<home>/examples/operators/<object>/<object>.o`

---

## blockrt（`blockrt-0.2.0-cp312-cp312-linux_aarch64.whl`）

仅 **图捕获 / Session / AICPU 载荷**，不含任何 SGLang 算子。

```text
blockrt/
├── __init__.py
├── paths.py
├── env.py                    # mk-env → LD_LIBRARY_PATH, MK_SOURCE_DIR
├── artifacts.py              # kernel_object_path(), operator_blockrt_so()
├── constants.py              # operator_home() ← MK_OPERATOR_HOME
├── runtime/ …
└── blade/
    ├── lib/                  # libmega.so, ascendmk_*.so, callbacks…
    ├── builder/include/
    ├── runtime/include/ …
    └── cmake/megakernelConfig.cmake
```

| 变量 | 设置方 | 含义 |
| --- | --- | --- |
| `MK_SOURCE_DIR` | 从 `blade/lib` 上溯，不必 export | 本包 `blockrt/` 根 |
| `MK_OPERATOR_HOME` | **sgl-npu-mega** | **AscendC 载荷根**（见下） |
| `LD_LIBRARY_PATH` | `blockrt.env` + 插件 | `blade/lib` + ascendc 目录（`blockrt_ops` 所在） |

---

## sgl-npu-mega（`sgl_npu_mega-0.3.0-cp312-cp312-linux_aarch64.whl`）

```text
sgl_npu_mega/
├── __init__.py
├── paths.py
├── plugin.py
├── models/ layers/ integration/ …
├── third_party/              # 动态融合用的 Catlass 头文件
│   ├── catlass/include/
│   └── catlass_a5/include/
└── operators/
    ├── __init__.py
    ├── python/               # torch.ops.mk_ascendc
    ├── ascendc/              # 算子源码，MK_OPERATOR_SOURCE_DIR
    └── runtime/              # MK_OPERATOR_HOME（平台 whl，~2MB）
        ├── blockrt_ops.so
        ├── artifacts.json
        └── kernels/*.o
```

``operators/ascendc/`` 的 C++/头文件随 whl 发布，供运行期融合在无源码机器上读取。``.o`` / ``.so`` 只放在 ``operators/runtime/``。Catlass 头文件在 ``third_party/``，融合编译从算子源码目录上溯找到它。

### 与开发树 CMake 输出对齐

本机构建写入同一布局（**不是**整仓 `output/` 根）：

```text
<repo>/output/
├── ascendc/                  # 内容与 whl 内 operators/runtime/ 相同
│   ├── blockrt_ops.so
│   └── kernels/*.o
└── lib/                      # 仅构建中间产物（如 libmk_operators.a），不进 whl
    └── libmk_operators.a
```

`scripts/set_env.sh`：`MK_OPERATOR_HOME=<repo>/output/ascendc`

### 解析示例

```python
from sgl_npu_mega.paths import ensure_operator_home
from blockrt.artifacts import kernel_object_path, operator_blockrt_so

ensure_operator_home()
kernel_object_path("add_rms_norm")
# → …/sgl_npu_mega/operators/runtime/kernels/add_rms_norm.o
operator_blockrt_so()
# → …/sgl_npu_mega/operators/runtime/blockrt_ops.so
```

---

## 部署

```bash
source $CANN_DIR/set_env.sh
pip install blockrt-*.whl sgl_npu_mega-*-linux_aarch64.whl
python3 -c "import sgl_npu_mega; from blockrt.artifacts import kernel_object_path; print(kernel_object_path('add_rms_norm'))"
mk-install-cann
```

勿再使用 `MEGA_KERNEL_HOME`、`native/`、`payload/` 或 `examples/operators/` 作为 **安装布局** 名称；`examples/operators` 仅 CMake **遗留回退** 与老 megakernel 测试树兼容。

---

## Follow-up（配套发布与收尾）

| 项 | 动作 | 验收 |
| --- | --- | --- |
| F1 | **megakernel C++ 变更后必须** `megakernel/scripts/build.sh`（CMake install + `blockrt` whl）并重装；只跑根目录 `build.sh` 不会更新 whl。旧 `libmega.so` 只认 `examples/operators/`，会报 `gather_v2.o` 等缺失 | `strings …/libmega.so` 含 `operatorHome` 或 capture 不再失败 |
| F2 | 在同一 CANN/架构机器上 `scripts/build.sh`，确认 `output/ascendc/{blockrt_ops.so,kernels/*.o}` | build 末尾 smoke 通过 |
| F3 | `pip wheel` 检查 whl 含 `operators/runtime/` 与 `operators/ascendc/` 源码，源码树里没有 `.o`/`.so` | `unzip -l … \| rg 'operators/ascendc/.*\.(cpp\|h)$'` 有输出 |
| F4 | 部署机：`env -u PYTHONPATH` + 双 whl + CANN；`kernel_object_path('add_rms_norm')` 落在 `…/operators/runtime/kernels/` | 路径打印正确 |
| F5 | （可选）blockrt 去掉 D1：`examples/operators` 硬编码路径，仅 manifest + `kernels/` | 需 megakernel + 插件同步发版 |
| F6 | （可选）CMake 构建目录仍名 `examples/operators`：仅源码树别名，与 whl / `MK_OPERATOR_HOME` 无关 | 文档已区分，改目录名非阻塞 |

**成对版本**：部署时 **blockrt** 与 **sgl_npu_mega** 平台 whl 应来自同一轮构建/发版；只升级其一可能缺少 `artifacts.py` 或载荷布局不匹配。