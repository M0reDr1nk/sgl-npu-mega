# 将 `develop` 回合到 `sync/megakernel-oss-20261128`（sgl-npu-mega）

> **📌 状态：已完成记录（2026-12-07）。** 合并已实施并提交，本文作为过程记录保留。
> 文中的 `sgl_npu_mega/operators/python/matmul.py` 等冲突文件已不存在（`operators/python/` 已撤销），操作步骤不要当实施依据。
> 现行统一口径见 [megakernel-plugin-design.md](megakernel-plugin-design.md)。

> 状态：**已实施并提交（merge `bfc9e9b`）**
> 仓：`sgl-npu-mega`
> 当前分支：`sync/megakernel-oss-20261128`（`9aba2e7`）
> 目标来源分支：`develop`（`9e05b0c`）
> 公共节点：`8120965`（旧 `sync/megakernel-oss-20261126` 适配提交）
> 当前分支独有 18 个提交；`develop` 独有 12 个提交；trial merge 仅有 **2 个内容冲突**

---

## 1. 分支现状

### 1.1 当前分支（9aba2e7，18 个独有提交）

| 主题 | 代表提交 |
| --- | --- |
| megakernel 0.3.0/0.3.1 适配、blade 依赖 | `9c254ee`、`717573b`、`b66bcf1`、`35eb50d` |
| `init_shmem` 拼写、MegaCapture 入口 | `022cdf7`、`c93ba02` |
| 设备 tiling 对齐 blade | `46bf610` |
| 算子 BaseOp 迁移（B0/B1/B2/B3/B4） | `4541f1b`、`7fee183`、`367b22b`、`de9dcc7`、`fe675cc`、`85d9194` |
| 依赖 blade 包、接口门禁 | `960fe65`、`c2f4e7f` |
| 合并记录 | `c482a0d`、`fbc9954`、`9aba2e7` |

### 1.2 `develop` 独有提交（12 个，6 个实际改动 + 6 个 merge）

| 提交 | 内容 |
| --- | --- |
| `c1f61cb` | 对齐远端算子头文件，移除 register 头文件里的 `blade` 命名空间引用（163 files） |
| `a42de98` | Blade 头文件目录放在工具链 include 之前（`CMakeLists.txt`、`operators/ascendc/CMakeLists.txt`、`add_rms_norm/CMakeLists.txt`） |
| `80faaf9` | 新增 `scripts/ci/*`、`tests/models`、`tests/operators/operator_tests.py`、`tests/unit` 迁移、ModelSlim 权重加载、build.sh 复制 wheel |
| `75243f1` | 无 checkpoint 时用构造权重跑 GLM forward/MTP |
| `ae6f76e` | README / packaging 文档按 A5 现状核对 |
| `99eb9ef` | 修复 matmul/matmul_colmajor 建图使用 `view` 导致执行图断边 |
| `3ed4af9`、`31e545e`、`07fdadb`、`1cbf916`、`1753afa`、`9e05b0c` | 旧 sync/CI/头文件分支的 merge 记录 |

`3ed4af9` 合并的 `8120965` 已是当前分支祖先，实际不会引入新内容。

### 1.3 差异量

| 方向 | 文件数 | 行数 |
| --- | --- | --- |
| `8120965..develop` | 196 | +13725 / −11717（含 163 个 register 头文件） |
| `8120965..HEAD` | 102 | +2931 / −3477 |

trial merge（`git merge --no-commit develop`）结果：**只有 2 个内容冲突**，其余 160 个修改（含 2 个冲突文件）、11 个新增、8 个 rename 自动合并，合计 179 个路径。

---

## 2. 冲突与处置

### 2.1 `sgl_npu_mega/operators/python/matmul.py`

冲突原因：

- 当前分支已迁到 `AscendCOp` + `CaptureResult`，capture 使用 `A.view(M, K)` 并把 2-D view 作为输入；
- `develop` 的 `99eb9ef` 修复“view 建图断边”：保留原始 `A`，用 `input_shape_overrides` 告诉图输入是 `[M, K]`，不再创建 Python view。

处置：**保留 BaseOp 类，移植 develop 的语义**：

```python
shape_overrides = (
    {0: [int(M), int(K)]} if tuple(A.shape) != (int(M), int(K)) else None
)
return CaptureResult(
    inputs=[A, B],                     # 不传 A.view(...)
    outputs=[out],
    options={
        "op_name": op_name,
        "kernel_bundle": kernel_bundle,
        "attrs": attrs,
        "input_shape_overrides": shape_overrides,
    },
)
```

**不要传 `meta`，并删除/停用当前 `MatmulOp.reshape()`**：`BaseOp.__call__` 会对 `ctx.record()` 的结果调用 `reshape()`，当前实现的 `recorded.view(M, N)` 即使输出已是 2-D 也会生成新 view，重新引入 `99eb9ef` 要修的“输出断边”。eager 的 `_preflight` / `_select_matmul_variant` 不变。**禁止**把 `OpNode.from_capture` / `ctx.record` 形式的 develop 旧代码带回来。

### 2.2 `sgl_npu_mega/operators/python/matmul_colmajor.py`

冲突原因：

- 当前 capture 用 `A_2d = A.view(M, K)` 记录输入，丢掉了 `develop` 的 contiguous 校验和 shape override；
- develop 版本用原始 `A` + `input_shape_overrides`，并在非连续 A 时明确报错。

处置：保留 BaseOp 类，补回 develop 语义：

```python
if not A.is_contiguous():
    raise RuntimeError(
        "matmul capture requires a contiguous A: the kernel reads it as "
        f"[{M}, {K}], got shape={tuple(A.shape)} strides={tuple(A.stride())}"
    )
shape_overrides = (
    {0: [int(M), int(K)]} if tuple(A.shape) != (int(M), int(K)) else None
)
return CaptureResult(
    inputs=[A, B],
    outputs=[out],
    options={
        "op_name": "matmul_lmheadA5",
        "attrs": attrs,
        "input_shape_overrides": shape_overrides,
    },
)
```

`kernel`/`kernel_object`、schema、eager 调用保持当前迁移结果。

### 2.3 无冲突但必须复核的自动合并

| 文件/目录 | 复核点 |
| --- | --- |
| `blade` 相关 163 个 register 头文件 | `c1f61cb` 移除头文件内 `blade` 命名空间引用；确认当前 `46bf610` 已改的 17 个 tiling 头文件没有被合并回旧写法 |
| `CMakeLists.txt`、`sgl_npu_mega/operators/ascendc/CMakeLists.txt` | `a42de98` 的 include 顺序（Blade 在工具链前）；与当前分支的 CMake 改动共存 |
| `sgl_npu_mega/models/glm52/weight_loader.py` | ModelSlim `quant_model_weights*.safetensors` 索引/分片回退逻辑（develop 新增） |
| `sgl_npu_mega/models/glm52/glm5_2.py` | 仅 docstring `test_mtp.py` → `test_glm52_mtp.py`，无逻辑改动 |
| `scripts/build.sh` | develop 新增 `dist/` 清理与 wheel 复制；与当前 `scripts/build.sh` 的 blade 产物路径兼容 |
| `scripts/ci/**`、`docs/ci.md`、`report/` | 新增文件；需按当前仓库布局确认没有把 `tests/*.py` 仍写到根目录 |
| `tests/unit/**` | develop 把原有 8 个测试从 `tests/` 迁到 `tests/unit/`；rename 自动完成 |
| `tests/models/**`、`tests/operators/operator_tests.py` | 新增整网/单算子测试，确保 import 路径指向当前包 |
| `README.md`、`docs/packaging_and_wheel_build.md` | **以 HEAD 版本为底**，不要整段采用 develop 的旧内容（develop 仍写 `blockrt==0.2.0`、`python -m blockrt.env`）；只摘取 develop 新增的 CI/SHMEM 说明，并把版本/命令统一为 `blade==0.3.1` / `python -m blade.env` |

---

## 3. 适配清单（除冲突外）

### 3.1 新增接口门禁测试并入 `tests/unit`

当前分支新增了 `tests/test_blockrt_interface.py`，develop 的 CI 用 `pytest tests/unit` 收集，根目录文件不会被收集。处置：

- 移动到 `tests/unit/test_blockrt_interface.py`；
- `ROOT = Path(__file__).resolve().parents[1]` → `parents[2]`（从 `tests/unit` 回到仓根）；
- 更新 `docs/megakernel_oss_python_refactor_sync.md` 中 3 处路径引用；
- 保留 4 项断言与 `blade` 白名单不变。

### 3.2 测试运行方式

- develop 的 `docs/ci.md` 写的是 `pytest tests/unit`，与迁移后的目录一致；
- 当前分支的 `test_blockrt_interface`、`test_operator_home`、`test_resolve_backend` 等 torch-free 测试统一从 `tests/unit` 运行；
- 保留 `tests/unit/` 无 `__init__.py` 的现状（develop 也是这样，pytest 可收集）。

### 3.3 CI / 构建

develop 新增的 CI 脚本仍按旧 `blockrt` 包书写，必须适配：

| 文件 | 旧 | 新 |
| --- | --- | --- |
| `scripts/ci/env.sh` | `import blockrt`、`python -m blockrt.env`、`blockrt.paths.blade_lib_dir` | `import blade`、`python -m blade.env`、`blade.graph.paths.blade_lib_dir` |
| `scripts/build_tests.sh` | `import blockrt`、错误提示 `blockrt is not importable` | `import blade`、提示 `blade is not importable` |
| `scripts/ci/*.sh` | 注释/变量名中的 blockrt | 仅保留原生库名 `blockrt_ops`，其余改 blade |
| `tests/models/test_glm52_forward.py` | `from blockrt.dist.utils import init_shemm`、`from blockrt.scheduling import SCHEDULING_MODE`、logger `blockrt.models.model_cache` | `from blade.graph.compile.shmem import init_shmem`、`from blade.graph.compile.scheduling import SCHEDULING_MODE`、logger `blade.graph.cache.model` |
| `tests/models/test_glm52_mtp.py` | `from blockrt.dist.utils import init_shemm` | `from blade.graph.compile.shmem import init_shmem` |
| `tests/operators/operator_tests.py` | 如引用旧包/旧路径 | 按当前 `operators/python/__init__.py` 的 `@register` 路径与 `blade` 模块名核对 |

- `scripts/build.sh` 保留当前 wheel 名/依赖 `blade==0.3.1`，只接受 develop 的 `dist/` 复制逻辑；
- `report/` 由脚本创建，不提交实际报告文件；
- `scripts/build_tests.sh` 加入 `bash -n` 与适配清单（不在 `scripts/ci/**` 下，容易漏）。

---

## 4. 验证计划

```bash
python3 -m compileall -q sgl_npu_mega tests tools
bash -n scripts/build.sh scripts/build_tests.sh scripts/ci/*.sh
PYTHONPATH=.:../megakernel python3 -m unittest \
  tests.unit.test_blockrt_interface tests.unit.test_operator_home tests.unit.test_resolve_backend
python3 tools/check_operator_parity.py  # 基线 35eb50d，E1/E2/E3
```

- 本机没有 pytest；`tests/unit` 中 `test_capture_backend`、`test_decode_loop`、`test_glm52_handoff`、`test_rank_admission`、`test_weights` 都是模块级 `import torch`，**收集阶段即失败**，不能写成“按环境 skip”。本机只跑上述 3 个 torch-free 模块；其余标注需要 NPU/torch 环境；
- `tests/unit` 迁移后 9 个文件应存在；`test_operator_home`、`test_resolve_backend`、`test_blockrt_interface` 应全绿；
- `check_operator_parity`：算子迁移不能被 develop 的 CMake/测试改动影响，期望 E1 65/65、E2 63/63（+RSAG 1/1）、E3 31/31；
- `tests/models` / `tests/operators` 需要 NPU/CANN，列上机项；
- CMake 头文件与 include 顺序无法在本机编译验证（无 CANN），只做文本/`cmake -P` 级别检查，列入上机项。

---

## 5. 风险与回滚

| 风险 | 处置 |
| --- | --- |
| matmul 冲突解决又引入 `view` | 代码评审 + grep `A.view`/`A_2d`；用 develop 的 `input_shape_overrides` 断言 |
| 根目录测试未迁入 `tests/unit` 导致 CI 漏跑 | 移动 `test_blockrt_interface.py`，`pytest --collect-only tests/unit` 验证 |
| 163 个头文件 merge 回退 `46bf610` 的命名空间修正 | merge 后 grep 当前 17 个 tiling 头文件，确认无 `blade` 命名空间旧写法 |
| CI 脚本按旧 blockrt wheel 安装 | 本仓当前依赖 `blade`，新增脚本只调用 `scripts/build.sh` 产出的 wheel；不在本方案改安装逻辑 |
| merge 带入旧 sync 提交覆盖当前算子迁移 | 只按 2 个 matmul 冲突解决；其他 `sgl_npu_mega/operators/python` 文件保持当前 BaseOp 版本，merge 后逐文件检查 `@register` |

回滚：本地分支未推送前 `git reset --hard 9aba2e7`。

---

## 6. 独立检视记录

独立审查 agent（`subagent_fork`）确认分支/冲突/`ROOT` 调整成立，初轮 **NEEDS-FIX**：

| # | 级别 | 发现 | 修正 |
| --- | --- | --- | --- |
| R1 | P0 | matmul 保留 `meta` 会让 `reshape()` 对 2-D 输出再 `view`，重新引入输出断边 | §2.1 改为不传 `meta`、删除/停用 `reshape()` |
| R2 | P0 | CI `scripts/ci/env.sh`、`scripts/build_tests.sh` 硬依赖 `blockrt` | §3.3 增加逐文件 `blockrt → blade` 映射（含 `python -m blade.env`、`blade.graph.paths`） |
| R3 | P0 | develop 新增 `tests/models/**` 仍 import `blockrt.dist.utils.init_shemm` / `blockrt.scheduling` | §3.3 增加测试 import 适配与 logger 名 |
| R4 | P1 | README/packaging 自动合并会带回 `blockrt==0.2.0` 旧内容 | §2.3 明确以 HEAD 为底，仅摘取 CI/SHMEM 说明并统一 blade 0.3.1 |
| R5 | P1 | 本机无 pytest，torch 测试在收集阶段失败，不是 skip | §4 改为只跑 3 个 torch-free 模块，其余列上机项 |
| R6 | P1 | 漏了 `scripts/build_tests.sh`（不在 `scripts/ci/**`） | §3.3 与 `bash -n` 增加 |
| R7 | P2 | trial merge 文件计数写成 158 modified | 改为 160 modified + 11 added + 8 renamed（179 路径） |
| R8 | P2 | 验证 PYTHONPATH 含失效的 `../megakernel/python` | 改为 `.:../megakernel` |

---

## 7. 执行顺序

1. 提交本方案；
2. 独立 agent 检视冲突处置、适配遗漏、验证口径并修正；
3. `git merge develop`，解决 §2 两个冲突，执行 §3 适配；
4. 运行 §4 验证并修复回归；
5. 生成 merge commit，记录 SHA 与验证结果；不推送（用户确认后推送）。


---

## 8. 执行记录

### 8.1 合并

| 项 | 值 |
| --- | --- |
| merge commit | `bfc9e9bb55aaa955265d60ef125388a40dd3567f` |
| parents | `4b487399`（方案）+ `9e05b0c`（develop） |
| 文件变化 | 143 files, +2207 / −181（相对第一父） |
| 冲突 | 2 个：`matmul.py`、`matmul_colmajor.py` |

### 8.2 实际冲突解决

| 文件 | 处置 |
| --- | --- |
| `matmul.py` | 保留 `AscendCOp`；`inputs=[A, B]`，`options` 增加 `input_shape_overrides`；删除 `meta`/`reshape()`，避免输出再 view；eager 守卫不变 |
| `matmul_colmajor.py` | 保留 `AscendCOp`；补 `A.is_contiguous()` 校验、`input_shape_overrides`；用原始 `A` 记录 |

### 8.3 适配与额外修复

- **CRLF 归一化**：develop 的 `c1f61cb` 改写的 163 个 register 文件中，有 40 个在 HEAD 原本是 LF，merge 后整文件变 CRLF；按 HEAD 的 LF 归一化，避免 11k 行纯换行 diff。其余 4 个 HEAD 原本就是 CRLF 的文件保持原样。
- CI 新脚本 `scripts/ci/env.sh`、`scripts/build_tests.sh`：`import blockrt` → `blade`、`python -m blockrt.env` → `python -m blade.env`、`blockrt.paths` → `blade.graph.paths`。
- `tests/models/**`：`init_shemm` → `init_shmem`、`blockrt.scheduling` → `blade.graph.compile.scheduling`、logger → `blade.graph.cache.model`。
- `tests/test_blockrt_interface.py` → `tests/unit/test_blockrt_interface.py`，`ROOT` 改 `parents[2]`，文档路径同步。
- README / `docs/packaging_and_wheel_build.md`：依赖版本改 `blade==0.3.1`，命令改 `python -m blade.env`，模块路径改 blade canonical；保留 `blockrt_ops` 原生库名与 `blockrt-runtime` 历史包名。
- `scripts/build.sh` 保留 develop 的 `dist/` 复制逻辑，同时保留当前 blade wheel 命名。
- 测试迁移后旧 `tests/*.py` 路径删除，`tests/unit/**` 由 develop 的 8 个 + 当前新增 1 个组成。

### 8.4 验证结果

| 项 | 结果 |
| --- | --- |
| `compileall`（sgl_npu_mega/tests/tools） | 通过 |
| `bash -n scripts/build.sh scripts/build_tests.sh scripts/ci/*.sh` | 通过 |
| `tests/unit` torch-free（interface / operator_home / resolve_backend） | **15 项通过** |
| `tools/check_operator_parity.py`（基线 35eb50d） | **E1 65/65、E2 63/63（+RSAG 1/1）、E3 31/31** |
| `git diff --check` | 通过 |
| 冲突标记 | 无 |
| `python/blockrt` tracked | 0 |

### 8.5 未执行（上机项）

- `pytest tests/unit` 全量：本机无 pytest，且 `test_capture_backend`、`test_decode_loop`、`test_glm52_handoff`、`test_rank_admission`、`test_weights` 模块级 `import torch`，收集阶段即失败，不能当作 skip；
- `tests/models/**` 的 GLM-5.2 forward/MTP：需要 NPU/CANN 和 checkpoint/构造权重；
- `tests/operators/**` 单算子：需要 NPU/CANN；
- CMake 编译、163 个 register 头文件与 Blade include 顺序：本机无 CANN，只做文本/编译检查；
- `scripts/ci/run_both.sh`、`mr.sh` 等端到端 CI。
