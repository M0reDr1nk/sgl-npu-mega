# 同步 megakernel python 重构后的接口变更（sgl-npu-mega 适配方案）

> **📌 状态：已完成记录（2026-12-07）。** 迁移已落地，本文作为过程与验证记录保留。
> 现行 import 是 `blade.graph.*`，不再是 `blockrt.*`；本文的版本 pin、操作步骤不要当实施依据。
> 现行统一口径见 [megakernel-plugin-design.md](megakernel-plugin-design.md)（依赖形态见 §1.1，出包见 §12）。

本仓是 megakernel 的**消费方**（插件）。本轮上游把 Python 包整体重构：

- 删除 `python/blockrt/**` + `python/megakernel/**`，新建 `blade/graph/**`（发行包名后续统一为 `blade`）；
- 算子与模型实现移到 `examples/python/**`（不打包）；
- 随后在上游 fix 分支把本仓依赖的 L1 接口**恢复到 canonical**（`blade/graph/**`）；
- 本仓侧的 megakernel 已把这套重构回合进 `sync/megakernel-oss-20261128`（commit `73c17290c` + `164d53b86`），并把 `python/blockrt/**` 重建为 26 个只做 re-export 的 **shim**。

目标：**在不动算子/模型实现的前提下**，让本仓对齐新的 megakernel 形态，并把对上游的依赖收敛到"声明过的接口面"。

- 本仓起点：`8120965`（`sync/megakernel-oss-20261126`）
- 本轮分支：`sync/megakernel-oss-20261128`
- 初始对端：`megakernel@sync/megakernel-oss-20261128`（`164d53b86`）发布的 `blockrt` **0.3.0**；当前发行包为 **`blade==0.3.1`**
- 状态：**初始适配已实施（commit `717573b`）；第二阶段 BaseOp 迁移已完成，见 §8**

---

## 1. 本仓对 megakernel 的依赖面（实测 12 类 import）

```bash
# 统计口径：AST 扫描全仓 from/import blockrt*
```

| 模块 | 符号 | 合并后落点 | 状态 |
| --- | --- | --- | --- |
| `blockrt` | `load_native` | `blade.graph.native` | ✅ shim 直通 |
| `blockrt.artifacts` | 模块本身、`operator_blockrt_so` | `blade.graph.artifacts` | ✅ |
| `blockrt.constants` | `kernel_object_path`、`operator_home` | `blade.graph.constants` | ✅ |
| `blockrt.dist.utils` | `init_shmem`（原 `init_shemm`，第 5 轮统一拼写） | `blade.graph.compile.shmem` | ✅ |
| `blockrt.opnode` | `OpNode`、`_resolve_tensor_id` | `blade.graph.capture` | ✅ |
| `blockrt.opnode.kernel` | `KernelBundle` | `blade.graph.capture.kernel` | ✅ |
| `blockrt.opnode.types` | `KernelType`、`OpType`（开放枚举：各算子模块 `OpType.register(...)` 自注册；兼容表已于第二阶段删除） | `blade.graph.capture.types` | ✅ |
| `blockrt.runtime.graph_unit` | `GraphUnit`、`capture_units`、`noop_update` | `blade.graph.compile.graph_unit` | ✅ |
| `blockrt.runtime.model_cache` | `GraphCacheKey`、`ModelCache`、`compute_graph_cache_key` | `blade.graph.cache.model` | ✅ |
| `blockrt.runtime.registry` | `MegaCapture`、`_get_capture_context`、`_set_layer_id`、`_reset_layer_id` | `blade.graph.capture.registry` | ✅ |
| `blockrt.runtime.tracer` | `DAGCapture` | `blade.graph.capture.dag` | ✅ |
| `blockrt.scheduling` | `moe_callback_options` | `blade.graph.compile.scheduling` | ✅ |

**实测（对着合并后的 megakernel，torch-free 主机）**：按 **模块 import** 口径 9 个成功、3 个按环境 gate（`dist.utils` 需 `shmem`；`model_cache`/`tracer` 需 `torch`）、**0 个 broken**；按本仓真实的 **from-import** 口径是 **8 成功 / 4 gate**（`from blockrt.opnode import OpNode` 也需 torch：`blade/graph/capture/node.py` 顶层 `from torch import Tensor`）。两种口径都不 broken。

这与合并前的对比：合并前 `blockrt.opnode.types` 在无 torch 主机**不可 import** —— 老 `blockrt/opnode/__init__.py` 无条件 `from blockrt.opnode.opnode import OpNode, ...`，而 `opnode.py` 顶层 `import torch`（`kernel.py` 本身不含 torch）。合并后上游 megakernel 把 `blockrt/{opnode,runtime}` 的包 `__init__` 改成 PEP 562 惰性导出 ⇒ 本仓侧反而**变得更宽松**，无需为此改动。

### 1.1 非 Python 依赖面

| 依赖 | 契约 | 合并后是否仍成立 |
| --- | --- | --- |
| CMake 期 payload 探测 | `<blockrt_pkg>/blade/cmake/megakernelConfig.cmake` | ✅ wheel 载荷装配未变（`setup.py` 的 `BuildPyWithPayload` 原样保留，载荷仍打进 `blockrt/blade/`） |
| 算子编译 include | `MK_HOST_INCLUDES` / `MK_DEVICE_INCLUDES`（5 个公开头） | ✅ `blade/runtime/include` 仍是 5 个头 |
| 算子 kernel `.o` 解析 | `MK_OPERATOR_HOME` + `artifacts.json` / `kernels/*.o` | ✅ `artifacts.kernel_object_path` 五级解析未变 |
| `blockrt_ops.so` 定位 | `operator_home()` | ✅ |
| console scripts | `mk-env` / `mk-install-cann` | ✅ |
| 版本 pin | `pyproject.toml: dependencies = ["blockrt==0.2.0"]` | ❌ **需改 0.3.0** |

---

## 2. 需要改动的地方（4 项，按必要性分级）

### 2.1 【必改】版本 pin

```toml
# pyproject.toml
dependencies = ["blockrt==0.3.0"]     # was 0.2.0
```

megakernel 本轮把 dist 版本从 `0.2.0` 升到 `0.3.0`（内部结构大变、对外 API 保持，minor 升级用于灰度与回滚）。本仓是精确 pin，不升级会导致 `pip install` 解析失败或装回旧 wheel。若灰度期需要同时支持两个版本，可放宽为 `blockrt>=0.2.0,<0.4`——**本轮不做**，先保持精确 pin 以尽早暴露不匹配。

### 2.2 【建议】停用 L3 私有字段（`capture._nodes` / `_segments`）

上游在 canonical `DAGCapture` 上新增了公开访问器，正是为了让消费方不必读私有字段：

| 现在 | 改为 | 位置 |
| --- | --- | --- |
| `cap._nodes` | `cap.nodes`（返回当前未关闭组的副本） | `models/glm52/glm5_2.py:558,570`、`glm5_2_mtp_graph.py:607` |
| `cap._nodes or getattr(cap, "_segments", None)`（判空"是否已记录"） | `cap.nodes or cap.node_groups()`（`node_groups()` 是 `segments()` 的公开名） | `models/glm52/glm5_2.py:549` |

收益：本仓对 megakernel 的依赖从"私有实现细节"变成"声明过的接口"，上游后续重构不会静默打断本仓。风险：低（访问器语义与私有字段一一对应，`nodes` 返回副本、只读）。

**注**：`runtime._capture_inputs`（`graph_backend.py:115`）是本仓**自己的**属性（`glm5_2.py:522` 赋值），与 megakernel 无关，不动。

### 2.3 【建议】`MEGA_KERNEL_HOME` 回退键收敛

`paths.resolve_operator_home()` 目前按 `MK_OPERATOR_HOME` → `MEGA_KERNEL_HOME` → whl 内 → 开发树 的顺序解析，其中 `MEGA_KERNEL_HOME` 是**旧语义**（megakernel 构建输出目录）。megakernel 本轮明确 `operator_home()` 只认 `MK_OPERATOR_HOME`，两边口径已经分叉。

处置：保留一个 release 周期（继续识别 + 发 `RuntimeWarning`），下一轮删除该回退键并把 `tests/test_operator_home.py::test_warns_for_deprecated_home...` 一并退役。**本轮不改**——它不属于"接口缺失恢复"，且改动会影响已有部署脚本。

### 2.4 【不改】算子/模型的实现范式

上游把 `examples/python/ops/**` 重写为 `BaseOp` + `@register` + `CaptureResult` 范式。本仓仍用 `OpNode.from_capture` 直连 + 自己的 `operators/triton/utils.py` fork：

- 功能上不冲突（上游新范式只是**多一种**写法，`OpNode` 仍是同一个 `blade.graph.capture.node.OpNode`）；
- 插件侧 `KernelBundle` / `KernelType` / `OpType` 的契约完全保留（legacy `OpType` 31 个具名成员 + `UNKNOWN=31` 由 canonical 提供）；
- 迁移收益低（换了写法但行为不变），成本是全量重写 63 个算子。

**结论：不跟。** 若将来要用 `blade.graph.ops` 的注册机制，单独排期。

---

## 3. 源码模式下的一个注意点（不是缺陷，但会踩）

本仓的 CMake 探测有两条路径：先按 `sys.path` 找带 payload 的 `blockrt`，找不到再 `import blockrt` 兜底。

合并后 `blockrt/__init__.py` 会 `from blade.graph import paths`，因此**源码模式**下 `import blockrt` 需要 `python/` 与仓库根**同时**在 `PYTHONPATH` 上：

```bash
# 能 import
PYTHONPATH=<megakernel>/python:<megakernel> python3 -c "import blockrt"
# 不能 import（只有 python/）——必须在 megakernel 仓「之外」的 cwd 执行，
# 否则 python3 -c 会把 cwd 注入 sys.path，blade 又能被找到
cd /tmp && PYTHONPATH=<megakernel>/python python3 -c "import blockrt"   # No module named 'blade'
```

megakernel 的 `set_env.sh` 明确**不**把源码树挂到 `PYTHONPATH`（避免遮蔽 wheel），所以正常流程不会触发；但**如果有人手工挂了 `python/` 再跑本仓 cmake**，会看到 `blockrt is not importable` 而非原来的 "CMake package is missing"。排障时先查 `PYTHONPATH`。

---

## 4. 适配后的验证

```bash
# 1) 12 类 import 面（CANN 机有 torch/shmem 时应全部 OK）
cd <megakernel> && PYTHONPATH=python:. python3 - <<'PY'
import importlib
mods = ["blockrt","blockrt.artifacts","blockrt.constants","blockrt.dist.utils",
        "blockrt.opnode","blockrt.opnode.kernel","blockrt.opnode.types",
        "blockrt.runtime.graph_unit","blockrt.runtime.model_cache",
        "blockrt.runtime.registry","blockrt.runtime.tracer","blockrt.scheduling"]
env_tokens = ("No module named 'torch'","No module named 'shmem'",
              "No module named 'ash'","No module named 'ascendmk")
ok, gated, broken = [], [], {}
for name in mods:
    try:
        importlib.import_module(name)
        ok.append(name)
    except Exception as exc:
        message = str(exc)
        if any(token in message for token in env_tokens):
            gated.append(name)
        else:
            broken[name] = message
print("ok:", len(ok), "gated:", len(gated), "broken:", broken)
assert not broken, broken
PY

# 2) OpType legacy 值域（本仓算子依赖具体数值）
cd <megakernel> && PYTHONPATH=python:. python3 -c "
from blockrt.opnode.types import OpType
assert int(OpType.UNKNOWN)==31 and int(OpType.MATMUL)==0 and len(list(OpType))==32
print('OpType OK')"

# 3) 本仓自身测试
cd <sgl-npu-mega> && python3 -m pytest tests/ -x -q

# 4) 插件构建（CANN 机）
pip install --force-reinstall --no-deps dist/blockrt-0.3.0-*.whl   # 注意 --no-deps
cmake -S . -B build && cmake --build build -j8
```

**`--no-deps` 的原因**：本仓 pin 在灰度期可能还停在 `0.2.0`，带依赖解析会拒绝/降级；本轮先把 pin 改到 `0.3.0`，但 CI 环境若预装旧 wheel，仍需 `--no-deps` 覆盖。

---

## 5. 风险

| # | 风险 | 缓解 |
| --- | --- | --- |
| R1 | 版本 pin 未同步导致装回旧 wheel | §2.1；CI 里断言 `importlib.metadata.version("blockrt")`（**不要**用 `blockrt.__version__`：源码模式下它是 `0.0.0`） |
| R2 | 仍有 L3 私有字段依赖，上游下次重构静默打断 | §2.2 迁移 + 加一条 AST 门禁（禁止 `capture._`、`runtime._` 形态，白名单除外） |
| R3 | `MEGA_KERNEL_HOME` 与 megakernel 口径继续分叉 | §2.3 记入下一轮 |
| R4 | 算子范式与上游分叉，追赶成本随时间上升 | §2.4 明确不跟，作为已知技术债 |
| R5 | 源码模式 `PYTHONPATH` 陷阱 | §3；文档 + 排障提示 |

---

## 6. 独立检视记录（GLM5.3 独立 agent，逐条实测）

结论 **NEEDS-FIX**，8 条全部已修（文档主体——依赖面盘点、落点映射、版本结论、L3 迁移点位、PYTHONPATH 陷阱——经实测均成立）。

| # | 级别 | 发现 | 处置 |
| --- | --- | --- | --- |
| P-1 | P1 | §1.1 的 console script 契约名写错（`mk-cann`），实际是 `mk-install-cann` | 已改 |
| P-2 | P1 | §4 的 OpType 验证脚本缺 `PYTHONPATH`（`PYTHONPATH=python:.` 只作用于 #1 那条命令），verbatim 会 `ModuleNotFoundError: No module named 'blockrt'` | 已补 `cd <megakernel> && PYTHONPATH=python:.` |
| P-3 | P2 | §1 的"9 个成功"只在 **模块 import** 口径成立；本仓真实 **from-import** 是 8/4/0（`from blockrt.opnode import OpNode` 也需 torch） | 已写明两种口径 |
| P-4 | P2 | `OpType` 计数前后打架（§1 写 30、§2.4 写 31、§4 断言 32） | 统一为"31 具名（0–30）+ `UNKNOWN=31` = 32" |
| P-5 | P2 | "合并前不可 import"的归因误写成"包 `__init__` 拉 `kernel`"（`kernel.py` 无 torch，torch 来自 `opnode.py`） | 已更正 |
| P-6 | P2 | §5 R1 建议"CI 断言 `blockrt.__version__`"，但源码模式下它是 `0.0.0` | 改为断言 `importlib.metadata.version("blockrt")` |
| P-7 | P2 | §3 的负例依赖 cwd（在 megakernel 根目录执行会成功） | 已加 `cd /tmp` 前提说明 |
| P-8 | P2 | §4 脚本里的分类三元表达式是死代码（`isinstance(gated, dict)` 恒 False），且 `import sys` 未用 | 已删 |

**已实测通过项**：12 个 from-模块与符号零遗漏；12 个落点全部在合并后的 megakernel 中真实存在（8 个 from-import 通过、4 个按 env gate）；`setup.py` 载荷装配与 5 个公开头未变；`pyproject.toml` 现值 `0.2.0`、对端 `0.3.0`；L3 迁移的 4 处行号与代码全对，canonical `nodes`/`node_groups` 确实存在；`_capture_inputs` 确系本仓自有属性；PYTHONPATH 正负例与 `set_env.sh` 证据行属实。

## 7. 执行记录

### 7.1 落地的改动（commit `717573b`，4 个文件）

| 文件 | 改动 |
| --- | --- |
| `pyproject.toml` | `blockrt==0.2.0` → `blockrt==0.3.0` |
| `sgl_npu_mega/models/glm52/glm5_2.py` | 3 处：`:549` 判空改 `cap.nodes or cap.node_groups()`；`:558`/`:570` 改 `cap.nodes` |
| `sgl_npu_mega/models/glm52/glm5_2_mtp_graph.py` | 1 处：`:607` 改 `capture.nodes` |
| `tests/unit/test_blockrt_interface.py`（新增） | 接口门禁 4 项：声明的 12 类模块、逐模块 import（env gate 不判失败）、禁止私有字段、pin 校验 |

### 7.2 验证

| 项 | 结果 |
| --- | --- |
| 接口门禁 `test_blockrt_interface` | **4/4 OK**；`environment-gated: ['blockrt.dist.utils', 'blockrt.runtime.model_cache', 'blockrt.runtime.tracer']`（本机无 torch/shmem） |
| 12 类 import（模块口径） | 9 成功 / 3 gate / **0 broken**（from-import 口径 8 / 4 / 0） |
| 私有字段残留 | `grep -rn '\._nodes\|\._segments\|\._hosts\|\._aliases' sgl_npu_mega` → **0 命中** |
| torch-free 插件测试 | `test_operator_home`（7 项）、`test_resolve_backend`、`test_blockrt_interface` 全绿 |
| 其余 6 个测试文件 | 模块级 `import torch` ⇒ 本机不可跑（合并前后一致，非本轮引入） |
| `python3 -m compileall sgl_npu_mega` | OK |

### 7.3 待 CANN 机执行

当前形态：`pip install --force-reinstall --no-deps dist/blade-0.3.1-*.whl` → `cmake -S . -B build` → `cmake --build` → 插件 ops 冒烟。

### 7.4 终审（独立 agent）结论

10 项实测：核心改动（pin、4 处访问器迁移、门禁测试、文档 §1 落点映射）**全部成立且自洽**；发现的 2 个 P2 是文档问题（§7 执行记录为空、状态仍标"方案"），已在本次提交回填。

---

## 8. 第二阶段实施记录（当前分支）

### 8.1 接口与发行形态更新

| 项 | 当前状态 |
| --- | --- |
| 发行包 | `blade==0.3.1`（distribution 名；**import 包仍为 `blockrt`**，shim 未删除） |
| 捕获入口 | `MegaCapture(CaptureMode.DAG)`；`MegaCapture` 已上移为 `blade.graph.capture.dag` 的会话基类，`DAGCapture` 为策略子类，新增 `open_capture()` 工厂 |
| `OpType` | 上游开放枚举（`UNKNOWN=0` + `register()`）；L2 的 `LEGACY_OP_TYPE_NAMES` 已删除，算子模块自注册 |
| 旧拼写 | `"DAGGraph"` / `"Eager"` 已删除，传入会显式 `ValueError` |
| 算子实现 | 52 个 AscendC 模块、9 个 Triton 模块已迁到上游 `BaseOp`/`TritonOp` + `@register` 范式 |
| 依赖 pin | `pyproject.toml: dependencies = ["blade==0.3.1"]` |

### 8.2 迁移提交

| 批次 | 提交 |
| --- | --- |
| B0 范式试点 | `4541f1b` |
| B1 简单算子 | `7fee183` |
| B2 两批 AscendC 完成 | `367b22b`、`c0f5b6a` |
| B3 Triton 与独立实现复核修复 | `99c5a8f` |
| 与主线 blade 命名合并 | `c482a0d` |

### 8.3 验证与上机项

- `tools/check_operator_parity.py`（基线 `35eb50d`）：**E1 65/65、E2 63/63（另有 RSAG 动态组 1/1）、E3 31/31**。
- `compileall` 全仓通过；recursive `symtable` 无未定义全局；torch-free 的接口、operator home、resolve backend 测试通过。
- 独立实现复核初轮发现 5 个 P0（迁移丢代码）+ 1 个 eager 守卫问题，全部修复；窄复核 PASS。
- **上机必做**：真实 import 注册（含 `MK_TRITON_SUPPORT_ENABLE=1`）、图构建、Triton capture 行为、`constexprs/attrs` 的 `None`→`{}` 兼容性、GLM-5.2 目标与 MTP 草稿端到端逐 token 一致性、性能回归。

详细设计与实施记录见 `megakernel/docs/plugin_operators_baseop_migration_plan.md` §11。
