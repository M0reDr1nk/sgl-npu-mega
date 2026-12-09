# glm52 pylint 剩余项整改方案：R0801 与 glm5_2.py 规模/复杂度

> **2026-12-08 补充**：文中提到的 `Glm52MTPPhaseOutput` 与 `forward_mtp_phase` 已随分步 draft 改造删除（宿主声明式槽 + `MegaGraphBackend._step_sessions`，见统一设计 §10.5.1）；facade 的导出清单以当前代码为准。
>
> 基准：`lint_fix` 分支 `report/pylint_report.txt`（pylint 4.1.5，9.16/10，306 条带代码消息 + 5 个重复代码块）。
> 状态：阶段 A/B/C 与边界收敛（P1/P2/P3）已实施；阶段 A 的 --dump 验证、真实 NPU 权重加载验证仍待办。
> 已做一次独立代码核查并按结果修订。
>
> **硬约束**：当前 8 张 NPU 全被同主机其他容器的 `sglang::schedul` 占用（每卡约 55.8 GB），
> `scripts/ci/env.sh:252` 的 `ci_devices_idle` 预检会持续等待。凡触及 graph/MTP ABI 或真实权重加载的改动，
> 必须等有空卡跑通验证才能合并。

## 0. 结论

| 项 | 决定 | 现在是否可做 |
|---|---|---|
| R0801（5 块重复） | 方案 A：保持不动 + 注释；B/C 后置 | 是（仅注释） |
| glm5_2.py 规模/复杂度 | 阶段 A（调试）+ B（权重适配）先做，但需补针对性测试；阶段 C（MTP 运行时）后置 | A/B 可开工，C 需 NPU |

共同原则：移动代码不会自动消除复杂度指标，函数级拆分必须一起做；每阶段刷新
`report/pylint_report.txt` 并单独提交。原稿中“零风险”“现有 CPU 测试足够”的表述不成立，已修正。

## 1. 行号基准与现状

`glm5_2.py` 共 1960 行，含 4 个不相干的关注点：

| 行区间 | 行数 | 内容 |
|---|---|---|
| 1-51 | 51 | imports 与 `_tensor_to_numpy` |
| 52-608 | 557 | `Glm52MegaKernel` 核心：init / capture / forward |
| 609-897 | 289 | 调试 dump：`dump_layer_outputs`、`_safe_save`、`_dump_embedding`、`_infer_split_dim` |
| 898-1327 | 430 | 权重布局适配：`_expand_sglang_fused_qkv_a_weights`、`_prepare_mxfp8_linear_weight`、`_to_dense_target_layout`、`_adapt_scale_layout`、`_adapt_dtype`、`_view_mxfp8_expert`、`_adapt_weight` |
| 1328-1431 | 104 | `Glm52MegaKernel.load_weights`（至 1424）+ `clear_graph_cache`（1426-1431） |
| 1434-1960 | 527 | MTP 运行时：`_Glm52MTPRuntimeModel`、`_Glm52SGLangMTPProposer`、`Glm52MTPPhaseOutput`、`Glm52MTPMegaKernel` |

`1432-1433` 为两段间空行。C0302 实测 **1960/1000**。

复杂度消息与函数对应（含原稿遗漏项）：

| 消息 | 位置 | 说明 |
|---|---|---|
| R0912/R0914/R0915 | `glm5_2.py:609` | `dump_layer_outputs`：23 分支、45 locals、82 语句 |
| R0911 | `glm5_2.py:1181` | `_adapt_scale_layout` 8 returns（`:1180` 是装饰器） |
| R0911 | `glm5_2.py:1639` | `_map_sglang_mtp_weight_name` 12 returns |
| R0912/R0916 | `glm5_2.py:1688` / `:1736` | `Glm52MTPMegaKernel.load_weights` 15 分支 / 9 布尔表达式 |
| R0914/R0912 | `glm5_2.py:898` | `_expand_sglang_fused_qkv_a_weights` 21 locals、13 分支 |
| R0914/R0916 | `glm5_2.py:1328` / `:1371` | 基类 `load_weights` 及其中 6/5 布尔表达式 |
| R0913 | `glm5_2.py:847` | `_dump_embedding` 参数偏多，迁移后仍需处理 |
| W0212 | `glm5_2.py:716`、`:752` | dump 里的 protected-access，迁移不会自动消失 |

核心 `forward`（`glm5_2.py:562`）本身未超限；复杂度热点集中在非核心路径。

## 2. R0801：共享字段的数据流样板，不是同一套 ABI

6 个调用点共享一组数据字段（`first_batch_info / input_ids / positions /
target_hidden_states / token_indices_to_sample / num_spec_steps / next_batch_infos` 等），
但各被调对象的契约并不相同——例如 `unit.update` 不传 `num_spec_steps`。
因此准确说法是“proposer/capture/staging/update 之间刻意显式展开的数据流样板”。

| 位置 | 被调对象 | 重复片段 kwargs 数 | 完整调用 kwargs 数 |
|---|---|---|---|
| `glm5_2.py:1513-1525` | `super().forward` | 11 | 11 |
| `glm5_2.py:1827-1835` | `self._mtp_graph_runner` | 8 | 8 |
| `glm5_2_mtp_graph.py:534-549` | `self.proposer` | 11 | 11（区间含后续注释） |
| `glm5_2_mtp_graph.py:618-625` | `_MTPGraphStaging` | 7 | 8（另含 `bind_direct`） |
| `glm5_2_mtp_graph.py:737-745` | `_capture_graph_unit` | 8 | 13（另含 `bind_direct/tune_serving_capture/defer_build/draft_output_buffer/debug_key`） |
| `glm5_2_mtp_graph.py:845-850` | `unit.update` | 5 | 6（`next_batch_infos` 在 `:851`） |

| 方案 | 做法 | 代价 | 结论 |
|---|---|---|---|
| A | 保持现状，在 `glm5_2_mtp.py` 的 `Glm52MTPProposer.forward` 签名旁加注释，声明这是刻意显式展开的数据流契约 | 5 条 R0801 保留 | **推荐，现在做** |
| B | 新增 `MTPStepInputs` dataclass 供内部调用点使用，仅最终 `proposer(...)` 展开 | 新类型 + `**` 展开；helper 收 11 个参数又新增 R0913；`**` 对静态分析不可见 | 后置，需 forward CI |
| C | 改 `Glm52MTPProposer.forward` 为收参数对象并贯穿整条链 | 触及 `glm5_2_mtp.py` / `glm5_2_mtp_graph.py` / `glm5_2.py` / `adapter.py` / 测试 / SGLang 对接 | 后置，需 forward CI |
| D | `.pylintrc` 调 `min-similarity-lines` | 默认 4；调到 10 仍有 13 行块，调到 14 近似关闭重复检测 | 不采用 |

## 3. 阶段 A：抽调试 dump（可开工，但不是零风险）

目标：新增 `sgl_npu_mega/models/glm52/glm5_2_dump.py`，把 609-897 的 dump 实现改为自由函数，
`Glm52MegaKernel.dump_layer_outputs` 保留薄 wrapper。

**wrapper 必须显式传递全部运行时状态**（原稿只写 `_last_graph` 是漏项）：

- `self._last_graph`（`:651-653`、`:796`）
- `self.param_dict`（`:700-702`）
- `self.model.model.layers`（`:714`、`:752-754`）
- `self.last_hidden_states`、`self.outs`（`:722-725`）
- `self._last_forward_batch_info`（`:730-733`）
- `self._safe_save`（`:718,727,743,783,820,826`）
- `self._dump_embedding`（`:807-815`）
- 模块依赖 `os` / `re` / `torch` / `numpy` / `sys`

其他注意点：

- `_infer_split_dim`（`:880-896`）全仓只有定义、没有调用，属未使用代码，考虑直接删除而非迁移。
- `_dump_dag_nodes_to_file` 是 `integration.graph_registry` 的别名（`:23-25`、`:430`、`:516`），与本段无依赖，留在原处；`tests/unit/test_weights.py:146,164` 有身份断言。
- `parse_ranges`（`:665-676`）已是独立嵌套函数，可直接外提。
- `selected` 同时被 semantic 与 ops 两条路径使用（`:704-711,717,726,736,782,805`），filter/config 必须共享，不能各复制一份。
- semantic-only 在 `:789-790` 提前返回，`both` 必须继续进 ops；helper 化后要保留这个控制流。
- `op_counts` 在筛选前递增（`:795-805`），过滤后的编号仍基于全部节点；embedding 分支在 `:807-816` 后直接 `continue`，不能再走通用输入/输出 dump。
- `dump_semantic_anchors` 若简单吞下 `:713-790` 仍可能超 R0912/R0914/R0915；KV cache/top-k 段 `:730-788` 需再拆。
- 迁移后仍保留的消息：`_dump_embedding` 的 R0913、dump 内 W0212（`:716,752`），除非另做处理。

风险与验证：默认 forward CI **不会执行 dump**（`tests/models/test_glm52_forward.py:389-390` 要求 `--dump`，
`scripts/ci/run_glm52.sh:171-179` 的启动参数没有它）。因此本阶段验收必须包含一次显式 `--dump` 的 forward 运行，
不能只依赖 `tests/unit`；有空卡之前只能做静态检查与导入验证。

## 4. 阶段 B：抽权重适配（可开工，但需新增测试）

自由函数化的实例状态核查结论：

- `_expand_sglang_fused_qkv_a_weights`（`:898`）是普通实例方法，但 `self` 仅用于调 `_prepare_mxfp8_linear_weight`（`:953-958`），不读实例属性。
- `_prepare_mxfp8_linear_weight` / `_to_dense_target_layout` / `_adapt_scale_layout` / `_adapt_dtype` 均为 staticmethod，只用入参与 `torch`/`torch_npu`。
- `_view_mxfp8_expert` 的 `cls` 仅用于调 `_adapt_dtype`（`:1283`）；`_adapt_weight` 的 `cls` 仅用于调 view/dense/scale/dtype（`:1301,1320,1322,1325`）。
- 无类常量（BF16/W4A8_MXFP/W8A8_MXFP8）依赖，无需额外传 scheme/kernel。

完整调用点（除 helper 内部链外）：

- 基类：`:1351`（expand）、`:1384`（adapt）
- MTP：`:1724`（expand）、`:1759`（adapt）——`Glm52MTPMegaKernel` 共享基类 helper
- 内部：expand→prepare（`:953-958`）、adapt→view/dense/scale/dtype（`:1301,1320,1322,1325`）、view→dtype（`:1283`）

`NextN` 未覆写这些私有扩展点；若删除类方法，属于有意收窄私有扩展面，需在提交信息里说明。

**原稿“现有 CPU 测试足够”不成立**：

- `tests/unit/test_weights.py:138-174` 只测 DAG dump，没有覆盖这些 helper 或两个 `load_weights`；`test_glm52_bridge.py` 也不覆盖。
- `_view_mxfp8_expert` 成功路径要求 resident ND NPU storage（`:1284-1289`），`_prepare_mxfp8_linear_weight` 的 NPU format 分支在 `:1022-1030`，纯 CPU 单测覆盖不到。

因此本阶段需新增针对 fused QKV weight/scale、dense/scale/dtype、storage 零拷贝、MTP name mapping 的直接测试，
并保留真实 NPU 权重加载验证（有空卡后）。

明确不自动消除的指标：`_expand_sglang_fused_qkv_a_weights` 的 R0912/R0914、`_adapt_scale_layout` 的 R0911、
两个 `load_weights` 的 R0914/R0916 与 MTP R0912。若本阶段只做迁移，这些消息**保留并在报告中接受**；
要清零必须同步做函数级拆分。

## 5. 阶段 C：拆 MTP 运行时（后置）

当前 import 方向已核实：`glm5_2.py` → `glm5_2_mtp.py` / `glm5_2_mtp_graph.py`（`:17-22`），后两者不反向导入 `glm5_2.py`，
`adapter.py:3-4` 从 `glm5_2.py` 与 `glm5_2_mtp.py` 导入。因此下述单向结构无环：

```text
glm5_2_kernel.py  ←  glm5_2_mtp_runtime.py  ←  glm5_2.py (facade)  ←  adapter.py
```

前提：kernel 不得反向 import runtime/facade；`glm5_2.py:17-22` 的 MTP 专属 import 不能原样搬进 kernel；
runtime 必须直接从 `glm5_2_kernel` 取 `Glm52MegaKernel`，不能从 facade 取。
debug/weights 保持叶子模块。

facade 再导出必须包含 `Glm52MegaKernel`、`Glm52MTPMegaKernel` **以及 `Glm52MTPPhaseOutput`**
（`:1569-1574`，是公开方法 `forward_mtp_phase` 的返回类型，`:1893-1902`），否则属有意的破坏性变更。
不要改用 `__getattr__` 惰性再导出：pylint/astroid 看不穿 PEP 562，会产生新的 E0611。

验收必须包含（默认 forward CI 覆盖不到）：

- facade 与 kernel/runtime 的对象身份断言：`Glm52MegaKernel`、`Glm52MTPMegaKernel`、`Glm52MTPPhaseOutput` 分别同一对象。
- `adapter.Target`（`adapter.py:7`）与 `NextN`（`:19-23`）的继承/MRO 检查。
- 真实 serving 路径经 `build_runtime` 构造 `NextN`/`Target`（`build.py:72-104`），执行 NextN capture/replay。
- `bash scripts/ci/ci.sh forward` 通过（有空卡后）。注意默认 synthetic 路径 `weight_dict=None`，会跳过基类 `load_weights`（`:374-394`），
  MTP smoke 直接构造 `Glm52MTPModel/Proposer/GraphRunner`（`tests/models/test_glm52_mtp.py:81-93`），不会构造 `Glm52MTPMegaKernel` 或 `NextN`。

## 6. 验证与提交清单

必须保持不变的对外入口：

- `sgl_npu_mega/models/glm52/adapter.py:3`
- `tests/models/test_glm52_forward.py:23,173,390`
- `tests/unit/test_graph_ownership.py:16,26`
- `tests/unit/test_weights.py:144-164`

每阶段固定动作：

1. 改动文件 `py_compile` 通过；涉及模块 import 冒烟成功。
2. `tests/unit` 全量通过；按上文补齐本阶段新增的直接测试。
3. 目标 pylint 消息清零；明确保留的消息（见 §4/§5）在报告中接受，不写“全部清零”。
4. 全量刷新 `report/pylint_report.txt`，随代码一起提交。
5. 阶段 A 另需显式 `--dump` 的 forward 运行；阶段 B 另需真实权重加载与 NPU format/zero-copy 验证；阶段 C 另需 §5 的 serving/capture/replay 验证。

行数预期：阶段 A+B 后约 **1220–1240 行**（A 还会带走 `_tensor_to_numpy` 的 23 行，同时新增 import 与 wrapper），
C0302 仍会剩 1 条；接受它或等阶段 C，不通过 `max-module-lines` 调阈值。

## 7. 实施记录

- **阶段 A（commit `64cca8e`）**：新增 `glm5_2_dump.py`，`Glm52MegaKernel.dump_layer_outputs` 保留 wrapper；
  `dump_layer_outputs` 拆成 semantic/KV/ops 三组 helper + `DumpContext`，R0912/R0914/R0915 热点消除；
  删除未使用的 `_infer_split_dim`。报告 9.17/10。仍待办：有空卡后做一次显式 `--dump` 的 forward 验证。
- **阶段 B（本提交）**：新增 `glm5_2_weights.py`，7 个适配 helper 改为公开自由函数，target/MTP 两个 `load_weights`
  改调用点；`map_sglang_mtp_weight_name` 改为前缀分发表，R0911 消除。新增 `tests/unit/test_glm52_weights.py`
  （30 个用例，`tests/unit` 合计 154 passed）。`glm5_2.py` 降至 **1228 行**，C0302 仍剩 1 条（不调阈值）。
  仍待办：真实 NPU 权重加载与 format/zero-copy 验证。
- **保留项**：`glm5_2_weights.py` 的 R0912/R0914（expand）与 R0911（adapt_scale_layout）按 §4 约定保留，
  未做进一步函数级拆分。R0801 的 5 块与阶段 C 维持原方案，等有空卡后处理。

- **阶段 C（本提交）**：拆为 `glm5_2_kernel.py`（737 行）+ `glm5_2_mtp_runtime.py`（508 行）+ `glm5_2.py`
  facade（14 行），新增 `tests/unit/test_glm52_facade.py`（身份与 MRO 断言）。C0302 消除，R0401 无新增环。
  拆分暴露了 kernel/mtp_runtime 两个 `load_weights` 的 2 块 R0801（原有重复，非新逻辑），按 P3 暂保留。

- **边界收敛（本提交）**：新增 `glm5_2_state_dict.py`，统一 `weight_scale_inv` 归一化、missing/shape/dtype
  校验与 `load_state_dict(assign=True)`，kernel/MTP 两个 `load_weights` 的重复编排消除（R0801 减少 2 块）。
  `map_sglang_mtp_weight_name` 移回 `glm5_2_mtp_runtime.py`，`glm5_2_weights.py` 回归纯表示适配。
  q_b 方向规则集中到 `glm5_2_state_dict.fix_q_b_square_orientation`，target/MTP 共用；启用与 FP8 门控留在调用方。
  `weight_loader.py` 的 TP split 方阵转置保留，并加注释指向该不变量。
  新增 `tests/unit/test_glm52_state_dict.py`，`tests/unit` 合计 171 passed。
