# sgl-npu-mega 设计与代码偏离分析

> **刷新：2026-12-09，基线 `sgl-npu-mega` 当前分支、`sglang` fork 本地 HEAD `25b140080b`。**
> 只保留刷新时仍成立的偏离；已对齐的条目已删除。
>
> 判定口径：统一设计 §2（四层所有权）、§9.2（中间态）、§11（技术债 / 扩展点），以及
> `architecture.md` 的仓库边界。当前 `models/glm52` 6566 行、`integration` 2658 行、
> `layers` 448 行。

## 结论

- **代码侧的层次整改已经完成**：`integration/` 不 import `models/`，公共机制都在
  `integration/`、`layers/`、`operators/` 与包根；没有需要改代码的偏离（§3）。
- **本仓现行文档已与代码对齐**；唯一剩下的不一致在 sglang fork 的
  `plugin_kernels/README.md`（跨仓、按约定不改），见 §2。

## 1. 仍有效的所有权

| 位置 | 拥有 | 不拥有 |
|---|---|---|
| `integration/` | 安装门控、`Binding`、`MegaGraphBackend`、准入、profile / draft 钩子、图登记、张量绑定原语、arg-time 告警、支持模型表 | 某个模型的融合、KV 布局、`ForwardBatchInfo` 怎么填、模型部署常量的权威来源（在 `models/<arch>/spec.py`） |
| `models/<arch>/` | 该模型的层、`accept`、`sglang_bridge.py`、`build.py`、`adapter.py`、单张图怎么录、`ModelConstraints` 的实际取值 | 跨模型的图登记、通用张量绑定、并行坐标 |
| `parallel.py`（包根） | `ParallelTopology`、`ExpertPartition` | 某模型的层布局 |
| `layers/`、`operators/native/` | 跨模型的层和 CANN tile 契约；`operators/ascendc/` 按需手写、按窗口回归 | 某一个 decoder 或 attention；不依赖 `integration/` 和 `models/` |
| SGLang 宿主 | bucket、warmup、`_graphs` 里的 NPU graph、`install_megakernels` | Session 内部 |

来源：统一设计 §2、`architecture.md` 的分层边界。

## 2. 仍不一致的文档

| 文档 | 仍不一致的点 |
|---|---|
| `sglang` 仓 `python/sglang/kernels/plugin_kernels/README.md` | 「How a plugin runs」主句写 argument resolution 期校验并 “stops the server”；NPU 实际是 `arg_gate` 只 warning、`prepare` 期 `Decline` 并回退原生。硬件表已列 `npu/` 行。**该仓是部署基线，按约定不改**，故保留为跨仓已知差异。 |

本仓现行文档（README、architecture、统一设计、backend_plugin、known_issues、envs_list、ci、profile、
dfx、packaging）已于 2026-12-09 逐项核对并修正，无剩余漂移。

## 3. 代码偏离

当前无。`integration/` 没有对 `models/` 的 import，`models/glm52` 里也没有应属
`integration/`、`layers/` 或包根的公共机制。

## 4. 与整改方案的关系

本文件只登记刷新时仍成立的偏离，不定施工顺序。P0–P4 的历史记录见 git；真正的中间态见统一
设计 §9.2，技术债见 §11.1，保留的扩展点见 §11.3。
