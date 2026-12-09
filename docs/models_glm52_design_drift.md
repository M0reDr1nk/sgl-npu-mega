# sgl-npu-mega 设计与代码偏离分析

> **刷新：2026-12-09，基线 `sgl-npu-mega@8e7727b`。** P0–P4 整改已全部落地（历史方案已删除，记录见 git）。本文只保留刷新时仍成立的偏离；已消除的旧条目不再列出。
>
> 判定口径：统一设计 §2（四层所有权）、§9.2（真正的中间态）、§10（逐项裁决），以及 `architecture.md` 的仓库边界。当前 `models/glm52` 6575 行、`integration` 2563 行、`layers` 448 行；公共机制迁出后，模型包不再承担跨模型骨架。

## 结论

代码侧的层次整改已经完成：

- `integration/` 不再 import `models/`；`profile_follow.py` 与 `graph_backend.py` 都不依赖模型包。
- `graph_registry.py`、`tensor_bind.py`、包根 `parallel.py` 与 `layers/` 的层原语都已就位；`glm5_2_attention.py` 已改为 import `layers/`。
- `profile_metadata.py`、`prewarm.py`、`execute_only.py` 与 target/MTP 两侧的 `ModelCache` 均已删除；`glm5_2_mtp_runtime.clear_graph_cache` 仍会清 `_fused_extend_graph_runner.graph_cache`，但该分支没有服务调用点（统一设计 §9.2 M7）。
- 服务重放仍由 `MegaGraphBackend` 的 `_sessions` / `_short_verify_sessions` / `_step_sessions` 托管，没有退回缓存入口。

刷新后仍不一致的只剩两类：

1. **文档侧**：几份旧文档仍保留已被代码推翻的实施口径；统一设计和 README 也有少量未跟上的行。
2. **代码侧**：`integration` 的 arg-time 门仍以 GLM 的约束作为默认值。它只影响参数解析期的告警，不影响 `prepare` 的按模型约束准入。`open_glm_capture` 别名仍在，但它是整改方案明确保留一个版本的兼容项，不计入偏离。

## 1. 仍有效的所有权

| 位置 | 拥有 | 不拥有 |
|---|---|---|
| `integration/` | 安装门控、`Binding`、`MegaGraphBackend`、准入、profile / draft 钩子、图登记、张量绑定原语、arg-time 告警 | 某个模型的融合、KV 布局、`ForwardBatchInfo` 怎么填、模型部署常量的权威来源 |
| `models/<arch>/` | 该模型的层、`accept`、`sglang_bridge.py`、`build.py`、`adapter.py`、单张图怎么录、`ModelConstraints` 的实际取值 | 跨模型的图登记、通用张量绑定、并行坐标 |
| `parallel.py`（包根） | `ParallelTopology`、`ExpertPartition` | 某模型的层布局 |
| `layers/`、`operators/native/` | 跨模型的层和 CANN tile 契约；`operators/ascendc/` 按需手写、按窗口回归 | 某一个 decoder 或 attention；不依赖 `integration/` 和 `models/` |
| SGLang 宿主 | bucket、warmup、`_graphs` 里的 NPU graph、`install_megakernels` | Session 内部 |

来源：统一设计 §2、`architecture.md` 的分层边界。`arg_gate.py` 也属于 `integration/`；它与 `policy.py` 的 GLM 默认约束是当前残留，见 §3。

## 2. 仍然过时的文档

「当前状态」标「已标历史」的行只登记仍可能误导施工的旧口径，不要求逐条回改；标「现行」的行是实际需要跟代码对齐的残留。

| 文档 | 当前状态 | 仍不一致的点 |
|---|---|---|
| `megakernel-plugin-design.md`（统一设计） | **现行主文档**，绝大多数结论已与代码对齐 | §1.3 的 `integration/` 清单漏了 `arg_gate.py`，且仍写 `register()` 安装 draft 钩子（实际装 `profile_follow` + `arg_gate`，draft 槽不需要安装）；§4 仍写「没有 arg-time 校验」；§7.1 与 §1.3 仍把 `operators/triton/` 写成存在的预留目录（代码无此目录） |
| `README.md` | 现行入口文档 | 「`register()` 只发布 … 并安装 profile-follow / draft-step 钩子」已过时（现装 `profile_follow` + `arg_gate`）；目录树仍列 `operators/triton/` |
| `architecture.md` | 现行；仓库边界、三类 MK Session、算子边界都与代码一致 | 仅「Triton 目录预留」一句暗示了不存在的 `operators/triton/`；其余不再列为偏离 |
| `审核遗留.md` | 基线已过期；已修复/已关闭条目已删除，剩余未修项并入统一设计 §11.1 | 仅保留仍未修的技术债 |
| `megakernel-plugin-layered-design.md` | 文首已把 §0.1–§0.3、第 1–4 章、§3.8、§5.1 起、附录 B 标为历史 | 正文仍写 `ModelCache` 留在模型源码、`operators/{python,triton,ascendc}`、`plugin.py`、`PrewarmDriver` / `GraphCache`；均为旧口径 |
| `SGLang接入.md` | 文首已标正文历史 | 文首自称「现行接缝是 `plugin.py`、`integration/` 和 `models/glm52/handoff.py`」也过期；正文仍写 AROUND 挂载、`plugin.py`、`capture_backend.py`、`_Dispatch`、子模块 `for-sgl-npu-mega`，以及把记录写进 `_graphs` 的伪代码 |
| `backend_plugin.md` | 已重写为现行口径，历史记录移到附录 B | 附录 B 仍用 `python/blockrt`、`sglang_npu/` 路径，以及 D1 模型自管图、D3 旧混图口径、D4 `model_execution_backend=megakernel` |
| `dfx_profile_log_design.md` | DFX 设计文档，未进统一设计的文档地图，也未标历史 | 仍把入口写成 `sgl_npu_mega.plugin.register` / `plugin.py`；现行入口是 `sgl_npu_mega/__init__.py:register` |

### 2.1 旧文档仍在重复、已被代码推翻的四条

1. **挂载方式。** 旧文写 `register()` 用 `HookRegistry.AROUND` 包住 `resolve_decode_backend`，并且不改宿主源码。当前 SGLang 在 NPU 分支直接调用 `npu_binding.graph_backend()`；插件 `register()` 只登记 spec，并安装 profile 与 arg-time 钩子。
2. **一个 shape 几张图。** 旧文统一说「双份图」（`_graphs` + `_sessions`），或要求「一个 shape 只留 `_graphs`」。代码是宿主 `_graphs` + 三类 MK Session：`_sessions`、`_short_verify_sessions`、`_step_sessions`。
3. **`ModelCache` 去留。** 旧文允许它留在模型源码、服务 replay 不查；接入计划阶段 C 要求删除查表。代码走了第三条：target 与 MTP 两侧的缓存/离线 `forward` 均已删除，服务只查 `_sessions`；只剩 `fused_extend` 死分支的 `_fused_extend_graph_runner.graph_cache` 清理（M7），服务不经过它。
4. **算子目录。** 旧文按 `operators/{python,triton,ascendc}` 分，`layers/` 含 `activation`、`elementwise`。现行是 `operators/native` + `operators/ascendc/moe_init_routing`；`operators/python/` 已撤销，`operators/triton/` 目录并不存在；`layers/` 是 `communicator`、`layernorm`、`linear`、`moe`、`quant_linear`。

## 3. 仍成立的代码偏离

| 代码 | 现状 | 为何仍算偏离 | 影响与建议 |
|---|---|---|---|
| `integration/policy.py` 的 `DEFAULT_MODEL_CONSTRAINTS` 与 `arg_gate.py` 的 `ARCHITECTURES` | `ModelConstraints()` 的默认值仍是 GLM 的 `page_size=128` / `fp8_e4m3` / `tp_size=8`；`arg_gate` 写死两个 GLM architecture 名 | 统一设计 §2 把单模型部署参数划给 `models/<arch>`。arg-time 阶段拿不到 spec，只能用 `DEFAULT_MODEL_CONSTRAINTS` 对已注册模型做告警 | 只影响参数解析期：第二个模型要把 architecture 名加进 `ARCHITECTURES` 才有 arg-time 告警，加进去后又会继承 GLM 默认约束；不加则完全没有 arg-time 告警。`prepare` / `open_role` 已按 `spec.py` 传入的 `ModelConstraints` 独立校验，不会拒绝。建议在 arg-time 注册表里补每架构约束，或等宿主在解析期暴露 spec 后再改。`tests/unit/test_arg_gate.py` 与 `test_policy_constraints.py` 目前把默认值锁成预期行为 |

除这一处外，`integration/` 没有对 `models/` 的 import，`models/glm52` 里也没有再发现应属 `integration/`、`layers/` 或包根的公共机制。

## 4. 与整改方案的关系

本文件只登记刷新时仍成立的偏离，不定施工顺序。P0–P4 的历史记录见 git；真正的中间态见统一设计 §9.2（`fused_extend`、文档基线、`SCHEDULING_MODE`），技术债见 §11.1。
