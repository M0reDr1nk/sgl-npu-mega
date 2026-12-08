# sgl-npu-mega 设计与代码偏离分析

> **📌 状态：整改已完成，本文未更新（2026-12-07）。** §3 列出的偏离项大多已落地（`graph_registry.py`、`parallel.py`、`tensor_bind.py`、`open_native_capture`、`ModelConstraints`、层原语合入 `layers/`、`prewarm.py`/`execute_only.py`/`profile_metadata.py` 已删），核对见 [megakernel-plugin-design.md](megakernel-plugin-design.md) §9.1。
> **2026-12-08 补充**：本文 §3.2 仍写「MTP 侧保留 `ModelCache`」，该结论已过时——分步 draft 改为宿主声明式槽 + `MegaGraphBackend._step_sessions` 后，`ModelCache` 与 `forward_mtp_phase` 已从插件删除（统一设计 §10.5.1 / §10.5.1 与 §0.2.1（ModelCache 行））。
> **需要修正**：本文仍写 `models/glm52/handoff.py`（现为 `sglang_bridge.py`）、「`prewarm.py` 留在 glm52」（已删）、`execute_only.py`（已删）、目标目录树含 `prewarm.py`。
> §1 所有权表与 §2 过时文档清单仍有效；§2.1 的四条「同一份文档里互相打架」仍有效，裁决见统一设计 §10。

> 判定口径：`megakernel-plugin-layered-design.md` §0.4、§3.1 第一棵目录树、§5.0，以及
> `architecture.md` 里仍与代码一致的仓库边界。同一份长文里被标成历史的章节不拿来判代码对错。
>
> 基线工作区：2026-12-02。整改顺序见 [models_glm52_layout_remediation.md](models_glm52_layout_remediation.md)。

## 结论

服务重放没有偏离现行方案 3：它仍在 `MegaGraphBackend._sessions`。偏离集中在两处：

1. 长文档里大段仍按已否决的方案 1 写成实施步骤。
2. 约 1200 行跨模型机制被放进 `models/glm52`，且 `integration/profile_follow.py` 反向依赖该模型包。

`models/glm52` 约 7900 行。其中图登记、预热骨架、执行开关、EP/TP 坐标和一套重复的层原语没有 GLM 语义。

## 1. 仍有效的所有权

| 位置 | 拥有 | 不拥有 |
|---|---|---|
| `integration/` | 安装门控、`Binding`、`MegaGraphBackend`、准入、profile / draft 钩子 | 某个模型的融合、KV 布局、`ForwardBatchInfo` 怎么填 |
| `models/<arch>/` | 该模型的层、`accept`、handoff、单张图怎么录 | 跨模型的图登记、预热骨架、并行坐标 |
| `layers/`、`operators/native/` | 跨模型的层和 CANN tile 契约 | 某一个 decoder 或 attention |
| SGLang 宿主 | bucket、warmup、`_graphs` 里的 NPU graph、`install_megakernels` | Session 内部 |

来源：`megakernel-plugin-layered-design.md` §0.4.2 与 §0.4.6。

## 2. 设计文档里已过时的部分

这些文件没有整篇作废。过时的是仍写成「按这个实现」的章节；文首的方案 3 声明盖不住后面的阶段和伪代码。

| 文档 | 还能引用 | 不要再当实施依据 |
|---|---|---|
| `megakernel-plugin-layered-design.md` | §0.4、§3.1 第一棵树、§5.0 | §0.0.4 的 `--npu-mtp-mode` / `fused_extend`；§0.1–§0.3、第 1–4 章、附录 B；§3.1.0 的 `plugins/` 十一文件；§5.1 起的 `GraphCache` / `PrewarmDriver` / TinyLFU；入口写成 `plugin.py`、依赖 `blockrt==0.1.0` |
| `SGLang接入.md` | 文首和 3.1.1 里「已选取方案 3」的段落 | 正文里的 AROUND 挂载、`plugin.py`、子模块 `for-sgl-npu-mega`、I1–I19，以及把记录写进 `_graphs` 的伪代码 |
| `blockrt_backend_改造与混图.md` | 文首的 `MegaGraphBackend` 与双图 | D1 保留模型自管图；D3 把 mk 与原生算子收进同一张 Session；D4 的 `model_execution_backend=megakernel`；`python/blockrt`、`sglang_npu/` 路径 |
| `接入实施计划.md` | §1 的三仓分工 | 阶段 B 把方案 1 当过渡；阶段 C 要求新建 `capture_backend.py`、删除 `ModelCache`、一个 shape 只留 `_graphs`；阶段 D 的 `fused_extend`；`list[GraphUnit]` 留位 |
| `megakernel_oss接入适配.md` | 文首已标明被取代（2026-11-26） | 全文：`for-sgl-npu-mega`、子模块 `2ee541b69`、`plugin.py` 里装 AROUND、`blockrt.models` 对照 |
| `architecture.md` | 仓库边界、双图、`sgl_npu_mega:register`、`operators/native` | 曾写 `operators/ascendc` / `python` / `triton`「仍留给旧调用方」。手写目录在 `1047427` 清空后，现各保留删除前最小样例（AscendC `masked_fill`、Triton `add`）；`operators/python/` 已撤销，由 `native/` 承接 |
| `megakernel_oss_python_refactor_sync.md`、`develop_merge_sync_plan.md` | 已完成迁移的记录 | `blockrt` shim 和 `sync/megakernel-oss-20261128` 的操作步骤。现行 import 是 `blade.graph` |

### 2.1 同一份文档里互相打架的四条

**挂载方式。** §0.4 写 `plugin.register` 用 `HookRegistry.AROUND` 包住 `resolve_decode_backend`，并且不改宿主源码。当前 `sglang` 的 `resolve_decode_backend` 直接调用 `npu_binding.graph_backend()`。插件 `register()` 只登记 spec，并安装 profile 与 draft 钩子。

**一个 shape 几张图。** §0.4 与 `architecture.md`：`_graphs` 留 NPU graph，`_sessions` 留 Session。`接入实施计划.md` 阶段 C 的验收写成「同一 shape 只有 `_graphs` 一份图」，并要求新建已否决的 `capture_backend.py`。

**`ModelCache` 去留。** §5.0.4 和 `审核遗留.md` N3：模型源码可以留 `ModelCache`，服务重放不查它。接入计划阶段 C 要求从 `forward` 删除查表。代码遵循前者。

**算子目录。** §3.1 写 operators 按 `python/` / `triton/` / `ascendc/` 分，layers 含 `activation` 与 `elementwise`。服务路径是 `operators/native`；`triton/` 与 `ascendc/` 各保留一个删除前最小样例，不进 Native 录图；`operators/python/` 已撤销。`layers/` 是 `linear`、`quant_linear`、`layernorm`、`moe`、`communicator`。

## 3. 代码相对现行口径的偏离

下面每行都违反 §0.4.6：`models/glm52` 只放这个模型自己的能力，`integration/` 放各模型共用的接缝。

| 代码 | 约行数 | 为何是公共的 | 现在的耦合 | 应有归属 |
|---|---|---|---|---|
| `profile_metadata.py` | 109 | 进程内 graph registry。没有 GLM 类型，target 与 draft 共用 | `integration/profile_follow.py` 反向 import。L2 依赖某一个模型包 | `integration/graph_registry.py` |
| `glm5_2_mtp_graph.py` 的 `_dump_dag_nodes_to_file` | ~60 | Target / Draft 共用的 DAG dump，无 GLM 语义，与 `profile_follow._copy_dag_nodes` 配套 | `glm5_2.py` 反向从 MTP 文件 import | 与 `profile_metadata.py` 合并进 `integration/graph_registry.py` |
| `prewarm.py` | 763 | 字段分类、staging、地址快照、拷贝、batch spec 解析。§5.6 写明通用骨架和 GLM 适配混在一个类 | 只挂在 `Glm52MegaKernel.forward` 的 `ModelCache` 入口。SGLang replay 不走它 | 底层拷贝与三态绑定抬到 `integration/tensor_bind.py`；GLM 字段表与合成骨架留在 `prewarm.py` |
| `execute_only.py` | 23 | 「这次 forward 只执行、不建 Session」的 contextvar，无模型类型 | `glm5_2.forward` 与 `Glm52MTPGraphRunner.forward` 各读一次；全仓已无 `execute_only()` 调用 | 不搬进 `integration`（见 N13）；删入口另开任务 |
| `parallel.py` | 85 | `ParallelTopology`、`ExpertPartition`。只有 EP/TP 坐标，没有 GLM 字段 | `weight_loader`、decoder、MegaKernel 构造 | 包根 `sgl_npu_mega/parallel.py` |
| `glm5_2_attention.py` 前段 | ~120 | `MxFp8Linear`、`RMSNormDynamicMxFp8`、`LayerNorm`。`layers/` 已有 `MXFP8Linear` 与 `RMSNorm` | attention 文件内第二套层原语 | 合入 `layers/quant_linear.py` 与 `layers/layernorm.py`；模型只保留 `DSAIndexer`、`Glm52Attention` |
| `glm5_2_mtp_graph.py` 前半 | ~450 | staging、指针快照、FBI 哈希、地址变化异常。不依赖 proposer | 服务捕获调用的是自带 `ModelCache` 的 `runner.forward(capture_only=True)`，仍白算缓存哈希 | 拆出 `record_suffix` 绕过缓存哈希；staging 与 `prewarm` 共用 `integration/tensor_bind.py` |
| `integration/policy.py` 的 `open_glm_capture` 与单模型约束 | — | 捕获门只检查 static、Ascend950 和 `operators/native`；`linear_config_failures` / `window_fits` 写死了 GLM 的 `page_size=128`、`fp8_e4m3`、`tp_size=8`、`128*128` | 公共策略层名字写成 GLM 且硬编码单模型部署参数 | 保持在 `integration/policy.py`，改名 `open_native_capture` 并参数化模型约束由 `spec.py` 传入 |

### 3.1 依赖方向

`profile_follow.py` 的注释写着延迟 import，以免插件入口带上模型。调用点仍是：

```python
from sgl_npu_mega.models.glm52.profile_metadata import flush_graph_registry
```

下一个模型的图登记会继续写进 GLM 目录，否则 profile stop 刷不出来。这是当前唯一一处 `integration → models.glm52` 的硬依赖。

### 3.2 服务路径没有退回 ModelCache

依据：

- `integration/graph_backend.py` 的 `replay` / `_capture_session`：Session 写在 `_sessions` / `_short_verify_sessions`。
- target 录图走 `runtime.capture_target_graph`（`capture_units`），不经 `ModelCache.insert`。
- draft 录图走 `adapter.capture_suffix_graph` → `Glm52MTPGraphRunner.forward(capture_only=True)`。
- `审核遗留.md` N3：服务路径的 `runner.model` 是 SGLang 模型；`Glm52MegaKernel.forward`、`ModelCache` 和 `prewarm` 是模型源码里的另一条入口。

因此「服务重放查 `ModelCache`」不是现行偏离；「公共机制放在 `glm52` 里」才是。

## 4. 现行设计允许留在 glm52 的部分

这些容易被一起挪走，但按 §0.4.6 和审核遗留 N3，它们就该在模型目录里：

| 代码 | 为何留下 |
|---|---|
| `spec.py` / `handoff.py` / `build.py` | §0.4.6 规定的模型三处宿主接缝。允许 import SGLang |
| `model_args.py` 的 `ForwardBatchInfo` | 现行设计把「怎么填这张 batch」划给模型，不放回 `integration` |
| `glm5_2.py`、layer、mtp、`weight_loader`、`target_metadata` | GLM 融合、权重和 packed 布局（历史 `vllm_handoff.py` / `vllm_debug.py` 已删除） |
| `Glm52MegaKernel.model_cache` | 审核遗留 N3：服务 replay 查 `_sessions`，这条入口留下。接入计划阶段 C 的「删除 ModelCache」已过时 |
| `integration` 的 `Binding`、`MegaGraphBackend` | 公共接缝在这里，没有被搬进模型包 |

## 5. 行数快照

来自 `sgl_npu_mega` 当前源码 `wc -l`（约数，随后续提交变化）：

| 范围 | 行数 |
|---|---|
| `models/glm52/*.py` | ~7900 |
| `integration/*.py` | ~1600 |
| `layers/*.py` | ~280 |
| 可脱离 GLM 类型搬走的公共机制（上表合计） | ~1200 |

## 6. 与整改方案的关系

本文件只登记偏离，不定施工顺序。搬迁落点、P0–P3 顺序、验收和不改项见 [models_glm52_layout_remediation.md](models_glm52_layout_remediation.md)。
