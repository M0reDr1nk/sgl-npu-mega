# models/glm52 公共代码整改方案

> **📌 状态：P0–P4 已落地，本文未更新（2026-12-07）。** 逐项核对见 [megakernel-plugin-design.md](megakernel-plugin-design.md) §9.1。
> **需要修正**：§4 落点表与目标目录树仍写 `handoff.py`（现为 `sglang_bridge.py`）、`prewarm.py` 留在 glm52（已删）、`execute_only.py`（已删）；§5 的 P3 已由 `record_suffix` 落地。
> §1 所有权与依赖方向、§6「这次不改」、§7 与过时文档的关系仍有效。

> 判定口径：`megakernel-plugin-layered-design.md` §0.4、§3.1 第一棵目录树、§5.0，以及
> `architecture.md` 里仍与代码一致的仓库边界。同一份长文里被标成历史的章节不拿来判代码对错。
>
> 目标：`models/glm52` 只放这个模型自己的能力，`integration/` 放各模型共用的接缝与图公共设施，且 `integration/` 严禁包含或依赖 `models/`。
> 服务重放仍走 `MegaGraphBackend._sessions`，不另建 L4 缓存。

## 1. 所有权与依赖方向

| 位置 | 拥有 | 不拥有 |
|---|---|---|
| `integration/` | 安装门控、`Binding`、`MegaGraphBackend`、准入、profile / draft 钩子、图登记与张量绑定原语 | 某个模型的融合、KV 布局、`ForwardBatchInfo` 怎么填、单模型硬编码参数；**不含 `models/` 目录，也不 import `models/`** |
| `models/<arch>/` | 该模型的层、`accept`、handoff、build、单张图怎么录；通过 `spec.py` 向 `integration.binding.open_role` 注册 | 跨模型的图登记、DAG dump、通用张量绑定、并行坐标 |
| `parallel.py`（包根） | `ParallelTopology`、`ExpertPartition`（无 SGLang/模型依赖） | 某模型的层布局 |
| `layers/`、`operators/` | 跨模型的通用层与 CANN tile 契约（含最小手写样例） | 某一个 decoder 或 attention；不依赖 `integration/` 和 `models/` |
| SGLang 宿主 | bucket、warmup、`_graphs` 里的 NPU graph、`install_megakernels` | Session 内部 |

依赖方向保持严格单向：

```text
sgl_npu_mega/__init__.py   (按字符串路径注册模型 spec + 装 SGLang 钩子)
          │
          ▼
models/<arch>/             (具体模型：通过 spec.py 调用 integration.binding.open_role 接入)
          │
          ├──► integration/   (跨模型公共接缝与图公共设施；严禁 import models/)
          ├──► parallel.py    (包根单文件；零上层依赖)
          ├──► layers/        (跨模型通用层；只依赖 operators/)
          └──► operators/     (底层算子契约；最底层)
```

## 2. 设计文档里已过时的部分

这些文件没有整篇作废。过时的是仍写成「按这个实现」的章节；文首的方案 3 声明盖不住后面的阶段和伪代码。

| 文档 | 还能引用 | 不要再当实施依据 |
|---|---|---|
| `megakernel-plugin-layered-design.md` | §0.4、§3.1 第一棵树、§5.0 | §0.0.4 的 `--npu-mtp-mode` / `fused_extend`；§0.1–§0.3、第 1–4 章、附录 B；§3.1.0 的 `plugins/` 十一文件；§5.1 起的 `GraphCache` / `PrewarmDriver` / TinyLFU；入口写成 `plugin.py`、依赖 `blockrt==0.1.0` |
| `SGLang接入.md` | 文首和 3.1.1 里「已选取方案 3」的段落 | 正文里的 AROUND 挂载、`plugin.py`、子模块 `for-sgl-npu-mega`、I1–I19，以及把记录写进 `_graphs` 的伪代码 |
| `blockrt_backend_改造与混图.md` | 文首的 `MegaGraphBackend` 与双图 | D1 保留模型自管图；D3 把 mk 与原生算子收进同一张 Session；D4 的 `model_execution_backend=megakernel`；`python/blockrt`、`sglang_npu/` 路径 |
| `接入实施计划.md` | §1 的三仓分工 | 阶段 B 把方案 1 当过渡；阶段 C 要求新建 `capture_backend.py`、删除 `ModelCache`、一个 shape 只留 `_graphs`；阶段 D 的 `fused_extend`；`list[GraphUnit]` 留位 |
| `megakernel_oss接入适配.md` | 文首已标明被取代 | 全文 |
| `architecture.md` | 仓库边界、双图、`sgl_npu_mega:register`、`operators/native` | 手写目录曾被清空；现 `ascendc/masked_fill` 与 `triton/add` 为删除前最小样例；`operators/python/` 已撤销 |
| `megakernel_oss_python_refactor_sync.md`、`develop_merge_sync_plan.md` | 已完成迁移的记录 | `blockrt` shim 和 `sync/megakernel-oss-20261128` 的操作步骤。现行 import 是 `blade.graph` |

同一套文档内部还打架的四条：

1. **挂载。** §0.4 写 `register()` 用 `HookRegistry.AROUND` 包住 `resolve_decode_backend`。当前 SGLang 的 `resolve_decode_backend` 直接调用 `npu_binding.graph_backend()`；插件 `register()` 只登记 spec，并安装 profile 与 draft 钩子。
2. **一个 shape 几张图。** §0.4 是 `_graphs` 留 NPU graph、`_sessions` 留 Session。接入计划阶段 C 的验收写成「只有 `_graphs` 一份图」。
3. **`ModelCache`。** §5.0.4 和 `审核遗留.md` N3 允许它留在模型源码里，服务重放不查它。阶段 C 要求从 `forward` 删掉查表。代码遵循前者。
4. **算子目录。** §3.1 仍按 `python/`、`triton/`、`ascendc/` 分。现行以 `operators/native` 为准，`triton/add` 与 `ascendc/masked_fill` 为最小样例，`operators/python/` 已撤销。

## 3. 代码相对现行口径的偏离

§0.4.6：`models/glm52/` 只放这个模型自己的能力，`integration/` 放各模型共用的接缝。

| 代码 | 约行数 | 为何偏离 | 现在的耦合 |
|---|---|---|---|
| `profile_metadata.py` | 109 | 进程内 graph registry，target / draft 共用 | `integration/profile_follow.py` 反向 import |
| `glm5_2_mtp_graph.py` 里的 `_dump_dag_nodes_to_file` | ~60 | Target / Draft 共用的 DAG dump，无 GLM 语义 | `glm5_2.py` 反向从 MTP 文件 import，且与 `profile_follow._copy_dag_nodes` 配套 |
| `prewarm.py` 里的拷贝 / 地址校验 | — | 指针快照、按名字拷贝、动态/持久绑定 | 与 MTP staging 各写一份；服务捕获也装在 `GraphUnit.update` |
| `execute_only.py` | 23 | 无模型类型的 contextvar | 全仓已无 `execute_only()` 调用；读取点只在另一条 `ModelCache` 入口 |
| `parallel.py` | 85 | 只有 EP/TP 坐标 | `weight_loader`、decoder、MegaKernel 构造 |
| `glm5_2_attention.py` 前段 | ~120 | `MxFp8Linear`、`RMSNormDynamicMxFp8`、`LayerNorm` | attention 文件内第二套层原语；`layers/quant_linear.py` 已有 `MXFP8Linear`，`layers/layernorm.py` 已有 `RMSNorm` |
| `glm5_2_mtp_graph.py` 前半 | ~450 | staging、哈希、地址变化异常 | 服务捕获走 `forward(capture_only=True)`，仍白算缓存哈希并与 `_full_staging_keys` 缠在一起 |
| `integration/policy.py` 的 `open_glm_capture` 与硬编码约束 | — | 捕获门仅检查 static / Ascend950 / `operators/native`；`linear_config_failures` / `window_fits` 写死了 GLM 的 `page_size=128`、`fp8_e4m3`、`tp_size=8`、`128*128` | 公共策略层名字写成 GLM 且硬编码单模型参数，接入第二个模型会被拦截 |

现行设计允许留在 `glm52` 的部分：`spec.py` / `handoff.py` / `build.py` / `adapter.py`、`ForwardBatchInfo`、decoder / MTP / `weight_loader` / `target_metadata`，以及审核遗留 N3 登记过的 `ModelCache` 入口。

> 历史 vLLM 调试/移交文件 `vllm_handoff.py`、`vllm_debug.py`、死代码 `execute_only.py` 及方案 1 遗留的 `prewarm.py`（`Glm52GraphPrewarmer` 与 lazy prewarm）已从 `models/glm52/` 删除；服务路径用的 `ForwardBatchInfo` 字段分类与 `bind_captured_update` 收归 `models/glm52/model_args.py`。

## 4. 落点规则与目标目录

| 机制 | 新位置 | 留在 `glm52` |
|---|---|---|
| graph registry + DAG dump | `integration/graph_registry.py`（合入 `profile_metadata.py` 与 `_dump_dag_nodes_to_file`） | 建图处继续调用 `record_graph` / `dump_dag_nodes_to_file` |
| 捕获门 | `integration/policy.py:open_native_capture`（旧名 `open_glm_capture` 留同函数别名一个版本） | 无 |
| 按名字拷贝、地址校验、三态绑定 | `integration/tensor_bind.py`（只认 `ignored` / `persistent` / `dynamic`，支持 `copy` 与 `bind_direct`） | GLM 字段集合留在 `prewarm.py`（`_TOKEN_SCALED_FIELDS` / `_REQUEST_FIELDS` 只用于合成，不拆碎文件） |
| `MxFp8Linear`、`RMSNormDynamicMxFp8`、`LayerNorm` | `MxFp8Linear` 合入 `layers/quant_linear.py`（不新建 `layers/mxfp8.py`，消除大小写同名陷阱）；`RMSNormDynamicMxFp8` 与规范化 `eps` 到 `__init__` 后的 `LayerNorm` 合入 `layers/layernorm.py` | `DSAIndexer`、`Glm52Attention` |
| `ParallelTopology`、`ExpertPartition` | 包根 `sgl_npu_mega/parallel.py` | 哪一层使用这组坐标 |
| 模型准入约束（`page_size` / `kv_cache_dtype` / `tp_size` / `max_window`） | `integration/policy.py` 参数化校验 | `models/glm52/spec.py` 声明 GLM-5.2 约束并传给 `open_role` |
| `Glm52GraphPrewarmer` | 不搬 | 类与 `ForwardBatchInfo` 合成继续留在 `prewarm.py` |

目标目录结构（仅标变动项）：

```text
sgl_npu_mega/
├── __init__.py                  # 插件入口：注册模型 spec + 装 SGLang 钩子
├── _runtime_env.py
├── paths.py
├── parallel.py                  # [迁入] ParallelTopology / ExpertPartition
├── integration/                 # 跨模型公共接缝与图公共设施（严禁 import models/）
│   ├── audit.py
│   ├── binding.py               # Binding、open_role
│   ├── draft.py
│   ├── draft_step.py
│   ├── graph_backend.py         # MegaGraphBackend
│   ├── graph_registry.py        # [新增] record_graph / flush_graph_registry / dump_dag_nodes_to_file
│   ├── pd_decode.py
│   ├── policy.py                # [改造] open_native_capture；P4 参数化模型约束
│   ├── preflight_log.py
│   ├── profile_follow.py        # [改造] import integration.graph_registry
│   └── tensor_bind.py           # [新增] ptr_snapshot / copy_into / 三态字段绑定
├── layers/                      # 跨模型通用层（不依赖 integration/ 和 models/）
│   ├── communicator.py
│   ├── layernorm.py             # [合入] RMSNorm + RMSNormDynamicMxFp8 + LayerNorm
│   ├── linear.py
│   ├── moe.py
│   └── quant_linear.py          # [合入] MXFP8Linear + 原 attention 内 MxFp8Linear
├── operators/                   # 底层算子契约与最小手写样例
│   ├── native/
│   ├── triton/
│   └── ascendc/
└── models/
    └── glm52/                   # [瘦身] 仅留 GLM-5.2 私有能力（已删 vllm_*；将移出 profile_metadata / parallel）
        ├── spec.py / handoff.py / build.py / adapter.py
        ├── model_args.py / glm5_2.py / glm5_2_model.py / glm5_2_layer.py
        ├── glm5_2_attention.py / glm5_2_mtp.py / glm5_2_mtp_graph.py
        └── weight_loader.py / target_metadata.py

tests/unit/
└── test_layer_boundaries.py     # [新增] AST 静态守卫：锁死 integration/layers/operators 不得 import models
```

## 5. 实施顺序

每步一次提交。同一次改完调用方和单测的 import。不留双份实现。

### P0 · 切断反向依赖 + 补架构边界守卫

1. `profile_metadata.py` 与 `glm5_2_mtp_graph.py` 里的 `_dump_dag_nodes_to_file` → 合并迁入 `integration/graph_registry.py`。`profile_follow.py`、`glm5_2.py`、`glm5_2_mtp_graph.py` 和 registry 单测改 import。`record_graph` / `flush_graph_registry` / `reset_for_tests` 签名不变。
2. `open_glm_capture` → `open_native_capture`。`graph_backend`、两处模型捕获和 capture 单测改名；`policy.py` 里保留同函数旧名，下一轮再删。
3. 新增 `tests/unit/test_layer_boundaries.py`（AST 静态检查）：锁死 `integration/`、`layers/`、`operators/` 任何文件不得 import `sgl_npu_mega.models.*`。

验收：`test_layer_boundaries.py` 通过；`integration/` 不再出现 `models.glm52`；profile stop 仍写出 `graph_registry_*.jsonl`；不改录图行为。

### P1 · 层原语出模型文件并消除同名双轨

1. `glm5_2_attention.py` 中的 `MxFp8Linear` 合入 `layers/quant_linear.py`（与现有 `MXFP8Linear` 明确区分命名或统一参数，不新建 `layers/mxfp8.py`，避免大小写同名陷阱）。
2. `RMSNormDynamicMxFp8` 合入 `layers/layernorm.py`；`LayerNorm` 将 `eps` 收进 `__init__` 对齐标准风格后合入 `layers/layernorm.py`（同步更新唯一调用点 `DSAIndexer.k_norm`）。
3. `glm5_2_attention.py` 改为 import；`test_native_rms_norm_dynamic_mx_quant.py` 一起改。

验收：`layers/` 不 import `models.glm52`；attention 文件从 `DSAIndexer` 开始。

### P2 · 并行坐标出模型包

1. `models/glm52/parallel.py` → `sgl_npu_mega/parallel.py`。
2. `weight_loader`、`glm5_2_layer`、`glm5_2` 和 forward 测试改 import。类定义不改。

验收：模型包外仍能构造 `ParallelTopology` / `ExpertPartition`。

### P3 · 拆地址绑定，draft 捕获不再走进缓存 forward

1. `integration/tensor_bind.py`：提供 `ptr_snapshot`、`copy_into` 和三态对象字段绑定器（只认 `ignored` / `persistent` / `dynamic`，支持 `copy` 与 `bind_direct` 两种模式，不认识 `ForwardBatchInfo` 或 Prewarmer 的 token/request 分类）。
2. `prewarm.py` 的 `bind_captured_update` 与 `glm5_2_mtp_graph.py` 的 `_MTPStagedFBI` 统一改调 `integration/tensor_bind.py`；`_TOKEN_SCALED_FIELDS` / `_REQUEST_FIELDS` 留在 `prewarm.py`，不新建 `batch_fields.py`。
3. `Glm52MTPGraphRunner` 增加 `record_suffix`，只做 staging/bind + `_capture` + 返回 `GraphUnit`，**彻底绕过**服务捕获用不到的 `Glm52MTPGraphCacheKey` 哈希计算和 `_full_staging_keys`；`adapter.capture_suffix_graph` 改调它。`forward` 仍服务独立测试里的 `ModelCache`。

验收：`test_bind_captured_update_copies_into_capture_buffers` 通过；`MegaGraphBackend.replay` 与 `_sessions` 的写入不改。

### P4 · 参数化 `integration/policy.py` 中的单模型硬编码约束

1. 将 `linear_config_failures` / `window_fits` 里写死的 `page_size=128`、`kv_cache_dtype="fp8_e4m3"`、`tp_size=8`、`max_window=128*128` 抽成可配置约束对象（带默认值保持向后兼容）。
2. `models/glm52/spec.py` 在调用 `open_role` 时显式声明 GLM-5.2 的约束，使 `integration/` 真正可承接第二个模型。

验收：单测验证不同模型约束可通过 `open_role` 传入并独立生效；GLM-5.2 默认行为不变。

## 6. 这次不改

| 留下的代码 | 原因 |
|---|---|
| `spec.py`、`handoff.py`、`build.py`、`adapter.py`、`ForwardBatchInfo` | §0.4.6 把宿主接缝和 batch 填写划给模型 |
| `Glm52GraphPrewarmer`、`ModelCache`、`glm5_2.forward` 的查表 | 审核遗留 N3：服务 replay 不走这里。删入口另开任务 |
| `execute_only.py` | 全仓已无 `execute_only()` 调用。搬进 `integration` 会把 N13 拆掉的依赖接回去 |
| `weight_loader`、`target_metadata`、decoder / MTP 本体 | GLM 权重布局和融合 |
| `PrewarmDriver`、`GraphCache`、`capture_backend.py` | §5.0 已否决。这次只搬机制，不新做 L4 缓存 |

## 7. 与过时文档的关系

本方案不替代 §0.4。它只落实「模型私有 vs 公共接缝」这一条。

下列句子若与本方案冲突，以本方案为准，不再按它们施工：

- `接入实施计划.md` 阶段 C 的「新建 `capture_backend.py` / 删除 `ModelCache` / 同一 shape 只有 `_graphs`」。
- 分层设计 §5.1 起的 `PrewarmDriver` / `GraphCache` / TinyLFU。
- 分层设计 §3.1 里仍写着的完整 `operators/{python,triton,ascendc}` 算子树与 `layers/{activation,elementwise}`（现行以 `operators/native` 为准；`triton`/`ascendc` 只留样例，不再恢复 `python/`）。
