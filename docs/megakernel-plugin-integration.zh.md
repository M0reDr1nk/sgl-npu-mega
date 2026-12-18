# Ascend MegaKernel 插件化接入 SGLang 设计

本文描述 `sgl-npu-mega` 插件化接入 SGLang 的现行设计，覆盖分层所有权、宿主契约、生命周期、图执行与路由、数据所有权、算子与模型扩展，以及配置和交付边界。

正文按“设计决策 → 执行流程 → 实现对应”组织。代码路径用于定位设计契约和实现入口，不逐行展开代码。安装与启动命令见 [README](../README.zh.md)，完整环境变量清单见 [环境变量](envs_list.zh.md)，图捕获与混图细节见 [图后端设计](graph_backend_mixed_graph.zh.md)。宿主侧通用契约以 SGLang 的 `kernels/plugin_kernels/README.md` 和 `plugin_kernels/npu/README.md` 为准，BladeRT 内部设计以 `Blade-private` 仓文档为准。

## 1. 设计目标与交付基线

### 1.1 设计目标

插件化接入围绕以下目标展开：

- **显式接入**：通过 SGLang 通用插件入口发现 provider，由宿主在明确的生命周期时点调用插件。
- **原生路径常驻**：每个已捕获 shape 都保留宿主 NPU graph；MegaKernel 只接管满足准入条件的执行路径。
- **单图与多图分离**：BladeRT 提供单图构建和执行能力，插件 backend 持有跨 shape 的图集合及其生命周期。
- **数据零拷贝**：宿主继续拥有模型权重和 KV pool，插件建立运行时视图并校验地址与布局。
- **模型与公共机制分层**：模型语义、宿主适配、通用算子和设备运行时各自独立演进。
- **分布式行为一致**：安装、录图发布和需要投票的回放路径在 TP rank 间保持一致，异常状态快速失败。

### 1.2 三仓交付基线

| 仓库 | 交付物 | 设计职责 | 当前基线 |
| --- | --- | --- | --- |
| `sglang` | 宿主框架与 NPU 插件契约 | 调度、KV pool、图 runner、插件发现、安装预检、原生图与 Draft 生命周期 | 使用包含 NPU 契约的 `sgl_mega_npu_dev` 分支，并定期合并上游 `main` |
| `Blade-private` | `bladert` wheel | 图 IR、单图捕获与执行、Session、原生子函数编译、编译缓存、设备调度和 AICPU 载荷 | Python 包为 `bladert`，版本 `0.3.2` |
| `sgl-npu-mega` | `sgl-npu-mega` wheel | L2 宿主适配、L3 模型与通用层、算子契约及手写算子载荷 | 版本 `0.3.2`，依赖 `bladert==0.3.2.*` |

NPU 的宿主契约和调用点随 `sgl_mega_npu_dev` 交付。该分支是部署基线，包含 `plugin_kernels/npu/spec.py`、`srt/kernel_plugins/npu/` 以及 Target、Draft 和 graph backend 的消费点。

`bladert==0.3.2.*` 同时匹配 `0.3.2` 正式版和 `0.3.2.devYYYYMMDD` 日期开发版。三仓使用同一 Python 解释器和同一套 CANN。

### 1.3 分层判则

逻辑归属由依赖类型决定：

1. 依赖 SGLang 类型或生命周期的逻辑归入 L1/L2。
2. 包含层数、head 数、packed 布局、融合顺序等模型语义的逻辑归入 L3 `models/`；跨模型复用的层与算子归入 L3 `layers/`、`operators/`。
3. 图捕获、Session、编译缓存和设备调度等执行原语归入 L4；集合通信算子的实现保留在插件算子层。

## 2. 总体架构与所有权

### 2.1 四层职责

| 层 | 交付位置 | 拥有的设计与状态 | 职责边界 | 主要实现 |
| --- | --- | --- | --- | --- |
| **L1 宿主** | `sglang` | bucket、warmup、`_graphs` 中的 NPU graph、插件安装与 TP 预检、Target/Draft 生命周期、capture hook | 不实现 MegaKernel 模型语义和 Session 内部机制 | `kernels/plugin_kernels/npu/spec.py`、`srt/kernel_plugins/npu/`、`model_runner.py`、`runner_backend/utils.py`、`speculative/eagle_megakernel.py` |
| **L2 对接** | `sgl_npu_mega/integration/` | 安装与热路径准入、`Binding`、`MegaGraphBackend`、跨 shape 图集合、TP 投票、张量绑定、profile/PD/Draft 钩子 | 不定义具体模型的 `ForwardBatchInfo`、权重布局和融合方式 | `binding.py`、`graph_backend.py`、`draft.py`、`policy.py`、`routing.py` |
| **L3 模型** | `sgl_npu_mega/models/<arch>/` | 模型准入、权重与 KV 视图、batch 到运行时输入的转换、单图捕获与回放 ABI、Target/NextN 融合 | 不持有跨 shape 图集合，不负责通用安装和投票骨架 | `models/glm52/` |
| **L3 通用** | `layers/`、`operators/`、`parallel.py` | 跨模型层、Native/AscendC/集合通信算子、并行坐标与专家分区 | 不依赖 SGLang 宿主对象和单一模型语义 | `layers/*.py`、`operators/{native,ascendc,collectives}/` |
| **L4 运行时** | `bladert` wheel | `MegaCapture`、`GraphUnit`、Session、依赖图、编译缓存、静态/动态调度、单图 `update`/`replay` | 不持有宿主 batch、shape key、多图容器和模型语义 | `bladert/graph/{capture,compile,ops,cache,native}` |

L4 是跨框架复用的运行时底座。L3 通用层和算子可随模型适配层复用；L1/L2 承接 SGLang 的类型与时点。插件路径不使用 BladeRT `ModelCache` 保存服务图，跨 shape 的唯一所有者是 `MegaGraphBackend`。

### 2.2 核心设计选择

**宿主显式调用。** 宿主在 NPU 分支调用 `npu_binding.graph_backend()` 获取图后端。插件不替换平台工厂，也不修改 `resolve_decode_backend` 的全局行为，因此接入范围限定在已准入的 binding 和 runner 实例。

**原生图与 MK Session 共存。** `MegaGraphBackend` 继承 `NPUCudaGraphBackend`，同时持有原生图与 MK Session。Target 和融合 Draft 使用 `_sessions`，短上下文变体使用 `_short_sessions`，分步 Draft 使用 `_step_sessions`。同一次 forward 只选择一种执行产物。

**可预期的回退与异常失败分离。** 配置或布局不支持时通过 `Decline` 回到原生路径；安装异常、TP 签名不一致、地址漂移以及 `unit.update`/`unit.replay` 异常直接上抛，避免各 rank 进入不同执行状态。

**Draft 的执行权与融合方式正交。** `SGLANG_NPU_MK_DRAFT_DECODE` 决定 Draft 是否由 MK 执行，`SGLANG_NPU_FUSE_DRAFT_DECODE` 决定递推步采用整轮融合还是逐步回放。两种模式共享图后端和模型 bridge，但采样边界不同。

**TP 一致性按数据来源选择。** 捕获和发布始终集体决策；回放根据输入是否跨 rank 复制选择 `replicated`、`auto` 或 `always`。PD decode 强制逐步投票，传输与后缀协议继续复用宿主能力。

### 2.3 包结构与依赖守卫

```text
sgl_npu_mega/
├── __init__.py                 # 通用插件入口 register()
├── paths.py                    # AscendC 载荷解析与 BladeRT 配置注入
├── parallel.py                 # 并行坐标与专家分区
├── integration/                # L2：宿主契约、图后端、路由、门禁与公共钩子
├── layers/                     # L3 通用：communicator / layernorm / linear / moe / quant_linear
├── operators/
│   ├── native/                 # CANN Native 算子的 TiledOperator 契约
│   ├── ascendc/                # 手写 AscendC 契约、源码与载荷加载
│   └── collectives/            # 集合通信算子
└── models/glm52/               # L3 模型：GLM-5.3/5.2 Target 与 NextN
```

依赖方向保持单向：`integration/` 不导入 `models/`，`layers/` 不反向依赖 `models/` 或 `integration/`，`operators/` 不反向依赖更高层。`routing.py` 只保留轻量依赖，`binding.py` 将 Draft 和 graph backend 的导入下沉到函数体，避免形成循环依赖。

实现守卫位于 `tests/unit/test_layer_boundaries.py`。`tests/unit/test_arg_gate.py` 进一步保证支持模型表、spec 约束和注册架构使用同一份定义。

## 3. L1 ↔ L2 宿主契约

### 3.1 注册与延迟加载设计

插件通过 `sglang.srt.plugins` entry point 注册为 `npu_megakernel`。`SGLANG_PLUGINS` 设置白名单时必须包含该名称。

`register()` 只发布 architecture 到 `module:attr` 的字符串映射，并安装 profile-follow 与参数解析钩子。模型导入、BladeRT 初始化和设备资源分配延迟到宿主按架构查找 spec 之后。支持模型表同时提供 spec 路径和 `ModelConstraints`，使注册、参数预警和正式准入共享同一事实来源。

当前发布两个 provider：

| Architecture | Spec | 角色 |
| --- | --- | --- |
| `GlmMoeDsaForCausalLM` | `sgl_npu_mega.models.glm52.spec:TARGET` | Target |
| `GlmMoeDsaForCausalLMNextN` | `sgl_npu_mega.models.glm52.spec:NEXTN` | NextN |

实现对应：`pyproject.toml`、`sgl_npu_mega/__init__.py`、`integration/supported_models.py`、`models/glm52/spec.py`。

### 3.2 契约类型设计

| 类型 | 契约成员 | 设计语义 |
| --- | --- | --- |
| `PreparationView` | `model`、`token_to_kv_pool`、`physical_slots` | 为 `prepare` 提供模型、KV pool 和请求槽类型；物理槽是 MK 地址绑定的前提 |
| `Decline` | `reason`、`expected=False` | 表达可预期或意外的准入拒绝；`expected=True` 由宿主记录为 info，其余记录为 warning |
| `MegakernelSpec` | `role`、`prepare` | 声明 Target/NextN 角色和准入函数；注册表只保存延迟导入路径 |
| `NpuBinding` | `role`、`draft_mode`、`build()`、`graph_backend()` | 安装成功后向宿主暴露构建和图后端能力 |

参数门禁和 `prepare` 都读取 SGLang 解析后的配置。宿主在 TP 预检时比较各 rank 的 `Binding.draft_mode`。未开启投机解码时，Target 固定使用字符串 `"none"`，跳过 Draft 环境变量的解析。开启投机解码后，Target 和 NextN 使用相同的 `"fused"` 或 `"stepwise"`。

宿主契约实现位于 `sglang/python/sglang/kernels/plugin_kernels/npu/spec.py`，插件实现位于 `integration/binding.py`。

### 3.3 安装与 TP 预检设计

SGLang 在权重和 KV 池就绪后、图捕获前安装插件。宿主完成跨 rank 预检，插件 `prepare` 只做本 rank 的纯准入计算，不在其中发起 TP collective。

安装顺序如下：

1. 宿主检查 NPU 设备和 `--enable-npu-megakernel`。
2. 按模型 architecture 查找 spec，并校验 spec 角色与 `runner.is_draft_worker`。
3. 调用 `spec.prepare(PreparationView(...), resolved_view(...))`，依次执行公共配置门禁和模型 `accept`。
4. 汇总各 rank 的 architecture、role、mode、投机步数、draft token 数、拒绝和错误。
5. 任一 rank 出现异常或签名不一致时终止启动；任一 rank 拒绝时全体保留原生路径；全体通过后调用 `Binding.build(model)`。

契约包含四条不变量：`prepare` 无 TP collective；拒绝使用 `Decline` 返回值；裸 `None` 按意外拒绝处理并记录 warning；不同 rank 不得使用不同 role、mode 或投机形状。

宿主入口位于 `ModelRunner._init_post_memory_pool_components` 和 `srt/kernel_plugins/npu/{__init__,binding}.py`。插件实现见 `integration/binding.py`、`integration/policy.py` 和 `models/glm52/spec.py`。

### 3.4 宿主消费点设计

| 消费点 | 宿主调用 | 插件返回 | 设计作用 |
| --- | --- | --- | --- |
| 构建 | `npu_binding.build(model)` | `None` | 在 `Binding` 内构建并保存 runtime，完成权重零拷贝交接，并确认宿主 storage 未被移动或释放 |
| Decode/Draft 图后端 | `npu_binding.graph_backend(runner, enable_memory_saver)` | `MegaGraphBackend` 或 `None` | 在匹配的 Decode/EAGLE runner 上接管图捕获与回放；`None` 表示使用宿主 backend |
| Draft runtime | `npu_binding.draft_runtime(worker)` | `NpuEagleDraftRuntime` | 将 MK Draft 选择逻辑接入既有 EAGLE 生命周期 |
| Target capture batch | `capture_head_hooks` | 临时 batch 观察钩子 | 在宿主捕获期间取得真实 `ForwardBatch` |
| NextN capture batch | `capture_tail_hooks` | 临时 batch 观察钩子 | 在 Draft 捕获完成后取得真实 `ForwardBatch` |

`hit`、`target_route` 和 dispatch 统计仅由插件内部使用。实现对应：宿主 `runner_backend/utils.py`、`speculative/eagle_megakernel.py`；插件 `integration/binding.py`、`integration/graph_backend.py`、`integration/draft.py`。

## 4. 生命周期设计

### 4.1 端到端时序

| 阶段 | 宿主职责 | 插件职责 | 结果 |
| --- | --- | --- | --- |
| 插件加载 | 扫描 entry point 并按白名单加载 | 注册 spec 路径、profile-follow、参数解析钩子 | 不导入模型，不初始化 NPU |
| 参数解析 | 完成 `ServerArgs` 解析 | 对匹配架构提前报告配置不支持原因 | 预警不阻断启动 |
| 安装与构建 | 查找 spec、执行 TP 预检、调用 `build` | 配置与模型准入、构建 runtime、校验权重 | 全体安装或全体保留原生路径 |
| 图后端创建 | 创建 Decode/Draft graph runner | 返回 `MegaGraphBackend`，按需安装 Draft runtime | 图后端与 binding 生命周期绑定 |
| 图捕获 | 按 bucket 驱动 warmup 和原生捕获 | 观察真实 batch、记录 MK Session、预热并集体发布 | 原生图始终保留，Session 按 shape 发布 |
| 回放 | 提供 shape key 与实时 batch | 路由到 MK 或原生图，更新输入并复制输出 | 每次 forward 只执行一种图 |
| 清理 | 销毁 graph runner | 关闭全部 Session、清理输出缓冲并调用父类清理 | 资源随 backend 统一释放 |

### 4.2 参数预警与正式准入

参数解析期门禁只处理 NPU、显式启用 MegaKernel 且 architecture 在支持表中的配置。它复用 `serving_config_failures`，按不同原因集合每进程告警一次。宿主钩子缺失或配置视图无法读取时只记录日志，正式准入仍在 `prepare` 中执行。

对不支持的配置，插件会记录告警并返回 `Decline`。开启投机解码时，已废弃开关 `MK_FUSED_DRAFT`、`SGLANG_ASCEND_DRAFT_MODE`，非法布尔值，以及 `FUSE=1` 且 `DRAFT=0` 的矛盾组合属于配置错误，直接抛出 `ValueError`。

实现对应：`integration/arg_gate.py`、`integration/policy.py`、`integration/binding.py`。

### 4.3 构建与运行时交接

构建阶段只在全体 rank 安装成功后执行。插件先校验各 rank 的投票模式和 PD 状态一致，再创建 Target 或 NextN runtime。权重交接遵循第 6 章的所有权约束；构建前后分别快照宿主参数 storage，地址或字节数变化即终止安装。

实现对应：`integration/binding.py`、`integration/routing.py`、`models/glm52/build.py`、`models/glm52/adapter.py`。

### 4.4 捕获、预热与发布

每个 shape 的宿主 `capture_native()` 恰好执行一次，生成 `_graphs[shape_key]`。当宿主未提供 `capture_inputs` 时，插件临时使用 Target head hook 或 NextN tail hook 获取真实 capture batch，并在捕获结束后移除钩子。

MK 捕获遵循以下顺序：

1. 根据真实 batch 计算本地路由，并通过 MIN 投票得到全体路由。
2. 路由非 HOST 时，由模型 bridge 准备隔离的 capture 输入和临时 KV。
3. 使用 `open_native_capture()` 记录单段 MK Session；短上下文 Target 先录短图，再录通用图，以复用工作区。
4. 通过 `all_admit` 集体确认各 rank 均已生成可用 Session。任一 rank 未生成时，全体放弃该 shape 的 MK Session。
5. 集体确认后，静态调度模式执行 `warmup_static()`，再按配置预热真实回放和 serving staging。
6. 预热完成后保存 Session；同 shape 重录时先关闭旧 Session，再保存新实例。

捕获被拒绝、形成多段图或不支持 Native capture 时，仅丢弃对应 MK Session，宿主 NPU graph 继续可用。实现对应：`integration/graph_backend.py`、`integration/policy.py`、`models/glm52/sglang_bridge.py`。

## 5. 执行路径与路由设计

### 5.1 图产物与 Target 路由

| 产物 | 存储位置 | 服务的执行路径 |
| --- | --- | --- |
| 宿主 NPU graph | 父类 `_graphs[shape_key]` | 所有未选择 MK 的已捕获 batch，以及 MK 捕获失败后的回退 |
| 通用 MK Session | `_sessions[shape_key]` | 准入的 Target decode/verify 和融合 Draft |
| 短上下文 Session | `_short_sessions[shape_key]` | 满足模型短上下文条件的 Verify 或融合 Draft |
| 单步 Draft Session | `_step_sessions[shape_key]` | 分步 Draft 的单次递推 |

Target 路由是三态选择：

- **HOST**：forward mode 不是 decode/target verify，缺少匹配 Session，使用 `input_embeds`，非 capture 时不满足 plain greedy，batch 为空，KV 写槽宽度不符，模型布局不支持，或上下文窗口越界。
- **GENERIC**：HOST 条件均不成立，且实际 batch 大小与捕获 bucket 精确匹配。
- **SHORT**：GENERIC 已满足，短上下文 Session 存在，并通过模型 bridge 的短上下文检查。GLM Verify 要求 `rows == bs * (steps + 1)`，回放时还要求 `max(seq_lens) + steps + 1 <= index_topk`。

捕获阶段不检查 greedy，因为 capture batch 没有完整的 `sampling_info`；回放阶段重新计算路由。父类 `can_run()` 继续以原生 `_graphs` 为准，因此 HOST 路由仍在同一 backend 内回放原生图。

实现对应：`integration/binding.py`、`integration/graph_backend.py`、`integration/policy.py`、`models/glm52/sglang_bridge.py`。

### 5.2 TP 路由与投票

路由枚举按 `HOST < GENERIC < SHORT` 排序，`agree_target_route` 在 `tp_group.cpu_group` 上执行 MIN `all_reduce`，`all_admit` 使用同一原语表达全体准入。构建前另用 `all_gather_object` 校验投票模式和 PD 状态一致。

| 模式 | 回放策略 | 适用前提 |
| --- | --- | --- |
| `replicated` | 使用本地路由，不逐步投票 | 非 PD 默认；scheduler batch 和已发布图集合在 TP rank 间复制 |
| `auto` | 仅当 HOST 结论完全来自复制输入时跳过投票 | 本地 shape、handoff 等条件可能产生分歧时仍需投票 |
| `always` | 每步投票 | PD decode 强制使用，并忽略环境变量设置 |

跳过投票必须满足双向不变量：判定输入在所有 rank 上相同，并且 `replicated_*_decline=True` 必然使本地路由为 HOST 或无可用图。任何只可能在部分 rank 成立的新准入条件都必须进入 `auto`/`always` 的投票路径。模型 hook 不得在局部分支额外发起 collective。

实现对应：`integration/routing.py`、`integration/binding.py`、`integration/draft.py`、`integration/graph_backend.py`。

### 5.3 融合 Draft

融合模式将递推步骤记录为一个 suffix Session，由 MK 完成整轮递推和采样，原生 Verify 继续负责候选验收。该模式要求 plain greedy、`hot_token_id is None`、有效 seed、匹配的写槽与上下文窗口，并要求实际 batch 大小等于捕获 shape。

`NpuEagleDraftRuntime.begin_draft_round()` 在每轮开始前完成准入、shape key 计算和 Session 选择。shape key 由实际 batch 大小、sampling variant 和 attention variant 组成；通用长上下文图还需匹配捕获时的 seed-topk 契约。选中的 backend、shape key 和 Session 一并交给 `MegaGraphBackend.replay()` 复核后回放，返回 `(bs, steps)` 的候选 token 及原生 Verify 所需结构。

短上下文 Draft 使用 `_short_sessions`。长上下文 Draft 复用首步 QLI 时，`fixed_prefix` 保持首步 KV 的可见长度。PD decode 额外要求当前 round 中每条请求的 Draft KV 交接代次均已验证。

实现对应：`integration/draft.py`、`integration/graph_backend.py`、`integration/pd_decode.py`、`models/glm52/adapter.py`、`models/glm52/sglang_bridge.py`。

### 5.4 分步 Draft

分步模式保留宿主 Draft 循环和完整采样器，只将选中的单步 forward 替换为 MK Session 回放。每轮先由 `_prepare_stepwise()` 统一检查 decode 模式、非捕获状态、上下文窗口、模型布局和实际 batch 大小，再按投票模式决定本轮是否选中单步 Session。

PD decode 还要求本轮请求数等于 batch 大小，且每条请求的 `npu_draft_kv_generation` 都匹配当前交接代次。代次缺失或过期时，本 rank 不选择 Session，并将该结果纳入现有 `all_admit` 集体准入。

命中后，实例级 dispatch 只对该 batch 包装 `draft_forward` 和 `draft_runner.forward`。每一步通过 `execute_draft_step()` 得到 recurrent hidden states，再交给宿主 logits processor 和采样器，因此分步模式不要求 greedy batch。未命中或缺少匹配 Session 时，原生 `can_run_graph()` 决定使用原生图还是 eager。

实现对应：`integration/draft.py`、`integration/graph_backend.py`、`models/glm52/adapter.py`、`models/glm52/sglang_bridge.py`。

### 5.5 回退与失败语义

| 情形 | 设计结果 |
| --- | --- |
| architecture 无匹配 spec，或配置、pool 布局、开关未通过准入 | 全体保留原生路径，宿主记录 decline |
| 任一 rank 的 `prepare` 抛异常，或 TP 签名、投票配置不一致 | 启动失败并报告错误 |
| 某 rank 无法生成当前 shape 的 Session | 全体不发布该 shape 的 MK Session，保留原生图 |
| Session 被拒绝或形成多段图 | 丢弃该 Session 并记录 warning |
| 回放时采样、窗口、布局或精确 batch 形状不符 | 使用对应 shape 的原生图或原生 Draft 路径 |
| 融合或分步 Draft 未选中 Session | 沿用原生 Draft 图或 eager |
| `unit.update`、`unit.replay`、持久地址校验或输出契约校验失败 | 异常上抛，不做逐 rank 静默回退 |

## 6. 数据所有权与张量绑定

### 6.1 权重所有权

宿主模型继续拥有原始权重。`build_runtime` 使用 `state_dict(keep_vars=True).detach()` 建立共享视图，并将宿主 storage 地址集合传给 `mark_host_owned_storages`。runtime 预处理可以转换自有存储，但不得释放或 resize 宿主存储。共享 embedding、Q-A 权重及可共享的 `w_vc` 通过地址断言或审计确认零拷贝关系。

KV-B loader 已拆分并释放原始 `kv_b_proj.weight` 时，插件从 `w_kc`/`w_vc` 重建一份 runtime 自有存储，供后续预处理释放。按现有 GLM TP8 布局，该额外存储约为 Target 与 Draft 合计 `289.93 MB/rank`。

构建完成后，runtime 派生权重与宿主原权重形成固定快照关系，因此在线权重更新被拒绝。构建前后 storage 快照不一致、共享 embedding 地址不同或 Q-A 权重发生意外复制都会终止安装。

实现对应：`integration/binding.py`、`models/glm52/build.py`、`models/glm52/glm5_2_attention.py`。

### 6.2 KV pool 所有权

SGLang 分配并拥有 KV pool。插件在 `accept` 中一次性校验模型和池布局，再通过 `detach()` 与 `view()` 建立逐层零拷贝视图，不调用会分配第二份缓存的 `contiguous()`。bridge 记录 pool 身份，运行期间更换 pool 直接报错。

GLM-5.3/5.2 的 packed 布局契约包括：

- `NPUMLATokenToKVPool`、`modelslim` 量化、完整 decoder 层和物理请求槽；
- `page_size == 128`，MLA 与 indexer 页范围一致，`index_kpool == 1`，未启用 `use_fia_nz` 和 post-capture 状态；
- FP8 E4M3 KV 存储，packed `kv_cache_dim == 656`，`kr_cache_dim == 0`，并提供 FP32 indexer scale；
- `(kv_lora_rank, qk_rope_head_dim, index_head_dim) == (512, 64, 128)`，使用 interleaved RoPE；
- replicated embedding；NextN 使用单层 `num_nextn_predict_layers == 1`。

捕获期临时 KV 由 backend 借用并在预热结束后释放。回放期的持久输入和捕获缓冲由 `tensor_bind` 校验地址，检测到漂移时终止回放。

实现对应：`models/glm52/sglang_bridge.py`、`integration/tensor_bind.py`、`integration/graph_backend.py`。

### 6.3 输出所有权

Session 内部输出不直接交给宿主。backend 为每个输出 key 维护两个交替缓冲区：本次返回的张量在下一次回放后仍有效，并在再下一次回放时复用。输出的 shape、dtype 或 device 与捕获契约不一致时抛出错误。安装门禁同时排除 `SGLANG_ENABLE_OVERLAP_PLAN_STREAM`，固定输出缓冲的使用边界。

实现对应：`integration/graph_backend.py`、`integration/binding.py`。

## 7. 算子与模型扩展设计

### 7.1 算子实现分层

Native 契约是服务主路径，手写算子用于有明确收益的局部窗口。三类现有实现保持独立，并按需扩展：

| 实现 | 当前职责 | 入图与回退设计 | 代码位置 |
| --- | --- | --- | --- |
| Native | 将 `aten::`/`npu::` overload 注册为 `TiledOperator`，与 `mk_*` 共同形成单张 Session | 经 `TORCH_CAPTURE` 和 `MegaCapture(native_ops=...)` 入图；导出缓存命中或显式启用 `MK_AUTO_COARSE_COLD` 时可处理额外支持的 overload | `operators/native/`、`integration/policy.py` |
| AscendC | `moe_init_routing` 的小批量 direct routing，以及 `pack_scatter_dsa_c8_kv` 的 KV pack/scatter 融合 | 仅在各自布局与窗口条件满足时入图，否则回到通用 SDK 路径；缺失 payload 不阻断服务 | `operators/ascendc/`、`models/glm52/` |
| Collectives | 提供插件模型使用的 AllReduce/AllGather 等集合通信算子 | 作为模型图内的显式算子，不转移到 BladeRT 包 | `operators/collectives/` |

`open_native_capture()` 在设备名以 `Ascend950` 开头且 `SCHEDULING_MODE` 为 `static` 或 `dynamic` 时创建 Native 捕获。其他组合抛出 `UnsupportedNativeCapture`，由 graph backend 记录 warning 并保留宿主图。

AscendC 载荷通过 `AscendCOp` 和 `@register` 声明。`moe_init_routing` 的 direct 窗口以 `DIRECT_ROUTE_MAX_ROUTES = 128` 为上界，并校验对齐、dtype 和连续布局；缺 payload 且命中窗口时每进程补充一次 warning。`pack_scatter_dsa_c8_kv` 仅融合符合 C8 KV 布局和行数上限的捕获路径。两者均为 capture-only，eager 路径继续使用 SDK。

Triton 作为后续按需手写算子的扩展形式，目录和生产用例尚未引入。

### 7.2 载荷解析与包内寻址

wheel 内载荷优先从 `sgl_npu_mega/operators/runtime` 解析，源码开发树回退到 `output/ascendc`。`ensure_operator_home()` 通过 `bladert.graph.constants.set_operator_home()` 发布载荷根，并通过 `bladert.graph.artifacts.declare()` 注册 kernel 名称到绝对 `.o` 路径的映射，不使用 `MK_OPERATOR_HOME` 环境变量。

`ascendc_ops.so` 是当前载荷名，`blockrt_ops.so` 作为兼容别名保留。`artifacts.json`、实际 `.so` 和 `kernels/*.o` 必须来自同一解析根，避免 Python 扩展与 BladeRT 使用不同载荷。

实现对应：`paths.py`、`operators/ascendc/_payload.py`、`scripts/build.sh`。

### 7.3 新模型接入契约

新增模型以保持 L2 不变为原则，按以下设计单元扩展：

| 设计单元 | 职责 | 实现位置 |
| --- | --- | --- |
| 支持表 | 为 Target/NextN architecture 登记 `ModelProvider(spec_path, constraints)`，Target-only 模型不登记 NextN | `integration/supported_models.py` |
| Spec | 创建 `MegakernelSpec(role, prepare)`，将共享约束、`accept` 和 `build_runtime` 交给 `open_role` | `models/<arch>/spec.py` |
| 宿主 bridge | 校验模型与 KV pool，提供 batch 布局、短上下文、capture staging、输入更新和回放 ABI | `models/<arch>/sglang_bridge.py` |
| Runtime 构建 | 零拷贝交接权重、标记宿主 storage、处理必要的派生权重 | `models/<arch>/build.py` |
| 模型适配 | 提供 Target/NextN 的 `capture_target_graph`、`capture_suffix_graph`、`capture_step_graph` 和采样边界 | `models/<arch>/adapter.py` |
| 参数映射 | 将 HF 配置和宿主 batch 映射为模型参数与 `ForwardBatchInfo` | `models/<arch>/model_args.py` |

`ModelBridge` 是 L2 对模型的最小接口，包含 `supports_batch_layout`、`can_use_short_context`、`stage_capture_batch`、`make_capture_recorder` 和 `replay`。可选的 `binding_layout` 用于审计快照，`prewarm_serving_staging` 用于预热输入准备。

新模型还需明确其依赖的宿主表面：runner 配置与 KV pool、capture head/tail hooks、EAGLE 的 `bind_draft_graphs`/`begin_draft_round`、Draft shape-key 辅助方法，以及 batch 的 mode、序列长度、写槽、spec 信息、请求索引、token 和 positions。PD 场景使用 `Req.npu_draft_kv_generation` 保存交接代次。

模型侧应补充 shape、投票和 bridge 布局测试，并保持 `test_layer_boundaries.py`、`test_arg_gate.py` 和 `scripts/build.sh` 的干净环境导入校验通过。

## 8. 配置与交付设计

### 8.1 部署门禁

公共门禁由 `ModelConstraints` 参数化，模型只声明约束值，比较逻辑保留在 L2。GLM-5.3/5.2 当前约束如下：

| 配置 | 准入要求 |
| --- | --- |
| 插件与设备 | `--enable-npu-megakernel`、`device=npu`、物理 request slot |
| 并行 | `tp_size=8`；`pp/dp/ep/attn_dp/attn_cp/moe_dp/dcp_size=1` |
| KV | `page_size=128`、`kv_cache_dtype=fp8_e4m3`、replicated embedding |
| 图 | `cuda_graph_config.decode.backend=full`；配置缺失时按 `full` 处理；禁用 memory saver |
| 调度与 PD | SGLang 默认使用重叠调度。添加 `--disable-overlap-schedule` 可在同步调度下使用 MegaKernel。保持 `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0`，`disaggregation_mode` 设为 `null` 或 `decode`。 |
| 投机 | 不启用，或 `NEXTN`/`EAGLE` 且 `topk=1`、`num_steps>1`、`num_draft_tokens=num_steps+1` |
| 排除能力 | return routed experts/indexer topk、HiSparse、分层缓存、LoRA、two-batch overlap、adaptive speculative、multi-layer EAGLE、rejection sampling 均关闭；`return_hidden_states_mode=None` |

SGLang 在安装前检查设备，并拒绝在 NPU 上启用水印。插件检查解析后的配置。DWDP 会将 `attn_dp_size` 和 `ep_size` 设为大于 1 的值，返回隐藏状态的开关会设置 `return_hidden_states_mode`。这两类配置仍会回退到原生路径。

### 8.2 行为开关

| 变量 | 设计作用 | 默认值 |
| --- | --- | --- |
| `SGLANG_NPU_MK_DRAFT_DECODE` | MK 是否执行 Draft | `1` |
| `SGLANG_NPU_FUSE_DRAFT_DECODE` | `1` 为 fused，`0` 为 stepwise | `1` |
| `SGLANG_NPU_MK_TP_VOTE` | `replicated`/`auto`/`always` | `replicated`；PD decode 强制 `always` |
| `SGLANG_NPU_MK_STAGE_PREWARM` | 预热 serving staging | `1` |
| `SGLANG_NPU_MK_SESSION_WARMUP` | 发布前预热 Session 回放 | `1` |
| `SGLANG_NPU_MK_SESSION_WARMUP_COUNT` | 每张图的预热回放次数 | `1` |
| `SCHEDULING_MODE` | BladeRT 调度模式，import 时读取 | `static`；支持 `static`/`dynamic` |
| `SGLANG_PLUGINS` | 通用插件白名单 | 不限制；设置时须含 `npu_megakernel` |
| `MK_PROFILE_FOLLOW_SGLANG` | MK profiling 跟随宿主 profiler | 开启 |
| `MK_PROFILE_DIR` | DAG dump 与 profile 目录 | `operator_home()/tools/profile`，再回退 `<cwd>/tools/profile` |
| `MK_PROFILE_MAX_STEPS` | 跟随窗口内每图 AICore 采集步数 | `2`；显式 `0` 不限 |
| `MK_PROFILE_WINDOW_ID` | 跟随窗口内部 ID | 自动生成 |
| `MK_PROFILE_STRICT` | device profile 导出或校验失败时上抛 | 关闭 |
| `MK_HOST_PROFILE_MAX_MB` | host profile buffer 上限 | `1024 MiB`，硬上限 `16384 MiB` |
| `MK_CACHE_DIR` | BladeRT 编译缓存根 | `${XDG_CACHE_HOME:-~/.cache}/megakernel` |

图内 page table 宽度由 `page_slots()` 根据 context length 和 page size 推导，向上取 2 的幂且下限为 128。`MK_PROFILE_DIR` 由 `graph_registry.profile_dir()` 统一解析。`SGLANG_PROFILE_V2` 开启时，profile-follow 不安装并记录错误；当前跟随能力仅支持非 V2 profiler。profile、dump、调试和审计变量的完整定义见 [环境变量](envs_list.zh.md) 与 [调试文档](debug.zh.md)。

### 8.3 双 wheel 包边界

| 包 | 拥有 | 构建与运行依赖 |
| --- | --- | --- |
| `bladert` | 图构建与执行、`libbladert.so`、`libbladert_builder.so`、Python 扩展、callback、AICPU tar、公开头、`megakernelConfig.cmake` | CANN、torch、torch_npu、pybind11；运行时需找到 CANN 与 `bladert/lib` |
| `sgl-npu-mega` | 插件入口、模型、Native 与集合通信契约；平台包另含 AscendC 源码、`ascendc_ops.so`、`kernels/*.o`、`artifacts.json` | 纯 Python 构建只需 Python/setuptools；平台包另需已安装的 `bladert` 与 CANN |

两个包的交叉点固定为三处：插件 CMake 从已安装的 `bladert` 获取 `megakernelConfig.cmake`；运行时通过 BladeRT 配置 API 注入算子目录和 `.o` 映射；`ascendc_ops.so` 通过 `libbladert_builder.so` 依赖 `bladert/lib`。因此部署前执行 `eval "$(python -m bladert.env)"`，将运行时库目录加入 `LD_LIBRARY_PATH`。

### 8.4 构建与部署形态

交付顺序为 **sglang → bladert → sgl-npu-mega**。宿主提供插件契约，BladeRT 提供 CMake package 和运行库，插件最后构建并执行干净环境校验。

本仓当前不通过 Git submodule 引入第三方源码；现有算子不需要 Catlass 或 SHMEM，也不解析 `MK_CATLASS_ROOT` 或 `SHMEM_HOME_PATH`。新增依赖这些头文件的 CUBE/MIX 算子时，交付设计必须同时提供受版本管理的头文件来源和 include 解析。

| 构建形态 | 命令 | 内容与用途 |
| --- | --- | --- |
| 纯 Python wheel | `python -m pip wheel --no-deps .` | 不含 AscendC payload，仅用于不使用手写算子的开发验证；direct routing 和 pack/scatter 融合不可用 |
| 平台 wheel | `PYTHON="$PY" JOBS=32 bash scripts/build.sh -c` | 构建并打包 AscendC payload，安装 wheel，从 wheel 目录校验载荷，以及 operators、graph backend 和模型适配层的导入 |

平台构建固定 A5、`AICORE_ARCH=c310`、`BUILD_OPERATOR_EXAMPLES=OFF`，并断言 `ascendc_ops.so`、`moe_init_routing.o` 和 `pack_scatter_dsa_c8_kv.o` 等产物存在。BladeRT 运行库和 AICPU tar 来自 `bladert` wheel。

部署机保持 `MEGA_KERNEL_HOME`、`MK_SOURCE_DIR` 和算子根覆盖变量不由人工预设。启动前加载 CANN 环境和 `bladert.env`；`SGLANG_PLUGINS` 白名单包含 `npu_megakernel`。详细命令与自检见 [README](../README.zh.md)。

### 8.5 启动模式

`scripts/launch.sh` 将 Target/Draft 的实现归属和 Draft 融合方式组合为 canonical mode：

| MODE | Target | Draft | MK Draft | Fused |
| --- | --- | --- | --- | --- |
| `sglang_nospec` | SGLang | 无 | `0` | `0` |
| `sglang_spec` | SGLang | SGLang | `0` | `0` |
| `mega_nospec` | MK | 无 | `0` | `0` |
| `mega_spec_sglang_draft` | MK | SGLang | `0` | `0` |
| `mega_spec_fused_draft`（默认） | MK | MK | `1` | `1` |
| `mega_spec_no_fuse_draft` | MK | MK | `1` | `0` |

启动脚本仅接受表中的 canonical mode，其他值以 `Unknown launch mode` 报错退出。脚本默认 `SCHEDULING_MODE=static`，并设置 embedding replication、overlap plan stream 和第 8.1 节对应参数。`MAX_RUNNING_REQUESTS` 与 `CUDA_GRAPH_BS` 必须一起调整，使服务 batch 均有对应捕获配置。`--print-config` 只输出解析结果。

### 8.6 验证分层

`scripts/ci/ci.sh` 按 build、unit、operators、forward 四段组织验证，可独立执行；`ops` 组合 unit 与 operators。CPU unit gate 使用 `scripts/ci/unit_tests.py`，Native 算子和整网验证使用设备，forward 支持 synthetic 与真实权重。完整命令见 [CI 文档](ci.zh.md)。

契约守卫分为三类：AST 测试固定包依赖和宿主方法面；单元测试固定门禁、路由、张量地址、预热和 Draft 行为；构建后干净环境校验固定 wheel 内容。设备侧整网与 e2e 验证覆盖实际服务路径。

## 9. 保留扩展点与兼容性约束

以下边界属于当前设计的一部分，扩展时保持其前提：

- **`capture_inputs` 扩展点**：graph backend 接受显式 capture batch；当前宿主路径使用 capture hooks 提供真实 batch。
- **Captured launch**：BladeRT 保留 `record_captured_launch`，服务路径没有调用方，Session 构建仍拒绝 `provider == "captured"`。启用前需定义 8 字节槽中的长度、标志和张量指针分类及重定位规则。
- **Paged Draft KV**：`draft_kv_ring` 仍是预留能力，PD readiness 当前要求其未启用。
- **权重预处理顺序**：`mark_host_owned_storages` 必须先于可能释放原始 KV-B 的 `preprocess_weights()`，防止宿主共享权重被 `resize_(0)`。
- **在线权重更新**：runtime 派生权重不随宿主原地更新自动刷新，当前安装后拒绝该能力。
- **旧载荷名称**：`blockrt_ops.so` 仅作为兼容别名，新的构建和校验以 `ascendc_ops.so` 为准。

## 附录：关键实现索引

| 主题 | 实现位置 |
| --- | --- |
| 插件注册与支持表 | `pyproject.toml`、`sgl_npu_mega/__init__.py`、`integration/supported_models.py` |
| 宿主 NPU 契约 | `sglang/python/sglang/kernels/plugin_kernels/npu/spec.py`、`sglang/python/sglang/srt/kernel_plugins/npu/` |
| 安装、门禁与路由 | `integration/binding.py`、`policy.py`、`routing.py`、`arg_gate.py` |
| 图捕获、回放与输出 | `integration/graph_backend.py`、`tensor_bind.py` |
| Draft 与 PD | `integration/draft.py`、`pd_decode.py` |
| Profile 与图登记 | `integration/profile_follow.py`、`graph_registry.py` |
| GLM 模型接入 | `models/glm52/{spec,build,adapter,sglang_bridge,model_args,target_metadata}.py` |
| 通用层与算子 | `layers/`、`operators/{native,ascendc,collectives}/`、`parallel.py` |
| BladeRT 单图运行时 | `Blade-private/bladert/graph/{capture,compile,ops,cache,native}` |
| 构建、启动与验证 | `scripts/build.sh`、`scripts/launch.sh`、`scripts/ci/ci.sh`、`tests/unit/` |
