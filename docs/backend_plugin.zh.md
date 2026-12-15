# blockrt 图捕获/重放 backend 化 + 单算子混图混跑设计

本文是 MegaKernel（`blade`）与 SGLang NPU 宿主之间的图捕获、重放与混图设计。§1–§6 是当前设计，§7 是可选扩展。

与宿主对接的包结构与安装点见 [megakernel-plugin-design.md](megakernel-plugin-design.zh.md) §2 / §3；出包、环境变量与加载约定见 [packaging_and_wheel_build.md](packaging_and_wheel_build.zh.md)。

## 1. 设计决策

SGLang 管理 runner 和原生 NPU graph。`install_npu_megakernel()` 安装模型绑定，SGLang 在解析图 backend 时通过 `Binding.graph_backend()` 取得 `MegaGraphBackend`。插件继承 `NPUCudaGraphBackend` 的 `can_run`，重写 `capture_one`、`replay` 和 `cleanup`（§6）。

| 编号 | 决策 | 实现 |
| --- | --- | --- |
| D1 | SGLang 管理图 bucket 和录制时机。backend 按 `ShapeKey` 分开保存原生图和 MK Session。 | `MegaGraphBackend`（§6） |
| D2 | 启用 MegaKernel 的 NPU runner 通过已安装的 binding 选择 backend。 | 开启 memory saver 或 runner 类型不受支持时，`Binding.graph_backend()` 返回 `None`，SGLang 使用原生 backend。 |
| D3 | 每张 Session 录制一个模型执行区域，可以是 target decode 或 verify、融合 draft 后缀，或单步 draft。 | 模型 bridge 提供录制函数。该区域的 `mk_*` 与注册进 `TORCH_CAPTURE` 的原生算子进入同一张 Session（§5）。 |
| D4 | SGLang 录制原生 NPU graph 供回退使用。 | 当前 runner 调用 `capture_one()` 时未显式传入录制输入。插件从原生录图获取 batch，再决定是否录 MK Session（§6.3）。 |

## 2. 分层：blade 被动库 / 引擎 backend 持图

单张图归 blade，多张图归 backend，控制权在推理引擎。现行代码按此实现。

| 层 | 职责 | 不该有的东西 | 现行落点 |
| --- | --- | --- | --- |
| blade（被动库） | 图 IR、构图、融合、执行、单张 `GraphUnit` 的 replay / update | 多图容器、FIFO、pin、bucket、捕获时机、`ShapeKey` | `blade/graph/compile/graph_unit.py`：`GraphUnit` 只持 `replay` / `outputs` / `update` / `runtime`（多段时加 `segment_runtimes`），docstring 写明「不保持缓存、不选 batch、不淘汰」；`capture_units(record, build, outputs=, update=, replay=, capture_cls=)` 不算键、不插表 |
| 引擎 backend | Session 所有权、生命周期、选图与回退 | 模型专用的张量布局与录制 | `MegaGraphBackend` 按 `ShapeKey` 保存 `_sessions`、`_short_sessions` 和 `_step_sessions`。 |
| 模型 bridge | 模型布局检查、录图输入与回放输出 | 调度与 Session 所有权 | backend 调用 bridge 的 `supports_batch_layout`, `can_use_short_context`、`stage_capture_batch`、`make_capture_recorder` 和 `replay`。 |

`update` 由调用方注入：target 用 `bind_captured_update`（`FieldBinder` 把本步张量拷进捕获时的 buffer），MTP 用 staging 的 `sync_inputs`。blade 不接收 batch 语义，也不自己决定生命周期。`Glm52MegaKernel.build_graph_for` 的 docstring 写明「调用方持有 units，这里没有 shape→graph 表」。

`MegaGraphBackend` 持有服务路径的 Session 表。`Glm52MegaKernel` 构建单张图并将其返回给调用方。

## 3. 混图策略

组图方式见 §5，调用时序见 §6.4。

一个 decode step、一个 `shape_key`，同一次 forward 只重放一种图。

- 路由给出 Session：重放这张 Session。进图的是模型内的 `mk_*` 和注册进 `TORCH_CAPTURE` 的 native 算子。这次重放不调用 `torch.npu.graph`，也不把 Session 套进 NPU graph。
- 路由给出 HOST：重放同一 `shape_key` 上留下的整张 NPU graph。不建 Session 的 shape 只有这一张。

**准入是三态路由，不是布尔校验。** target 走 `Binding.target_route(batch, *, generic_ready, short_ready, capture=False)`，返回 `TargetRoute`：

| 路由 | 条件 |
|---|---|
| `HOST` | 非 decode / target_verify；`supports_batch_layout` 或 `window_fits` 不满足；带 `input_embeds`；非 capture 时非 greedy；`out_cache_loc` 宽度与 `input_ids` 不符 |
| `GENERIC` | 上述都通过，且该 `shape_key` 在 `_sessions` 里已有 Session |
| `SHORT` | `GENERIC` 通过，加 `is_target_verify()`、`rows == batch_size * (steps + 1)`、`bridge.short_verify`、capture 或 `max(seq_lens_cpu) + steps + 1 <= bridge.index_topk`，且该 key 在 `_short_sessions` 里已有 Session |

`routing.py` 负责 TP 一致性。`agree_target_route` 对本地路由做 MIN（`HOST < GENERIC < SHORT`），`all_admit` 在全体 rank 接受时通过。运行时，纯 TP 默认使用 `replicated`，直接采用本地判定。在 `auto` 下，target 或融合 draft 若能根据各 rank 相同的输入得出拒绝结论，可以跳过投票。分步 draft 在 `auto` 和 `always` 下投票。PD Decode 强制使用 `always`。录图时，backend 在记录 MK 图前先对路由达成一致。借用 KV 和 Session 就绪分别投票（§6.3）。

`shape_key` 不含 greedy、embedding、proxy，也不含 draft 的 scheduler batch，所以捕获通过之后重放仍可能落到 `HOST`。因此只要这次捕获建了 Session，就同时保留父类 `capture_one` 留下的 NPU graph，不把它盖掉。Session 与 NPU graph 分开保存，同一次 forward 只重放一种。

**进图的是显式注册的算子。** `open_native_capture()` 建 `MegaCapture(native_ops=TORCH_CAPTURE)`，`CaptureAux`（`TorchDispatchMode`）在 dispatch 层为注册过的 Torch overload 记节点；`mk_*` 走自己的 `KernelBundle`，节点经 `addOpWithShapeInfer` 进 `GraphBuilder`。没有注册的设备 launch 不进图，留在图外按原函数执行；没有 launch 观察层，`record_captured_launch` 没有调用方，`Session::build()` 遇到 `provider == "captured"` 直接抛错。「任意原生 launch 自动入图」是可选扩展，见 §7。

`CaptureMode` 的 `DAG` / `EAGER` 两个成员记录行为完全相同，枚举用于 dump 区分。嵌套捕获只改当前捕获，不新开节点列表。重放是一次 `Session.run`。

**三张 Session 表。** `_sessions`（generic）、`_short_sessions`（短上下文 target verify 和融合 draft）、`_step_sessions`（分步 draft）；另有 `_output_copies` 做输出双缓冲。`cleanup` 关掉三张表里的每个 unit 并清 `_output_copies`。

**Draft 执行路径**

- **融合 draft（`draft_mode == "fused"`）。** `can_run_graph()` 包装器保存实际 `ForwardBatch`，并返回宿主的图可用性判定。进图前，`begin_draft_round()` 检查 draft 输入，PD Decode 下还会校验 handoff generation。它按实际 batch 大小和图变体选择 Session，再应用 TP 准入策略。`MegaGraphBackend.replay()` 消费选图结果，核对 backend、`ShapeKey` 和实际 batch 大小。匹配时回放融合后缀，缺少匹配时回放原生图。宿主判定本轮走 eager 时，执行原生 draft 循环。
- **分步 draft（`draft_mode == "stepwise"`）。** `can_run_graph()` 包装器先用 `draft._can_run_stepwise_draft()` 判断准入，再从 `_step_sessions` 查找精确匹配的单步图。MK 接管时，包装器返回 `False`，SGLang 进入 Python `draft_forward()` 循环。`_install_forward_dispatch()` 把该循环中的模型 forward 转到 `execute_draft_step()`。插件将返回的 hidden states 交给模型的 logits processor，再由 SGLang 采样。MK 未接管时，包装器返回宿主原有的图可用性判定，由 SGLang 选择原生图或 eager。

PD decode 下，两种 draft 模式都要求每条请求的 KV 交接代次与当前回撤次数一致。分步选图早于 `begin_draft_round()`，因此 worker 仅在当前 `draft()` 调用期间提供请求列表。若交接记录缺失或过期，该 rank 在写 KV 前投反对票，全组回退。

target 与 draft 分开，每个通过路由的 `shape_key` 各有一张 Session，不因为同一个 role 已经捕获过就省掉。模型前的 `build_batch_info`、模型后的组装输出是主机步骤，留在 `Session.run` 的前后，不产生 OpNode。从设备读回标量会结束当前节点组；`capture_units` 把一次捕获切成多段时，`MegaGraphBackend._session_or_none` 要求 `len(capture.segments()) <= 1` 且 `not capture.rejected`，否则关掉全部 runtime、不写表，这个 `shape_key` 重放已经留下的整张 NPU graph。blade 的 `capture_units` 本身支持多段加主机步骤按序重放（`segment_runtimes`、`replay_all`），服务路径当前不用。

---

## 4. 两个设计点的结论

### 设计点：整图由 `MegaGraphBackend` 记录

**整 step 图由 `MegaGraphBackend.capture_one` 记录。** 整图走 `open_native_capture()` → `capture_units` → `GraphUnit`（§3、§5）。

### 设计点：图缓存只有 backend 一层

**结论：唯一的图缓存是 `MegaGraphBackend` 的三张 Session 表，blade 不持有任何跨 step 的图表。** `Glm52MegaKernel` 只提供 `capture_target_graph` / `build_graph_for` / `replay_unit`（离线调用方自己持有 unit），没有 shape→图 表。`blade/graph/compile/graph_unit.py` 的 docstring 写明它「不保持缓存、不选 batch、不淘汰」。

依赖方向是单向的：backend 持图、管生命周期，调 blade 构图与执行；blade 是被调用的库。跨引擎复用的是单张图的捕获、执行和 `update`，不是多图容器；各引擎的 backend 持有自己的表，用各自的键（§7）。

## 5. 现行组图

当前 runner 传入 `capture_inputs=None`。`capture_one()` 先调用父类录制原生 NPU graph，同时获取录制 batch，再汇总 MK 录图路由。通过准入的变体进入 `_capture_session()`，在发布前完成 TP 准入和预热（§6.3）。

算子对象的定位不经环境变量：载荷根由 `blade.graph.constants.set_operator_home()` 给出，`artifacts.declare()` 的名字→绝对 `.o` 绑定经 `SessionDesc.declaredObjects` 传给 C++ planner，每次构图读取。

| 调用 | 捕获时 | 进图方式 |
| --- | --- | --- |
| `mk_*` 算子（带 `KernelBundle`） | 只记录，不跑 kernel | `addOpWithShapeInfer` 进 `GraphBuilder` |
| 注册进 `TORCH_CAPTURE` 的 native 算子 | `CaptureAux` 在 dispatch 层记节点 | 与 `mk_*` 进同一张 Session |
| 未注册的设备 launch | 照常执行 | 不进图，留在图外按原函数执行 |
| view / 原地写 | 由各算子 wrapper 在 `record` 里处理 | 记别名或写回原存储，不切图 |
| 拼 batch、`mark_complete`、组装 `LogitsProcessorOutput` | 照常执行 | 不产生 OpNode；replay 时仍在 `Session.run` 前后按原顺序调用 |
| `.item()` 以及用这个值选择后面的 Python | 真实执行 | `note_scalar_read` 结束当前节点组；多段时这张 Session 不发布，重放 NPU graph |

## 6. 插件 backend 接入 SGLang

本节宿主调用点以 [SGLang PR #51708 的 `5c288ead`](https://github.com/sgl-project/sglang/tree/5c288ead9a61713505afbe60ec316214dde0a062) 为准。

### 6.1 安装

1. 权重和 KV 池就绪后，`ModelRunner.init_attention_backends()` 调用 `install_npu_megakernel()`。启用了 MegaKernel 的 NPU runner 才进入 `install_megakernels()`。
2. `install_megakernels()` 查找模型架构对应的 spec，校验 role 与 runner 是否匹配，再调用 `spec.prepare(resources, cfg)`。它在 TP 组内汇总准备结果和签名。遇到 decline 时保留宿主路径，预检异常或签名不一致时抛出错误。TP 同意后，binding 构建模型 runtime，并校验宿主权重存储。
3. NPU runner 有 binding 时，`resolve_decode_backend()` 调用 `Binding.graph_backend(runner, enable_memory_saver)`。该方法返回 `None` 时，SGLang 构建 `NPUCudaGraphBackend`。
4. 对 NextN，`Binding.graph_backend()` 在 worker 接入该 binding 时安装 `NpuEagleDraftRuntime`。在 PD Decode 上创建 runtime 还会注册 transfer commit 的 AFTER hook。EAGLE draft runner 在录图前调用 `bind_draft_graphs()`。

### 6.2 选图与回放

| 方法 | 职责 |
| --- | --- |
| `capture_one()` | 保留原生 NPU graph。Target 调用 `Binding.target_route(..., capture=True)`，draft 由 bridge 判断支持的变体。backend 在 TP 组内汇总路由后录制对应的 MK 图。 |
| `can_run()` | 沿用父类实现，检查 `_graphs` 中是否有对应 `ShapeKey` 的原生图。 |
| `replay()` | Target 用实际 batch 和已有 Session 表选图。融合 draft 消费 `begin_draft_round()` 的选图结果。未命中时交给父类回放。 |
| `get_draft_step_graph()` 和 `execute_draft_step()` | 每轮选择一张单步 Session，再在每个被接管的模型 forward 中回放。Draft bridge 返回供下一步使用的 hidden states。 |
| `cleanup()` | 关闭三张 Session 表里的图，清理输出缓冲，再调用父类清理。 |

Target 和融合 draft 都由图 runner 调用 `MegaGraphBackend.replay()`。分步 draft 则由 Python 循环通过包装后的模型 forward 调用 `execute_draft_step()`。各 MK 路径都由模型 bridge 准备输入，调用 `unit.update()` 和 `unit.replay()`，再组装 SGLang 需要的返回值。MK 启动回放后的异常会向上传递。

### 6.3 录图与预热

| 阶段 | 当前行为 |
| --- | --- |
| 原生录图 | 父类先执行两次 warmup forward，若 runner 提供 `post_warmup_hook`，每次预热后都会调用，再录制原生 NPU graph。两个 runner 都传入 `capture_inputs=None`。插件临时注册 target head hook 或 draft tail hook，获取录制 batch。 |
| MK 录图 | 对通过准入的变体，bridge 的 `stage_capture_batch()` 用借用的 KV 页准备独立 batch。`make_capture_recorder()` 提供模型录制函数，`_capture_unit()` 在 `open_native_capture()` 内调用它。录制被拒绝或切成多段时，丢弃该图。 |
| MK 预热与发布 | 全体 rank 准入后，静态调度的 Session 执行 `warmup_static()`。可选回放预热在发布前使用借用的 KV，归还页面前需同步。预热失败时关闭该 unit 并抛出异常。 |

### 6.4 调用时序

```mermaid
sequenceDiagram
    participant R as SGLang 图 runner
    participant W as EAGLE draft worker
    participant B as MegaGraphBackend
    participant M as 模型 bridge

    R->>B: Binding.graph_backend 提供 backend
    R->>B: capture_one
    B->>B: 父类预热并录制原生图
    opt MK 录图路由通过
        B->>M: stage_capture_batch 和 make_capture_recorder
        B->>B: 录图，检查 TP 就绪状态，按配置预热
        B->>B: 发布 Session
    end

    alt Target 图回放
        R->>B: replay
        B->>B: 选择 target Session 或原生图
    else 融合 draft 图回放
        W->>R: can_run_graph 保存实际 batch
        W->>W: begin_draft_round 尝试选 Session
        W->>R: execute
        R->>B: replay 消费选图结果
    else 分步 MK draft
        W->>R: can_run_graph 选择单步 Session
        loop 宿主 draft_forward 的模型执行步骤
            W->>B: execute_draft_step
        end
    end
```

## 7. 可选扩展（当前阶段不做）

当前阶段以代码为准：只有注册进 `TORCH_CAPTURE` 的算子入图，其余设备 launch 留在图外按原函数执行。下面这些是**可选扩展**，不是当前设计目标；跨引擎扩展的设计分析见 §7.1。

| 扩展 | 当前阶段 | 启用前提 | 代价 |
|---|---|---|---|
| 原生 launch 自动入图（§3、§5 描述的默认 wrapper） | 不做。`sgl_npu_mega/operators/native` 的 31 个算子经 `_helpers.register(...)` 注册到 `TORCH_CAPTURE`，`CaptureAux` 在 dispatch 层记节点；未注册的 launch 不进图 | 重建 launch 观察层：`libmk_capture` host hook、native function-info 表，让 `CaptureMode` 的 `DAG` / `EAGER` 重新区分「只记录」与「记录并 launch」，并移除 `Session::build()` 对 `provider == "captured"` 的守卫 | 多一层隐式依赖：未注册算子是否进图取决于观察层覆盖率，边界不再由算子清单决定；`record_captured_launch` 与 C++ `provider == "captured"` 分支会重新有生产者，本节第二条的 8 字节槽问题随之变成可达，必须先给出槽分类规则 |
| captured launch 的参数包槽重定位（§3、layered-design §0.4.7） | 不做，**当前场景不支持**：`node.provider = "captured"` 只在 `record_captured_launch`（`dag.py:365`）里设置，而它没有任何调用方；`Session::build()` 遇到 `provider == "captured"` 直接抛错（`session.cpp:656-665`）；builder 的 captured 分支与 `bindCapturedIo` 没有测试覆盖 | 移除 `Session::build()` 的守卫，并给出槽分类规则：哪些 8 字节槽是长度 / 标志、哪些是张量指针，未匹配的指针槽要重定位还是拒绝 | `bindCapturedIo` 现在只改写 placeholder 与已匹配槽，其余 8 字节保持捕获时的字节；未认出来的指针槽会在 replay 时继续用捕获地址，KV 池换存储后静默读错 |

---

### 7.1 多引擎扩展：支持 vLLM 时要重写多少

**结论：要再写一份 backend，但只是薄适配层（生命周期胶水，量级数百行）；捕获、构图、融合、重放核心全部复用。前提是 §2 的分层严格执行。**

公共部分的实现位置归一到 blade，它是两个引擎共享代码的自然归宿；但要把两个容易混淆的维度分开：

| 维度 | 归属 | 说明 |
| --- | --- | --- |
| 实现位置（代码在哪） | blade 仓库 | 图 IR、Session、单张 `GraphUnit` 的 replay / update。不含多图容器、FIFO、pin、预热循环 |
| 控制权（谁来驱动） | 推理引擎侧 backend | 什么时候捕获 / 重放 / 淘汰、用什么键、怎么 fallback，全由 SGLang / vLLM 的 backend 决定；状态（缓存实例）也由 backend 持有 |

这与「全由 blade 管理」不矛盾，判别标准是控制流方向：全 blade 管理是主动拥有者（吸收 runner 语义、自己决定生命周期）；归一到 blade 的库是被动提供者，只暴露单张图的捕获、执行和 `update`，多图的表由各引擎 backend 自己持有，不实例化 blade 的淘汰策略。

引擎无关核（一次实现、两引擎复用）：

| 组件 | 位置 | 为什么引擎无关 |
| --- | --- | --- |
| 捕获引擎 | `blade/graph/capture/dag.py` `MegaCapture` | 只认 torch op 与 contextvars，不感知引擎 |
| 节点 → Session 构建 | `blade/graph/compile/runtime.py` `MegakernelRuntime.build` | 输入是 OpNode 列表，与引擎无关 |
| 单算子进 Session | `mk_*` 的 `KernelBundle`，以及注册进 `TORCH_CAPTURE` 的 native 算子（§3） | 都经 `addOpWithShapeInfer` 进同一个 `GraphBuilder` |
| 重放原语 | `run_with_static_tuning` / `run` | 裸张量 + 固定 buffer |
| 单张图的地址更新 | `GraphUnit.update`（target 由 `bind_captured_update` 注入，MTP 由 staging 的 `sync_inputs` 注入） | 绑定表是参数，不感知 batch 语义；预热循环不在 blade |

必须按引擎重写（薄适配层）：

| 组件 | SGLang 侧 | vLLM 侧 |
| --- | --- | --- |
| 图生命周期接口 | `BaseCudaGraphBackend`（`capture_one` / `can_run` / `replay`） | vLLM 的 CUDAGraphRunner / compilation 接口 |
| shape / batch 键 | `ShapeKey` ← `ForwardBatchInfo` | vLLM batch metadata → 自己的键 |
| 捕获触发点 | runner 遍历 `capture_bs` | vLLM 的 capture_one_batch_size 流程 |
| KV / 输入绑定 | SGLang KV 布局、slot 分配 | vLLM KV 布局 |
| eager fallback | runner 的 `can_run` → eager | vLLM 的等价路径 |

对当前设计的反推：

1. 多图容器不进 blade：多图的表和键都在引擎 backend；blade 不接收 batch / seq / mask。
2. 模型层只暴露「裸张量 + 绑定表」：`Glm52MegaKernel` 提供 `capture_target_graph` / `build_graph_for` / `replay_unit`，batch → 裸张量的翻译由各引擎自己做。
3. 「全由 blade 管理」不成立：那个方案把 runner 语义吸收进 blade，支持 vLLM 时要在 blade 内部平行维护两套 runner 语义；backend 方案把引擎差异留在引擎侧，多引擎成本 = 每引擎一份薄适配层。
