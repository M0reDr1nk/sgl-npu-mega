# blockrt 图捕获/重放 backend 化 + 单算子混图混跑设计

本文是 MegaKernel（`bladert`）与 SGLang NPU 宿主之间的图捕获、重放与混图设计。§1–§6 是当前设计，§7 是可选扩展。

与宿主对接的包结构与安装点见 [megakernel-plugin-integration.md](megakernel-plugin-integration.zh.md) §2 / §3。

## 1. 设计决策

SGLang 持有 runner 和各个 shape 桶。`Binding.graph_backend()` 返回继承自 `NPUCudaGraphBackend` 的 `MegaGraphBackend`。插件将原生图可用性检查交给宿主，并可将捕获、回放和清理交给模型策略。

只有一条路径：`capture_one` 先录父类的整张 NPU graph，再按路由决定是否记录 Session（§3、§5）。

| 编号 | 决策 | 落点 |
| --- | --- | --- |
| D1 | SGLang runner 持有 bucket 和 `_graphs`，插件的 `capture_one` 录 MK 整 step。 | `MegaGraphBackend`（§6） |
| D2 | 不改 `resolve_decode_backend` 的源码，也不注册 AROUND 钩子：NPU 且插件启用时返回插件 backend，否则调用原函数。 | `install_npu_megakernel` 装出 `runner.npu_binding`，`resolve_decode_backend` 调 `npu_binding.graph_backend()`；memory saver 打开或 runner 类型不符时返回 `None` |
| D3 | 每个 Blade 计算 Session 记录模型的 `mk_*` 算子和已注册的原生算子。入口元数据可由独立的准备图生成。 | 见 §3、§5。 |
| D4 | 没有 backend 名字开关这一层，宿主不关 capture。 | 宿主 `init_cuda_graphs` |

对于同一 `shape_key`，runner 可同时保存宿主图和 Blade Session。每次 forward 选择其中一个执行模型计算。没有可用的 Session 时，仍可使用宿主图。

这一步内部怎么组图，策略在 §3，图示和伪代码在 §5。

## 2. 分层：BladeRT 被动库 / 引擎 backend 持图

单张图归 BladeRT，多张图归 backend，控制权在推理引擎。现行代码按此实现。

| 层 | 职责 | 不该有的东西 | 现行落点 |
| --- | --- | --- | --- |
| BladeRT（被动库） | 图 IR、构图、融合、执行、单张 `GraphUnit` 的 replay / update | 多图容器、FIFO、pin、bucket、捕获时机、`ShapeKey` | `bladert/graph/compile/graph_unit.py`：`GraphUnit` 只持 `replay` / `outputs` / `update` / `runtime`（多段时加 `segment_runtimes`），docstring 写明「不保持缓存、不选 batch、不淘汰」；`capture_units(record, build, outputs=, update=, replay=, capture_cls=)` 不算键、不插表 |
| 引擎 backend（薄） | 图的所有权、生命周期、shape 键、通过模型 bridge 转换 batch、fallback | 任何构图 / 融合 / 执行逻辑 | `MegaGraphBackend` 持 `_sessions` / `_short_sessions` / `_step_sessions` 三张表与 `_output_copies`，键是 runner 的 `ShapeKey`，`cleanup` 逐个 `_close_unit` |

`update` 由调用方注入：target 用 `bind_captured_update`（`FieldBinder` 把本步张量拷进捕获时的 buffer），MTP 用 staging 的 `sync_inputs`。BladeRT 不接收 batch 语义，也不自己决定生命周期。`Glm52MegaKernel.build_graph_for` 的 docstring 写明「调用方持有 units，这里没有 shape→graph 表」。

多图容器在 backend：插件侧没有 shape→图缓存，`Glm52MegaKernel` 不持有图表。BladeRT 仓的 `bladert/graph/cache/model.py`（`ModelCache` / `GraphCacheKey`）不参与任何构图路径。

## 3. 混图策略

本节是现行策略，捕获和 replay 的图示、伪代码在 §5。

同一次 forward 可以先准备元数据，再为当前 `shape_key` 执行一次模型计算。

- 走 MK 路径时，GLM-5.3-Flash 可以用小型入口准备图 `torch.npu.NPUGraph` 刷新 Target 元数据或准备融合 Draft 输入。这些图填充固定缓冲区。随后 Blade 单独执行 Target 的 `GraphUnit` 或 Draft 的 `StaticSession`。计算 Session 绝不嵌套在 `NPUGraph` 中。入口图无法复用时，仍可用 eager 方式准备输入。
- 走 HOST 路径时，SGLang 回放 `_graphs[shape_key]` 中完整的原生模型图。

通用 Target 路由选择 `HOST`、`GENERIC` 或 `SHORT`，详见[集成指南](megakernel-plugin-integration.zh.md) §5.2。

GLM-5.3-Flash 在集体回放前校验本地绑定和输入。`auto` 和 `always` 模式通过一次 CPU MIN 投票决定 `FATAL`（地址变化）、`DECLINE`（回退原生）或 `READY`（执行 Blade）。分步 Draft 每轮投票一次。默认的 `replicated` 模式假设各 rank 决策一致，跳过回放投票。捕获结果仍需 TP 一致同意才能发布。

GLM-5.3-Flash Verify 在包括 BS1 在内的所有批量下，都使用设备端的 `vb.active` 掩码更新 KPool 尾部的键和分数。未激活的行保留共享池中的原值。回放时无需将激活标志读回主机，捕获时使用的占位槽也不会导致跳过静态调优。

**进图的是显式注册的算子。** `open_native_capture()` 建 `MegaCapture(native_ops=TORCH_CAPTURE)`，`CaptureAux`（`TorchDispatchMode`）在 dispatch 层为注册过的 Torch overload 记节点；`mk_*` 走自己的 `KernelBundle`，节点经 `addOpWithShapeInfer` 进 `GraphBuilder`。没有注册的设备 launch 不进图，留在图外按原函数执行；没有 launch 观察层，`record_captured_launch` 没有调用方，`Session::build()` 遇到 `provider == "captured"` 直接抛错。「任意原生 launch 自动入图」是可选扩展，见 §7。

`CaptureMode` 的 `DAG` / `EAGER` 两个成员记录行为完全相同，枚举用于 dump 区分。嵌套捕获只改当前捕获，不新开节点列表。重放是一次 `Session.run`。

**三张 Session 表**——`_sessions` / `_short_sessions` / `_step_sessions`，另有 `_output_copies` 做输出双缓冲；`cleanup` 关掉每个 unit 并清 copies。见 [megakernel-plugin-integration.md](megakernel-plugin-integration.zh.md) §5.1 / §6.3。

**Draft 有两条路径**（[megakernel-plugin-integration.md](megakernel-plugin-integration.zh.md) §5.4 / §5.5）。融合 Draft 在 `begin_draft_round()` 中选择 Session，由 `MegaGraphBackend.replay()` 回放。分步 Draft 在 `_prepare_stepwise()` 中每轮选择一次 Session，由宿主驱动循环和采样。实际 batch 大小没有匹配的 Session 时，两条路径均沿用原生执行。

target 与 draft 分开，每个通过路由的 `shape_key` 各有一张 Session，不因为同一个 role 已经捕获过就省掉。模型前的 `build_batch_info`、模型后的组装输出是主机步骤，留在 `Session.run` 的前后，不产生 OpNode。从设备读回标量会结束当前节点组；`capture_units` 把一次捕获切成多段时，`MegaGraphBackend._session_or_none` 要求 `len(capture.segments()) <= 1` 且 `not capture.rejected`，否则关掉全部 runtime、不写表，这个 `shape_key` 重放已经留下的整张 NPU graph。BladeRT 的 `capture_units` 本身支持多段加主机步骤按序重放（`segment_runtimes`、`replay_all`），服务路径当前不用。

---

## 4. 两个设计点的结论

两点在上文已经成立：整 step 图由 `MegaGraphBackend.capture_one` 经 `open_native_capture()` → `capture_units` → `GraphUnit` 记录（§3、§5）；唯一的图缓存是 backend 的三张 Session 表，BladeRT 不持有跨 step 的表（§2）。依赖方向是单向的——backend 持图并管生命周期，调用 BladeRT 构图与执行；跨引擎复用的是单张图的捕获、执行与 `update`，而不是多图容器，每个引擎的 backend 各持自己的表和自己的键（§7）。

## 5. 现行组图

当 `capture_inputs=None` 时，`capture_one` 先捕获原生图，通过钩子取得 batch。各 rank 通过 `agree_target_route` 确定路由。对准入的 shape，`_capture_session` 逐个录制变体，在预热和发布前检查 `all_admit`。路由为 `HOST` 时只保留原生图。

算子对象的定位不经环境变量：载荷根由 `bladert.graph.constants.set_operator_home()` 给出，`artifacts.declare()` 的名字→绝对 `.o` 绑定经 `SessionDesc.declaredObjects` 传给 C++ planner，每次构图读取。

| 调用 | 捕获时 | 进图方式 |
| --- | --- | --- |
| `mk_*` 算子（带 `KernelBundle`） | 只记录，不跑 kernel | `addOpWithShapeInfer` 进 `GraphBuilder` |
| 注册进 `TORCH_CAPTURE` 的 native 算子 | `CaptureAux` 在 dispatch 层记节点 | 与 `mk_*` 进同一张 Session |
| 未注册的设备 launch | 照常执行 | 不进图，留在图外按原函数执行 |
| view / 原地写 | 由各算子 wrapper 在 `record` 里处理 | 记别名或写回原存储，不切图 |
| 拼 batch、`mark_complete`、组装 `LogitsProcessorOutput` | 照常执行 | 不产生 OpNode；replay 时仍在 `Session.run` 前后按原顺序调用 |
| `.item()` 以及用这个值选择后面的 Python | 真实执行 | `note_scalar_read` 结束当前节点组；多段时这张 Session 不发布，重放 NPU graph |

## 6. 插件 backend 接入 SGLang

组图方式是 §3。本节只写这张 Session 怎么接到 SGLang 的 decode 图 runner。挂载点以 [megakernel-plugin-integration.md](megakernel-plugin-integration.zh.md) §2.2 / §4 为准，方法是否还能用父类实现，按 `NPUCudaGraphBackend` 的现有代码核对。

### 6.1 SGLang 侧已经定下的挂载

宿主管理 bucket 和捕获循环，原生图保存在 `_graphs` 中。`install_npu_megakernel` 调用 `install_megakernels` 安装 binding。任一 rank 拒绝或报错时不安装。`resolve_decode_backend` 调用 `Binding.graph_backend()`，后者还会为 NextN 安装 `NpuEagleDraftRuntime`。见 [megakernel-plugin-integration.md](megakernel-plugin-integration.zh.md) §3.3 / §3.4 / §4.3。

插件类是 `sgl_npu_mega.integration.graph_backend.MegaGraphBackend`，继承 `NPUCudaGraphBackend`。父类 `capture_one` 里的 `_native_compiler` 分支没有调用方，插件不接它。

### 6.2 哪些方法必须换掉

父类 `replay`（`npu_cudagraph_backend.py:486`）对 `_graphs[shape_key]` 调用 `.replay()`；没有 `_native_compiler` 时这个对象是 `torch.npu.NPUGraph`。`_graphs[shape_key]` 保持这张 NPU graph，Session 另存。沿用父类 `replay` 只会重放 NPU graph，不会跑 `Session.run`。

父类 `replay` 在非 DSA 模型上会调用 `replay_with_input_update`（同文件 577 行），用 `NPUGraph.update(cpu_update_input=...)` 重绑 `seq_lens`。MK 的图不走这个接口：`_replay_target` 先按本步 batch 重建 step，再 `unit.update(info, ids, positions)` 写入捕获时的 buffer，然后 `unit.replay()`。draft 的参数是 suffix 或单步那组输入，不是 `cpu_update_input`。

`can_run` 由宿主判断原生图是否可用。即使 Session 拒绝准入，符合条件的 batch 仍可使用原生图。

`capture_one`（父类，418 行）先做两次 warmup，然后用 `torch.npu.graph` 把 `forward_fn()` 录进去。插件每次都调用它，把 NPU graph 留在 `_graphs[shape_key]`；`capture_inputs` 为 `None` 时用 `capture_head_hooks` / `capture_tail_hooks` 记住这次 batch。路由给出 Session 时再记一张，与 NPU graph 分开保存，不覆盖 `_graphs[shape_key]`。父类录的是 SGLang 模型 forward，不会进入 `Glm52MegaKernel.forward`。

| 方法 | 插件 |
| --- | --- |
| `capture_one` | 保留原生图。Target 调用 `target_route`，Draft 检查 `supports_batch_layout`，再通过 `agree_target_route` 决定是否录制 Session。Verify 和融合 Draft 可另录短上下文变体。 |
| `replay` | Target 调用 `target_route` 选择 Session。融合 Draft 核对已选 backend、shape key 和实际 batch 大小。两者在没有匹配 Session 时调用父类回放。 |
| `can_run` | 由宿主判断原生图是否可用，回放时选择模型计算路径。 |
| `get_draft_graph` / `_replay_fused_draft` | 按 `ShapeKey` 从 `_sessions` 或 `_short_sessions` 取 Session，融合回放整轮并返回 draft token。 |
| `get_draft_step_graph` / `execute_draft_step` | 分步 draft：从 `_step_sessions` 取单步 Session，重放后返回 `final_hidden_states` |
| `cleanup` | 重写。关掉三张表里的每个 unit（多段图关掉 `segment_runtimes` 里的其余 Session），清 `_output_copies`，再调父类 |

两个 runner 都向 `capture_one` 传入 `capture_inputs=None`。Target 和融合 Draft 通过 `backend.replay(shape_key, forward_batch)` 进入。分步 Draft 在宿主循环中由 `draft._run_step()` 调用 `execute_draft_step()`。三条路径共用 `_replay_session()`，由 `ModelBridge.replay()` 负责输入准备和输出处理（§3）。

### 6.3 warmup 与 capture

父类 `capture_one` 预热并捕获原生图。对每个准入的 shape，`_capture_session` 在静态调度下调用 `warmup_static()`，默认在发布前用临时 KV 页回放一次 Session。随后 `_prewarm_serving_staging` 预热服务阶段的输入准备逻辑。

| 阶段 | 调用次数 | 捕获模式 | 产出 |
| --- | --- | --- | --- |
| warmup | 两次，由父类 `capture_one` 做 | 关闭。算子真实执行，不记 `OpNode` | 无 Session。同时录下一张 NPU graph |
| 记录 | 宿主 `forward_fn` 在 `MegaCapture` 外；`_capture_unit` 用 `open_native_capture()` 只包住模型 build（`capture_target_graph` / `capture_suffix_graph` / `capture_step_graph`） | `CaptureMode` 的 `DAG` / `EAGER` 记录行为相同 | `GraphUnit` 与 NPU graph 分开保存。多段或 `rejected` 则 `_close_unit`，不写表 |
| 发布 | 一次 `all_admit(unit is not None)` | 无 | 全部 rank 通过才写 `_sessions` / `_short_sessions` / `_step_sessions`；任一 rank 拒绝则所有 rank 丢弃（含旧 entry） |
| replay | 不调用 `run_once` | 无 | 路由给出 Session 则 `unit.update` → `unit.replay` → `_copy_output`；地址失配抛 `AddressChangedError`，不回退 NPU graph |

warmup 里每次执行后仍调用 runner 传入的 `post_warmup_hook`，用来恢复 attention 被 warmup 改过的状态。记录那一次不再调它。

dump 对 `kv_seq_len` 做 `.item()`。记录阶段不包住这段；它留在 warmup 的真实执行里，若记录阶段读到它，会按 §5 结束当前节点组。

### 6.4 时序

```mermaid
sequenceDiagram
    participant MR as ModelRunner
    participant H as install_npu_megakernel
    participant R as DecodeCudaGraphRunner
    participant B as MegaGraphBackend
    participant M as 模型 build

    MR->>H: install_npu_megakernel(runner)
    H->>H: install_megakernels：find_spec / prepare / TP 汇总 / build
    H-->>MR: runner.npu_binding
    R->>R: resolve_decode_backend 读 npu_binding
    R->>B: npu_binding.graph_backend(runner, enable_memory_saver)
    R->>B: capture_one(shape_key, forward_fn, capture_inputs)
    B->>B: 父类 capture_one：warmup + 整张 NPU graph
    B->>B: target_route / supports_batch_layout，agree_target_route
    alt 路由给出 Session
        B->>M: _capture_session：open_native_capture() 记录模型 build
        B->>B: all_admit 和预热完成后写 _sessions / _short_sessions / _step_sessions
        Note over B: Session 与 NPU graph 分开保存<br/>不覆盖 _graphs 里的 NPU graph
    end
    R->>B: replay(shape_key, forward_batch)
    alt Target 或融合 Draft 命中 Session
        B->>B: unit.update → unit.replay → _copy_output
    else 其它
        B->>B: 父类 replay：NPUGraph.replay
    end
```

## 7. 可选扩展（当前阶段不做）

当前阶段以代码为准。注册进 `TORCH_CAPTURE` 的算子入图。未注册的 `aten::` / `npu::` 只有导出缓存命中或 `MK_AUTO_COARSE_COLD=1` 时才入图；冷导出默认关闭，未知描述符保持 eager，按原函数执行。下面这些是**可选扩展**，不是当前设计目标；跨引擎扩展的设计分析见 §7.1。

| 扩展 | 当前阶段 | 启用前提 | 代价 |
|---|---|---|---|
| 原生 launch 自动入图（§3、§5 描述的默认 wrapper） | 不做 launch 观察层。显式契约是 `sgl_npu_mega/operators/native` 的 32 个模块、37 处 `register()`，经 `_helpers.register(...)` 进入 `TORCH_CAPTURE`，`CaptureAux` 在 dispatch 层记节点。未注册的 `aten::` / `npu::` 只有导出缓存命中或 `MK_AUTO_COARSE_COLD=1`（默认关闭）时才被 auto-coarse 录进图 | 重建 launch 观察层：`libmk_capture` host hook、native function-info 表，让 `CaptureMode` 的 `DAG` / `EAGER` 重新区分「只记录」与「记录并 launch」，并移除 `Session::build()` 对 `provider == "captured"` 的守卫 | 复活观察层会重新给 `record_captured_launch` 生产者。必须先给出槽分类规则：`bindCapturedIo` 已不存在，没有当前实现去改写未匹配的指针槽 |
| captured launch 的参数包槽重定位（§3） | 不做，**当前不支持**。`record_captured_launch`（`dag.py` 的 `record_captured_launch`，约第 461 行）是唯一设置 `provider == "captured"` 的地方，且没有调用方。`Session::build()` 遇到 `provider == "captured"` 直接抛错（`session.cpp` 约第 644–648 行）。`prepareCaptured` 是兼容空操作。不存在 `bindCapturedIo` | 移除 `Session::build()` 的守卫，并给出槽分类规则：哪些 8 字节槽是长度 / 标志、哪些是张量指针，未匹配的指针槽要重定位还是拒绝 | 旧的改写函数已删除。重放不会让未识别指针槽继续用捕获地址；`build()` 会在那条路径之前失败 |

---

### 7.1 多引擎扩展：支持 vLLM 时要重写多少

**结论：要再写一份 backend，但只是薄适配层（生命周期胶水，量级数百行）；捕获、构图、融合、重放核心全部复用。前提是 §2 的分层严格执行。**

公共部分的实现位置归一到 BladeRT，它是两个引擎共享代码的自然归宿；但要把两个容易混淆的维度分开：

| 维度 | 归属 | 说明 |
| --- | --- | --- |
| 实现位置（代码在哪） | BladeRT 仓库 | 图 IR、Session、单张 `GraphUnit` 的 replay / update。不含多图容器、FIFO、pin、预热循环 |
| 控制权（谁来驱动） | 推理引擎侧 backend | 什么时候捕获 / 重放 / 淘汰、用什么键、怎么 fallback，全由 SGLang / vLLM 的 backend 决定；状态（缓存实例）也由 backend 持有 |

这与「全由 BladeRT 管理」不矛盾，判别标准是控制流方向：全 BladeRT 管理是主动拥有者（吸收 runner 语义、自己决定生命周期）；归一到 BladeRT 的库是被动提供者，只暴露单张图的捕获、执行和 `update`，多图的表由各引擎 backend 自己持有，不实例化 BladeRT 的淘汰策略。

引擎无关核（一次实现、两引擎复用）：

| 组件 | 位置 | 为什么引擎无关 |
| --- | --- | --- |
| 捕获引擎 | `bladert/graph/capture/dag.py` `MegaCapture` | 只认 torch op 与 contextvars，不感知引擎 |
| 节点 → Session 构建 | `bladert/graph/compile/runtime.py` `MegakernelRuntime.build` | 输入是 OpNode 列表，与引擎无关 |
| 单算子进 Session | `mk_*` 的 `KernelBundle`，以及注册进 `TORCH_CAPTURE` 的 native 算子（§3） | 都经 `addOpWithShapeInfer` 进同一个 `GraphBuilder` |
| 重放原语 | `run_with_static_tuning` / `run` | 裸张量 + 固定 buffer |
| 单张图的地址更新 | `GraphUnit.update`（target 由 `bind_captured_update` 注入，MTP 由 staging 的 `sync_inputs` 注入） | 绑定表是参数，不感知 batch 语义；预热循环不在 BladeRT |

必须按引擎重写（薄适配层）：

| 组件 | SGLang 侧 | vLLM 侧 |
| --- | --- | --- |
| 图生命周期接口 | `BaseCudaGraphBackend`（`capture_one` / `can_run` / `replay`） | vLLM 的 CUDAGraphRunner / compilation 接口 |
| shape / batch 键 | `ShapeKey` ← `ForwardBatchInfo` | vLLM batch metadata → 自己的键 |
| 捕获触发点 | runner 遍历 `capture_bs` | vLLM 的 capture_one_batch_size 流程 |
| KV / 输入绑定 | SGLang KV 布局、slot 分配 | vLLM KV 布局 |
| eager fallback | runner 的 `can_run` → eager | vLLM 的等价路径 |

对当前设计的反推：

1. 多图容器不进 BladeRT：多图的表和键都在引擎 backend；BladeRT 不接收 batch / seq / mask。
2. 模型层只暴露「裸张量 + 绑定表」：`Glm52MegaKernel` 提供 `capture_target_graph` / `build_graph_for` / `replay_unit`，batch → 裸张量的翻译由各引擎自己做。
3. 「全由 BladeRT 管理」不成立：那个方案把 runner 语义吸收进 BladeRT，支持 vLLM 时要在 BladeRT 内部平行维护两套 runner 语义；backend 方案把引擎差异留在引擎侧，多引擎成本 = 每引擎一份薄适配层。
