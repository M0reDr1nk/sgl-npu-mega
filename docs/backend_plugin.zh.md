# blockrt 图捕获/重放 backend 化 + 单算子混图混跑方案

本文是 MegaKernel（`blade`）与 SGLang NPU 宿主之间的图捕获、重放与混图方案。§1–§7 是现行口径；附录 A 是现行代码位置；附录 B 是设计收紧过程的历史记录，保留原章节编号，仅供追溯。

与宿主对接的包结构与安装点见 [megakernel-plugin-design.md](megakernel-plugin-design.zh.md) §2 / §3；出包、环境变量与加载约定见 [packaging_and_wheel_build.md](packaging_and_wheel_build.zh.md)。

## 1. 方案 3 的细化与已定决策

方案 3 要的是 SGLang runner 的外壳：MK 接得住的 shape 用 §3 的一张 Session，接不住的 shape 用父类的整张 NPU graph。插件类是 `MegaGraphBackend`，继承 `NPUCudaGraphBackend`，重写 `capture_one`、`replay`、`cleanup`，`can_run` 沿用父类。backend 由 `Binding.graph_backend()` 返回，宿主 `install_npu_megakernel` 安装（§6）。

现行只有一条路径：`capture_one` 先录父类的整张 NPU graph，再按路由决定是否记录 Session（§3、§5）。旧的多入口设计见附录 B。

已定决策与现状：

| 编号 | 决定 | 现状 |
| --- | --- | --- |
| D1 | 做方案 3：SGLang runner 持有 bucket 和 `_graphs`，插件的 `capture_one` 录 MK 整 step；旧的两条路径先留着。 | 已实施；旧路径都已不存在 |
| D2 | 不改 `resolve_decode_backend` 的源码。在插件 `register()` 里用 `HookRegistry.AROUND` 包住它。NPU 且插件启用时返回插件 backend，否则调用原函数。 | 已实施：`install_npu_megakernel` 装出 `runner.npu_binding`，`resolve_decode_backend` 调 `npu_binding.graph_backend()`；不注册 AROUND 钩子；memory saver 打开或 runner 类型不符时返回 `None` |
| D3 | 本期就要在同一次 `capture_one` 里把整 step 的 `mk_*` 和原生算子收进同一张 Session。做法见 §5，不再另存一张设备图。 | 部分：`mk_*` 与注册进 `TORCH_CAPTURE` 的 native 算子进同一张 Session；任意原生 launch 自动入图是可选扩展（§7） |
| D4 | — | 作废：不再有这一层 backend 名字开关，宿主 `init_cuda_graphs` 也不关 capture |

`capture_backend.py` 仍未创建，插件类就是 `MegaGraphBackend`。同一 `shape_key` 上同时留 Session 与父类的 NPU graph，供路由落到 `HOST` 的 batch 使用；同一次 forward 只重放一种。接不住的 shape 只有这张 NPU graph。

这一步内部怎么组图，策略在 §3，图示和伪代码在 §5。附录 B §8 是对比过的候选和收紧过程，其中「Eager 留在图外按原函数重放」「用 `torch.npu.graph` 把多段包起来」「把原生算子的 `_Scope` 另存一张图」都不再采用。

## 2. 分层：blade 被动库 / 引擎 backend 持图

单张图归 blade，多张图归 backend，控制权在推理引擎。这条分层没有变，现行代码就是按它落的。

| 层 | 职责 | 不该有的东西 | 现行落点 |
| --- | --- | --- | --- |
| blade（被动库） | 图 IR、构图、融合、执行、单张 `GraphUnit` 的 replay / update | 多图容器、FIFO、pin、bucket、捕获时机、`ShapeKey` | `blade/graph/compile/graph_unit.py`：`GraphUnit` 只持 `replay` / `outputs` / `update` / `runtime`（多段时加 `segment_runtimes`），docstring 写明「不保持缓存、不选 batch、不淘汰」；`capture_units(record, build, outputs=, update=, replay=, capture_cls=)` 不算键、不插表 |
| 引擎 backend（薄） | 图的所有权、生命周期、shape 键、batch → 裸张量翻译、fallback | 任何构图 / 融合 / 执行逻辑 | `MegaGraphBackend` 持 `_sessions` / `_short_verify_sessions` / `_step_sessions` 三张表与 `_output_copies`，键是 runner 的 `ShapeKey`，`cleanup` 逐个 `_close_unit` |

`update` 由调用方注入：target 用 `bind_captured_update`（`FieldBinder` 把本步张量拷进捕获时的 buffer），MTP 用 staging 的 `sync_inputs`。blade 不接收 batch 语义，也不自己决定生命周期。`Glm52MegaKernel.build_graph_for` 的 docstring 写明「调用方持有 units，这里没有 shape→graph 表」。

多图容器没有留在 blade：插件侧的 shape→图缓存已删除，`Glm52MegaKernel` 不再持有图表。blade 仓里还留着 `blade/graph/cache/model.py`（`ModelCache` / `GraphCacheKey`），三仓零生产消费者、只有 megakernel 自测引用，不参与任何构图路径。

## 3. 混图策略

现行策略以本节为准，捕获和 replay 的图示、伪代码在 §5。附录 B §8 里的方案 S / N / M / G 是收紧过程中的候选，不再采用。

一个 decode step、一个 `shape_key`，同一次 forward 只重放一种图。

- 路由给出 Session：重放这张 Session。进图的是模型内的 `mk_*` 和注册进 `TORCH_CAPTURE` 的 native 算子。这次重放不调用 `torch.npu.graph`，也不把 Session 套进 NPU graph。
- 路由给出 HOST：重放同一 `shape_key` 上留下的整张 NPU graph。不建 Session 的 shape 只有这一张。

**准入是三态路由，不是布尔校验。** target 走 `Binding.target_route(batch, *, generic_ready, short_ready, capture=False)`，返回 `TargetRoute`：

| 路由 | 条件 |
|---|---|
| `HOST` | 非 decode / target_verify；`shape_ok` 或 `window_fits` 不满足；带 `input_embeds`；非 capture 时非 greedy；`out_cache_loc` 宽度与 `input_ids` 不符 |
| `GENERIC` | 上述都通过，且该 `shape_key` 在 `_sessions` 里已有 Session |
| `SHORT` | `GENERIC` 通过，加 `is_target_verify()`、`rows == batch_size * (steps + 1)`、`bridge.short_verify`、capture 或 `max(seq_lens_cpu) + steps + 1 <= bridge.index_topk`，且该 key 在 `_short_verify_sessions` 里已有 Session |

跨 rank 一致性由 `routing.py` 保证：`agree_target_route` 对本地路由做 MIN all-reduce（`HOST < GENERIC < SHORT`），`all_admit` 用同一个 MIN 投票。`Binding.vote_mode` 决定要不要投票：`replicated`（默认，纯 TP）直接用本地判定，因为 `replicated_target_decline` / `replicated_draft_decline` 的输入在所有 rank 上相同；`auto` 只在本地判 HOST 且输入全 replicated 时跳过投票；`always` 每步投票，PD decode 强制 `always`。捕获提交同样集体决策：`_capture_session` 用 `all_admit(unit is not None)` 决定是否发布这张 Session，任一 rank 拒绝就在所有 rank 上丢弃（含旧缓存项），replay 不再需要第二次投票。

`shape_key` 不含 greedy、embedding、proxy，也不含 draft 的 scheduler batch，所以捕获通过之后重放仍可能落到 `HOST`。因此只要这次捕获建了 Session，就同时保留父类 `capture_one` 留下的 NPU graph，不把它盖掉。Session 与 NPU graph 分开保存，同一次 forward 只重放一种。

**进图的是显式注册的算子。** `open_native_capture()` 建 `MegaCapture(native_ops=TORCH_CAPTURE)`，`CaptureAux`（`TorchDispatchMode`）在 dispatch 层为注册过的 Torch overload 记节点；`mk_*` 走自己的 `KernelBundle`，节点经 `addOpWithShapeInfer` 进 `GraphBuilder`。没有注册的设备 launch 不进图，留在图外按原函数执行——观察原始 launch 的那一层已随 native 执行层移除（附录 B），`record_captured_launch` 没有调用方，`Session::build()` 遇到 `provider == "captured"` 直接抛错。「任意原生 launch 自动入图」是可选扩展，见 §7。

`CaptureMode` 的 `DAG` / `EAGER` 两个成员今天记录行为完全相同——「只记录」与「记录并 launch」的区分属于已移除的观察层，枚举保留只为将来重挂行为和 dump 区分。嵌套捕获只改当前捕获，不新开节点列表。重放仍是一次 `Session.run`，不另挂 FixedGraph。

**三张 Session 表。** `_sessions`（generic）、`_short_verify_sessions`（short verify）、`_step_sessions`（分步 draft）；另有 `_output_copies` 做输出双缓冲。`cleanup` 关掉三张表里的每个 unit 并清 `_output_copies`。

**draft 有两条路。**

- 融合（`mode == "decode_loop"`）：`NpuEagleDraftRuntime.replay_draft_graph` 按 runner 给的 `ShapeKey`（pad 后的 batch 宽度、sampling 变体、attention 变体）调 `get_draft_graph`，再由 `execute_draft_graph` 做 `unit.update` → `unit.replay`，返回 `unit.outputs.token_ids`。没有这个键就返回空，同一次 `execute` 再重放这个键上的逐步 NPU graph；不使用最后一次捕获留下的那张。
- 分步（`mode == "native"`）：宿主驱动循环，MK 只换单步执行体。`owns_draft_round` 决定这一轮是否由 MK 跑，`run_draft_step` 跑一步；`draft_step.eligible` 检查形状、窗口和 capture 模式，`recorded_step` 按 bucket 精确匹配取 `_step_sessions` 里的 Session（需要 pad 就返回 `None`，batch 留在宿主），`run_step` 调 `execute_draft_step` 后把 hidden 交给宿主的 `logits_processor` 与采样器。

target 与 draft 分开，每个通过路由的 `shape_key` 各有一张 Session，不因为同一个 role 已经捕获过就省掉。模型前的 `build_batch_info`、模型后的组装输出是主机步骤，留在 `Session.run` 的前后，不产生 OpNode。从设备读回标量会结束当前节点组；`capture_units` 把一次捕获切成多段时，`MegaGraphBackend._session_or_none` 要求 `len(capture.segments()) <= 1` 且 `not capture.rejected`，否则关掉全部 runtime、不写表，这个 `shape_key` 重放已经留下的整张 NPU graph。blade 的 `capture_units` 本身支持多段加主机步骤按序重放（`segment_runtimes`、`replay_all`），服务路径当前不用。

先前写过的两条做法不再采用：

- 把 FixedGraph 留在 Session 旁边，一次 forward 先 `Session.run` 再 `NativeCall.run`。launch 描述进 Session 自己的 `GraphBuilder`，重放仍是一次 `Session.run`。
- 方案 N：backend 按事先划定的 region 分片重放（Session、原生 region、原函数各跑一次）。原生算子要进同一张图，而不是在图外再跑一遍。

---

## 4. 两个设计点的结论

### 设计点：整图由 `MegaGraphBackend` 记录

**结论：整 step 图由 `MegaGraphBackend.capture_one` 记录，不走 Dynamo / compile backend。** 现行代码里没有 compile backend 这条路径（附录 B）；整图走 `open_native_capture()` → `capture_units` → `GraphUnit`（§3、§5）。

### 设计点：图缓存只有 backend 一层

**结论：唯一的图缓存是 `MegaGraphBackend` 的三张 Session 表，blade 不持有任何跨 step 的图表。** `Glm52MegaKernel` 只提供 `capture_target_graph` / `build_graph_for` / `replay_unit`（离线调用方自己持有 unit），没有 shape→图 表。`blade/graph/compile/graph_unit.py` 的 docstring 写明它「不保持缓存、不选 batch、不淘汰」。

依赖方向是单向的：backend 持图、管生命周期，调 blade 构图与执行；blade 是被调用的库。跨引擎复用的是单张图的捕获、执行和 `update`，不是多图容器；各引擎的 backend 持有自己的表，用各自的键（§7）。

## 5. 现行组图

本节替换 附录 B §8 里已被收紧掉的做法：不把原生算子留成单独的 `_Scope`，不用 `torch.npu.graph` 把多段包起来，也不按 `with` 的次数切图。

先按 §3 的三态路由决定这一个 `shape_key` 用哪种图。路由给出 Session 时，`capture_one` 调父类留下整张 NPU graph，再由 `_capture_session` 记录一张 Session；路由落到 `HOST` 时只有父类那张 NPU graph。捕获与发布都是集体决策（`agree_target_route` / `all_admit`）。

算子对象的定位不经环境变量：载荷根由 `blade.graph.constants.set_operator_home()` 给出，`artifacts.declare()` 的名字→绝对 `.o` 绑定经 `SessionDesc.declaredObjects` 传给 C++ planner，每次构图读取；`MK_OPERATOR_HOME` 与 `MK_KERNEL_MANIFEST` 已移除（见 [packaging_and_wheel_build.md](packaging_and_wheel_build.zh.md) §4.2）。

| 调用 | 捕获时 | 进图方式 |
| --- | --- | --- |
| `mk_*` 算子（带 `KernelBundle`） | 只记录，不跑 kernel | `addOpWithShapeInfer` 进 `GraphBuilder` |
| 注册进 `TORCH_CAPTURE` 的 native 算子 | `CaptureAux` 在 dispatch 层记节点 | 与 `mk_*` 进同一张 Session |
| 未注册的设备 launch | 照常执行 | 不进图，留在图外按原函数执行 |
| view / 原地写 | 由各算子 wrapper 在 `record` 里处理 | 记别名或写回原存储，不切图 |
| 拼 batch、`mark_complete`、组装 `LogitsProcessorOutput` | 照常执行 | 不产生 OpNode；replay 时仍在 `Session.run` 前后按原顺序调用 |
| `.item()` 以及用这个值选择后面的 Python | 真实执行 | `note_scalar_read` 结束当前节点组；多段时这张 Session 不发布，重放 NPU graph |

## 6. 插件 backend 接入 SGLang

组图方式是 §3。本节只写这张 Session 怎么接到 SGLang 的 decode 图 runner。挂载点以 [megakernel-plugin-design.md](megakernel-plugin-design.zh.md) §2.2 / §4 为准，方法是否还能用父类实现，按 `NPUCudaGraphBackend` 的现有代码核对。

### 6.1 SGLang 侧已经定下的挂载

现行方案 3（统一设计 §2.2）把 bucket、捕获循环和 `_graphs` 留在 `DecodeCudaGraphRunner`。插件不改 `resolve_decode_backend` 的源码，也不注册 AROUND 钩子：

1. `model_runner.py:1261` 调 `install_npu_megakernel(self)`（`srt/kernel_plugins/npu/__init__.py:4`）。它只在 `runner.device == "npu"` 且 `enable_npu_megakernel` 为真时继续，然后 `runner.npu_binding = install_megakernels(runner)`。
2. `install_megakernels`（`srt/kernel_plugins/npu/binding.py:14`）按架构名 `find_spec`、校验 role 与 `is_draft_worker`、跑 `spec.prepare(resources, cfg)`、在 TP 组内汇总签名；任一 rank decline 或报错就整体不装，通过后调 `npu_binding.build(runner.model)`（构建 runtime，并校验宿主权重存储没有被搬动或释放）。
3. `runner_backend/utils.py:109-111` 的 `resolve_decode_backend` 读 `model_runner.npu_binding`，非 `None` 时用 `npu_binding.graph_backend(cuda_graph_runner, enable_memory_saver)` 的返回值。memory saver 打开，或 runner 不是 decode / EAGLE draft 时，`graph_backend` 返回 `None`，宿主继续用 `NPUCudaGraphBackend`。
4. draft 侧由 `srt/speculative/eagle_megakernel.py:197-199` 调 `npu_binding.draft_runtime(draft_worker)`，得到 `NpuEagleDraftRuntime`（`replay_draft_graph` / `owns_draft_round` / `run_draft_step`）。

插件类是 `sgl_npu_mega.integration.graph_backend.MegaGraphBackend`，继承 `NPUCudaGraphBackend`。父类 `capture_one` 里的 `_native_compiler` 分支没有调用方，插件不接它。

### 6.2 哪些方法必须换掉

父类 `replay`（`npu_cudagraph_backend.py:486`）对 `_graphs[shape_key]` 调用 `.replay()`；没有 `_native_compiler` 时这个对象是 `torch.npu.NPUGraph`。`_graphs[shape_key]` 保持这张 NPU graph，Session 另存。沿用父类 `replay` 只会重放 NPU graph，不会跑 `Session.run`。

父类 `replay` 在非 DSA 模型上会调用 `replay_with_input_update`（同文件 577 行），用 `NPUGraph.update(cpu_update_input=...)` 重绑 `seq_lens`。MK 的图不走这个接口：`_replay_target` 先按本步 batch 重建 step，再 `unit.update(info, ids, positions)` 写入捕获时的 buffer，然后 `unit.replay()`。draft 的参数是 suffix 或单步那组输入，不是 `cpu_update_input`。

`can_run` 沿用父类，只看 `shape_key in self._graphs`。NPU graph 在这个键上，所以路由落到 `HOST` 的 batch 仍然进 `replay`，由 `replay` 改走 NPU graph，而不是退出到 eager。

`capture_one`（父类，418 行）先做两次 warmup，然后用 `torch.npu.graph` 把 `forward_fn()` 录进去。插件每次都调用它，把 NPU graph 留在 `_graphs[shape_key]`；`capture_inputs` 为 `None` 时用 `capture_head_hooks` / `capture_tail_hooks` 记住这次 batch。路由给出 Session 时再记一张，与 NPU graph 分开保存，不覆盖 `_graphs[shape_key]`。父类录的是 SGLang 模型 forward，不会进入 `Glm52MegaKernel.forward`。

| 方法 | 插件 |
| --- | --- |
| `capture_one` | 重写。总是调用父类留下整张 NPU graph；按 `target_route` / `forward_ready` 与 `agree_target_route` 决定是否 `_capture_session`；short verify 变体另记一张 |
| `replay` | 重写，只服务 target。`target_route` 给出 Session 时走 `_replay_target`：`unit.update` → `unit.replay` → `_copy_output`；否则调用父类重放 NPU graph。draft 不在这里取 Session |
| `can_run` | 沿用父类。键在 `_graphs` 里就可以进 `replay`，由 `replay` 在 Session 和 NPU graph 之间选 |
| `get_draft_graph` / `execute_draft_graph` | 融合 draft：按 `ShapeKey` 从 `_sessions` / `_short_verify_sessions` 取 Session，`unit.update` → `unit.replay`，返回 `unit.outputs.token_ids` |
| `get_draft_step_graph` / `execute_draft_step` | 分步 draft：从 `_step_sessions` 取单步 Session，重放后返回 `final_hidden_states` |
| `cleanup` | 重写。关掉三张表里的每个 unit（多段图关掉 `segment_runtimes` 里的其余 Session），清 `_output_copies`，再调父类 |

runner 里调用 `capture_one` 的循环不改；`uses_capture_batch` 与 `capture_inputs` 都保留为宿主契约扩展点，当前两个 runner 都传 `capture_inputs=None`。target 的成功路径是 `load_batch` 然后 `backend.replay(shape_key, forward_batch)`。draft 不走这个入口：融合路径由 `NpuEagleDraftRuntime.replay_draft_graph` 调 `execute_draft_graph`，分步路径由宿主的 `owns_draft_round` / `run_draft_step` 调 `execute_draft_step`（§3）。

### 6.3 warmup 与 capture

`capture_one` 先调用父类，留下 NPU graph。Session 只在路由给出时再记录一次，父类 warmup 已经跑过，不再另做两轮。每个 shape 都重新 `build()`，不复用上一张的 `_capture_inputs`。

| 阶段 | 调用次数 | 捕获模式 | 产出 |
| --- | --- | --- | --- |
| warmup | 两次，由父类 `capture_one` 做 | 关闭。算子真实执行，不记 `OpNode` | 无 Session。同时录下一张 NPU graph |
| 记录 | 宿主 `forward_fn` 在 `MegaCapture` 外；`_capture_unit` 用 `open_native_capture()` 只包住模型 build（`capture_target_graph` / `capture_suffix_graph` / `capture_step_graph`） | `CaptureMode` 的 `DAG` / `EAGER` 记录行为相同 | `GraphUnit` 与 NPU graph 分开保存。多段或 `rejected` 则 `_close_unit`，不写表 |
| 发布 | 一次 `all_admit(unit is not None)` | 无 | 全部 rank 通过才写 `_sessions` / `_short_verify_sessions` / `_step_sessions`；任一 rank 拒绝则所有 rank 丢弃（含旧 entry） |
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
    B->>B: target_route / forward_ready，agree_target_route
    alt 路由给出 Session
        B->>M: _capture_session：open_native_capture() 记录模型 build
        B->>B: all_admit 后写 _sessions / _short_verify_sessions / _step_sessions
        Note over B: Session 与 NPU graph 分开保存<br/>不覆盖 _graphs 里的 NPU graph
    end
    R->>B: replay(shape_key, forward_batch)
    alt target 且路由给出 Session
        B->>B: unit.update → unit.replay → _copy_output
    else 其它
        B->>B: 父类 replay：NPUGraph.replay
    end
```

## 7. 可选扩展（当前阶段不做）

当前阶段以代码为准：只有注册进 `TORCH_CAPTURE` 的算子入图，其余设备 launch 留在图外按原函数执行。下面这些是**可选扩展**，不是当前设计目标；跨引擎扩展的设计分析见 §7.1。

| 扩展 | 当前阶段 | 启用前提 | 代价 |
|---|---|---|---|
| 原生 launch 自动入图（§3、附录 B §8.13、§5 描述的默认 wrapper） | 不做。`sgl_npu_mega/operators/native` 的 31 个算子经 `_helpers.register(...)` 注册到 `TORCH_CAPTURE`，`CaptureAux` 在 dispatch 层记节点；未注册的 launch 不进图 | 重建 launch 观察层：`libmk_capture` host hook、native function-info 表，让 `CaptureMode` 的 `DAG` / `EAGER` 重新区分「只记录」与「记录并 launch」，并移除 `Session::build()` 对 `provider == "captured"` 的守卫 | 多一层隐式依赖：未注册算子是否进图取决于观察层覆盖率，边界不再由算子清单决定；`record_captured_launch` 与 C++ `provider == "captured"` 分支会重新有生产者，本节第二条的 8 字节槽问题随之变成可达，必须先给出槽分类规则 |
| captured launch 的参数包槽重定位（§3、附录 B §8.12、layered-design §0.4.7、历史 B8） | 不做，**当前场景不支持**：`node.provider = "captured"` 只在 `record_captured_launch`（`dag.py:365`）里设置，而它没有任何调用方；`Session::build()` 遇到 `provider == "captured"` 直接抛错（`session.cpp:656-665`）；builder 的 captured 分支与 `bindCapturedIo` 没有测试覆盖 | 移除 `Session::build()` 的守卫，并给出槽分类规则：哪些 8 字节槽是长度 / 标志、哪些是张量指针，未匹配的指针槽要重定位还是拒绝 | `bindCapturedIo` 现在只改写 placeholder 与已匹配槽，其余 8 字节保持捕获时的字节；未认出来的指针槽会在 replay 时继续用捕获地址，KV 池换存储后静默读错 |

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

## 附录 A：现行代码位置

现行树（2026-12-09）：

- blade 捕获：`megakernel/blade/graph/capture/dag.py`（`MegaCapture` L44 / `record` L181 / `segments` L293 / `record_captured_launch` L346 / `build` L439）
- blade 捕获模式与 dispatch 钩子：`megakernel/blade/graph/capture/registry.py`（`CaptureMode` L96）、`megakernel/blade/graph/capture/aux_mode.py`（`CaptureAux` L57）
- blade 构建与重放：`megakernel/blade/graph/compile/runtime.py`（`MegakernelRuntime`）
- blade 单张图：`megakernel/blade/graph/compile/graph_unit.py`（`GraphUnit` L31 / `capture_units` L50）
- blade 算子对象绑定：`megakernel/blade/graph/artifacts.py`（`declare` / `declared_objects`），经 `SessionDesc.declaredObjects` 传给 C++
- 插件 backend：`sgl_npu_mega/integration/graph_backend.py`（`MegaGraphBackend` L25 / `capture_one` L39 / `_capture_session` L122 / `replay` L305 / `execute_draft_graph` L410 / `execute_draft_step` L423 / `cleanup` L451）
- 插件准入与路由：`sgl_npu_mega/integration/binding.py`（`Binding` L102 / `graph_backend` L205 / `target_route` L219）、`sgl_npu_mega/integration/routing.py`（`TargetRoute` L23 / `agree_target_route` L45 / `all_admit` L50）
- 插件 draft：`sgl_npu_mega/integration/draft.py`（`NpuEagleDraftRuntime` L33 / `replay_draft_graph` L40 / `owns_draft_round` L104 / `run_draft_step` L120）、`sgl_npu_mega/integration/draft_step.py`（`eligible` / `recorded_step` / `run_step`）
- 插件捕获入口：`sgl_npu_mega/integration/policy.py`（`open_native_capture` L21）
- 插件模型层：`sgl_npu_mega/models/glm52/adapter.py`（`Target` / `NextN` / `capture_suffix_graph` / `capture_step_graph`）、`glm5_2_kernel.py`（`capture_target_graph` L426 / `build_graph_for` L507 / `replay_unit` L532）
- 插件 native 算子注册表：`sgl_npu_mega/operators/native/_helpers.py`（`TORCH_CAPTURE` L93）
- 宿主安装点：`sglang/srt/kernel_plugins/npu/__init__.py:4`（`install_npu_megakernel`），由 `srt/model_executor/model_runner.py:1261` 调用
- 宿主 backend 解析：`sglang/srt/model_executor/runner_backend/utils.py`（`resolve_decode_backend`）
- 宿主 NPU backend：`sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py`（`NPUCudaGraphBackend` L53 / `capture_one` L418 / `can_run` L479 / `replay` L486 / `replay_with_input_update` L577 / `cleanup` L617）

历史路径与已不存在的模块见附录 B 开头。

---

## 附录 B：历史设计变更（保留原章节编号）

本附录是设计收紧过程的记录。里面描述的机制多数已不存在：`ModelCache`、`Glm52MegaKernel.forward`、`prewarm`、`execute_only`、`ObserveLaunches`、`libmk_capture.so`、`mode=DAGGraph` / `mode=Eager` 的语义、`compiler_backend`、`DirectGraph` / `PackedGraph` / `_PLANS`、`model_execution_backend=megakernel` / `megakernel-native`、`LowerCopies`、`SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE`，以及 `megakernel/python/blockrt`、`python/megakernel`、`sglang_npu/` 这些路径。编号沿用当时的章节号，附录内引用自洽；原 §7（多引擎扩展）已提升为正文 §7.1，原 §12.2、§13.1、§13.2 已删除，正文不再引用它们。

## 0. 术语与两条现状路径

当前仓库存在**两套相互独立的捕获体系**，选型互斥（由 `model_execution_backend` 决定）：

| 路径 | 触发 | 捕获引擎 | 图所有权 | 架构 |
| --- | --- | --- | --- | --- |
| **blockrt 整图** | `--model-execution-backend megakernel` | blockrt `DAGCapture` → C++ `Session` | blockrt `ModelCache` | 整模型（`Glm52MegaKernel`） |
| **compile_graph 单算子** | `--model-execution-backend megakernel-native` 或 torch.compile | megakernel `_direct.capture` → `DirectGraph`/`PackedGraph` | `_PLANS`（`megakernel/_runtime.py`） | FX 单 region / 单算子 |

两条路径**不共享图、不共享缓存、不共享捕获引擎**。本文的核心工作就是把它们统一到一个
backend 抽象下，并能混图混跑。

下图给出两条现状路径在 SGLang 运行栈中的**位置与归属**（每条链标注了函数所在文件:行号）：

```mermaid
flowchart TB
    subgraph SGLang["SGLang 运行栈 sglang_npu"]
        MR["model_runner.py:666 maybe_init_megakernel_compiler"]
        GPR["decode 图 runner / NPUCudaGraphBackend npu_cudagraph_backend.py:41"]
    end

    subgraph B1["路径① —— blockrt 整图 (megakernel)"]
        M1["glm4_moe.py:1829 forward_megakernel"]
        M2["glm5_2.py:469 __capture"]
        M3["tracer.py:20 DAGCapture → OpNode"]
        M4["runtime/__init__.py:297 MegakernelRuntime.build → C++ Session"]
        M5["model_cache.py:162 ModelCache"]
        C1[["C++ Session (依赖调度/静态融合)"]]
    end

    subgraph B2["路径② —— compile_graph 单算子 (megakernel-native / torch.compile)"]
        N1["model_runner.py:672 install_compiler(capture=True)"]
        N2["compiler_backend.py:32 MegaKernelBackend.__call__"]
        N3["backend.py:76 compile_backend (Dynamo)"]
        N4["_direct.py:455 capture → DirectGraph"]
        N5["_runtime.py _PLANS 缓存"]
    end

    MR -- "旧树 model_runner.py:1003-1013 曾关闭 SGLang 图；当前 init_cuda_graphs 在 1265 行，没有这段" --> B1
    MR -- "model_execution_backend=megakernel-native → 由 SGLang runner 驱动" --> B2
    B1 -. "NPUCudaGraphBackend._graphs 不生效" .- GPR
    B2 --> GPR
```

图归属结论（§1.5 详述）：路径①的图**完全属于 blockrt**（C++ Session + ModelCache），
SGLang 关闭自己的 `capture_decode_cuda_graph`；路径②的图属于 SGLang runner 驱动的
DirectGraph/`_PLANS`。`model_execution_backend` 二选一，**同一模型上不叠加**。

---

## 1. 现状一：blockrt 整图的捕获/重放/缓存

### 1.1 捕获（`DAGCapture`）

- 切入点：`Glm52MegaKernel.__capture`（`blockrt/models/glm_5_2/glm5_2.py:469`）
  `with DAGCapture() as cap:` 包住 `self.model.model(...)` 与 `lm_head(...)`，
  跑一次 forward，然后 `cap.build(device_id=..., **moe_callback_options)`。
- 拦截机制：`DAGCapture.__enter__`（`blockrt/runtime/tracer.py:74`）把 `self` 写进
  contextvars `_capture_ctx`。每个自定义 op（`torch.ops.mk_ascendc.*`/`mk_triton.*`）实现里
  `ctx = _get_capture_context()`（`blockrt/runtime/registry.py:21`）——**活跃就只记录不执行**，
  否则走 pybind 跑内核（见 `ops/ascendc/abs.py:33`）。
- 记录内容：`DAGCapture.record`（`tracer.py:85`）组装 `OpNode`，**隐含按 tensor 身份建生产者→消费者边**；
  被下游消费的中间量 `storage.resize_(0)` 归还（`tracer.py:111`）；`cap.retain_output(...)`
  （`tracer.py:144`）保活图输出。每个 op 还带 `kernel_bundle`（预编译 `.o`/schema）。

### 1.2 构建（DAG → C++ Session）

- `cap.build` → `MegakernelRuntime.build(dag)`（`blockrt/runtime/__init__.py:297`）：
  1. 遍历 OpNode，`GlobalKernelCache` 编译缓存 + `aclrt_registry_triton_op` 注册 schema/tiling（L307/L135）;
  2. 汇总所有输入/输出张量为 `SessionDesc`（`_extract_session_desc`，L172），地址按「图内/边界」——
     `resize_(0)` 释放的中间量 `addr=0`（回收池），保留输出用真实 `data_ptr`（External）;
  3. `create_session(desc)` + `session.build()`（L312-318）：**C++ 端构图、依赖调度、静态融合、MoE tile 调度**全在 C++ `Session`。

### 1.3 缓存（`ModelCache`）

- `Glm52MegaKernel.forward`（`glm5_2.py:637`）：`compute_graph_cache_key(forward_batch_info, input_ids)`
  → `model_cache.get_graph(key)`，MISS 则 `build_graph_for`（捕获+编译+insert），HIT 则直接 replay。
- `GraphCacheKey`（`blockrt/models/model_cache.py:47`）：**static 字段**（模型结构）+ **runtime-varying 字段**
  （batch_size / seq_len / num_blocks / mask_type / num_tokens），后两者变化即重建——这是按 **shape** 缓存。
- FIFO 淘汰 + `pin()` 预热固定 + 淘汰回调（`model_cache.py:162`，容量 16）。
- 输出句柄：`_graph_outputs[key.hash()] = (outs, last_hidden_states)`（`glm5_2.py:567`）。

### 1.4 重放

- `graph._run_with_static_tuning()`（`glm5_2.py:685`）：静态调度下首次先 `_warmup_static()` 校准静态队列
  （跨 TP 取最慢，`runtime/static_tuning.py`），然后 `run()`。
- `run()`（`runtime/__init__.py:341`）= `self._session.run(current_stream)`：**不再跑模型 Python forward**。
- 动态输入：prewarmer 的 `sync_inputs` 把本 step 的 KV/slot 拷进固定 staging buffer 再 replay
  （`glm5_2.py:666` / `prewarm.py`）。

### 1.5 现状小结（blockrt）

- **图所有权在 blockrt 侧**（C++ Session + ModelCache + 固定 buffer + replay），SGLang 完全不参与。
- 旧工作区曾在 `model_runner.py:1003-1013` 把 `capture_decode_cuda_graph` 置为 `False`。当前 `npu-mega-oss/sglang` 的 `init_cuda_graphs` 在 `model_runner.py:1265`，没有这段。
- 局限：整图为模型耦合（模型 forward 用 blockrt op 手写），无法用单个 MK 算子替换局部 region，
  也无法与 SGLang eager 算子混跑。

blockrt「捕获 → 构图 → 缓存 → 重放」的完整时序（关键节点标注文件:行号）：

```mermaid
sequenceDiagram
    participant R as SGLang model_runner
    participant F as Glm52MegaKernel.forward (glm5_2.py:637)
    participant DC as DAGCapture (tracer.py:20)
    participant RT as MegakernelRuntime (runtime/__init__.py:62)
    participant MC as ModelCache (model_cache.py:162)
    participant RK as C++ Runtime/Session

    R->>F: forward(fbi, input_ids, positions)
    F->>MC: compute_graph_cache_key(fbi, ids) → key
    alt key 命中
        MC-->>F: get_graph(key) HIT
        F->>RK: _run_with_static_tuning() (glm5_2.py:685)
        RK-->>R: 输出（不再跑 Python forward）
    else key 未命中 (MISS)
        F->>DC: with DAGCapture(): run model.forward + lm_head (glm5_2.py:469)
        DC->>DC: record() 逐 op 建 OpNode / 中间量 resize_(0) (tracer.py:85/111)
        F->>DC: cap.build() (tracer.py:163)
        DC->>RT: MegakernelRuntime.build(dag) (runtime/__init__.py:297)
        RT->>RT: _extract_session_desc (L172) + 注册 kernel/schema
        RT->>RK: create_session(desc) + session.build() (L308/312)
        RT-->>F: MegakernelRuntime(graph)
        F->>MC: insert(key, graph) + _maybe_lazy_prewarm (glm5_2.py:574)
        MC-->>F: 返回当前 step 输出
    end
```

---

## 2. 现状二：compile_graph 单算子入 blockrt 图

### 2.1 触发链路

- `--model-execution-backend megakernel-native` → `model_runner.py:667`
  `install_compiler(self.model, capture=True)`（`hardware_backend/npu/megakernel/compiler_backend.py:99`）
  → `CaptureCompiler`（整模型 native）——这是「整模型 native」，与 blockrt 无关。
- **单算子/单 region 路径是 torch.compile 的 Dynamo backend**：
  `megakernel.backend.compile_backend(gm, example_inputs)`（`megakernel/backend.py:76`），注册为
  `torch_dynamo_backends` entry point（`megakernel/setup.py:93`）。
  SGLang 侧封装：`MegaKernelBackend.__call__`（`hardware_backend/npu/megakernel/compiler_backend.py:32`）
  → `megakernel.compile_backend(graph, example_inputs)`。

### 2.2 DirectGraph 捕获（单 region）

- `backend.py`：`specialize_inputs` 拆 FX graph + 例（L79），`pack_swiglu`/`PackedGraph`（融合，L91-92），
  `_Graph` 包住（L28）。首调 `capture(self.forward, args)`（`megakernel/_direct.py`）→ `DirectGraph`。
- `DirectGraph`（`_direct.py:313`）：记录实际 Torch dispatch/launch（复用 `_trace.CallGraph`），
  按依赖折叠成 `_Scope`（`_direct.py:205`，一次 native launch）——**单 region 内的算子被录成一个
  MK 原生 launch 的 DAG**。
- SDK 资源 / 全局属性：`_launch_capture.observe_launches`、`compile_static_capture`（准备 descriptor/bin）。
- 缓存：`_PLANS[(cache_id, stream)]`（`megakernel/_runtime.py`，`backend.py:54/61`）——按 region + 流缓存。

### 2.3 PackedGraph 融合

- `megakernel/fusion.py:81`：把一批算子（如 SwiGLU + residual）打包成单 launch（`pack_swiglu`）。
- `_fx.py`、`_triton_mixed.py` 等做 FX 重写与 Triton 混合。

### 2.4 现状小结（compile_graph）

- 粒度为 **FX region / 单算子**，可作用于任意模型的局部（经 torch.compile），但**没有整模型图所有权**、
  没有 shape 维度的整图缓存（`_PLANS` 是 region+stream 级）。
- 与 blockrt 整图**体系隔离**：一个管整模型（C++ Session），一个管 FX 单 region（DirectGraph）。

---

## 3. 改造方向：把 blockrt 整图改造成 backend 形式

目标：让 blockrt 的「捕获/重放/缓存」对齐 SGLang 的
`BaseCudaGraphBackend` 抽象（`sglang_npu/.../runner_backend/base_cuda_graph_backend.py:28`），
从而：`model_execution_backend` 一套开关、SGLang 的 decode graph runner 统一驱动、blockrt 作为
一个 backend 插件被调用。

改造的核心原则（贯穿全文，多引擎论证见 §7.1）：

> **实现位置：单张图归 blockrt，多张图归 backend。控制权归推理引擎。**
> blockrt 保留图 IR、执行引擎，以及一张图的 `GraphUnit`（`replay` / `outputs` / `update`）和 `capture_units`。
> **不**把多图容器、FIFO、pin 或预热循环留在 blockrt。多图字典由 backend 持有，bucket、捕获时机和 `cleanup` 由引擎驱动。
> 方案 1 里模型自己的 `ModelCache` 只是 backend 就绪前的过渡，退出时删除，不泛化成 blockrt 的缓存库。

### 3.1 目标 backend 抽象（对齐 base_cuda_graph_backend.py）

```
BaseCudaGraphBackend (ABC)
 ├─ capture_session(stream)          # blockrt：DAGCapture 进入权/捕获上下文
 ├─ capture_one(shape_key, forward_fn, capture_inputs, post_warmup_hook)
 │                                    # backend 持有 _graphs；blockrt 只提供 capture_units
 ├─ can_run(forward_batch, shape_key) # backend：shape_key 是否已有 list[GraphUnit]
 ├─ replay_session()                  # backend：重放前调用 GraphUnit.update
 ├─ replay(shape_key, static_forward_batch, **kwargs)
 │                                    # GraphUnit.replay（Session.run）
 ├─ replay_with_input_update(...)     # GraphUnit.update 后 replay
 └─ cleanup()                         # backend 丢掉对应 list[GraphUnit]，不是 blockrt FIFO
```

### 3.3 关键映射（现在 blockrt 内部 → backend 方法）

| blockrt 现状 | 位置 | backend 方法 | 说明 |
| --- | --- | --- | --- |
| `DAGCapture.__enter__/__exit__` | tracer.py:74/78 | `capture_session` | 捕获上下文进出权 |
| `cap.build(...)` | tracer.py:163 | `capture_one` | DAG→Session→按 `shape_key` 缓存 |
| `ModelCache.get_graph(key)` | model_cache.py:201 | `can_run` | 用 `GraphCacheKey` == `shape_key` |
| `compute_graph_cache_key(fbi, ids)` | model_cache.py:117 | shape_key 构造 | 纳入 runner 的 `ShapeKey` |
| `forward` 命中分支 `_run_with_static_tuning` | glm5_2.py:657/685 | `replay` | 只重放，不跑 Python |
| `prewarmer.sync_inputs` | glm5_2.py:666 | `replay_with_input_update` | 动态 KV/slot 写入固定 staging |
| `clear_graph_cache` / 淘汰回调 | model_cache.py:286 | `cleanup` | 释放 C++ Session + 输出 buffer |

映射后各行的**实现归属**（§3.2）：捕获上下文、构图、`_run_with_static_tuning`、单张图的 `update` 留在 blockrt。多图的存取、淘汰时机和键留在 backend。`GraphCacheKey` 退役，由 runner 的 `ShapeKey` 取代；`ShapeKey` 盖不住的维度放在 backend 私有索引，不放进 blockrt。不把 FIFO 或 pin 抽成 blockrt 库。

### 3.4 backend 化后的效果

- **SGLang 的 decode graph runner 统一驱动**：blockrt 不再自己管 `forward` 的缓存分支，
  而是实现 backend 的 `capture_one/can_run/replay`; runner 遍历 `shape_key` 捕获、每步 `can_run` 判定、`replay` 执行。
- **`capture_decode_cuda_graph=False` 的 hack 可去掉**：不再是「两套互斥关一方」，
  而是 blockrt backend 与 `NPUCudaGraphBackend` 一样，作为 runner 的一个可选 backend 被实例化。
- **与现有 `NPUCudaGraphBackend` 同构**：`megakernel-native` 走的 native 捕获也应接同一接口，
  形成「blockrt 整图 backend」与「native/单算子 backend」的统一抽象。
- **多引擎免费搭车（§7）**：因为能力已按 §3.2 分层沉淀为被动库，支持 vLLM 只需再写一份
  薄适配层，图 IR / 融合 / 执行 / 缓存策略零改动复用。

---

### 4.7 对比：如果反过来「全由 blockrt 管理」，能否实现混图混跑？

**结论：图内容层可以，编排层不行——且存在多个结构性不合理点。本方案（backend 化）与它并不冲突于「合图」，分歧在「谁持有图的生命周期」。**

#### 4.7.1 它做不到的部分

「全由 blockrt 管理」= 维持现状架构不动（ModelCache/DAGCapture/Session 都在 blockrt，
SGLang 侧继续 `capture_decode_cuda_graph=False`），在此基础上扩展混图能力。

- **不可行**：混跑不只是合图，还包括 shape 分派、捕获时机、draft/target 区分、prefill/decode runner 区分。这些是 SGLang runner 的语义。全由 blockrt 管理，就要在 blockrt 里再实现一遍 runner。合图本身按 §4：能记成节点的调用进同一张 Session，不把 DirectGraph 留成另一张图。

#### 4.7.2 不合理点（对比本方案）

| # | 不合理点 | 说明 | 本方案（backend 化）如何避免 |
| --- | --- | --- | --- |
| 1 | **层级倒置** | blockrt 定位是引擎无关的「图 IR + 执行库」（tracer/runtime）。让它持有 `GraphCacheKey`、prewarm、淘汰策略，就要把 SGLang 的批处理语义（batch/seq/mask/num_blocks，`model_cache.py:47`）**下沉复制**进 blockrt，每支持一个新模型/新 runner 都要同步改 blockrt | 缓存键用 runner 统一的 `ShapeKey`，批处理语义留在 SGLang；blockrt 无状态（§4.6 终态） |
| 2 | **缓存语义重复且永久分裂** | `GraphCacheKey` vs `ShapeKey` 两套键、两套淘汰（ModelCache FIFO vs runner 捕获策略）。旧树用 `capture_decode_cuda_graph=False`（曾写在 `model_runner.py:1013`）做互斥；当前 `init_cuda_graphs` 在 1265 行，没有这行 | 单一缓存 + 单一键；互斥开关随 Phase 1 移除 |
| 3 | **控制流倒挂** | region 级 fallback 需要「C++ Session 反向回调 Python/SGLang 执行 eager 段」——跨语言边界、难调试、每步有开销 | runner 天然按 `can_run` → 图 / eager 顺序兜底，控制流单向 |
| 4 | **演进耦合** | SGLang `runner_backend/` 已有 full / piecewise / breakable / dedup 多个实现，每演进一次，blockrt 侧都要平行跟进 | blockrt 只实现一次 `BaseCudaGraphBackend` 接口，runner 演进对其无感 |
| 5 | **draft/target 场景重复实现** | EAGLE draft worker 与 target worker 的图管理差异。旧树在 `model_runner.py:1004-1012` 有 `SGLANG_MEGAKERNEL_TARGET_ONLY` 分支；当前文件的 `init_cuda_graphs` 从 1265 行起，没有这个分支 | 复用 runner 现成的 worker 区分逻辑 |
| 6 | **可观测/回归割裂** | SGLang 侧的图捕获指标、日志、`test_native_backend.py` 等回归资产对 blockrt 内部路径不生效，需另建一套 | blockrt 作为 backend 插入后，天然被 runner 的统计/回归覆盖 |

#### 4.7.3 什么情况下「全 blockrt 管理」反而合理

- 混图范围**封闭**在：单模型、decode-only、单一 runner、团队同时完全掌控 blockrt 与 SGLang 两仓；
- 此时它的优势是**少改 SGLang 核心**（`runner_backend/` 完全不动），接口改动小、落地快。
- 但一旦要支持新 runner 语义（piecewise、MTP extend）、多模型或开源协作，维护成本立刻反超——
  这正是 §3 选择 backend 化作为目标形态的原因：图的内容按 §4 收成一张 Session，图的生命周期归 SGLang runner。

---

## 5. 实施路线

本文只保留目标形态：backend 持有 `_graphs`，blockrt 只提供单张 `GraphUnit`。不把 `ModelCache` 泛化成带 FIFO / pin 的 blockrt 缓存库。

---

## 6. 风险与待确认

本节是方案 M 收紧前的记录。逐条对照现行代码：

| 当时的风险项 | 现状 |
| --- | --- |
| C++ Session 是否接受单算子节点（`provider=captured` / native） | 已作废：`provider=captured` 没有生产者，`Session::build()` 直接拒绝；native 算子经 `TORCH_CAPTURE` 走 `KernelBundle` 路径进同一个 `GraphBuilder` |
| 依赖识别跨 region（DirectGraph 用 `_capture_access.dependencies`，blockrt 用 tensor 身份） | 已作废：`DirectGraph` 不存在；依赖按张量身份在 `record` 里建边，标量读回用 `note_scalar_read` 结束当前节点组 |
| MoE 单算子在整图内：SkipInactive callback 契约是否对直入的单算子 region 生效 | 仍有效：`capture_target_graph` 用 `moe_callback_options(num_experts)`，MTP 用 `moe_callback_options(self.num_experts, self.skip_steps)` |
| 性能：方案 N（分片）达不到内核级融合 | 已作废：方案 N 不采用，混图走单张 Session |
| 两套实现并存期的回归（`megakernel` 与 `megakernel-native` 互斥） | 已作废：只剩 `MegaGraphBackend` 一条路径 |

## 8. 一个 step 里怎么组图

本节记录收紧过程。方案 S / N / M / G 没有被采用。现行策略是 §4，图示和伪代码在 §9。

### 8.1 原生算子今天怎么入图

`compile_backend`（`backend.py:76`）先拿 Dynamo 的 FX 图，`pack_swiglu` 只改 FX 上的元数据。入图发生在第一次真实调用：`_Graph.__call__`（`backend.py:45`）调用 `_direct.capture`（`_direct.py:455`）。

这次 forward 在 `observe_launches` 下真实执行。`capture_calls`（`_trace.py:223`）按 Torch dispatch 记下每次调用，并把两次 checkpoint 之间的 CANN launch 挂到这次调用上。

`DirectGraph`（`_direct.py:313`）再按调用顺序处理：

- `_pure`（`_direct.py:47`）要求这次调用有 schema、参数没有写别名、返回值不是 view，tags 里也没有 `nondeterministic`、`dynamic_output_shape`、`data_dependent_output`。
- `_children`（`_direct.py:80`）把一次纯调用里的 launch 收成 cube/vector 子节点。张量要是连续 ND，指针要能对上 ABI，每个输出都要由受支持的 launch 写出。
- 连续成功的子节点收进同一个 `_Scope`（`_direct.py:205`），对应一次 `NativeCall`。
- 下面任一情况会 `flush`：当前 scope 先结束，这次调用留在 `steps` 里，重放时仍调用原来的函数。
  - 调用不满足 `_pure`（view、原地写、有状态）。
  - `_children` 抛 `NotImplementedError`（没有可识别的 launch、ABI 对不上、执行过程中 shape 变了）。
  - cube 的 block 宽度不一致，或 vector 的 block 数大于最小 cube 宽度的 2 倍（`_direct.py:361`）。
- 整图 `eager_only`（`_direct.py:329`）：输出里出现从设备读回的标量、存在 Torch dispatch 之外的 launch，或输入输出树不是静态的。这时不建 scope，整段走原来的 forward。

重放（`DirectGraph.__call__`，`_direct.py:411`）按 `steps` 往下走。`_Scope` 做 MK launch，其余步骤调用原来的函数。某个 scope 的输入签名对不上时，只把这个 scope 退回 eager，后面的 scope 继续。

原生算子进入的是这条 `steps` 列表：能降下的连续 launch 合成一个 `_Scope`，夹在中间的计算留在原位。这里没有 blockrt `Session`，也没有 `torch.npu.graph`。当前流已经在做 NPU graph capture 时，`_Graph` 直接拒绝预热（`backend.py:55`）。

### 8.2 DAGCapture 的边界标在哪里

边界是 `with DAGCapture()` 这一个 context（`tracer.py:74`）。只有 `torch.ops.mk_ascendc.*` 和 `mk_triton.*` 会查它（`blockrt/runtime/registry.py:21`）。context 开着时，算子记录一个 `OpNode` 并返回占位张量，不启动 kernel（`abs.py:40`）。普通 Torch 算子不查这个 context，照常执行，Session 看不见它们。

被下游 MK 算子吃掉的中间张量会 `resize_(0)`。SessionDesc 里地址记 0，C++ 放进可回收池（`runtime/__init__.py:198`）。还要被段外读取的张量，必须在第一次被消费之前 `retain_output`。`glm5_2.py:486` 对 `hidden_states` 就是这样做的：它既进 `lm_head`，又要留给 SGLang。Session 把这些张量标成 External，建图后核对设备地址（`_validate_retained_output_addresses`）。

今天 `__capture` 用一个 `with` 包住 `model.forward` 和 `lm_head`，整步是一张 Session。context 中途不关，就不会出现第二段。

同一次调用里，同一个算子只能进一种捕获。DAGCapture 跳过 launch，DirectGraph 要看到真实 launch 才能收下子节点。混图按算子种类切段，一段只用一种捕获。

### 8.3 「一张图」指哪一种产物

| 产物 | 一个 shape 下有什么 | 现在谁在做 | 中间还有其他计算时 |
| --- | --- | --- | --- |
| 顺序计划 | 按调用顺序排列的段 | `DirectGraph.steps` | 中间计算成为下一段，顺序重放 |
| 一张设备图 | 一个 `torch.npu.NPUGraph` | `NPUCudaGraphBackend.capture_one` 的非 native 分支。`capture_fixed` 是另一套固定地址图 | 录下的是 launch 顺序。中间计算不会融进 MK 的 DAG |
| 一张 Session，或一个 `_Scope` | 一次 C++ 调度能看见的节点 | `DAGCapture` → Session；DirectGraph 里的一个 `_Scope` | 中间计算也变成节点时，才能收进这张图 |

上表是今天已经存在的三种产物。现行方案要的是第三行里的一张 Session，原生算子也记成这张 Session 的节点，不用 `torch.npu.NPUGraph`。做法在 §8.5。

### 8.4 并图什么时候合法

下面三条是收紧前、按「原生 launch 留在 `_Scope`」写的限制。现行方案不再沿用第 1 条里对原地写的排除：view 和原地写都记进当前 Session（§8.5）。没有 `KernelBundle` 的 launch 按 §4 的默认路径进同一张 Session，一次 launch 一个 OpNode。仍然有效的限制是第 3 条。

1. 中间没有这张图看不见的计算。看不见的计算包括普通 eager、原地写、有状态调用、从设备读回的标量、Torch dispatch 之外的 launch，以及 shape 随数据变化。
2. 中间若有计算，这段计算本身要能变成节点。DirectGraph 用 `_pure`、`_children` 和 block 宽度决定能不能留下当前 `_Scope`。DAGCapture 只看见查过 context 的自定义 op。没有查过 context 的 op，不能凭张量身份相同，事后粘进同一张 Session。
3. 跨出本段、还要被段外读取的张量保持真实地址（`retain_output`）。已经 `resize_(0)` 的存储不能再当段间边界。

两段 MK 算子中间夹着一段 eager 时，把两侧抽进同一张 Session、让 C++ 跨过这段 eager 做静态融合，不满足第 1 条。Session 按自己看见的依赖调度，中间那段副作用不在图里。

相邻的 blockrt op 已经在同一个 `with DAGCapture()` 里，这就是今天的整步图。相邻的原生 launch 已经由 `flush` 规则收成一个 `_Scope`（`_direct.py:350`）。这两种合并都在现有代码里。

`_Scope` 上的 `definitions`（name、inputs、outputs、blocks、provider）和 `OpNode.make_session_op_desc` 用的 `KernelBundle` 不是同一套描述。`provider=captured` 是 CANN launch 的指针 ABI，`provider=registered` 是已注册 kernel。Session 现有的 op 来自 blockrt 的 `.o` 和 schema。把 `_Scope` 塞进 Session，要给 Session 增加一种新的 op 来源。

### 8.5 实现路径

实现路径已经确定，就是 §4 的策略。不按方案 S / N / M / G 分叉实现。

`capture_one` 走访整个 `run_once`，能记成 OpNode 的调用收进同一张 Session：

1. 有 `schema_builder` 的算子记指定路径的 OpNode。`mode=DAGGraph` 时只记录，不跑 kernel。〔R1〕服务路径上的 `mk_*` 走这里。`aten.copy_` 不在这次捕获里记成节点。
2. 没有 schema 的设备算子走默认路径。`mode=Eager` 时真实执行。一次 launch 一个 OpNode，不把多次 launch 合成一个。
3. view 记成别名，原地写记成写回原存储的节点。这两类不切图。
4. 上述 OpNode 一起 `build` 成一张 Session，按 `shape_key` 另存。`_graphs[shape_key]` 仍是父类留下的 NPU graph。主机步骤不进这张图。
5. replay 在 `Session.run` 前后跑 `build_batch_info` 和组装 `LogitsProcessorOutput`。图本身只调用一次 `Session.run`。这次重放不调用 `torch.npu.graph`。
6. 上面五步只用于 MK 接得住、并且记录没有被拆开的 shape。接不住的 shape 只留父类的 NPU graph。记录被标量读回或 kind 1 拆开时，不保存这张 Session，replay 走同一 key 上的 NPU graph。同一次 forward 只跑一种。判定见 §4。

切换 `MegaCapture` 的 mode 不新建一张图，也不在 OpNode 进图之后再合并。

路径按有没有 schema 自动分。`add`、`mul`、`index` 在补上 schema 之前走第 2 条。

### 8.6 和先前几条路径的对照

现行方案是 §8.5。下表用来看它和收紧前四条路径的差别。

| | 现行方案（§8.5） | 方案 S | 方案 N | 方案 M | 方案 G |
| --- | --- | --- | --- | --- | --- |
| 一个 step 里的内容 | 一张 Session。`mk_*`、显式 wrapper、默认 wrapper 的节点都在里面 | Session、原生 `_Scope`、eager 按调用自动切成多段 | 同样三类，按事先写好的 region | 段内能并的才并；跨引擎靠 M3 | S 或 N 的多段外面再包一张 `NPUGraph` |
| 捕获模式 | `DAGGraph` 只记录不执行；`Eager` 执行并记节点。两种都进同一张图 | 不区分这两种模式。原生 launch 收成 `_Scope`，其余按原函数重放 | 不区分。region 名单决定谁进哪张图 | 同 S 或 N，再判断相邻段能不能并 | 先按 S 或 N 切好，第二趟用 `torch.npu.graph` 录重放 |
| 中间夹着其他计算 | 能记成节点的（含 view、原地写、Eager 下的设备算子）留在这张 Session 里 | 成为下一段，顺序重放 | 落在 region 之间，顺序重放 | 中间计算 Session 看不见时不能并，退回分段 | 成为设备图里的下一段 launch |
| 什么时候不使用这张 Session | 读回标量并据此选择后面的 Python，或 kind 1 落在两组张量算子中间。这个 shape 改走同一 key 上的 NPU graph | 每次算子种类变化，或 `_Scope` 的 `flush` | 每多写一个 region | 不能并进 Session 时 | 不减少段数，只是外面多一层设备图 |
| 重放 | 主机步骤在一次 `Session.run` 的前后。`_graphs` 里仍是 NPU graph | `Session.run`、`_Scope`、原函数交替 | 按 region 名单逐段重放 | 合并成功的一段 `Session.run`，其余仍分段 | 一次 `NPUGraph.replay` |
| 已有代码能复用的部分 | `DAGCapture`→Session；显式 wrapper 用 `ops/tensor_copy.py`、`tensor_arithmetic.py`、`tensor_index.py` 已有的 lowering | `DirectGraph.steps`；DAGCapture 目前是整步一段 | 没有这段编排 | M2 已有；M1 是今天的整步；M3 没有 | `NPUCudaGraphBackend` 会录 `torch.npu.graph`，不会录 Session |

差别集中在三处。现行方案把能记成节点的调用收进一张 Session，S 和 N 把它们分成多段各自重放。`Eager` 在现行方案里仍然进图，在 S 里会变成原函数重放。G 是在已经切好的多段外面再包一层 `torch.npu.graph`，现行方案不这么包。MK 接不住的 shape 是另一条路：整次 forward 只录父类的 NPU graph，不建 Session，也不是 G 那种「Session 外面再套一层」。

### 8.7 组图设计点

组图的现行结论在 §4 与 §9。本节把收紧过程中的三个问题改写成设计点，并标出现行实现。

| 设计点 | 现行实现 |
| --- | --- |
| 整步记录成一张 Session | `MegaGraphBackend._capture_session` 只记录模型自己的 build：target 走 `capture_target_graph`，draft 走 `_suffix_build`（融合）或 `_step_build`（分步），宿主 forward 在 `MegaCapture` 之外。单段且未 `rejected` 才发布；多段或 `rejected` 就关掉全部 runtime，这个 `shape_key` 重放已留下的 NPU graph。同一次 forward 不混用 |
| 捕获模式不切图 | `CaptureMode` 的 `DAG` / `EAGER` 今天记录行为相同（观察层已移除）；嵌套捕获只改当前捕获，不新开节点列表 |
| 按注册表分路，不维护算子名单 | 注册进 `TORCH_CAPTURE` 的算子由 `CaptureAux` 在 dispatch 层记节点，`mk_*` 走自己的 `KernelBundle`；未注册的设备 launch 不进图。`operators/native` 当前有 31 个算子，其中没有 `copy_` 与 `index` |

### 8.8 按当前 forward 的形状定底（收紧过程）

§8.8 是按当时 forward 形状做的记录。组图结论以 §4 和 §8.5 为准。

`capture_one` 录的是 `DecodeCudaGraphRunner` 的 `run_once`（`decode_cuda_graph_runner.py:1104`）。megakernel 模式下它进 `Glm4MoeForCausalLM.forward_megakernel`。这个函数前后是宿主逻辑，中间才是 MK 模型：

- 模型之前：`build_batch_info`、可选的 dump。dump 里对 `kv_seq_len` 做 `.item()`，再 `index_select` / `torch.cat`（`glm4_moe.py:1976` 起）。这是主机同步和按步变化的下标，不能收进 Session，也不能收进 DirectGraph。
- 模型：`Glm52MegaModel.forward`，embed → 各层 → norm → `lm_head`。TP=1 的 embed 是一次 `gather_v2`（`glm5_2_model.py:77`）。层和 norm 走 `mk_ascendc` / `mk_triton`。今天的 `__capture` 用一个 `with DAGCapture()` 包住这段。
- 模型之后：`mark_complete`、按层 dump、拼 `LogitsProcessorOutput`。这是 Python，用的是 `retain_output` 留下的 logits 和 `last_hidden_states`。

TP>1 的 embed 是现成的反例。`glm5_2_model.py:73` 的注释写明：对 `gather_v2` 的捕获占位做普通 PyTorch mask，会在图外求值，把 embedding 和它要当 residual 的那份张量断开。所以 TP=1 故意收成一个 mk op。decoder 层里没有这种夹层。

MTP draft（`glm5_2_mtp.py`）里有 `argmax` 之后再 `scatter` 的 Python 循环，输出里有设备读回的标量。DirectGraph 会把这种图标成 `eager_only`。它不是本期 target decode 的第二段。

由此得到四条和决策有关的事实：

1. 已验证的 target decode，MK 模型内部是一段连续的 mk op。方案 S 在这段上走一遍，切出来的还是一张 Session，和现在的 `__capture` 相同。
2. 方案 S 如果去切整个 `run_once`，会碰到 `.item()`、dump 和 `mark_complete`。这些要么把图打成 `eager_only`，要么在每次换手时 `retain_output`。切出来的段不是可融合的算子段。
3. 方案 N 的第一份名单可以只有一段，名字就是 `mk_model`，范围等于现在的 `__capture`。`capture_one` 的重放列表长度为 1。DirectGraph 要混进来时，是往这份名单加一段，并写清它读哪几个 External 张量。没有这段声明之前，没有第二段的地址契约可测。
4. 方案 G 包住的是重放，不是捕获。现在列表里只有一次 `Session.run`（`runtime/__init__.py:341`），C++ 已经在这次调用里调度完整段。再套 `torch.npu.graph` 少掉的 host launch 只有这一次。同时 `_warmup_static` 和 DirectGraph 预热都拒绝 capturing 流（`backend.py:55`，`_direct.py:293`）。MoE callback 和 replay 前的 `sync_inputs` 也要留在图外。段数变成 2 段以上、而且每段都是多次小 launch 时，再评估 G。

M1/M2 不是另一条底。M1 就是 `mk_model` 这一个 `with`。M2 是 DirectGraph 已有的 `flush`，名单里还没有原生 region 时不会被调用。两条都保持打开，避免现有段内融合退步。

上面这四条还没把「模型 forward 外面的算子」算进去。`capture_one` 录的是 `run_once`，它调用的是 `ForCausalLM.forward`，不是 `Glm52MegaModel.forward`。

`Glm4MoeForCausalLM.forward`（`glm4_moe.py:1390`）先跑 `self.model`，再跑 `self.logits_processor`。后者在模型外面，里面有剪枝、`_compute_lm_head`、可选的 TP all-gather、写 logits buffer（`logits_processor.py:332`、`646`）。`run_once` 在这次 forward 返回之后还会跑 `capture_tail_hooks`（`decode_cuda_graph_runner.py:1110`）。

两条 MK 路径对这段的处理不一样：

- target decode 的 `forward_megakernel` 不调用 `logits_processor`。`lm_head` 在 `Glm52MegaModel` 里面，返回前只是把已有 logits 装进 `LogitsProcessorOutput`（`glm4_moe.py:2078`）。模型前面还有每次 step 都要做的 `build_batch_info`。
- draft 的 `forward_megakernel_mtp` 在 MK 给出 hidden 之后，显式调用 `self.logits_processor`（`glm4_moe.py:2405`）。这里的 matmul、gather、拷贝都在模型外面。

方案 3 的 replay 只重放 `capture_one` 存下来的图，不会再执行 Python forward。模型外面的算子若没进这张图，replay 时就不会跑。

| 路径 | 模型外面的算子会怎样 |
| --- | --- |
| S，扫描整个 `run_once` | 顺序能留住。`build_batch_info`、dump 里的 `.item()`、`LogitsMetadata` 的分支留在原函数。`_compute_lm_head` 若满足 `_pure`，收成 `_Scope`。不会并进 Session。dump 的设备标量可能把尾部整段打成 `eager_only`，执行仍然按原函数走，只是没有图。 |
| N，名单只有 `mk_model` | 接不住。replay 只跑 Session。draft 的 `logits_processor` 和 `capture_tail_hooks` 不会再执行。target 上现在碰巧没有第二段 kernel，这个漏洞在 draft 上是实的。 |
| N，名单是 `mk_model` + `after_model` | 接得住。`after_model` 放 `logits_processor` 和 `capture_tail_hooks`。target 上这段当前只是把 Session 已经算好的 logits 交出去。draft 上这段是真计算：能降下的 matmul 用 M2，其余调用按原函数重放。 |
| G | 只包已经切好的段。`logits_processor` 里的 Python 分支不会进设备图。它不能补上「名单里漏了模型外面」这件事。 |

`build_batch_info`、dump、`logits_processor`、`capture_tail_hooks` 都在同一次走访里。能降下的收成 `_Scope` 或 Session，不能降下的留成原函数段。依赖本步 batch 的下标不冻进 Session，重放时用本步输入再跑那一段。

### 8.9 多段和合并，不假设段数

方案 N 的容器是一张有序列表。长度可以是 0、1 或多段，方案本身不规定段数。「两段：`mk_model` + `after_model`」和「模型前没有算子」是按当前 GLM 调用填的一份名单，不是 N 的能力上限。

N 自己不合并。名单上相邻的两段保持两次重放。合并是方案 M：

- M1：相邻的 blockrt op 收成一张 Session。中间若有 Session 看不见的计算，context 关掉，前后各是一段。
- M2：相邻、能降下的原生 launch 收成一个 `_Scope`。`flush` 之后就是下一段。
- M3：把 `_Scope` 和 Session 收成同一张 Session。本期不做。

所以「多段 + 合并」是 N 的列表加上 M1/M2，不是 N 单独完成的。合并只发生在相邻且合法的段上，合完之后列表变短。模型前、模型中、模型后都按同一条规则处理，不单独假定某一侧为空。

事先写死的名单做不到这件事。名单没写上的调用，replay 不会跑。要段数和位置都随 forward 变化，走访必须覆盖 `run_once` 里的每一次调用。

下面这条是当时的推荐，已被 §9 替换：Eager 也进同一张 Session，不再把原生算子留成单独的 `_Scope`，也不套 `torch.npu.graph`。

~~**推荐（待确认）：一次 `capture_one` 走访整个 `run_once`。相邻合法段用 M1/M2 合并。`_graphs[shape_key]` 存合并后的有序列表，长度不固定。事先写死的 region 只作验证。不上 G，不做 M3。**~~

换手处被下一段读取的张量做 `retain_output`。`.item()` 并据此选择后续调用时，Session 在这里断开。§8.10 到 §8.12 里「aten 单独成 `_Scope`、图外按原函数重放」是收紧前的分析，现行做法见 §9。

### 8.10 为什么曾经推荐 N，以及 S 加上入口/出口标记

曾经推荐 N，是因为当时看到的 forward 只有一块连续的 MK，一份写死的名单就能把现有 `__capture` 原样留下，不必新写走访。N 也不碰到「同一次调用里 DAGCapture 不启动 kernel、DirectGraph 却要看真实 launch」这件事：MK 段继续用现在的 `with`，外面的函数单独再捕一次。

这个理由依赖两件事：段的个数和位置事先知道，以及名单不会漏调用。这两件在 `run_once` 上都不成立。模型前、模型后、draft 的 `logits_processor` 都会变。名单漏掉的调用，replay 不会跑。

S 是更通用的切法。它不规定段数，也不规定 MK 段在列表的第几位。MK 段的入口和出口仍然由模型标记，就是现在的 `with DAGCapture()`。走访看到标记就收成一张 Session（M1），标记外面的调用按 DirectGraph 的 `flush` 切段（M2）。标记可以出现零次或多次。模型前有计算时，它自然成为标记之前的段。

### 8.11 更多 native 算子混入时，选择变不变

底不变，仍然是 S。native 算子变多，改变的是一段 MK 会被切成几段、M2 合掉多少、以及以后要不要为融合加 M3、为提交开销加 G。

按插入的疏密分四种，走访规则相同：

| 形态 | 走访得到什么 | 对选择的影响 |
| --- | --- | --- |
| native 只在整块 MK 的前面或后面（当前 target 的打包，draft 的 `logits_processor`） | 一张 Session，前后各若干原函数段或 `_Scope` | 和现在的结论一样 |
| 少数几块连续的 native（某一层、TP embedding 的 mask、lm_head 留在 SGLang） | 每块 native 把 MK 拆开。块内部若是连续可降的 launch，M2 收成一个 `_Scope` | 底仍是 S。手写标记要从「模型前后各一个 `with`」变成「每块连续 MK 一个 `with`」 |
| 算子级交错：mk、aten、mk、aten | 每个 aten 都是边界。M1 合不出跨过它的 Session。能降下的 aten 自己成 `_Scope`，不能降下的留原函数 | 执行顺序仍然正确。MK 侧的静态融合退回到两段 MK 各自的内部。要跨过这个 aten 合成一张 Session，才需要 M3 |
| 数据相关或通信（MTP 的 `argmax` 后再 `scatter`；Torch 的 HCCL） | 标量回读让该段 `eager_only`（`_direct.py:329`）。HCCL 在 DirectGraph 里是主机提交包，不是 AICore 子节点（`_hccl.py` 开头）。未知集合通信留在原调用。blockrt 自己的 `allreduce` 只有在 `DAGCapture` 里才成为 OpNode | 这些调用留在列表里按原函数重放。G 录不进 `.item()` 和 Python 分支。M3 也吃不下未建模的集合通信 |

TP>1 embedding 已经是算子级交错的例子。`glm5_2_model.py:73` 说明：`gather_v2` 的占位张量一旦拿去做 `torch.where` 和乘法，求值发生在图外，embedding 和后面要当 residual 的那份张量就断开。一个包住整段模型的 `with DAGCapture()` 盖不住这种洞。洞的两边要各有入口和出口，或者走访在遇到非 mk 调用时先结束当前 Session。

因此：

- S 和 N 的取舍不变。洞越多，事先名单越容易漏。走访仍然是切段的来源。
- M1/M2 继续叠在走访上。native 若是成块的纯 launch，M2 把它们收成少量 `_Scope`，段数不会等于 aten 调用次数。
- 能进 Session 的 native launch 走 M3，和相邻的 blockrt op 在同一张图里。进不去的调用留在图外按原函数重放。合法性仍是 §8.4：中间有 Session 看不见的计算时，不能为了合成一张图把两侧抽到一起。
- 不用 G。提交开销不靠 `torch.npu.graph` 解决。

标记的粒度要跟着洞变。连续的 MK 一块一个 `with DAGCapture()`。一块标记内部再出现 native 调用时，走访先看这次调用能不能变成 Session 节点。能，就留在当前 Session 里。不能，就结束当前 Session，这次调用按原函数留下，后面的 MK 另开一块。

### 8.12 原生算子进 MK 的图，不套 NPU graph

MK 接得住的 shape，目标是一张 Session。blockrt 的 `mk_*` 算子和能降下的原生 launch 都是这张图的节点，重放只调用一次 `Session.run`。不使用 `torch.npu.graph` 把这张 Session 包起来，也不把 `NPUCudaGraphBackend` 的 `NPUGraph` 当作它的外壳。接不住的 shape 不进入这张 Session，整次 forward 单独录一张 NPU graph。

原生 launch 的记录沿用 `capture_fixed` 的观察：`observe_launches` 看见 function、blocks、kind、参数包和地址槽。一次 launch 一个 OpNode，不把连续 launch 收成一个节点。重放不再另建 FixedGraph。`Session::buildOpGraph` 对 `provider=captured` 的节点使用 `NativeCall` 已有的粗粒度 schema 和 `CAPTURED_NATIVE_FLAG`，和 `mk_*` 插进同一个 `GraphBuilder`。`KernelBundle` 节点仍走 `addOpWithShapeInfer`。一次 forward 一次 `Session.run`。target 与 draft 分开，每个 `shape_key` 各一张。

走访仍然先跑。能记成节点的调用留在当前 Session，包括 `mode=Eager` 下真实执行并观察到的 launch。读回标量并据此选择后续 Python 调用时，当前 Session 结束。主机步骤留在 `Session.run` 前后。终态不保留「Session 一段、FixedGraph 一段」的两张图。

### 8.13 显式 wrapper 和默认 wrapper

进同一张 Session 的有两条 wrapper，显式的优先。

**显式 wrapper（细粒度）。** 针对一个 Torch 算子手写，调用点改走这个 op。形式和现在的 `mk_ascendc` 相同：`DAGCapture` 开着时 `OpNode.from_capture` 然后 `record`，关着时调用原来的实现。节点带自己的 `KernelBundle`、schema 和 tiling，`make_session_op_desc` 能直接描述它。

**默认 wrapper（按观察到的 launch）。** 调用点仍然是原来的 aten。显式 wrapper 没有接住这次调用时，`mode=Eager` 下算子真实执行，`observe_launches` 记下这次设备 launch。一个 aten 可以对应多次 launch，每次 launch 一个 OpNode。节点字段是 name、inputs、outputs、blocks、`provider=captured`，各自带这次的 function，不保存 Python 函数，也不把多次 launch 合成一个 OpNode。这些 OpNode 和前后的 `mk_*`、显式 wrapper 进同一张 Session，由 `Session::buildOpGraph` 插进同一个 `GraphBuilder`。对不上调用的 launch、以及从设备读回标量，不收进这张图。

方案 S 的走访规则变成：

- 走访按 `run_once` 的调用顺序记录。
- 显式 wrapper、默认 wrapper 收进来的节点、已有 `mk_*`，在同一次 `DAGCapture` 里都是 `OpNode`，收成一张 Session。
- `MegaCapture` 的 mode 只决定捕获这一趟要不要真实执行算子，不决定这段在不在图里。`mode=DAGGraph` 等于今天的 `DAGCapture`：记 `OpNode`，不跑 kernel。`mode=Eager` 捕获时真实执行，同时把这次调用记成同一张 Session 的节点。没写 `with` 的代码按 `Eager` 捕获：真实执行，并且进图。
- Eager 节点和前后的 `mk_*`、显式 wrapper、默认 wrapper 收成一张 Session。replay 走 `Session.run`，不再把 Eager 那段退回 Python 原函数。来回切换 mode 不切图。
- 只有无法记成节点的调用才让这张 Session 不能用，例如从设备读回标量并据此走了另一条 Python 分支，或 kind 1 落在两组张量算子中间。这时不把后面的节点再开一张 Session 来重放，这个 shape 改走已经留下的 NPU graph。
- 同一趟记录里，`DAGGraph` 不产生真实数值。后面的 `Eager` 若在这一趟里读取它的输出，读到的是占位张量。需要真实数值时，先做一次真实执行的 warmup，再做只记录节点的那一趟。这不额外拆图。

显式 wrapper 覆盖了某个 aten 时，默认 wrapper 不再为这次调用记第二个节点。默认 wrapper 记下的是 `observe_launches` 看到的每次设备 launch，一次 launch 一个 OpNode。这些 OpNode 落在这张 Session 里，不另建 FixedGraph，也不再合并。

### 8.14 组图选择

U1、U4 已由两种路径定下。U2、U5 按「Eager 也进同一张 Session、replay 走一次 `Session.run`」收紧（2026-11-23）。有没有 schema 自动分路，不再用一份算子名单决定谁进图。U3 只记录哪些算子已经带了 schema、哪些还走默认路径。

| 编号 | 状态 | 事项 |
| --- | --- | --- |
| U1 | 已确认 | 没有显式 wrapper 的算子走默认 wrapper。记下 `observe_launches` 看到的每次设备 launch，一次 launch 一个 OpNode，并入当前 Session。不把多次 launch 合成一个 OpNode。不记 Python 函数，不另建 FixedGraph。 |
| U2 | 已收紧 | 默认 wrapper 的节点在 `Session.run` 时按捕获到的 launch 发射，不回调 Python。字段与 `NativeCall` 的 `provider=captured` 相同。显式 wrapper 仍用自己的 `KernelBundle`。 |
| U3 | 当前验证集已定，名单继续加 | 见 §8.16。当前只把 megakernel 已有 native 实现、且出现在 GLM5.2 模型 forward 之外的算子做成显式 wrapper。其余先走默认 wrapper。 |
| U4 | 已确认 | 显式 wrapper 在调用点。默认 wrapper 在 dispatch。显式优先。 |
| U5 | 已收紧 | view 记成别名，不单独发射 kernel，也不切图。原地写记成写回原存储的节点，不切图。从设备读回标量并据此选择后续 Python 调用时，这次读回断开 Session。 |

### 8.15 U2 和 U5

默认 wrapper 的节点要能被 `Session.run` 重放，replay 时不能再进 Python。`mode=Eager` 捕获时算子真实执行，这次执行的设备 launch 就是节点要重放的内容。节点记下这次 launch 的 kernel、指针和 block，Session 按这个描述发射。这和 DirectGraph 的 `_children` 看到的是同一次 launch，区别是节点进当前 Session，不再单独成为一个 `_Scope`。

`mode=DAGGraph` 不跑 kernel，默认 wrapper 在这一模式下看不到设备 launch。因此走默认 wrapper 的原生算子用 `mode=Eager` 捕获。已经有 `KernelBundle` 的显式 wrapper 和 `mk_*` 继续用 `DAGGraph`，只记录不执行。两种节点仍然进同一张 Session。

三类调用分开处理：

- **view** 没有设备 launch。默认 wrapper 把它记成输入存储上的别名（shape、stride、offset），不生成 kernel 节点，不结束 Session。后面的算子继续用这份别名。
- **原地写** 有设备 launch，并且写回已有存储。节点的输出与被写的输入是同一块存储，沿用现在 `record` 里对原地写调用 `retain_output` 的约定（`tracer.py:133`，方法定义在 144 行）。不因为「不是纯函数」而切图。
- **读回标量再分支** 没有静态的后续节点。`.item()` 以及用这个值选择下一次调用的 Python，默认 wrapper 无法把后面的调用收进当前 Session。这次读回结束当前 Session。读回之前的节点仍是一张图。

U3 不阻塞这套规则。显式 wrapper 用在默认节点的 kernel 或 tiling 不够的算子上。当前验证集和以后怎么加，见 §8.16。

### 8.16 U3：当前验证哪些显式 wrapper

显式 wrapper 的名单会继续加。当前阶段只取两边的交集：`megakernel/python/megakernel/ops` 里已经有 native 实现，并且这个算子出现在 GLM5.2 的 `Glm52MegaModel.forward` 外面。验证的是「模型外的算子记成 `OpNode`，和模型内的 Session 融成一张图」。不在这个交集里的算子先走默认 wrapper。

〔R1〕下面这份「模型外算子进同一张 Session」仍是以后的显式 wrapper 目标，不是当前服务捕获。当前 target / draft 的 handoff 填缓冲在 `MegaCapture` 外完成，replay 用 `unit.update` 重填，不把这些 `copy_` 编进 Session。target 的 `forward_megakernel` 在模型外没有第二段 kernel，`lm_head` 已经在模型里面。dump 里的 `.item()` 不进这张图。原先列为模型外、准备进图的调用是 draft padding 的 `copy_`，以及 `logits_processor` 里的下标选择、`logit_scale` 的 `mul_`、logits buffer 的 `copy_`（`glm4_moe.py:2390`、`logits_processor.py:676`、`859`）。

| 当前显式 wrapper | 已有实现 | 模型外的出现位置 |
| --- | --- | --- |
| `aten.copy_`（含 `tensor_copy` 已接纳的同族 copy） | `ops/tensor_copy.py`、`ops/sdk_view_copy.py` | MTP padding；logits buffer 的 `copy_` |
| `aten.add` / `aten.mul`（含对应的原地形式，`tensor_arithmetic` 已接纳的） | `ops/tensor_arithmetic.py` | `logits_processor` 的 `logit_scale` `mul_` |
| `aten.index_select`、`aten.embedding`、`aten.index` | `ops/tensor_index.py` | `logits_processor` 按 sample index 取 hidden |

〔R1〕这三项现在不进服务 Session。`copy_` 现有的 `copy_kernel` 经 `@native` 包成 `_NativeKernel`，不是 BlockRT 编译器要的 `JITFunction`，签名也不是 `(io_tensors, tile_id, tile_count)`。等有可编译的 mega-kernel 之后，再按有没有 schema 分路径：`copy_` 走指定路径，`add`、`mul`、`index` 在补上 schema 之前走默认路径。

先不做成显式 wrapper 的：

- `logits_processor` 里的 `lm_head` 矩阵乘、TP all-gather、`log_softmax`。megakernel 里有 `batch_matmul` 等实现，但是当前验证先不包进来。
- `ops/tensor_reduce.py` 的 ArgMax、attention、norm、量化 matmul。它们要么已经在模型内部用 `mk_*` 覆盖，要么不在这条模型外的路径上。
- dump 的 `.item()`、`index_select`。那是调试路径，读回标量会断开 Session。

以后新增显式 wrapper 仍用同一条标准：已有 native 实现，并且需要比默认 wrapper 更明确的 kernel 或 tiling。加上之后组图方式不变。

---

### 9.1 捕获时怎么收成一张图

```mermaid
flowchart TD
    A["capture_one：父类留下 NPU graph"] --> B{"target_route / forward_ready"}
    B -->|"HOST"| C["只有 NPU graph"]
    B -->|"GENERIC / SHORT"| D["_capture_session：open_native_capture() 记录模型 build"]
    D --> E{"capture.rejected 或 segments() > 1"}
    E -->|"是"| F["_close_unit，不写表；这个 shape 重放 NPU graph"]
    E -->|"否"| G["all_admit(unit is not None)"]
    G -->|"任一 rank 拒绝"| F
    G -->|"全部通过"| H["写 _sessions / _short_verify_sessions / _step_sessions"]
```

`CaptureMode` 的 `DAG` / `EAGER` 记录行为相同，切换不切图。

### 9.2 捕获与重放的时序

```mermaid
sequenceDiagram
    participant R as decode / EAGLE draft runner
    participant B as MegaGraphBackend
    participant C as MegaCapture
    participant S as Session

    R->>B: capture_one(shape_key, forward_fn, capture_inputs)
    B->>B: 父类 capture_one：两次 warmup + 整张 NPU graph
    B->>B: target_route / forward_ready，agree_target_route
    alt 路由给出 Session
        B->>C: _capture_session 记录模型 build（target / suffix / step）
        C-->>B: GraphUnit（单段且未 rejected）
        B->>B: all_admit(unit is not None)
        B->>B: 写 _sessions / _short_verify_sessions / _step_sessions
    end
    R->>B: replay(shape_key, static_forward_batch)
    alt target 且路由给出 Session
        B->>S: unit.update(info, ids, positions)
        B->>S: unit.replay()
        S-->>B: logits / hidden
        B-->>R: LogitsProcessorOutput（_copy_output 双缓冲）
    else 其它
        B->>B: 父类 replay：NPUGraph.replay
    end
```

### 9.3 伪代码

```python
def capture_one(shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None):
    # 父类先做两次 warmup 并留下整张 NPU graph；_graphs[shape_key] 不被 Session 盖掉。
    super().capture_one(shape_key, forward_fn, capture_inputs, post_warmup_hook)
    batch = capture_inputs or captured_batch_from_hooks()
    route = target_route(batch, generic_ready=..., short_ready=..., capture=True)
    route = agree_target_route(route)      # MIN 投票；replicated 模式直接用本地判定
    if route:
        _capture_session(shape_key, batch)  # 记录 + all_admit + 写表
    if route == TargetRoute.SHORT or nextn_short_verify:
        _capture_session(shape_key, batch, short=True)


def replay(shape_key, static_forward_batch, **kwargs):
    if role == "target" and static_forward_batch is not None:
        generic = _sessions.get(shape_key)
        short = _short_verify_sessions.get(shape_key)
        route = target_route(batch, generic_ready=generic is not None,
                             short_ready=short is not None)
        if route:
            unit = short if route == TargetRoute.SHORT else generic
            step = _build_target_step(batch, batch.input_ids, batch.positions, short=...)
            unit.update(step.info, step.ids, step.positions)  # 地址失配抛 AddressChangedError
            unit.replay()                                     # 一次 Session.run
            logits, hidden = unit.outputs
            return LogitsProcessorOutput(
                next_token_logits=_copy_output((shape_key, "logits"), logits),
                hidden_states=_copy_output((shape_key, "hidden"), hidden) if verify else None,
            )
    return super().replay(shape_key, static_forward_batch, **kwargs)
```

`_capture_session` 里的 staging（`block_tables.zero_()`、draft 的 `suffix` 输入）在 `MegaCapture` 之外完成，replay 由 `unit.update` 重填。draft 的两条路径见 §4。

## 10. 实现缺口

对照 §8.5 与现行代码。缺口已经关闭或作废的标在「现状」列。

| 编号 | 当时的缺口 | 现状 |
| --- | --- | --- |
| T1 | `MegaCapture` 能在 `DAGGraph` / `Eager` 之间切换，嵌套不新开节点列表 | 已落地；两个模式今天记录行为相同（观察层移除），枚举保留 |
| T2 | `ObserveLaunches` 对一次 host 参数包 launch 记一个 OpNode | 已作废：观察层随 native 执行层移除，`record_captured_launch` 没有调用方 |
| T3 | 服务捕获不记 `copy_`；`add` / `mul` / `index` 没有 schema | 现行按 `TORCH_CAPTURE` 注册表决定：`add` / `muls` / `cast` / `select_v2` 等 31 个算子已注册，`copy_` 与 `index` 未注册、不进图 |
| T4 | 建图时换槽：`bindCapturedIo` 在 `bindOpHandles` 之后改槽，`static` 调 `prepareCaptured` | 不可达：没有生产者，`Session::build()` 拒绝 `provider == "captured"` |
| T5 | target 与 draft 都记录模型自己的 build | 已落地：`_capture_session` 分别走 `capture_target_graph`、`_suffix_build`、`_step_build` |
| T6 | 插件 backend 挂载 | 已落地；`ModelCache` / `execute_only` 已从插件删除 |
| T8 | `CaptureAux` 在模型 build 打开的 `MegaCapture` 里记 view 别名 | 部分：`CaptureAux` 只处理注册过的 overload 与标量读回（`note_scalar_read`）；view 与原地写由各算子 wrapper 在 `record` 里处理 |
| T9 | 不建 steps 列表 | 已落地：主机步骤留在 `Session.run` 前后；多段时整张 Session 丢掉，改走 NPU graph |
| T10 | `.item()` 结束节点组 | 已落地：`aux_mode.py` 对 `aten._local_scalar_dense` 调 `capture.note_scalar_read()` → `_close_nodes()` |

收尾前以 §4、§9 与 §12 为准。`bindCapturedIo` / `prepareCaptured` 仍在 C++ 里，但当前没有生产者，`Session::build()` 会拒绝这条路径。

### 11.5 适配分支相对分叉点

对照的是 `sglang` 分支 `codex/ascend-glm52-megakernel` 相对并入的 `upstream/main`（`d96ae9588b`）。净差 17 个文件，+368/−7。本地 `origin/main`（`e75e3b8a98`）更早，用它做 diff 会卷进无关的上游提交。第一条 megakernel 提交 `2dee1b6708` 的父提交是 `c09ff83ef4`。这两个点上，NPU 的 `resolve_decode_backend` 都是直接返回 `NPUCudaGraphBackend`。

| 差异 | 哪边合适 | 处理 |
| --- | --- | --- |
| 文档写 `init_cuda_graphs` 关掉 capture | 代码和主干。分叉点上没有这几行 | 改文档，见 T7。不往主干加这几行 |
| `resolve_decode_backend` 里直接问插件 | 文档的 AROUND。分支曾加过 5 行，已删 | 保持现状。选择只在插件 `register()` |
| `capture_inputs=forward_batch` | 代码。父类参数本来就有，§4 的分叉需要这个 batch | 保留这一处。循环结构不改 |
| target 在 `execute` 里调用 `try_target_graph` 并提前返回 | 文档。成功路径应是 `load_batch` 然后 `backend.replay(shape_key)` | 已删掉提前返回。`replay` 用 `target_supported` 决定跑 Session 还是同一 key 上的 NPU graph |
| 捕获通过但重放可能失败 | 需要 fallback。`shape_key` 不含 greedy、embedding、proxy，draft 的 `can_decode` 还要看 scheduler batch | 建 Session 的同时保留父类 NPU graph。同一次 forward 只重放一种 |
| draft 的 `execute(batch=)` / `execute_draft_graph` | 一次 `Session.run` 产出多步 token。`replay` 没有 scheduler 的 `batch`。多张 draft 图时不能用最后一次捕获的那张 | 保留 `propose_chain`。runner 把和 NPU graph 相同的 `ShapeKey` 传进来，按 `_sessions[shape_key]` 取。没有这个键就返回空，再重放这个键的逐步 NPU graph |
| `kernel_plugins/npu/eagle.py` 和 `init_eagle_draft_runtime` 的薄钩子 | 代码。钩子必须留在 worker 上才能把 scheduler batch 交进去；图的重放仍是插件 backend 的 `execute_draft_graph` | 保留。不把这段准入塞进 `replay` |
| PD 的 `npu_draft_kv_generation` | 不在这张图的设计里 | 不动 |

---

## 12. 收尾前要核对的差异

本章是 2026-11-23 对照当时设计和代码的清单。**多数结论已被代码推翻**（`ModelCache`、`ObserveLaunches`、`mode` 语义都已变化），逐条现状见 §13；本节只保留仍然成立的部分。

### 12.1 已经对齐

`resolve_decode_backend` 不内嵌选择，backend 由 `Binding.graph_backend()` 返回（宿主 `install_npu_megakernel` 安装）。target 成功路径是 `load_batch` 然后 `backend.replay`。同一个路由决定走 Session 还是这张 key 上的 NPU graph，一次 forward 只跑一种。动态输入用 `GraphUnit.update`，不走 `replay_with_input_update`。draft 的融合 suffix 仍走 `execute_draft_graph`。

`MegaCapture` 嵌套只改当前捕获，不新开节点列表。外面已经开着捕获时，`capture_units` 记进这一张，不再另开。宿主 forward 不放进这张 capture。handoff 的 `copy_` 在 `MegaCapture` 外执行，不记成 `OpNode`；replay 由 `unit.update` 重填缓冲。`cleanup` 关掉三张 Session 表里的每个 unit（多段图关掉 `segment_runtimes` 里的其余 Session）。

### 12.2 代码更合适，保持不动

| 差异 | 为什么留着代码 |
| --- | --- |
| draft 不进 `replay(shape_key)` | 一次 `Session.run` 产出多步 token，而且 `replay` 看不到 scheduler 的 `batch`。融合路径按 runner 传入的 `ShapeKey` 从 `_sessions` / `_short_verify_sessions` 取；分步路径走宿主的两个声明式槽 |
| `eagle.py` 与 draft runtime 的薄钩子 | 钩子必须留在 worker 上才能把这份 batch 交进去。融合路径的重放是 `execute_draft_graph`；分步路径是 `owns_draft_round` / `run_draft_step` → `draft_step.run_step` |
| 主机步骤没有单独的 steps 列表 | 现行不建 steps 列表。多段时整张 Session 丢掉，改走 NPU graph，不按段重放 |
| 三态路由与 TP 投票 | `TargetRoute`（HOST / GENERIC / SHORT）加 `agree_target_route` / `all_admit` 的 MIN 投票，replicated 输入时用 `replicated_target_decline` / `replicated_draft_decline` 跳过集体投票。§4 的二态「校验通过 / 不通过」表达不了 short verify 和跨 rank 一致性 |
| 双缓冲输出隔离 | `_copy_output` 让返回给宿主的张量与 Session 隔离：同一 key 交替用两块缓冲，返回的 tensor 能活到下一次重放之后 |
| 捕获提交也是集体决策 | `_capture_session` 用 `all_admit(unit is not None)` 决定是否发布这张 Session；任一 rank 拒绝就在所有 rank 上丢弃（含旧缓存项），replay 不再需要第二次投票 |

---

## 修订记录

| 编号 | 日期 | 修改 |
| --- | --- | --- |
| R1 | 2026-11-25 | 服务捕获不再用 `LowerCopies` 把 `aten.copy_` 记进 Session。target 的 handoff `build` 和 `block_tables.zero_()` 挪到 `MegaCapture` 外，与 draft 的填缓冲相同；捕获里只记录模型自己的 `build`。原因：`copy_kernel` 是 `@native` 包出来的 `_NativeKernel`，BlockRT 编译器要求 `JITFunction`，并且签名也不是 `(io_tensors, tile_id, tile_count)`。这些拷贝在 replay 时由 `unit.update` 重填。§8.16 里「模型外 `copy_` / `mul` / `index` 进同一张 Session」留到有可编译的 mega-kernel 之后。正文〔R1〕标在 §4、§8.5、§8.16、§9、§9.1、T3、§12.1。 |
| R2 | 2026-11-25 | 修复推理回放时在 `batch.seq_lens.cpu()` 暴露的异步 NPU 内核异常（`507011`）。原因：`megakernel_oss` 中 `GraphBuilder::addOpWithShapeInfer`（`graph.cpp`）和 `Session::buildOpGraph`（`session.cpp`）将双算子集合通信（`all_reduce_publish` / `all_reduce_rsag_stage` / `all_gather_publish`）声明为输出张量的 `ShmemRecyclable` / `ShmemPersistent` 覆写成了普通 HBM `Recyclable`，导致 AIV kernel 调用 `shmem_ptr` 解析非对称堆地址触发内存异常；同时 `memory_planner.cpp` 将所有 `ShmemRecyclable` alias 到 offset 0 且将 `publish/consume`、`RSAG`、`onehot` 三类协议的 `ShmemPersistent` 混排在同一偏移段。修复：保留 schema 的 `Shmem*` 输出池属性，在固定 128 MiB `ShmemPersistent` 前缀内划分三类协议独立 sync 区间，并为 `all_reduce_publish` / `all_reduce_onehot` 分配位于共享 stage 之后的私有 `ShmemRecyclable` 槽位。 |
| R3 | 2026-11-25 | 修复 R2 之后仍然复现的 `507011`：原生 NPU Graph（target decode/verify）在 `KvQuantSparseFlashAttention` 上报 AIV `errcode:(341)` UB 越界。定位依据：`[SYNC-DBG]` 最后停在全部 rank 的 `enter=before_native_replay role=target`，且未加载 `libmk_capture.so` 时 `MegaCapture` 已被拒、没有任何 Session 重放过，说明故障发生在**纯原生路径**，只可能来自安装期的副作用。根因：权重是零拷贝交接的（`build.py:_rank_local_weights` 直接取 `model.state_dict(keep_vars=True)`，并用 `embed_tokens.weight.data_ptr()` 相等来断言共享），而 `Glm52MegaKernel._prepare_runtime_weights` 对 78 层调用 `Glm52Attention.preprocess_weights`，其中 `source.resize_(0)` 把**宿主仍在使用的** `kv_b_proj.weight` 存储直接释放，并且每层还跟一次 `torch.npu.empty_cache()` 把块还给驱动；`kept` 白名单里只有 MegaKernel 自己 `.contiguous()` 出来的 `w_kc` / `w_vc`，永远拦不住宿主张量。SGLang 的 `ascend_backend` 以及 `deepseek_v2_attention_mla_npu` 的 prefill/extend 仍走 `layer.kv_b_proj(kv_a)`，于是读到被回收重用的显存 → KV cache 与 indexer 输入变成随机字节 → `npu_quant_lightning_indexer` 产出越界的 `sparse_indices` → `npu_kv_quant_sparse_flash_attention`（`sparse_mode=3`、`sparse_block_size=1`、`tile_size=128`）按这些索引计算 UB 搬运偏移，触发 AIV UB 越界、邻近 AIC 等待超时 trap。修复：`_rank_local_weights` 一并返回宿主自有的 storage 指针集合（在本函数里用 `torch.cat` 重建的 KV-B 不计入），`build_runtime` 通过 `Glm52MegaKernel.mark_host_owned_storages` 下发，`preprocess_weights(host_owned_storages)` 把它并入 `kept` 白名单并记在模块上供 `prepare_attn` 的惰性调用复用；删除逐层的 `torch.npu.empty_cache()`。同时在 `Binding.build` 前后快照宿主全部权重的 `(data_ptr, nbytes)`，一旦运行时搬动或释放宿主存储就在安装期直接报错，避免以后再出现同类静默破坏。附带两处：`MegaGraphBackend._capture_{target,draft}_session` 去掉 `MegaCapture` 之前多余的那次 `forward_fn()`（`capture_one` 已经走过两次 warmup 加一次录制，第四次只会在两次图捕获之间搅动分配器和 KV 槽位）；`_dbg_sync` 改为 `SGLANG_NPU_MK_SYNC_DEBUG=1` 显式开启，默认不再为每次重放付一次全设备同步。 |
| R7 | 2026-12-09 | 正文只留现行设计：§0.1 / §3.2 / §4 / §4.6 / §9 / §11.1–§11.4 / §13.3 重编号为 §1–§7，分层保留在 §2（未变）；§0、§1、§2、§3.1/§3.3/§3.4、§4.7、§5、§6、§7、§8、§10、§11.5、§12、§13.1/§13.2 移入附录 B 并保留原编号；去掉文档开头的历史 / 过时 / 已刷新标记。 |
| R6 | 2026-12-09 | §13.2「代码与设计冲突」的唯一一条（captured launch 的 8 字节槽重定位）转为可选扩展，并写明当前场景不支持：`record_captured_launch` 没有调用方、`Session::build()` 守卫拒绝、builder 的 captured 分支无测试覆盖。§13.2 与 §12.2 因此删除，后续小节顺延；§13 改为三类（与代码不一致 / 文档与代码一致 / 可选扩展）。 |
| R5 | 2026-12-09 | 把高度确认「实现优于设计」的部分写进正文：§0.1 的 D1–D4 补现状列；§4 改为三态路由、TORCH_CAPTURE 注册表、两张 draft 路径与三张 Session 表；§4.6 与 §8.7 的 Q&A 改成设计点；§6 与 §10 逐条标出已落地 / 已作废 / 仍有效；§9 的表格、流程图、时序图与伪代码按 `capture_one` / `_capture_session` / `replay` 重写；§11.1 的挂载改为 `install_npu_megakernel` → `npu_binding` → `resolve_decode_backend`（不再有 AROUND 钩子），§11.2–§11.4 同步；头部状态块改为「已刷新 / 仍是历史记录 / 仍然成立」三段。 |
| R4 | 2026-12-09 | 按现行代码复核全文：重写头部状态块（列出已失效章节与仍然成立的设计）；§11.3 的重放行按代码改写（地址失配直接抛 `AddressChangedError`，不 warning、不回退、无严格开关）；§12 三小节按现状重写（`ModelCache` / `ObserveLaunches` / `mode` 语义已变，新增三态路由、双缓冲输出、捕获集体决策）；新增 §13「当前状态核对」，分「与代码不一致 / 代码与设计冲突且设计更合适 / 文档与代码一致 / 代码更合适 / 可选扩展」五类逐条给出代码位置；原生 launch 自动入图归入可选扩展，当前阶段以 `TORCH_CAPTURE` 注册表为准；附录改为现行树路径。 |
