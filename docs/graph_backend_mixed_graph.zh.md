# blockrt 图捕获/重放 backend 化 + 单算子混图混跑设计

本文是 MegaKernel（`bladert`）与 SGLang NPU 宿主之间的图捕获、重放与混图设计。§1–§6 是当前设计，§7 是可选扩展。

与宿主对接的包结构与安装点见 [megakernel-plugin-integration.md](megakernel-plugin-integration.zh.md) §2 / §3。

## 1. 设计决策

当前设计要的是 SGLang runner 的外壳：MK 接得住的 shape 用 §3 的一张 Session，接不住的 shape 用父类的整张 NPU graph。插件类是 `MegaGraphBackend`，继承 `NPUCudaGraphBackend`，重写 `capture_one`、`replay`、`cleanup`，`can_run` 沿用父类。backend 由 `Binding.graph_backend()` 返回，宿主 `install_npu_megakernel` 安装（§6）。

只有一条路径：`capture_one` 先录父类的整张 NPU graph，再按路由决定是否记录 Session（§3、§5）。

| 编号 | 决策 | 落点 |
| --- | --- | --- |
| D1 | SGLang runner 持有 bucket 和 `_graphs`，插件的 `capture_one` 录 MK 整 step。 | `MegaGraphBackend`（§6） |
| D2 | 不改 `resolve_decode_backend` 的源码，也不注册 AROUND 钩子：NPU 且插件启用时返回插件 backend，否则调用原函数。 | `install_npu_megakernel` 装出 `runner.npu_binding`，`resolve_decode_backend` 调 `npu_binding.graph_backend()`；memory saver 打开或 runner 类型不符时返回 `None` |
| D3 | 在同一次 `capture_one` 里把整 step 的 `mk_*` 和注册进 `TORCH_CAPTURE` 的 native 算子收进同一张 Session，不另存一张设备图。 | 做法见 §5；任意原生 launch 自动入图是可选扩展（§7） |
| D4 | 没有 backend 名字开关这一层，宿主不关 capture。 | 宿主 `init_cuda_graphs` |

插件类就是 `MegaGraphBackend`。同一 `shape_key` 上同时留 Session 与父类的 NPU graph，供路由落到 `HOST` 的 batch 使用；同一次 forward 只重放一种。接不住的 shape 只有这张 NPU graph。

这一步内部怎么组图，策略在 §3，图示和伪代码在 §5。

## 2. 分层：BladeRT 被动库 / 引擎 backend 持图

单张图归 BladeRT，多张图归 backend，控制权在推理引擎。现行代码按此实现。

| 层 | 职责 | 不该有的东西 | 现行落点 |
| --- | --- | --- | --- |
| BladeRT（被动库） | 图 IR、构图、融合、执行、单张 `GraphUnit` 的 replay / update | 多图容器、FIFO、pin、bucket、捕获时机、`ShapeKey` | `bladert/graph/compile/graph_unit.py`：`GraphUnit` 只持 `replay` / `outputs` / `update` / `runtime`（多段时加 `segment_runtimes`），docstring 写明「不保持缓存、不选 batch、不淘汰」；`capture_units(record, build, outputs=, update=, replay=, capture_cls=)` 不算键、不插表 |
| 引擎 backend（薄） | 图的所有权、生命周期、shape 键、batch → 裸张量翻译、fallback | 任何构图 / 融合 / 执行逻辑 | `MegaGraphBackend` 持 `_sessions` / `_short_verify_sessions` / `_step_sessions` 三张表与 `_output_copies`，键是 runner 的 `ShapeKey`，`cleanup` 逐个 `_close_unit` |

`update` 由调用方注入：target 用 `bind_captured_update`（`FieldBinder` 把本步张量拷进捕获时的 buffer），MTP 用 staging 的 `sync_inputs`。BladeRT 不接收 batch 语义，也不自己决定生命周期。`Glm52MegaKernel.build_graph_for` 的 docstring 写明「调用方持有 units，这里没有 shape→graph 表」。

多图容器在 backend：插件侧没有 shape→图缓存，`Glm52MegaKernel` 不持有图表。BladeRT 仓的 `bladert/graph/cache/model.py`（`ModelCache` / `GraphCacheKey`）不参与任何构图路径。

## 3. 混图策略

本节是现行策略，捕获和 replay 的图示、伪代码在 §5。

一个 decode step、一个 `shape_key`，同一次 forward 只重放一种图。

- 路由给出 Session：重放这张 Session。进图的是模型内的 `mk_*` 和注册进 `TORCH_CAPTURE` 的 native 算子。这次重放不调用 `torch.npu.graph`，也不把 Session 套进 NPU graph。
- 路由给出 HOST：重放同一 `shape_key` 上留下的整张 NPU graph。不建 Session 的 shape 只有这一张。

**准入是三态路由，不是布尔校验。** `Binding.target_route(batch, *, generic_ready, short_ready, capture=False)` 返回 `HOST` / `GENERIC` / `SHORT`，各自条件见 [megakernel-plugin-integration.md](megakernel-plugin-integration.zh.md) §5.2。

跨 rank 一致性（`agree_target_route` / `all_admit` 的 MIN 投票、`Binding.vote_mode`）见 [megakernel-plugin-integration.md](megakernel-plugin-integration.zh.md) §5.3。只在这里的是：捕获提交同样是集体决策——`_capture_session` 只在 `all_admit(unit is not None)` 时发布，任一 rank 拒绝就在所有 rank 上丢弃（含旧缓存项），replay 不再需要第二次投票。

`shape_key` 不含 greedy、embedding、proxy，也不含 draft 的 scheduler batch，所以捕获通过之后重放仍可能落到 `HOST`。因此只要这次捕获建了 Session，就同时保留父类 `capture_one` 留下的 NPU graph，不把它盖掉。Session 与 NPU graph 分开保存，同一次 forward 只重放一种。

**进图的是显式注册的算子。** `open_native_capture()` 建 `MegaCapture(native_ops=TORCH_CAPTURE)`，`CaptureAux`（`TorchDispatchMode`）在 dispatch 层为注册过的 Torch overload 记节点；`mk_*` 走自己的 `KernelBundle`，节点经 `addOpWithShapeInfer` 进 `GraphBuilder`。没有注册的设备 launch 不进图，留在图外按原函数执行；没有 launch 观察层，`record_captured_launch` 没有调用方，`Session::build()` 遇到 `provider == "captured"` 直接抛错。「任意原生 launch 自动入图」是可选扩展，见 §7。

`CaptureMode` 的 `DAG` / `EAGER` 两个成员记录行为完全相同，枚举用于 dump 区分。嵌套捕获只改当前捕获，不新开节点列表。重放是一次 `Session.run`。

**三张 Session 表**——`_sessions` / `_short_verify_sessions` / `_step_sessions`，另有 `_output_copies` 做输出双缓冲；`cleanup` 关掉每个 unit 并清 copies。见 [megakernel-plugin-integration.md](megakernel-plugin-integration.zh.md) §5.1 / §6.3。

**draft 有两条路**（[megakernel-plugin-integration.md](megakernel-plugin-integration.zh.md) §5.4 / §5.5）。融合走 `get_draft_graph` → `execute_draft_graph`；没有这个键时同一次 `execute` 重放这个键上的逐步 NPU graph，不使用最后一次捕获留下的那张。分步由宿主驱动循环（`owns_draft_round` / `run_draft_step`）：`draft_step.eligible` 检查形状、窗口和 capture 模式，`recorded_step` 需要 pad 时返回 `None`，batch 留在宿主。

target 与 draft 分开，每个通过路由的 `shape_key` 各有一张 Session，不因为同一个 role 已经捕获过就省掉。模型前的 `build_batch_info`、模型后的组装输出是主机步骤，留在 `Session.run` 的前后，不产生 OpNode。从设备读回标量会结束当前节点组；`capture_units` 把一次捕获切成多段时，`MegaGraphBackend._session_or_none` 要求 `len(capture.segments()) <= 1` 且 `not capture.rejected`，否则关掉全部 runtime、不写表，这个 `shape_key` 重放已经留下的整张 NPU graph。BladeRT 的 `capture_units` 本身支持多段加主机步骤按序重放（`segment_runtimes`、`replay_all`），服务路径当前不用。

---

## 4. 两个设计点的结论

两点在上文已经成立：整 step 图由 `MegaGraphBackend.capture_one` 经 `open_native_capture()` → `capture_units` → `GraphUnit` 记录（§3、§5）；唯一的图缓存是 backend 的三张 Session 表，BladeRT 不持有跨 step 的表（§2）。依赖方向是单向的——backend 持图并管生命周期，调用 BladeRT 构图与执行；跨引擎复用的是单张图的捕获、执行与 `update`，而不是多图容器，每个引擎的 backend 各持自己的表和自己的键（§7）。

## 5. 现行组图

先按 §3 的三态路由决定这一个 `shape_key` 用哪种图。路由给出 Session 时，`capture_one` 调父类留下整张 NPU graph，再由 `_capture_session` 记录一张 Session；路由落到 `HOST` 时只有父类那张 NPU graph。捕获与发布都是集体决策（`agree_target_route` / `all_admit`）。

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

当前设计（统一设计 §2.2）把 bucket、捕获循环和 `_graphs` 留在 `DecodeCudaGraphRunner`。四个挂载点——`install_npu_megakernel`（`model_runner.py:1261`）、`install_megakernels`（`srt/kernel_plugins/npu/binding.py:14`）、`resolve_decode_backend`（`runner_backend/utils.py:109-111`）以及 draft 侧的 `npu_binding.draft_runtime`（`srt/speculative/eagle_megakernel.py:197-199`）——见 [megakernel-plugin-integration.md](megakernel-plugin-integration.zh.md) §3.3 / §3.4 / §4.3。插件不改 `resolve_decode_backend` 的源码、不注册 AROUND 钩子，且任一 rank decline 或报错时 `install_megakernels` 整体不装。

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
| 原生 launch 自动入图（§3、§5 描述的默认 wrapper） | 不做。`sgl_npu_mega/operators/native` 的 32 个算子模块经 `_helpers.register(...)` 注册到 `TORCH_CAPTURE`，`CaptureAux` 在 dispatch 层记节点；未注册的 launch 不进图 | 重建 launch 观察层：`libmk_capture` host hook、native function-info 表，让 `CaptureMode` 的 `DAG` / `EAGER` 重新区分「只记录」与「记录并 launch」，并移除 `Session::build()` 对 `provider == "captured"` 的守卫 | 多一层隐式依赖：未注册算子是否进图取决于观察层覆盖率，边界不再由算子清单决定；`record_captured_launch` 与 C++ `provider == "captured"` 分支会重新有生产者，本节第二条的 8 字节槽问题随之变成可达，必须先给出槽分类规则 |
| captured launch 的参数包槽重定位（§3） | 不做，**当前场景不支持**：`node.provider = "captured"` 只在 `record_captured_launch`（`dag.py:365`）里设置，而它没有任何调用方；`Session::build()` 遇到 `provider == "captured"` 直接抛错（`session.cpp:656-665`）；builder 的 captured 分支与 `bindCapturedIo` 没有测试覆盖 | 移除 `Session::build()` 的守卫，并给出槽分类规则：哪些 8 字节槽是长度 / 标志、哪些是张量指针，未匹配的指针槽要重定位还是拒绝 | `bindCapturedIo` 现在只改写 placeholder 与已匹配槽，其余 8 字节保持捕获时的字节；未认出来的指针槽会在 replay 时继续用捕获地址，KV 池换存储后静默读错 |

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
