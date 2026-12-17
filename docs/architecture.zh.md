# A5 原生融合架构与层边界

本文合并原 `architecture.md` 与 `layer_boundaries.md`，描述 A5 原生融合架构、三仓与仓内分层、SGLang 交界、BladeRT 交界、图与数据所有权、编译缓存及性能验证边界。判定以 import、entry point 和运行时对象为准，不以历史设计稿为准。

依赖声明：`pyproject.toml` 固定 `bladert==0.3.2.*`（正式版 `0.3.2` 与日期 nightly `0.3.2.devYYYYMMDD`），并在 `sglang.srt.plugins` 登记 `npu_megakernel = "sgl_npu_mega:register"`。

## 1. 三仓与仓内分层

| 仓 | 拥有 | 不拥有 |
|---|---|---|
| **SGLang** | 调度、bucket、warmup、采样器、KV / request 池、NPU graph 的生命周期（`_graphs`）、插件发现与 `HookRegistry` | Session 内部、tile 契约、GLM 的 packed batch 怎么填 |
| **sgl-npu-mega** | 插件登记、准入、`MegaGraphBackend` 三类 MK Session（通用 `_sessions` / 短上下文 `_short_sessions` / 分步单步 `_step_sessions`）与宿主 NPU graph（`_graphs`）、GLM 权重/KV 零拷贝交接、模型组图、`TiledOperator` 契约、`operators/collectives/` 里的 SDK 集合通信（AllReduce、AllGather、WaitTensor） | 调度器、采样策略、图编译器、设备静态调度、子函数二进制 |
| **Blade-private / BladeRT（bladert）** | 公共录图、张量和依赖图、原生子函数编译与缓存、设备静态/动态调度、AICPU 载荷、BladeRT 内部 `ModelCache`（插件无调用点）。集合通信算子不在本仓；BladeRT 只编译 native child 并按 ProcessGroup 保序 | SGLang 的 batch 语义、哪一个模型该进 MK |

调用方向是单向的：SGLang 发现插件，插件调用 BladeRT；BladeRT 不 import `sgl_npu_mega`，也不 import `sglang`。

```text
SGLang
  entry point sgl_npu_mega:register
  spec 路径、HookRegistry、NPUCudaGraphBackend._graphs
        │
        ▼
sgl-npu-mega
  integration/   准入、Binding、MegaGraphBackend 的 Session、profile / draft 钩子
  models/glm52/  spec、sglang_bridge、组图、ForwardBatchInfo
  operators/native/       aten / npu → TiledOperator（32 个模块、37 处 register()）
  operators/collectives/  _c10d_functional all_reduce / all_gather / wait_tensor
        │  bladert.graph.*
        ▼
Blade-private / BladeRT
  MegaCapture、GraphUnit、Session、编译与设备回放
```

仓内再分四层，依赖也不回头：`models/` 可以 import `integration/`、`layers/`、`operators/`、`bladert`；`integration/`、`layers/`、`operators/` 不得 import `models/`。`tests/unit/test_layer_boundaries.py` 用 AST 静态锁住后三条。

## 2. 和 SGLang 的交界

### 2.1 发现与安装

`register()` 只做三件事，不加载模型、不碰 NPU：

1. `sglang.kernels.plugin_kernels.npu.spec.register` 登记两条字符串路径：
   - `GlmMoeDsaForCausalLM` → `sgl_npu_mega.models.glm52.spec:TARGET`
   - `GlmMoeDsaForCausalLMNextN` → `sgl_npu_mega.models.glm52.spec:NEXTN`
2. `install_profile_follow()`：AFTER 钩在 `SchedulerProfilerManager._start_profile` / `_stop_profile`。
3. `install_arg_gate()`：用 `register_resolution_hook("handle_other_validations")` 在参数解析期跑纯配置门禁（warning + 回退原生，不抛异常）。

NextN 的 Draft runtime 由 `Binding.graph_backend()` 安装。分步 Draft 由 `draft._install_forward_dispatch()` 包装当前 worker 的 `draft_forward` 和 `draft_runner.forward`。

宿主按架构延迟 import spec。`spec.prepare_*` 调用 `integration.binding.open_role`，把模型自己的 `accept`、`build_runtime` 和 `ModelConstraints` 交进去。`open_role` 先跑公共门（`decode.backend == full`、`serving_config_failures`、物理 request id），再调用模型的 `accept`。拒绝时返回 SGLang 的 `Decline`，服务继续走宿主原路径。

### 2.2 运行时对象

| SGLang 对象 | 插件怎么用 | 插件不改什么 |
|---|---|---|
| `NPUCudaGraphBackend` | `MegaGraphBackend` 继承它。`capture_one` 先 `super().capture_one`，把 NPU graph 留在 `_graphs` | 不替换 runner 生命周期，不把 Session 写进 `_graphs` |
| `DecodeCudaGraphRunner` / `EAGLEDraftCudaGraphRunner` | `Binding.graph_backend` 只在 runner 类型匹配且未开 memory saver 时返回 `MegaGraphBackend` | 不改这两个 runner 的源码 |
| `ForwardBatch`、KV pool、`req_to_token` | `sglang_bridge` 读 pool，用 `target_metadata.stage_target` 把本步写进 MK 的固定缓冲 | 不拥有 pool 的分配和淘汰 |
| `LogitsProcessor` / `ModelRunnerOutput` | 分步 draft 把 MK 的 hidden 交回宿主 logits，再交给宿主采样器 | 融合 suffix 路径自己回放 token；分步路径不采样 |
| `get_parallel()` | 取 tp group，做安装期和录图期的 all-reduce 投票 | 不创建并行组 |
| `HookRegistry` | profile、PD decode 的 handoff 钩子 | 不包 `resolve_decode_backend`；分步 Draft 使用实例级包装。宿主直接调 `npu_binding.graph_backend()` |

### 2.3 一个 shape 上的宿主图与三类 MK Session

`MegaGraphBackend.capture_one` 对每个 bucket：

1. 捕获宿主 NPU 图并保存到 `_graphs[shape_key]`，通过捕获钩子取得 batch。
2. 全体 rank 对 route 做一次 `MIN` 投票（`agree_target_route`）。
3. route 不是 HOST 时按角色录 MK Session：通用 `_sessions`；短上下文 Verify 和融合 Draft 按需录 `_short_sessions`；分步 draft（`draft_mode=stepwise`）录 `_step_sessions`，且没有 short 变体。

默认 `replicated` 模式下，普通 decode 和 verify 使用各 rank 一致的调度批次，无需逐步 CPU 投票。PD decode 强制使用 `always`，Draft 通过 `all_admit` 确认 KV 就绪。

Target 和融合 Draft 的回放输出拷进插件自己的双缓冲再交给宿主。宿主只按当步消费这些张量，不能长期持有。`SGLANG_ENABLE_OVERLAP_PLAN_STREAM` 在安装期就被拒绝。

### 2.4 三条执行缝

| 路径 | 谁驱动循环 | MK 做什么 | 回退 |
|---|---|---|---|
| Target decode / verify | SGLang runner | `sglang_bridge` 填 `ForwardBatchInfo`，`capture_target_graph` / Session `replay` | route 为 HOST 时 `NPUCudaGraphBackend.replay` |
| 融合 draft（`SGLANG_NPU_FUSE_DRAFT_DECODE=1`） | 图 runner | 按实际 batch 选整轮 Session，由 `MegaGraphBackend.replay()` 回放 | 缺图时沿用原生图或 eager |
| 分步 draft（MK draft 开、融合关） | SGLang 的 draft 循环和采样器 | 每轮选择一次单步 Session，`execute_draft_step()` 回放每一步，插件交回 logits | 整轮未准入或缺图时沿用原生图或 eager |

分步路径允许 batch>1，但要求每请求一个 token、物理 slot、bf16 hidden，且当前 stream 不在 NPU graph capture 里。

## 3. 算子和录图：与 BladeRT 的交界

`operators/native/` 每个 CANN 算子一个 `TiledOperator` 契约，是服务路径的默认算子契约目录：32 个模块、37 处 `register()`（不含 `_helpers.py` 里的文档示例）。模型显式使用原生 Torch/TorchNPU 调用，BladeRT 根据重载找到契约、编译并复用子函数。未注册的 `aten::` / `npu::` 只有导出缓存命中或 `MK_AUTO_COARSE_COLD=1` 时才会被 auto-coarse 录进图；冷导出默认关闭，未知描述符保持 eager。通信在 `operators/collectives/`，注册 `_c10d_functional` 的 AllReduce、AllGather 和 WaitTensor。BladeRT 编译这些 native child 并按 ProcessGroup 保序，不随仓提供集合通信算子。

模型只通过 `bladert.graph.capture.current_capture()` 和 `layer_scope()` 查询或标注录图。上下文 token、张量身份实现和私有 registry 留在 BladeRT 内部。插件只通过 `bladert.graph` 的公开面进入下层：

| BladeRT 模块 | 插件侧调用点 | 边界 |
|---|---|---|
| `bladert.graph.capture` | `MegaCapture`、`current_capture`、`layer_scope`、`UnsupportedNativeCapture` | 模型用原生 `torch` / `torch_npu` 写出计算；BladeRT 按重载匹配契约。插件不维护算子指针表 |
| `bladert.graph.ops` | `TiledOperator`：`operators/native/*.py`，由 `TORCH_CAPTURE` 按 `aten::` / `npu::` 键挂上；`AscendCOp` + `@register`：`operators/ascendc/moe_init_routing.py`（手写，按窗口回归） | 契约描述 tile、dtype、轴；编译和子函数缓存在 BladeRT |
| `bladert.graph.compile` | `capture_units`、`GraphUnit`、`moe_callback_options` | 插件提供 record / build 回调和 `GraphUnit.update`；编译、静态队列、MoE callback 在 BladeRT |
| `bladert.graph.cache.ModelCache` | 插件无调用点；target / MTP 侧缓存与离线 `forward` 均已删除 | BladeRT 自有 L4 缓存；服务 Session 由 `MegaGraphBackend._sessions` / `_short_sessions` / `_step_sessions` 按 shape 托管 |
| `bladert.graph.native` | `load_native`、`load_pybind_module("ascendmk_rt")` | 插件负责 `ensure_operator_home()`；设备运行时在 BladeRT |
| `bladert.graph.profiling` | profile stop 时 `convert_profile_dir` | 插件只开关环境变量并把 graph registry 写到 SGLang 的 capture 目录 |

`open_native_capture()` 在 Ascend950 上接受 `static` 和 `dynamic`。不支持的配置在录图阶段抛出 `UnsupportedNativeCapture`，宿主 NPU 图仍可用。

**按需手写 AscendC / Triton** 是受支持的形态：不是「未加入」，而是按算子、按窗口回归。当前落地的只有 `operators/ascendc/moe_init_routing`，用 `bladert.graph.ops` 的 `AscendCOp` + `@register` 注册，由 `models/glm52/glm5_2_layer.py` 在录图上下文里通过 `try_direct_route` 调用（窗口 `DIRECT_ROUTE_MAX_ROUTES = 128`，窗口外回退 SDK 路径）。因此服务录图除了 `operators/native/` 的契约**还会**加载 `ascendc_ops.so`（旧名 `blockrt_ops.so` 仍兼容；`operators/ascendc/_payload.py` 在 import 期加载，失败只记 warning；命中窗口却没有 payload 时 `try_direct_route` 打一次 warning 后回退，不阻断服务）。Triton 目前没有目录与算子，需要时按 `ascendc/` 的同样形态加入。通信走 `torch.ops._c10d_functional` 进入 `operators/collectives/`，按当前 ProcessGroup 保序。BladeRT 里没有第二套 all-reduce 实现。

SHMEM 与 Catlass 输入已整体移除，构建与运行都不再需要；`operators/python/` 已撤销。发布包按带 AscendC 载荷的形态准备；服务命中 direct-route 窗口时才会 import `operators.ascendc`，未命中时不加载——这只是加载时机，不作为一种「native-only 部署形态」对外声称。

## 4. 回放、输出所有权与跨界数据

`integration/graph_backend.py` 复用 `NPUCudaGraphBackend` 生命周期。录图时全 TP 确认每个 Session 的就绪状态，默认 `replicated` 模式下，回放使用各 rank 一致的调度批次；PD Draft 的 KV readiness 是本地状态，仍须全体准入。

每个桶保留宿主 NPU 图。准入的 Target 和融合 Draft 按 shape 录制通用 Session，并按需录制短上下文 Session。分步 Draft 仅为准入的 shape 录制单步 Session。捕获日志记录耗时、已分配显存增量以及宿主图、通用图和短上下文图的存在情况。显存增量是分配器统计值，包含图对象以外的开销。

短上下文采用逐 token 的 `position + 1` 顺序前缀，范围受 `index_topk` 与 MTP 步数约束；长上下文 Draft 复用首步 QLI 时保持首步 KV 可见长度。两类拓扑和缓存键分离，越过阈值后切回通用图，不能把短图继续用于长请求。

Target 和融合 Draft 的 Session 输出通过预分配双缓冲交给宿主，保留隔离、避免逐次分配；准入仍拒绝 `SGLANG_ENABLE_OVERLAP_PLAN_STREAM`。返回张量只按 runner 的逐步消费契约使用，不能长期持有。

| 数据 | 从哪来 | 到哪去 | 所有权 |
|---|---|---|---|
| 权重 storage | SGLang `state_dict` | `build_runtime` 零拷贝交给 runtime，并 `mark_host_owned_storages` | 地址仍属宿主。插件预处理不得释放或改这些 storage；安装后用前后指针断言 |
| KV / request 表 | `get_token_to_kv_pool`、`get_req_to_token_pool` | `sglang_bridge` 写入 MK 的 slot、page、RoPE 缓冲 | 池属宿主。MK 图把缓冲地址烤进 Session，地址变化必须报错而不是静默回放 |
| 本步 token / position | `ForwardBatch` | `ForwardBatchInfo` + `GraphUnit.update` 拷进捕获期缓冲 | 插件拥有捕获期缓冲；宿主每步给新张量 |
| logits / hidden | Session 输出 | `MegaGraphBackend._copy_output` 双缓冲 | 插件拥有副本；宿主只消费当步 |
| 图元数据 | `record_graph` 进程内表 | profile stop 时写成 `graph_registry_*.jsonl`，与 SGLang 的 `*_ascend_pt/bladert` 放在一起 | 插件写文件；SGLang 只提供目录和 start/stop |
| 准入约束 | `integration/supported_models.py` 的 `GLM52` | `open_role(..., constraints=)` | 数值是模型的；比较逻辑在 `integration/policy.py` |

`ForwardBatchInfo` 的字段分类（token / request / persistent / ignored / override）留在 `models/glm52/model_args.py`。`integration/tensor_bind.py` 只做拷贝、地址快照和三态绑定，不认识这张 batch 的字段含义。

## 5. 编译与缓存

`MK_CACHE_DIR` 指定进程统一的绝对缓存根；未指定时使用 `${XDG_CACHE_HOME:-~/.cache}/megakernel`。配置在公共缓存模块首次载入时读取一次，CANN、Triton、插件集合通信子函数和 native runtime 共用该根，切换 CWD 不改变缓存位置。

相同静态请求跨节点去重、并行编译，全部输出校验成功才发布。每 rank 最多四个 worker，再按 CPU affinity 与本机 rank 数分配预算；未提供 `LOCAL_WORLD_SIZE` 时采用通信组规模保守限流。

## 6. 性能验证边界

MlaPrologV3 与 interleaved 分解路径遵循宿主 MLA/RoPE 布局选择，不能单方面改 MK 开关导致原生 fallback 的 KV 布局失配。归一化权重转换在预处理完成，Indexer 系数由元数据 kernel 一次写出，图内直接读取。分解路径的投影 Gather 仍承担连续存储物化，删除前须补齐通用 stride 接入并做数值验证。

Verify → 宿主 Draft Extend → MK Draft Decode 是当前执行边界。Extend 进入 Session 必须另行验证采样、隐藏状态交接和 KV 生命周期。

硬件同步方向与消费者 prewait 必须在相同 tile 排布、精度通过后用 A5 单变量实测决定。源码简化和 CPU 回归不能替代 TP8 的 Verify / TPOT / 接受长度 / 精度对照。

## 7. 明确不跨的东西

- 插件不改 SGLang 源码，也不在 `register()` 里用 AROUND 包住 `resolve_decode_backend`。
- 插件不实现 L4 的 `PrewarmDriver`、`GraphCache` 或 `capture_backend.py`。`MK_PREWARM_*` 懒预热和 `execute_only` 已从模型包删除。
- 插件已无 `Glm52MegaKernel.model_cache` 与离线 `forward`；服务 Session 由 `MegaGraphBackend._sessions` / `_short_sessions` / `_step_sessions` 按 shape 托管。
- BladeRT 不解释 speculative verify、短上下文 `index_topk` 或 GLM 的 page 布局；这些判断停在 `Binding.target_route` 和 `sglang_bridge`。
- 第二个模型应新增 `models/<arch>/{spec,sglang_bridge,build}.py`，并在 `integration/supported_models.py` 登记各个 provider，而不是往 `integration/` 里加模型目录或 GLM 常量。
