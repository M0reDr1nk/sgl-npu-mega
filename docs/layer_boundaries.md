# sgl-npu-mega 与上层 SGLang、下层 MegaKernel 的边界

> **📌 状态：现行（2026-12-07 复核）。** 本文与代码一致的部分见 [megakernel-plugin-design.md](megakernel-plugin-design.md) §2、§5、§6。
> **已修正（2026-12-07）**：§3 的算子层原写「手写 `operators/triton/` 与 `operators/ascendc/` 暂未随本分支加入；服务录图只使用 `operators/native/`，不加载 `blockrt_ops.so`」——现已改为「native 是默认、手写 AscendC 按算子按窗口回归」，并把 `blade.graph.ops` 一行拆成 `TiledOperator`（native）与 `AscendCOp`（手写）两条。
> **已改为 `sglang_bridge`**（2026-12-07）：指向模块的 `handoff` 都已换成 `models/glm52/sglang_bridge.py`。§2.2 表的「PD decode 的 handoff 钩子」指的是 KV 交接这个概念（`integration/pd_decode.py`），不是模块名。
> **仍需注意**：§5「明确不跨的东西」仍是有效约束；分步 draft 原先的两个宿主钩子已于 2026-12-08 改为宿主显式调用的声明式槽（`owns_draft_round` / `run_draft_step`），不再违反「不改 SGLang 源码」这一条（统一设计 §10.5.1）。

> 依据：2026-12-02 的 `sgl_npu_mega` 源码。判定以 import、entry point 和运行时对象为准，不以历史设计稿里的方案 1 伪代码为准。
>
> 依赖声明：`pyproject.toml` 固定 `blade==0.3.2`，并在 `sglang.srt.plugins` 登记 `npu_megakernel = sgl_npu_mega:register`。

## 1. 三仓各管什么

| 仓 | 拥有 | 不拥有 |
|---|---|---|
| **SGLang** | 调度、bucket、warmup、采样器、KV / request 池、NPU graph 的生命周期（`_graphs`）、插件发现与 `HookRegistry` | Session 内部、tile 契约、GLM 的 packed batch 怎么填 |
| **sgl-npu-mega** | 插件登记、准入、`MegaGraphBackend` 三份图（宿主 NPU graph + 通用 Session + 短上下文 Session）、GLM 权重/KV 零拷贝交接、模型组图、`TiledOperator` 契约 | 调度器、采样策略、图编译器、设备静态调度、子函数二进制 |
| **MegaKernel / Blade** | 录图上下文、依赖图、子函数编译、Session、设备调度、SDK 通信、进程内 `ModelCache` | SGLang 的 batch 语义、哪一个模型该进 MK |

调用方向是单向的：SGLang 发现插件，插件调用 Blade。Blade 不 import `sgl_npu_mega`，也不 import `sglang`。

```text
SGLang
  entry point sgl_npu_mega:register
  spec 路径、HookRegistry、NPUCudaGraphBackend._graphs
        │
        ▼
sgl-npu-mega
  integration/   准入、Binding、MegaGraphBackend._sessions、profile / draft 钩子
  models/glm52/  spec、sglang_bridge、组图、ForwardBatchInfo
  operators/native/  aten / npu → TiledOperator
        │  blade.graph.*
        ▼
MegaKernel / Blade
  MegaCapture、GraphUnit、Session、编译与设备回放
```

仓内再分四层，依赖也不回头：`models/` 可以 import `integration/`、`layers/`、`operators/`、`blade`；`integration/`、`layers/`、`operators/` 不得 import `models/`。`tests/unit/test_layer_boundaries.py` 锁住后三条。

## 2. 和 SGLang 的交界

### 2.1 发现与安装

`register()` 只做三件事，不加载模型、不碰 NPU：

1. `sglang.kernels.plugin_kernels.npu.spec.register` 登记两条字符串路径：
   - `GlmMoeDsaForCausalLM` → `sgl_npu_mega.models.glm52.spec:TARGET`
   - `GlmMoeDsaForCausalLMNextN` → `sgl_npu_mega.models.glm52.spec:NEXTN`
2. `install_profile_follow()`：AFTER 钩在 `SchedulerProfilerManager._start_profile` / `_stop_profile`。
3. `install_arg_gate()`：用 `register_resolution_hook("handle_other_validations")` 在参数解析期跑纯配置门禁（warning + 回退原生，不抛异常）。

分步 draft 不需要安装任何钩子：宿主在 `EagleDraftRuntime` 上调用 provider 的 `owns_draft_round` / `run_draft_step` 两个声明式槽（统一设计 §10.5.1）。

宿主按架构延迟 import spec。`spec.prepare_*` 调用 `integration.binding.open_role`，把模型自己的 `accept`、`shape_ok`、`build_runtime` 和 `ModelConstraints` 交进去。`open_role` 先跑公共门（`decode.backend == full`、`linear_config_failures`、物理 request id），再调用模型的 `accept`。拒绝时返回 SGLang 的 `Decline`，服务继续走宿主原路径。

### 2.2 运行时对象

| SGLang 对象 | 插件怎么用 | 插件不改什么 |
|---|---|---|
| `NPUCudaGraphBackend` | `MegaGraphBackend` 继承它。`capture_one` 先 `super().capture_one`，把 NPU graph 留在 `_graphs` | 不替换 runner 生命周期，不把 Session 写进 `_graphs` |
| `DecodeCudaGraphRunner` / `EAGLEDraftCudaGraphRunner` | `Binding.graph_backend` 只在 runner 类型匹配且未开 memory saver 时返回 `MegaGraphBackend` | 不改这两个 runner 的源码 |
| `ForwardBatch`、KV pool、`req_to_token` | `sglang_bridge` 读 pool，用 `target_metadata.stage_target` 把本步写进 MK 的固定缓冲 | 不拥有 pool 的分配和淘汰 |
| `LogitsProcessor` / `ModelRunnerOutput` | 分步 draft 把 MK 的 hidden 交回宿主 logits，再交给宿主采样器 | 融合 suffix 路径自己回放 token；分步路径不采样 |
| `get_parallel()` | 取 tp group，做安装期和录图期的 all-reduce 投票 | 不创建并行组 |
| `HookRegistry` | profile、PD decode 的 handoff 钩子 | 不包 `resolve_decode_backend`；分步 draft 不再走 HookRegistry（改为宿主声明式槽）。宿主直接调 `npu_binding.graph_backend()` |

### 2.3 一张 shape 上的两套图

`MegaGraphBackend.capture_one` 对每个 bucket：

1. 全体 rank 对 route 做一次 `MIN` 投票（`agree_target_route`）。
2. 始终录宿主 NPU graph（`_graphs[shape_key]`），给采样、布局、超窗、未准入的 batch。
3. route 不是 HOST 时再录一张 MK Session（`_sessions`）；短上下文 verify 再录 `_short_verify_sessions`。

回放只读调度器已经复制到各 rank 的 batch。普通 decode / verify 不再逐步 CPU 投票。PD decode 的 KV readiness 是 rank 本地状态，仍走 `all_admit`。

回放读到的 Session 输出拷进插件自己的双缓冲再交给宿主。宿主只按当步消费这些张量，不能长期持有。`SGLANG_ENABLE_OVERLAP_PLAN_STREAM` 在安装期就被拒绝。

### 2.4 三条执行缝

| 路径 | 谁驱动循环 | MK 做什么 | 回退 |
|---|---|---|---|
| Target decode / verify | SGLang runner | `sglang_bridge` 填 `ForwardBatchInfo`，`capture_target_graph` / Session `replay` | route 为 HOST 时 `NPUCudaGraphBackend.replay` |
| 融合 draft（`SGLANG_NPU_FUSE_DRAFT_DECODE=1`） | `MegaGraphBackend.execute_draft_graph` | 一次录完 suffix，回放 token | 无 fused graph 时宿主 draft backend |
| 分步 draft（MK draft 开、融合关） | SGLang 的 draft 循环和采样器 | `HookType.AROUND` 替换 `ModelRunner.forward` 的一步；`can_run_graph` 被 REPLACE 成 false，避免同一 forward 录两次 | 不满足 `_eligible` 时调用原来的 `ModelRunner.forward` |

分步路径要求 batch 1、单 token、物理 slot、bf16 hidden，且当前 stream 不在 NPU graph capture 里。

## 3. 和 MegaKernel / Blade 的交界

插件只通过 `blade.graph` 的公开面进入下层。

| Blade 模块 | 插件侧调用点 | 边界 |
|---|---|---|
| `blade.graph.capture` | `MegaCapture`、`current_capture`、`layer_scope`、`UnsupportedNativeCapture` | 模型用原生 `torch` / `torch_npu` 写出计算；Blade 按重载匹配契约。插件不维护算子指针表 |
| `blade.graph.ops` | `TiledOperator`：`operators/native/*.py`，由 `TORCH_CAPTURE` 按 `aten::` / `npu::` 键挂上；`AscendCOp` + `@register`：`operators/ascendc/moe_init_routing.py`（手写，按窗口回归） | 契约描述 tile、dtype、轴；编译和子函数缓存在 Blade |
| `blade.graph.compile` | `capture_units`、`GraphUnit`、`moe_callback_options` | 插件提供 record / build 回调和 `GraphUnit.update`；编译、静态队列、MoE callback 在 Blade |
| `blade.graph.cache.ModelCache` | 仅 `Glm52MegaKernel.forward` 与 `Glm52MTPGraphRunner.forward` 的离线入口 | **服务回放不查它**。服务 Session 在 `MegaGraphBackend._sessions` |
| `blade.graph.native` | `load_native`、`load_pybind_module("ascendmk_rt")` | 插件负责 `ensure_operator_home()`；设备运行时在 Blade |
| `blade.graph.profiling` | profile stop 时 `convert_profile_dir` | 插件只开关环境变量并把 graph registry 写到 SGLang 的 capture 目录 |

`open_native_capture()` 是这道门的唯一构造点：要求 `SCHEDULING_MODE == "static"` 且设备名以 `Ascend950` 开头，然后 `MegaCapture(native_ops=TORCH_CAPTURE)`。不满足时抛 `UnsupportedNativeCapture`，`MegaGraphBackend._capture_unit` 丢掉这张 Session，已录好的 NPU graph 继续可用。

**按需手写 AscendC / Triton** 是受支持的形态：不是「未加入」，而是按算子、按窗口回归。当前落地的只有 `operators/ascendc/moe_init_routing`，用 `blade.graph.ops` 的 `AscendCOp` + `@register` 注册，由 `models/glm52/glm5_2_layer.py` 在录图上下文里通过 `try_direct_route` 调用（窗口 `DIRECT_ROUTE_MAX_ROUTES = 128`，窗口外回退 SDK 路径）。因此服务录图除了 `operators/native/` 的契约**还会**加载 `ascendc_ops.so`（旧名 `blockrt_ops.so` 仍兼容；`operators/ascendc/_payload.py` 在 import 期加载，失败只记 warning。命中窗口却没有 payload 时 `try_direct_route` 打**一次** warning 后回退，不阻断服务）。Triton 目录预留、随后加入。通信走 `torch.ops._c10d_functional`，由 Blade 的 SDK 通信按当前 ProcessGroup 保序，不在插件里再写一套 all-reduce 算子。

## 4. 跨界的数据

| 数据 | 从哪来 | 到哪去 | 所有权 |
|---|---|---|---|
| 权重 storage | SGLang `state_dict` | `build_runtime` 零拷贝交给 runtime，并 `mark_host_owned_storages` | 地址仍属宿主。插件预处理不得释放或改这些 storage；安装后用前后指针断言 |
| KV / request 表 | `get_token_to_kv_pool`、`get_req_to_token_pool` | `sglang_bridge` 写入 MK 的 slot、page、RoPE 缓冲 | 池属宿主。MK 图把缓冲地址烤进 Session，地址变化必须报错而不是静默回放 |
| 本步 token / position | `ForwardBatch` | `ForwardBatchInfo` + `GraphUnit.update` 拷进捕获期缓冲 | 插件拥有捕获期缓冲；宿主每步给新张量 |
| logits / hidden | Session 输出 | `MegaGraphBackend._copy_output` 双缓冲 | 插件拥有副本；宿主只消费当步 |
| 图元数据 | `record_graph` 进程内表 | profile stop 时写成 `graph_registry_*.jsonl`，与 SGLang 的 `*_ascend_pt/bladert` 放在一起 | 插件写文件；SGLang 只提供目录和 start/stop |
| 准入约束 | `models/glm52/spec.py` 的 `GLM52_CONSTRAINTS` | `open_role(..., constraints=)` | 数值是模型的；比较逻辑在 `integration/policy.py` |

`ForwardBatchInfo` 的字段分类（token / request / persistent / ignored / override）留在 `models/glm52/model_args.py`。`integration/tensor_bind.py` 只做拷贝、地址快照和三态绑定，不认识这张 batch 的字段含义。

## 5. 明确不跨的东西

- 插件不改 SGLang 源码，也不在 `register()` 里用 AROUND 包住 `resolve_decode_backend`。
- 插件不实现 L4 的 `PrewarmDriver`、`GraphCache` 或 `capture_backend.py`。`MK_PREWARM_*` 懒预热和 `execute_only` 已从模型包删除。
- 服务回放不查 `Glm52MegaKernel.model_cache`。那条 cache 只服务离线 `forward` / 整网测试。
- Blade 不解释 speculative verify、短上下文 `index_topk` 或 GLM 的 page 布局；这些判断停在 `Binding.target_route` 和 `sglang_bridge`。
- 第二个模型应新增 `models/<arch>/{spec,sglang_bridge,build}.py` 并 `register_spec`，而不是往 `integration/` 里加模型目录或 GLM 常量。
