# SGLANG接入方案设计

> **📌 状态：部分过时（2026-12-07）。** 现行统一口径见 [megakernel-plugin-design.md](megakernel-plugin-design.md)；本文哪些设计点已被代码采用见该文 §0.2（§3.1 图 backend 方案 3 ✅、§3.2 投机方案 5 ⚠️、§3.3 插桩点总表多数 ❌），逐条裁决见 §10。
> 仍可引用：§1 对 sgl-nvidia-mega 的对照分析、§3.1 方案对比、§3.2 投机方案对比。
> **不要再当实施依据**：正文里的 AROUND 挂载、`plugin.py`、子模块 `for-sgl-npu-mega`、I1–I19 插桩表、把记录写进 `_graphs` 的伪代码、§4.2.2 的包结构（`integration/` 文件清单已变）。

> **现行方案是方案 3。** 实施依据是 [megakernel-plugin-layered-design.md](megakernel-plugin-layered-design.md) §0.4。本文第 1 章是 NVIDIA 插件对照。第 2–4 章里写成「尚未落地 / 目标文件」的 `spec.py`、`registry.py`、`binding.py`、`dispatch.py`、`metadata.py`、`kv_pool.py`、`capture_backend.py` **不采用**。现行接缝是 `sgl_npu_mega/__init__.py` 的 `register()`、`integration/`，以及模型侧的 `spec.py` / `sglang_bridge.py` / `build.py`。图是同一个 `shape_key` 上的 NPU graph 加 Session，不是 `_graphs → list[GraphUnit]`。

## 1 sgl-nvidia-mega现有方案分析

> **分析基线**
>
> | 仓 | 分支 @ commit | 日期 | 说明 |
> | --- | --- | --- | --- |
> | `sglang/` | `main` @ `b947a615f6` | 2026-11-15 | 宿主框架，含 NVIDIA kernel-spec 契约 |
> | `sgl-nvidia-mega/` | `main` @ `cff001c` | 2026-11-11 | NVIDIA megakernel 外置插件 |
> | `sglang_npu/` | `script_opt_1108` @ `4d93a0554` | 2026-11-16 | Ascend NPU fork，仅用于对照插桩点可达性 |
>
> 本节只回答三个问题：**NV 做了什么、它挂在 SGLang 的哪些位置、这些位置在 NPU 上还剩多少可用**。只涉及 `sglang` 与 `sgl-nvidia-mega` 两个仓；不展开 Ascend 方案本身（见第 2、4 章）。

---

### 1.1 方案整体情况

#### 1.1.1 定位与目标

`sgl-nvidia-mega` 是**完全外置的 SGLang general plugin**：

- 通过 setuptools entry point `sglang.srt.plugins` 注册，入口为 `sgl_nvidia_mega.plugin:register`；
- **不修改 SGLang 源码**，不 patch 模型类，不向主仓合入 kernel；
- 目标是用「整 step megakernel」替换 **decode / target_verify** 阶段的模型 forward，把整层循环、attention、MoE、logits 的调度权收进插件；
- prefill、未被覆盖的 batch、非目标模型、未开启 flag 的进程，全部保持 SGLang 原生路径。

它解决的核心问题是：**NVIDIA 需要独立迭代融合 kernel，而不希望把 kernel 代码持续合入 SGLang 主仓**。因此 SGLang 侧只维护一份稳定契约，插件侧按模型实现 `build/plan/forward`。

#### 1.1.2 核心设计：四层契约 + 四条旁路

| 契约 | SGLang 侧载体 | 插件侧动作 | 作用 |
| --- | --- | --- | --- |
| ① 注册契约 | `kernels/plugin_kernels/nvidia/spec.py` 的 `_REGISTRY` / `register()` / `find_spec()` | `plugin.register()` 登记 8 个 `architecture -> "module:attribute"` | 惰性登记，未开 flag 不 import 模型代码 |
| ② 启动校验契约 | `srt/kernel_plugins/nvidia/binding.py:handle_nvidia_megakernel()`（L1151） | 提供 `Requirements` / `Feature` / `config_disable_reasons` | 权重加载前 fail-fast，所有 rank 一次列全原因 |
| ③ 构建 / 运行契约 | `install_megakernel()`（L1235）+ `_Dispatch`（L1593） | 实现 `MegakernelSpec.build()` 与 `BuiltMegakernel.plan()/forward()` | 构建期完成一切；每 step 由 `plan()` 决定接管或回退 |
| ④ 运行时状态契约 | `MegakernelBinding` / `EagleBinding` / `ForwardView` | 只读消费 KV pool、attention metadata、mamba/KDA state、Engram 表 | 插件不持有 runner/batch，边界清晰 |

四条旁路入口：

| 旁路 | 入口 | 覆盖对象 |
| --- | --- | --- |
| EAGLE / MTP draft | `draft_loop` / `draft_extend` / `begin_draft_round` / `draft_step_fold` | Qwen3.5 MTP、GLM NextN |
| DSpark draft | `draft_sampler` | DeepSeek-V4.1 DSpark |
| 投机 runtime hooks | `speculative_runtime_hooks`（目前只允许替换 `local_keys`） | Qwen3.5 `sharded_gumbel` |
| 组件级 hook | `HookRegistry` 的 `AROUND` | Muse Spark（非整 step 替换） |

#### 1.1.3 支持模型矩阵

`plugin.py:SPECS`（L18）注册 8 个 HF architecture：

| HF architecture | spec 路径 | 角色 | binding | max_rows | 覆盖 mode |
| --- | --- | --- | --- | --- | --- |
| `DeepseekV4ForCausalLM` | `deepseek_v41.spec:SPEC` | DeepSeek-V4.1 target | `MegakernelBinding` | 384 / 48 | `target_verify` |
| `DeepseekV4ForCausalLMDSpark` | `deepseek_v41.draft:SPEC` | DSpark draft | `MegakernelBinding` | 48 / 0 | 只提供 `draft_sampler` |
| `Qwen3_5MoeForConditionalGeneration` | `qwen3_5.spec:SPEC` | Qwen3.5 target | `EagleBinding` | 896 | `target_verify` |
| `Qwen3_5ForCausalLMMTP` | `qwen3_5.draft:SPEC` | Qwen3.5 MTP draft | `EagleBinding` | 0 | `draft_loop` / `draft_extend` |
| `KimiK3ForConditionalGeneration` | `kimi_k3.spec:SPEC` | Kimi K3 target | `MegakernelBinding` | 64 | decode + `target_verify` |
| `GlmMoeDsaForCausalLM` | `glm5_3.spec:SPEC` | GLM-5.3/5.2 target | `MegakernelBinding` | 48 | `target_verify` |
| `GlmMoeDsaForCausalLMNextN` | `glm5_3.draft:SPEC` | GLM NextN draft | `MegakernelBinding` | 跟随 target | `draft` / `draft_rowselect` |
| `MuseSparkForConditionalGeneration` | `muse_spark.spec:SPEC` | Muse Spark target | `MegakernelBinding` | 骨架 | 组件 hook |

#### 1.1.4 职责边界

| 能力 | SGLang 拥有 | 插件拥有 |
| --- | --- | --- |
| 进程 / 调度 / 请求生命周期 | ✅ | ❌ |
| 权重加载、post-load 变换 | ✅ | ❌（只读消费） |
| KV pool 分配与容量预算 | ✅（插件可申报额外 state 预算） | ❌ |
| CUDA graph 的录制原语与 bucket 生命周期 | ✅ | ❌（只定义图内容、固化地址、捕获后校验） |
| 采样、验收、语法约束 | ✅ | 可替换 `local_keys`（受 env 控制） |
| 被覆盖 step 的完整执行 | ❌ | ✅ |
| prefill / 未覆盖 step | ✅ | ❌（`plan()` 返回 `None` 即回退） |
| 融合 kernel、tactic、slot 策略 | ❌ | ✅ |

一句话：**SGLang 掌握「什么时候算、算多大、怎么验收」；插件掌握「这一段怎么算」。**

#### 1.1.5 设计原则

1. **零侵入**：主仓只新增契约包 + binding + 少量调用点；插件不 patch 主仓（Muse Spark 走官方 `HookRegistry`）。
2. **惰性加载**：未开 `--enable-nvidia-megakernel` 时，`register()` 只存路径字符串，不 import 任何模型/kernel 代码。
3. **fail-stop，不静默回退**：启动校验、构建、capture 后覆盖率、跨 GPU 等待，任一失败都显式报错；运行期等待超时写 `0x0` 触发 fault，绝不返回错误 token。
4. **rank 一致性**：所有影响 collective 的决策（widths、entries、graph variants、draft sampler 服务范围、hooks 存在性）都经 `megakernel_agree()` 在 TP 组内校验。
5. **graph-safe**：`plan()` 只读 host 状态，capture 时的决策在 replay 时原样重放；`_seal` 记录 `(data_ptr, shape, dtype)`，捕获后任何重分配都抛错。
6. **构建期完成一切**：权重绑定、buffer 分配、kernel 编译、tactic 选择全部在 `build()` 内完成，step 内不编译、不分配、不做 host sync。
7. **契约即测试**：`test/unit/test_contract.py` 用 AST 静态钉住插件读取的每个 SGLang 名字；`Numerics` 声明被 kernel 测试直接读取。

#### 1.1.6 总体架构图

```mermaid
flowchart TB
    subgraph HOST["SGLang 进程<br/>launcher / scheduler<br/>worker / detokenizer"]
        LP["srt.plugins.load_plugins()<br/>entry point: nvidia_megakernel"]
        ARG["arg_groups.pipeline<br/>handle_nvidia_megakernel()"]
        MR["ModelRunner.initialize()<br/>install_megakernel()"]
        WR["BaseRunner._warmup()<br/>prepare_megakernel()"]
        CG["DecodeCudaGraphRunner<br/>capture / replay"]
        DISP["_Dispatch<br/>plan() -> Step | None"]
        EAG["EagleWorkerV2<br/>DSpark / hooks"]
    end

    subgraph CONTRACT["契约层（SGLang 主仓）"]
        SPEC["kernels/plugin_kernels/nvidia/spec.py<br/>MegakernelSpec<br/>Requirements<br/>BuiltMegakernel"]
        BIND["srt/kernel_plugins/nvidia/binding.py<br/>MegakernelBinding<br/>ForwardView<br/>_Dispatch"]
        HOOK["srt/plugins/hook_registry.py<br/>BEFORE / AFTER / AROUND / REPLACE"]
    end

    subgraph PLUGIN["sgl-nvidia-mega（外置包）"]
        REG["plugin.py<br/>register() -> 8 个 spec 路径"]
        MSPEC["&lt;model&gt;/spec.py<br/>SPEC + Requirements + Numerics"]
        MBUILD["&lt;model&gt;/runtime/<br/>build()<br/>executor / plan / state"]
        COMP["&lt;model&gt;/<br/>boundary · attention<br/>moe · engram · logits"]
        KERN["&lt;model&gt;/sm103/<br/>CuTe DSL / CUDA / NVRTC"]
    end

    LP --> REG
    REG --> SPEC
    ARG --> BIND
    MR --> BIND
    WR --> BIND
    CG --> BIND
    DISP --> BIND
    EAG --> BIND
    BIND --> MSPEC
    MSPEC --> MBUILD
    MBUILD --> COMP
    COMP --> KERN
    HOOK -.-> PLUGIN
```

---

### 1.2 各层级结构

#### 1.2.1 五层划分

| 层 | 位置 | 内容 | 规模 |
| --- | --- | --- | --- |
| L0 宿主运行时 | `sglang/srt/` | 调度器、ModelRunner、graph runner、KV pool、投机 worker | 主仓 |
| L1 契约层 | `sglang/kernels/plugin_kernels/nvidia/spec.py` | `MegakernelSpec` / `Requirements` / `Feature` / `Numerics` / `BuildContext` / `Step` / `BuiltMegakernel` / 视图与 Protocol / 注册表 | 706 行 |
| L2 集成分发层 | `sglang/srt/kernel_plugins/nvidia/` | 启动校验、构建安装、forward 替换、运行时视图、TP 一致性、图覆盖检查、EAGLE/DSpark 绑定 | 2462 行（`binding.py` 1750 + `eagle_binding.py` 482 + `dspark_binding.py` 110 + `speculative_runtime.py` 113 + `__init__.py` 7） |
| L3 插件模型层 | `sgl_nvidia_mega/<model>/` | 每模型 `spec.py` + `runtime/` + 组件包 | 5 个 `spec.py` 共 1806 行 |
| L4 kernel 层 | `sgl_nvidia_mega/<model>/sm103/`、`common/` | CuTe DSL / CUDA / NVRTC、JIT、跨 GPU 同步、argmax key | 337 个 `.py`（全包口径；其中 `sm103/`+`common/` 为 95 个） |

#### 1.2.2 L1 契约层的关键成员

| 成员 | 行 | 职责 |
| --- | --- | --- |
| `MEGAKERNEL_API_VERSION = 2` | L26 | 破坏性变更时递增，spec 必须相等 |
| `ENTRY_POINT = "nvidia_megakernel"` | L29 | general plugin 名，也是 `plugin_reasons()` 检查对象 |
| `FLAG = "--enable-nvidia-megakernel"` | L30 | 总开关 |
| `Feature` | L33 | 列出 SGLang 默认拒绝、必须由 spec 显式接受的特性 |
| `Requirements` | L58 | ISA / TP size / resident_blocks / dtype / graph backend / server_args / hf_config / env |
| `Numerics` / `NumericsKind` | L76-90 | `BITWISE` 或 `TOLERANCE`，声明即测试 |
| `BuildContext` | L92 | widths / tokens_per_request / deadline_s / binding |
| `Step` | L100 | `mode` / `rows` / `view`，不可变 |
| `BuiltMegakernel` | L377 | `widths` / `draft_sampler` / `draft_loop` / `draft_extend` / `begin_draft_round` / `graph_variants` / `speculative_runtime_hooks` / `plan` / `forward` |
| `ENTRIES` | L451 | 5 个可选 draft 入口 |
| `GRAPH_VARIANT_RUNNERS` | L460 | `target_verify` / `draft_loop` / `draft_extend` |
| 扩展 Protocol | L464-595 | prefill body、draft aux/selector/embed、state slot reset、recurrent commit、draft accept、rank0 broadcast、sampled accept |
| `MegakernelSpec` | L617 | 模型级契约：name / requires / features / numerics / max_rows / build / api_version / 可选回调 / binding / prefill_graph |
| `_REGISTRY` / `register` / `find_spec` | L653-706 | 惰性注册表；import 失败变成所有 rank 可见的拒绝原因 |

**关键设计**：`spec.py` 刻意不 import `sglang.srt`，只依赖 `msgspec` / `torch`，因此可以在参数解析阶段（launcher 进程）安全导入。

#### 1.2.3 L2 集成分发层

| 文件 | 关键符号 | 职责 |
| --- | --- | --- |
| `binding.py` | `KvPoolView` / `KdaStateView` / `MlaPoolView` / `HybridPoolView` / `PreparationView` / `ForwardView` | 运行时只读视图 |
| `binding.py` | `MegakernelBinding`（L352） | 运行时状态唯一入口，惰性读取 pool/backend |
| `binding.py` | `handle_nvidia_megakernel()`（L1151） | 参数解析期 fail-fast |
| `binding.py` | `install_megakernel()`（L1235） | 校验 + `spec.build()` + 替换 `model.forward` |
| `binding.py` | `_Dispatch`（L1593） | 每 step 的 `plan()` / `forward()` 分派 |
| `binding.py` | `_CaptureCheck`（L1677） | capture 后覆盖率与地址存活性检查 |
| `binding.py` | `prepare_megakernel()`（L1334） | pool 就绪后、capture 前的 prepare hook |
| `binding.py` | `megakernel_agree()`（L1391） | TP 组内一致性校验 |
| `binding.py` | `megakernel_verify_variants()`（L1433） | target verify 的 graph variants |
| `eagle_binding.py` | `EagleBinding` / `EagleForwardView` / `EagleDraftLoopIO` / `EagleDraftExtendIO` / `EagleDraftRoundIO` | Qwen3.5 混合注意力专用 binding |
| `dspark_binding.py` | `bind_dspark_draft_strategy` | DSpark proposal 策略 |
| `speculative_runtime.py` | `default_post_verify` / `default_local_keys` | stock 验证策略 |

#### 1.2.4 L3 插件模型层

每个模型包遵循同一骨架：

```
sgl_nvidia_mega/<model>/
├── spec.py              # MegakernelSpec：Requirements / Feature / Numerics / build
├── runtime/
│   ├── __init__.py      # build()：组装各 package，生成 slots
│   ├── executor.py      # 整 step 执行器（如 MegakernelDecode）
│   ├── state.py         # 单 step 跨 package 状态（如 StepState）
│   ├── plan.py          # 按 width 选择 kernel slot
│   └── embedding.py     # embedding 复制 / prologue
├── boundary/            # 层间边界（mHC / hop A/B / two-shot）
├── attention/           # attention step / 稀疏 decode / indexer
├── moe/                 # routed / shared / gate
├── engram/              # hash / prefetch
├── logits/              # LM head
├── draft*.py            # DSpark / MTP draft
└── sm103/               # CuTe DSL / CUDA / NVRTC kernel
```

`build()` 的共同骨架（以 DeepSeek-V4.1 `runtime/__init__.py:build` L333 为例）：

1. 取 TP group，构造 `PackageContext`；
2. 逐 package `build(model, pctx, group)`；
3. embedding 全表复制（`embedding.replicate`）；
4. `plan.plan(widths, facts)` 为每个 width 生成 `Slots`；
5. 任一请求的 slot 未构建成功 → 所有 rank `RuntimeError`；
6. 返回执行器（`MegakernelDecode` / `GlmMegakernelVerify` / `KimiK3MegakernelExecutor` / `Qwen35Verify`）。

#### 1.2.5 L4 kernel 层

- `common/jit.py`：NVRTC 编译缓存、PDL launch；
- `common/sync.py`：跨 GPU Lamport / mbarrier 等待与超时；
- `common/accept_tail.py`：DSpark 静态 greedy accept 融合；
- `common/argmax_keys.py`：vocab-sharded logits 的 64-bit argmax key；
- `<model>/sm103/`：CuTe DSL / CUDA / NVRTC kernel。

#### 1.2.6 分层视图

```mermaid
flowchart TB
    subgraph L0["L0 宿主运行时<br/>（SGLang）"]
        A1["Scheduler<br/>Engine"]
        A2["ModelRunner<br/>BaseRunner"]
        A3["DecodeCudaGraphRunner"]
        A4["KV Pool<br/>Allocator"]
        A5["EagleWorkerV2<br/>DSpark"]
    end
    subgraph L1["L1 契约层<br/>（SGLang）"]
        B1["MegakernelSpec"]
        B2["Requirements<br/>Feature / Numerics"]
        B3["Step<br/>BuiltMegakernel"]
        B4["register<br/>find_spec"]
    end
    subgraph L2["L2 集成分发层<br/>（SGLang）"]
        C1["handle_nvidia_megakernel"]
        C2["install_megakernel"]
        C3["_Dispatch<br/>_CaptureCheck"]
        C4["MegakernelBinding<br/>ForwardView"]
        C5["EagleBinding<br/>DSpark / hooks"]
    end
    subgraph L3["L3 插件模型层<br/>（sgl-nvidia-mega）"]
        D1["&lt;model&gt;/spec.py"]
        D2["runtime/build<br/>+ executor"]
        D3["boundary / attention<br/>moe / engram / logits"]
    end
    subgraph L4["L4 kernel 层<br/>（插件）"]
        E1["sm103 kernels"]
        E2["common:<br/>jit / sync<br/>accept / argmax"]
    end
    L0 --> L1
    L1 --> L2
    L2 --> L3
    L3 --> L4
```

---

### 1.3 plugin插桩位置

NV 方案在 SGLang 主仓的插桩点可以归为 **14 个位置（P1–P14）**。它们全部是「契约式插桩」：主仓提供固定调用点，插件通过注册表或 hook 挂入，不直接改模型代码。

| # | 插桩位置 | SGLang 代码位置 | 机制 | 插件侧动作 | 失败/回退 |分析|
| --- | --- | --- | --- | --- | --- | --- |
| P1 | 插件发现与加载 | `srt/plugins/__init__.py:load_plugins()` L103 | entry point `sglang.srt.plugins` | `plugin.register()` 登记 8 个 spec 路径 | 未开 flag 不加载模型代码 |拉起服务的时候会调这个插件加载|
| P2 | spec 注册表 | `kernels/plugin_kernels/nvidia/spec.py:register()` L656 | `architecture -> "module:attribute"` | 登记 spec 路径 | `find_spec` 返回拒绝原因 |会调插件仓的register，注册spec|
| P3 | 参数解析校验 | `srt/arg_groups/pipeline.py` L382 | `run_hook(handle_nvidia_megakernel, server_args)` | 提供 `Requirements` / `config_disable_reasons` | 任一原因 → `ValueError`，所有 rank 退出 |查spec，看下是不是支持|
| P4 | 模型构建 / forward 替换 | `srt/model_executor/model_runner.py:initialize()` L783 | `install_megakernel(...)` | `spec.build()` + `BuiltMegakernel` | 构建失败 → 所有 rank 报错 |继续做检查，然后_Dispatch换掉model的forward|
| P5 | KV 预算申报 | `model_runner.py:init_kv_cache_configurator()` L690 | `megakernel_state(model)` | 实现 `SupportsStateSlotReset` 时申报额外 state 预算 | 不实现则按原生预算 |新引入的插桩点，里面获取匹配到的model的BuiltMegakernel，然后刷新kvcache的参数配置|
| P6 | pool 就绪后准备 | `srt/model_executor/runner/base_runner.py:_warmup()` L278 | `prepare_megakernel(mr)` | `spec.prepare(built, PreparationView)` | 无 prepare 则 no-op |额外会调里面的prepare，绑定sglang管理的kv pool（当前仅KimiK3）|
| P7 | 每 step forward 分派 | `binding.py:_Dispatch` L1593 | 包装 `model.forward` | `plan()` 返回 `Step` 或 `None`；`forward()` 接管 | `None` → 原生 forward |前面已经调_Dispatch换完了|
| P8 | target verify graph variants | `srt/model_executor/runner/decode_cuda_graph_runner.py` L436 | `megakernel_verify_variants(...)` | 提供 `graph_variants["target_verify"]` | 为空 → 用 SGLang 自己的 variants |同一forward下的变体选择|
| P9 | capture 后检查 | `decode_cuda_graph_runner.py` L1519 | `capture_tail_hooks` → `_CaptureCheck` | `seal_capture_buffers` / `assert_live` | 一个 graph 都没接管 → `ValueError` |forward之后，sampler在capture_tail_hooks |
| P10 | EAGLE / MTP draft | `eagle_worker_v2.py` L317/719/1076/1375；`eagle_draft_cuda_graph_runner.py` L318；`eagle_draft_extend_cuda_graph_runner.py` L307/559 | `draft_loop` / `draft_extend` / `begin_draft_round` / `draft_step_fold` | 提供对应入口 | 入口为 `None` → 原生 draft ||
| P11 | DSpark draft sampler | `dspark_draft_sampler.py` L302/329 | `megakernel_draft_sampler(draft_model)` | 提供 `draft_sampler` 工厂 | `None` → stock proposal ||
| P12 | 投机 runtime hooks | `eagle_worker_common.py` L137 | `bind_speculative_runtime_hooks` | 提供 `speculative_runtime_hooks` | env 关闭 → stock identity ||
| P13 | prefill body（可选） | `binding.py:_install_prefill_body()` L1660 | 替换 transformer layer 的 forward | 实现 `SupportsPrefillBody` | 不实现 → 原生 prefill ||
| P14 | 组件级 hook（Muse Spark） | `srt/plugins/hook_registry.py` | `HookRegistry.register(target, hook, AROUND)` | 包裹单个调用（norm / attention / MoE finalize） | 失败只记录不启用 ||

**插桩粒度**：P7 是**整模型 forward 替换**，不是逐算子替换。插件拿到 `input_ids / positions / forward_batch` 后，可以完全绕开 SGLang 的 `Model.forward` 与 decoder layer `forward`，直接按自己的顺序调用已加载的 module/权重。这是「megakernel」的本质。

#### 1.3.1 每个插桩点怎么生效

表里的「分析」只标了名字。下面按调用顺序写清：这段代码在 SGLang 的哪一步被调用、插件在这里交出什么、交出去之后谁接着用。插件进程里没有一个总的 `install()` 入口；`install_megakernel` 只是 P4 这一个函数，由 `ModelRunner.initialize` 调用。

**P1 插件发现。** 服务拉起时，主进程、scheduler、detokenizer、data parallel controller 各自调用一次 `load_plugins()`。它读 `sglang.srt.plugins` 这个 entry point，加载到 `sgl_nvidia_mega.plugin:register` 就执行 `register()`。这一步不看 `--enable-nvidia-megakernel`，也不申请 GPU。`register()` 返回后，SGLang 再 `HookRegistry.apply_hooks()`，把已经登记的函数钩子装上。没装这个包，后面的 P2–P13 都不会发生。

```python
# srt/plugins/__init__.py，每个进程启动时
plugins = load_plugins_by_group("sglang.srt.plugins")
plugins["nvidia_megakernel"]()   # 即 sgl_nvidia_mega.plugin.register
HookRegistry.apply_hooks()
```

**P2 spec 注册表。** `register()` 里对 8 个模型各调用一次 `spec.register(architecture, path)`。表里只存字符串，例如 `GlmMoeDsaForCausalLM -> sgl_nvidia_mega.glm5_3.spec:SPEC`。此时不 import 那份 spec，所以不开 flag 也不会把 kernel 拉进内存。以后 `find_spec` 按类名取出路径，再 `import` 出 `MegakernelSpec`。类名不在表里，`find_spec` 给出拒绝原因，这个模型继续走 SGLang 原生 forward。

```python
# sgl_nvidia_mega/plugin.py
spec.register(architecture="GlmMoeDsaForCausalLM",
              path="sgl_nvidia_mega.glm5_3.spec:SPEC")
```

**P3 参数解析。** 权重还没加载。`pipeline.py` 在解析 `server_args` 时调用 `handle_nvidia_megakernel`。flag 关着，函数直接返回，服务器按原生配置启动。flag 开着，才 `find_spec`，把当前 TP、dtype、decode graph backend、HF config 和环境变量对上 spec 的 `Requirements`。任何一条对不上，收集成一份原因列表，抛 `ValueError`，所有 rank 退出。这一步还看不到加载后的权重和 KV pool，那些留到 P4。

```python
# flag 开启时。reasons 非空就启动失败，不会进入模型加载。
spec, why = find_spec(architectures, isa)
reasons = features_in_use(cfg) - spec.features
if reasons or why:
    raise ValueError(...)
```

**P4 构建并换上 forward。** 这是 `install_megakernel` 的唯一调用点：`ModelRunner.initialize`，在 post-load 变换之后、KV 分配之前。flag 关着不会进这个函数。

函数先在 TP 上对齐「这个 rank 有没有 spec、拒绝原因是什么」。有人拒绝就全体 `_refuse`，不换成半安装状态。通过之后调用插件的 `spec.build(model, hf_config, context)`，得到 `BuiltMegakernel`，放进 `model.__dict__["_megakernel"]`，不放进 `nn.Module` 子模块，避免被 `state_dict` 扫到。然后执行：

```python
model.forward = _Dispatch(built, original_forward, binding).wrapped()
```

从这一行起，SGLang 任何 `model.forward(...)` 都先进入 `_Dispatch`。构建过程抛异常，所有 rank 报错退出，不会留下一个只换了一半的 forward。

**P5 KV 预算。** `init_kv_cache_configurator` 在真正划 KV 之前问 `megakernel_state(model)`。P4 已经把 `BuiltMegakernel` 挂在 model 上。对象如果实现了 `SupportsStateSlotReset`，这里把它要的额外 state 字节算进预算，随后分配的 pool 才放得下插件自己的槽。没实现这个接口，预算与原生模型相同，插件不能在 pool 之外再偷偷占一块。

**P6 pool 就绪后的 prepare。** KV pool 和 attention backend 都已存在，图还没捕获。`BaseRunner._warmup` 调用 `prepare_megakernel(model_runner)`。spec 提供了 `prepare` 就调用 `spec.prepare(built, PreparationView)`，此时插件才能把 SGLang 的 pool 绑到自己的 executor 上。当前仓库里做这件事的是 Kimi K3。没有 `prepare` 的 spec，这个函数是空操作，P4 的 forward 替换仍然有效。

**P7 每个 step 的分派。** P4 已经把 `model.forward` 换成 `_Dispatch.wrapped`。之后每一次前向都进这个包装函数，没有第二处安装。

包装函数第一行调用 `built.plan(input_ids, forward_batch, ...)`。`plan` 看 host 上的 batch：模式是 decode、target_verify 还是 prefill，行数是否在 `widths` 里。返回 `None`，包装函数马上调用 P4 保存的原始 `forward`，这一步和没装插件一样。返回 `Step(mode, rows)`，包装函数不再进 decoder layer，改为调用 `built.forward(step, original, ...)`。CUDA graph 正在捕获时，还会把这个 `Step` 记到 `captured[batch_size]`，供 P9 检查。

```python
def forward(input_ids, positions, forward_batch, *args, **kwargs):
    step = built.plan(input_ids, forward_batch, *args, **kwargs)
    if step is None:
        return original_forward(input_ids, positions, forward_batch, *args, **kwargs)
    return built.forward(step, original_forward, input_ids, positions, forward_batch, ...)
```

**P8 target verify 的 graph 宽度。** decode CUDA graph 捕获前，`DecodeCudaGraphRunner` 调用 `megakernel_verify_variants(model, capture_bs, tokens_per_request)`。插件在 `graph_variants["target_verify"]` 里列出要捕获的行数。列表为空，runner 用 SGLang 自己的 batch 列表。列表非空，捕获循环就按这些行数各做一张图，每张图仍通过 P7 的 `plan` / `forward` 进入插件。

**P9 捕获结束检查。** 捕获循环末尾跑 `capture_tail_hooks`。P4 往这个列表里追加了 `_CaptureCheck`。它看 `captured` 里有没有至少一个 batch 被 `plan` 接走过。一个都没有，说明 flag 开了但这组形状全部退回原生 forward，抛 `ValueError`，避免带着「看起来开了 megakernel、实际每步都在跑原模型」的图去服务。有接管的 batch，则 `seal_capture_buffers` 把这块捕获缓冲封住，replay 时不能再换地址。

**P10 EAGLE / MTP draft。** target 的 forward 替换不管 draft。draft worker 在 `EagleWorkerV2` 初始化时调用 `init_eagle_draft_runtime`。`BuiltMegakernel` 上如果有 `draft_loop`、`draft_extend` 或 `begin_draft_round`，worker 在对应时机调用它们：一轮 draft 开始、extend、循环出 token。某个入口是 `None`，该时机仍走 SGLang 原来的 draft kernel。Qwen3.5 MTP 填的是这些入口；不是每个模型都填。

```python
# 入口缺失就用原来的 draft，而不是报错。
if built.draft_loop is not None:
    built.draft_loop(...)
else:
    stock_draft_loop(...)
```

**P11 DSpark 的 draft sampler。** DeepSeek 的 proposal 不走 P10 的 loop。`dspark_draft_sampler.py` 调用 `megakernel_draft_sampler(draft_model)`。插件返回一个工厂，sampler 就用它生成 draft token。返回 `None`，继续用 stock proposal。这个点和 P10 互斥：DSpark 模型填 sampler，Qwen MTP 填 loop。

**P12 投机 runtime 的局部替换。** `eagle_worker_common.py` 调用 `bind_speculative_runtime_hooks`。插件通过 `speculative_runtime_hooks` 交出要换的函数，目前契约只允许换 `local_keys`（分片 logits 上选 token 的那一步）。环境变量把这项关掉时，绑定函数用 stock identity，verify 的其余部分不变。没提供这个字典的模型不受影响。

**P13 prefill 的 layer forward。** 整步替换（P7）不覆盖「prefill 仍要走 SGLang layer、只换其中一段」的情况。`install_megakernel` 末尾如果发现 `BuiltMegakernel` 实现了 `SupportsPrefillBody`，`_install_prefill_body` 把 transformer layer 的 forward 换成插件的 body。没实现这个接口，prefill 仍是原生 layer forward；decode / verify 仍由 P7 决定。

**P14 单个调用上的钩子。** 这和 P4/P7 无关，不替换 `model.forward`。Muse Spark 在 `register()` 里调用 `register_all()`，每个组件对 SGLang 的一个函数做 `HookRegistry.register(target, hook, AROUND)`。例如 `final_norm` 包住 `MuseSpark1xModel._forward`：SGLang 调用该函数时先进入插件，插件可以自己做 final norm，或再调用原函数。组件 `register()` 返回假或抛异常，只记一条日志，这个调用保持原实现，服务器继续启动。开关 `MUSE_VR_*` 都没设时，这些组件不启用。

```python
# final_norm.register()，由 register_all 在插件加载时调用一次。
HookRegistry.register(
    "sglang...MuseSpark1xModel._forward",
    hook,
    HookType.AROUND,
)
```

P1–P2 在每个进程启动时发生，和 flag 无关。P3 在 flag 打开后、加载权重前把不合法配置直接拒绝。P4 在模型加载后换上 `_Dispatch`。P5–P6、P8–P9 发生在划 KV 和捕获图的过程中。P7 在那之后的每一次前向生效。P10–P13 只在对应 draft、sampler 或 prefill 路径上生效。P14 从 `apply_hooks()` 起生效，且只包住登记过的那一个函数。

```mermaid
flowchart LR
    P1["P1 插件发现"] --> P2["P2 spec 注册"]
    P2 --> P3["P3 参数校验"]
    P3 --> P4["P4 构建/安装"]
    P4 --> P5["P5 KV 预算"]
    P5 --> P6["P6 pool 后 prepare"]
    P6 --> P8["P8 graph variants"]
    P8 --> P9["P9 capture 后检查"]
    P4 --> P7["P7 每 step 分派"]
    P7 --> P10["P10 EAGLE/MTP draft"]
    P7 --> P11["P11 DSpark sampler"]
    P7 --> P12["P12 runtime hooks"]
    P7 --> P13["P13 prefill body"]
    P4 --> P14["P14 组件 hook"]
```

---

### 1.4 时序

#### 1.4.1 启动与注册

```mermaid
sequenceDiagram
    participant L as Launcher
    participant PL as srt.plugins.load_plugins
    participant P as sgl_nvidia_mega.plugin.register
    participant R as spec._REGISTRY
    participant H as HookRegistry

    L->>PL: load_plugins()
    PL->>PL: load_plugins_by_group("sglang.srt.plugins")
    PL->>P: entry point ep.load()<br/>-> register()
    P->>R: register(architecture, path)<br/>× 8
    P->>P: muse_spark.components<br/>.register_all()（可选）
    P-->>PL: 返回
    PL->>H: apply_hooks()
```

调用点包括 `launch_server.py`、`srt/entrypoints/engine.py`、`managers/scheduler.py`、`data_parallel_controller.py`、`detokenizer_manager.py` —— **每个进程都会加载**。注册只做字符串登记，不做 GPU 操作，因此 launcher 进程也能安全执行。

#### 1.4.2 参数解析（权重加载前）

```
server_args 解析
  → pipeline.py run_hook(handle_nvidia_megakernel, server_args)   [L382]
      → flag 关闭：立即返回
      → flag 开启：
          plugin_reasons()                    # entry point / SGLANG_PLUGINS 白名单
          find_spec(architectures, isa)       # 惰性 import + api_version + ISA
          features_in_use(cfg) - spec.features
          tp_size / decode_graph_backends / server_args 白名单
          hf_config / env 精确匹配
          watchdog deadline 下限（MIN_DEADLINE_S = 5s）
          spec.config_disable_reasons(cfg, hf_config)
      → 任一 reason：ValueError，列出全部
```

**能检查**：ISA、TP size、dtype、decode graph backend、server_args、HF config、env、watchdog deadline。
**不能检查**：加载后的模型结构、SM 数量（`resident_blocks`）、pool 布局 —— 这些在 `install_megakernel` 里检查。

#### 1.4.3 构建与安装

```
ModelRunner.initialize()
  → load_model()
  → prepare_moe_topk()
  → maybe_apply_post_load_model_transforms()
  → maybe_init_lora_manager()
  → maybe_enable_batch_invariant_mode()
  → configure_kv_cache_dtype()
  → install_megakernel(model, hf_config, capture_tail_hooks, is_draft)   [L783]
      → _find_spec_on_every_rank()          # all_gather_object 交换 (是否注册, reason, spec identity)
      → _requirement_reasons / _layout_reasons / _model_disable_reasons
      → _gather_reasons() → _refuse()
      → tokens = _tokens_per_request()      # 无投机=1，否则 speculative_num_draft_tokens
      → _binding_class(...)                 # spec.binding 优先，其次 _BINDINGS
      → spec.build(model, hf_config, context)
      → model.__dict__["_megakernel"] = _InstalledMegakernel(...)
      → megakernel_agree(widths / entries / graph_variants)
      → model.forward = _Dispatch(...)
      → capture_tail_hooks += _CaptureCheck
```

**位置关键性**：
- 在**所有 post-load 变换之后** —— 否则插件读到的权重不是最终形态；
- 在**KV cache 分配之前** —— 这样插件能参与 KV 预算（P5）；
- 不进入 module/state tree（放在 `model.__dict__`）—— 避免被 `state_dict` / `_apply` 影响。

#### 1.4.4 捕获

```mermaid
sequenceDiagram
    participant BR as BaseRunner._warmup
    participant MR as ModelRunner
    participant DCR as DecodeCudaGraphRunner
    participant D as _Dispatch
    participant B as BuiltMegakernel
    participant CC as _CaptureCheck

    BR->>MR: prepare_megakernel(mr)  【P6】
    MR->>B: spec.prepare(built, PreparationView)  【P6】
    DCR->>DCR: megakernel_verify_variants(<br/>model, capture_bs,<br/>tokens_per_request)  【P8】
    loop 每个 batch size
        DCR->>D: forward(input_ids,<br/>positions, forward_batch)  【P7】
        D->>B: plan(...)<br/>-> Step("target_verify", rows)  【P7】
        D->>D: capturing?<br/>captured[bs] = step
        D->>D: binding.forward_view(...)<br/>+ seal_capture_view(...)
        D->>B: forward(step, original, ...)  【P7】
    end
    DCR->>CC: capture_tail_hooks  【P9】
    CC->>CC: seal_capture_buffers + assert_live  【P9】
    alt 一个 graph 都没接管
        CC-->>DCR: ValueError
    end
```

`_CaptureCheck` 是「覆盖率的守门员」：若 `set(runner.capture_bs) <= set(captured)` 且没有任何 batch size 被接管，直接报错。

**插桩点对应**：P6（`prepare_megakernel`，pool 就绪后准备）→ P8（`megakernel_verify_variants`，target verify graph variants）→ P7（每 step forward 分派与 `plan/forward` 接管）→ P9（`_CaptureCheck`，capture 后检查）。

#### 1.4.5 单 step 执行（DeepSeek-V4.1 target verify）

```mermaid
sequenceDiagram
    participant SCH as Scheduler
    participant DCR as DecodeCudaGraphRunner
    participant D as _Dispatch
    participant B as MegakernelDecode
    participant L as Layers

    SCH->>DCR: replay(bs)
    DCR->>D: model.forward(<br/>input_ids, positions,<br/>forward_batch)  【P7】
    D->>B: plan(input_ids, forward_batch)  【P7】
    alt 非 target_verify / rows 不在 widths / 有 pp_proxy_tensors
        B-->>D: None
        D->>D: original(...)  # 原生 forward（回退）
    else 接管
        B-->>D: Step("target_verify", rows)  【P7】
        D->>D: binding.forward_view(forward_batch)
        D->>B: forward(step, original, ...)  【P7】
        B->>L: embedding / boundary.start  【P7 插件内部】
        loop 每层
            L->>L: engram.before_layer
            L->>L: boundary.pre<br/>-> attention.step<br/>-> boundary.post
            L->>L: engram.before_moe<br/>-> moe.step<br/>-> boundary.post
        end
        L->>L: boundary.final / logits
        B-->>SCH: LogitsProcessorOutput
    end
    SCH->>SCH: sampling / acceptance（不经过插件，P7 之外原生）
```

注意：它**完全不经过** SGLang 的 `DeepseekV4Model.forward` 或 decoder layer 的 `forward`，而是直接复用已加载的 module/权重，按自己的顺序调用 SGLang op 或插件 kernel。

#### 1.4.6 EAGLE / MTP draft

> 本节三个时序图的代码位置均相对 `sglang/srt/speculative/`（NV 主仓）；`【P10】` = draft 插桩点。**谁在什么时候触发**：worker 初始化一次（①）→ runner 捕获前绑定一次（②）→ 捕获时固化一次（③）→ 每轮 replay 反复调用（④）。

```mermaid
sequenceDiagram
    autonumber
    participant W as EagleWorkerV2<br/>eagle_worker_v2.py
    participant RT as EagleDraftRuntime<br/>eagle_megakernel.py L40
    participant M as EagleMegakernel<br/>eagle_megakernel.py L157
    participant DR as EagleDraftCudaGraphRunner
    participant ER as EagleDraftExtendCudaGraphRunner

    Note over W,RT: ① worker 初始化（进程启动时，一次）
    W->>RT: init_eagle_draft_runtime(draft_worker)  【P10】<br/>触发： eagle_worker_v2.py:317
    RT->>M: init_eagle_megakernel(...)  【P10】<br/>定义： eagle_megakernel.py.137/151
    M->>M: _offers_eagle_entries? + _unservable_reasons?
    Note over M: 不满足 -> ValueError（所有 rank）

    Note over W,DR: ② capture 前：工厂绑定（每个 runner 一次）
    W->>DR: bind_draft_graphs(runner)  【P10】<br/>runner 内触发： eagle_draft_cuda_graph_runner.py.317
    DR->>M: _draft_loop 工厂(num_steps,<br/>max_bs, draft_tokens)<br/>定义： eagle_megakernel.py.193
    M-->>DR: {bs: step}（megakernel_agree）

    Note over W,ER: ③ capture 内：固化执行体（每 bucket 一次）
    DR->>M: run_draft_loop(...)（capture 内）  【P10】<br/>runner:578 → 定义： eagle_megakernel.py.205
    W->>ER: bind_extend_graphs(runner)  【P10】<br/>runner 内触发： eagle_draft_extend_cuda_graph_runner.py.308
    ER->>M: draft_extend(...) / run_draft_extend(...)<br/>（capture 内）<br/>runner:559 → 定义： eagle_megakernel.py.326

    Note over W,M: ④ 每轮 draft round（稳态，反复）
    W->>M: begin_draft_round(...)<br/>触发： eagle_worker_v2.py.719 → 定义： eagle_megakernel.py.394
    W->>M: extend_tokens(...)<br/>触发： eagle_worker_v2.py.1375 → 定义： eagle_megakernel.py.377
```

**插桩点对应**：本图是 Qwen3.5 EAGLE/MTP 路径，全部走 **P10**。worker 侧触发点：`init_eagle_draft_runtime`（`eagle_worker_v2.py:317`）、`begin_draft_round`（`:719`）、`note_draft_extend`（`:1076`）、`extend_tokens`（`:1375`）；runner 侧捕获点：`eagle_draft_cuda_graph_runner.py:317/578`、`eagle_draft_extend_cuda_graph_runner.py:308/559`；契约侧定义：`eagle_megakernel.py`（`init_eagle_megakernel:137` / `init_eagle_draft_runtime:151` / `bind_draft_graphs:183` / `run_draft_loop:205` / `bind_extend_graphs:251` / `run_draft_extend:326` / `extend_tokens:377` / `begin_draft_round:394`）。`speculative_runtime_hooks`（P12，`eagle_worker_common.py` L137）与 `draft_sampler`（P11，`dspark_draft_sampler.py` L302/329）分别对应 **Qwen3.5 `sharded_gumbel`** 与 **DeepSeek DSpark**，不在本图中体现（见 1.4.7 投机矩阵）。

**draft 图的 bind 与 capture 流程**（server 启动时一次，`eagle_worker_v2.py:558` 构造 runner 时同步完成——「bind → 立即 capture」都在 runner `__init__` 内）：

```mermaid
sequenceDiagram
    autonumber
    participant W as EagleWorkerV2<br/>eagle_worker_v2.py
    participant DR as EAGLEDraftCudaGraphRunner<br/>eagle_draft_cuda_graph_runner.py
    participant ER as EAGLEDraftExtendCudaGraphRunner<br/>eagle_draft_extend_cuda_graph_runner.py
    participant M as EagleMegakernel<br/>eagle_megakernel.py

    Note over W,M: ① worker 初始化（一次）
    W->>M: init_eagle_draft_runtime → init_eagle_megakernel<br/>触发： eagle_worker_v2.py.317 → 定义： eagle_megakernel.py.137/151
    Note over M: _offers_eagle_entries? 不满足 -> ValueError

    Note over W,DR: ② 构造 draft runner：bind + 立即 capture
    W->>DR: draft_runner_cls(self)<br/>触发： eagle_worker_v2.py.558（构造即捕获）
    DR->>M: bind_draft_graphs(runner)<br/>触发： __init__:317 → 定义： eagle_megakernel.py.183
    M-->>DR: _draft_loop 工厂(num_steps, max_bs, draft_tokens)<br/>→ {bs: step}（eagle_megakernel.py.193）<br/>命中集记为 specialized_batches
    DR->>DR: self.capture()（__init__:332）

    Note over DR,M: ③ 逐 bucket 捕获（对 capture_bs 每个 bs）
    DR->>DR: capture_one_shape(bs)（:423）<br/>warmup → 进 cuda graph capture
    DR->>M: run_draft_loop(runner, forward_batch,<br/>stock=run_stock)（:578 → 定义： eagle_megakernel.py.205）
    alt bs 命中 served 集
        M-->>DR: MK 多步 step 固化进图
    else bs 未命中
        M-->>DR: stock()（原生多步 loop）固化进图
    end

    Note over W,ER: ④ draft extend 图同理（bind → capture）
    W->>ER: extend_runner_cls(self)<br/>触发： eagle_worker_v2.py.677
    ER->>M: bind_extend_graphs(runner)（:308 → 定义： eagle_megakernel.py.251）
    ER->>ER: self.capture()（__init__:343）
    ER->>M: capture_one_shape → run_draft_extend(...)<br/>（:559 → 定义： eagle_megakernel.py.326）
```

**流程要点**：

- **bind 在 runner `__init__` 内、capture 之前**：一次 `_draft_loop` 工厂调用决定「哪些 bs 的图装 MK step」，返回的 served 集合记为 `specialized_batches`（后续 `graph_variants` 只在这个集合上选 variant）；
- **构造即捕获**：worker 构造 runner（`eagle_worker_v2.py:558`/`:677`）时在 `__init__` 末尾就调 `self.capture()`，所以 bind → capture 是启动期同步完成的，不发生在首个请求；
- **未命中的 bs 也照样成图**：`run_draft_loop` 的 `stock` 参数是原生多步 loop 兜底——未命中 served 集的 bs 捕获的是原生路径。**所有 bucket 都有图**，replay 期不需要 Python 分支判断（对齐 §1.1.5 原则 5）；
- **replay 期的每轮切换**只由 `begin_draft_round` 的 host 状态（active 标志）驱动输入来源，图本身不再变化。

关键约束：
- draft entries **只在 graph replay 中生效**；eager draft step 走 SGLang 自己的 loop；
- `begin_draft_round` 是纯 host 调用，**不得发起 collective**（TP 组可能跨主机）；
- 工厂返回的 batch size 集合必须所有 rank 一致；
- `draft_extend` 的 logits 留在 megakernel 内，返回 `LogitsProcessorOutput(next_token_logits=None, hidden_states=...)`。

**replay 过程时序（稳态，按融合 / 非融合分场景）**：

场景 A：**融合**（draft decode loop 融合，Qwen3.5 型——多步 loop 在 MK 图内，一次 replay 跑完）。**入口**：`EagleWorkerV2.draft()`（`eagle_worker_v2.py:699`），每轮由 target verify 之后的 draft 阶段进入：

```mermaid
sequenceDiagram
    participant W as EagleWorkerV2<br/>eagle_worker_v2.py
    participant M as EagleMegakernel<br/>eagle_megakernel.py
    participant DR as EagleDraftCudaGraphRunner
    participant ER as EagleDraftExtendCudaGraphRunner

    Note over W,M: 入口：W.draft()（eagle_worker_v2.py.699）<br/>每轮 draft round 一次
    W->>M: begin_draft_round(seed_tokens, ...)  【P10】<br/>触发： eagle_worker_v2.py.719 → 定义： eagle_megakernel.py.394<br/>（纯 host，不发 collective）
    W->>DR: execute(forward_batch)<br/>（draft decode 融合 loop 图重放）<br/>触发： eagle_worker_v2.py.742
    Note over DR,M: 图内固化的执行体： run_draft_loop<br/>（eagle_megakernel.py.205，capture 时已进图）
    M->>M: 多步 decode 融合执行 + top-1 采样<br/>写 draft_tokens_out
    DR-->>W: N 步候选一次产出
    W->>ER: execute(...)<br/>（draft extend 图重放）<br/>触发： eagle_worker_v2.py.1306
    Note over ER,M: 图内固化： run_draft_extend<br/>（eagle_megakernel.py.326）
    W->>M: extend_tokens(...)<br/>触发： eagle_worker_v2.py.1375 → 定义： eagle_megakernel.py.377
    M-->>W: 最终 proposal（tokens + hidden）
```

场景 B：**非融合**（单步接入，GLM NextN 型——loop 由 SGLang 驱动，每步一次重放）。worker 侧入口与场景 A 相同（`draft()`，`eagle_worker_v2.py:699`），区别在图内容：draft 图内固化的不是多步 loop，而是 MK 单步 forward：

```mermaid
sequenceDiagram
    participant W as EagleWorkerV2<br/>eagle_worker_v2.py
    participant DR as EagleDraftCudaGraphRunner
    participant ER as EagleDraftExtendCudaGraphRunner
    participant M as MK 模型 FusedDraft<br/>（sgl-npu-mega 插件）
    participant S as SGLang sampler

    Note over W,M: 入口：W.draft()（eagle_worker_v2.py.699）<br/>SGLang 驱动 loop，逐步执行
    loop num_steps 次（每步一次图重放）
        W->>DR: execute(...)（draft decode 单步图重放）<br/>触发： eagle_worker_v2.py.742
        DR->>M: 图内固化： FusedDraft.forward(draft_decode)
        M-->>DR: draft_logits
        DR-->>W: logits
        W->>S: top-1 / acceptance 采样
    end
    W->>ER: execute(...)（draft extend 单步图重放）<br/>触发： eagle_worker_v2.py.1306
    ER->>M: 图内固化： FusedDraft.forward(draft_extend)
    M-->>W: logits / hidden
    W->>S: proposal 组装
```

**两场景对比**：

| 维度 | A 融合（Qwen3.5 型） | B 非融合（GLM NextN 型） |
| --- | --- | --- |
| loop 归属 | MK 图内（一次 replay 跑完 N 步） | SGLang Python 驱动（每步一次 replay） |
| 每轮 host 开销 | 1 次 `begin_draft_round` + 2 次图重放 | N 次图重放 + N 次采样调用 |
| sampler | 图内 **top-1 子集**（`draft_tokens_out` 直出） | SGLang **全功能 sampler**（top-1 / acceptance） |
| logits/hidden | 留在 MK 内，`extend_tokens` 取最终 proposal | 每步返回 `draft_logits`，SGLang 组装 proposal |
| 融合收益 | 多步 loop 级（消除逐步 host 开销） | 单步 forward 级（loop 开销仍在） |

**`begin_draft_round` 怎么"进到"draft model 的 replay——两者没有调用关系**，衔接靠 host 状态 + 静态 buffer 地址：

```mermaid
sequenceDiagram
    autonumber
    participant W as EagleWorkerV2.draft()<br/>eagle_worker_v2.py.699
    participant M as EagleMegakernel<br/>eagle_megakernel.py
    participant R as EAGLEDraftCudaGraphRunner<br/>execute()：631
    participant G as 捕获期固化的图<br/>（run_draft_loop 内的 MK step）

    W->>W: prepare_for_draft(...)<br/>构造 forward_batch（L701）
    W->>M: begin_draft_round(...)  【P10】<br/>触发： eagle_worker_v2.py.719 → 定义： eagle_megakernel.py.394
    Note over M: 纯 host：把 EagleDraftRoundIO<br/>(bs, from_served_extend, topk_index,<br/>hidden_states) 交给插件回调<br/>不碰 GPU、不发 collective
    W->>R: cuda_graph_runner.execute(forward_batch)<br/>触发： eagle_worker_v2.py.742 —— replay 的真正触发点
    Note over R: ① bs 对齐 bucket（_pad_to_bucket）
    Note over R: ② 把本轮输入拷入静态 buffer：<br/>seq_lens / out_cache_loc / positions /<br/>topk_index / topk_p / hidden_states
    R->>G: ③ 图重放（读的就是这些 buffer 的固化地址）
    Note over G: graphs.steps[bs](<br/>EagleDraftLoopIO(...))<br/>（eagle_megakernel.py.220）<br/>MK 多步 draft forward 执行
    G-->>R: ④ 输出写回图 buffer：<br/>draft_tokens / parent_list / top_scores_index
    R-->>W: (parent_list, top_scores_index,<br/>draft_tokens, draft_probs)
```

**衔接机制读法**：

1. **`begin_draft_round` 不触发任何 GPU 工作**——它只把「本轮输入从哪来」（`from_served_extend`）等 host 上下文交给插件回调（`eagle_megakernel.py:394`），供图重放时路由输入；
2. **replay 的触发点是 `execute()`**（`eagle_worker_v2.py:742` → runner `:631`）：bs 对齐 bucket → 把 `forward_batch` 里的本轮输入**拷进静态 buffer** → 重放图。capture 时固化进图的正是这些 buffer 的**地址**，所以拷完即可重放；
3. **图内跑的就是 draft model**：重放执行的是捕获期固化的 `run_draft_loop`（`eagle_megakernel.py:205`）→ `graphs.steps[bs](EagleDraftLoopIO(...))`（`:220`），即 MK 多步 draft forward；它从静态 buffer 读输入、把候选写回图 buffer；
4. 换句话说：**`begin_draft_round`（host 状态）与图（GPU 地址）通过静态 buffer 的固定地址衔接**——host 每轮只改 buffer 内容，图结构与地址永不变，这正是 §1.1.5 原则 5「capture 时的决策在 replay 时原样重放」的实现方式。

#### 1.4.7 投机推理接入矩阵：哪些模型接入、哪些做了融合

> 契约层提供了 6 个可选 draft 入口（`draft_sampler` / `draft_loop` / `draft_extend` / `begin_draft_round` / `graph_variants` / `speculative_runtime_hooks`），但**不是每个模型都填**。要区分两件事：
>
> - **接入**：该模型注册了 draft spec，且对应 slot 开启；
> - **融合**：多步 draft decode loop（或 draft extend + decode 组合 loop）被合到一个 MK model 内执行；
> - **单步接入 ≠ 融合**：某个 draft step 跑 MK model，但 loop 仍由 SGLang 驱动，不算融合。

| 模型 / spec | 注册的 draft spec | draft decode | draft extend | sampler 处理 | graph_variants | 融合结论 |
| --- | --- | --- | --- | --- | --- | --- |
| DeepSeek-V4.1 + DSpark | `DeepseekV4ForCausalLMDSpark` → `deepseek_v41.draft` | `DraftDecode.forward` 在 **TARGET_VERIFY** block 上替换 draft forward；不走 EAGLE `draft_loop` | 无（`draft_extend = None`） | `draft_sampler`（Markov，slot `markov` 开启时）；SGLang 的 folded proposal 调用它 | 无 | **target_verify + proposal 单步接入**；无 draft loop 融合 |
| Qwen3.5 MTP | `Qwen3_5ForCausalLMMTP` → `qwen3_5.draft` | `draft_loop` 工厂（slot `draft_loop` 开启时） | `draft_extend` 工厂（slot `draft_extend` 开启时） | `draft_sampler = None`；`draft_loop` 内写 top-1 到 `draft_tokens_out`（slot `draft_xchg` 时跨 shard 选 token），SGLang 只接收 | `draft_loop` / `draft_extend` 的 KV-length variants | **decode loop 融合**（`draft_loop`）；extend 是单步接入，不是 extend+decode 合并 |
| GLM-5.3 / 5.2 NextN | `GlmMoeDsaForCausalLMNextN` → `glm5_3.draft` | `FusedDraft.plan/forward` 处理 `draft_decode` | `FusedDraft.plan/forward` 处理 `draft_extend` | `draft_sampler = None`；`draft_logits` 返回 logits，SGLang sampler 做 top-1 / acceptance | 无（`graph_variants = None`） | **单步 decode/extend 接入**；不是 loop 融合 |
| Kimi K3 | 无独立 draft spec | — | — | SGLang sampler | — | **只接入 target_verify**；插件 flag 不启用 DSpark，draft 执行/acceptance 留给 SGLang |
| Muse Spark | 无独立 draft spec | — | — | SGLang sampler | — | **只做 target/component 级接入**，无 draft 融合 |

**结论**：

1. NV 的 draft 支持是**模型级 + slot 级**，不是统一契约级；`draft_loop` / `draft_extend` 槽存在，但不保证每个模型都填。
2. **真正多步 loop 融合的只有 Qwen3.5 的 `draft_loop`（decode）**；它的 `draft_extend` 仍是单步接入，不是 extend+decode 合并。
3. **GLM-5.3 / 5.2 NextN 是单步接入**：`FusedDraft.plan/forward` 覆盖 draft decode/extend 的单步执行，但 loop 仍由 SGLang 驱动，不是 loop 融合。
4. **target_verify + proposal 单步接入**：DeepSeek-V4.1 DSpark。
5. **不接入 draft**：Kimi K3、Muse Spark。
6. 在已接入的模型中，**没有看到把 extend + decode 合成一个 model 的实现**；如果 NPU 方案要做这种合并，属于新增能力，不是复用 NV。
7. 对 NPU 的启示：不能假设「NV 有 draft 契约 = 所有模型都支持 draft loop 融合」；必须按模型确认 slot 是否开启、以及融合发生在 loop 级还是单步级。

**draft decode 多步 loop 融合场景下的 sampler（仅 Qwen3.5 `draft_loop`）**：

> NV 目前只有 Qwen3.5 的 `draft_loop` 是多步 decode loop 融合；它的 sampler 是 **top-1 子集**，不是全功能 sampler。

| 能力 | 支持 | 实现方式 |
| --- | --- | --- |
| top-1 / argmax | ✅ | stock：`layer.top1` 做 LM head → TP all-gather → `torch.argmax`；融合：`layer.top1_into` 做分片 argmax |
| TP 分片 argmax | ✅ | `Top1Exchange` 在 TP 组内一次 launch 完成跨 shard argmax，不 all-gather logits |
| NaN / tie 语义 | ✅ | `NAN_KEY_SPLIT_ARGMAX` 对齐 SGLang 的 `torch.argmax` 选择 |
| `topk_p` | ⚠️ 固定 `1.0` | 只写 top-1 的占位概率，不是真实概率 |
| top-k > 1 | ❌ | loop 内只保留 top-1 token，不产出 top-k 列表 |
| top-p / temperature | ❌ | 不做分布采样，只做 argmax |
| 返回全量 logits | ❌ | loop 内直接写 `draft_tokens_out`，不把 logits 交给 SGLang sampler |

**实现要点**：

- **stock 路径**：`layer.top1(parts, hidden)` → `_compute_lm_head` → `tensor_model_parallel_all_gather` → `torch.argmax`；
- **融合路径**：`layer.top1_into(...)` → 本 rank 的 vocab shard 上算 LM head → `Top1Exchange` 做分片 argmax → 写 `tokens[:, column]`、`topk_p = 1.0`、推进 positions；
- **不是全功能 sampler**：没有 top-k > 1、top-p、temperature，也没有真实概率分布；如果 NPU 需要这些能力，不能复用 NV 的 loop 内 sampler，必须改成「loop 返回 logits + SGLang sampler」或另写 sampler。

> 其他 NV 模型不在多步 loop 融合场景：GLM-5.3 返回 logits 给 SGLang sampler；DeepSeek DSpark 用 plugin `draft_sampler`（Markov）。

**draft_loop 插桩后的关键伪码（Qwen3.5 MTP 为例）**：

```python
# 1) SGLang 在 capture 前调用一次工厂；插件只返回 step_for(bs)，不接管 bucket
step_for = megakernel.draft_loop(
    num_steps=num_steps, max_bs=max_bs, draft_tokens=draft_tokens,
)

# 2) SGLang 的 draft graph runner 对每个 bs 询问；不支持的 bs 回原生 loop
step = step_for(bs)
if step is None:
    return original_draft_loop(...)

# 3) 捕获时：整个多步 decode loop 进一张图，host 不参与每步
@torch.no_grad()
def step(io):
    tokens = io.draft_tokens_out
    tokens[:, :1].copy_(io.topk_index)          # 第 0 列 = round 首 token
    token, hidden = io.topk_index.view(-1), io.hidden_states

    for i in range(io.num_steps - 1):
        # 多层/多算子合并：fc -> decoder layer -> top1 都在同一张图内
        x = fc(token, hidden)
        hidden = layer.layer(
            parts, x, io.positions,
            io.out_cache_loc[i], io.steps[i], io.kv,
        )
        token = layer.top1(parts, hidden)        # sampler：loop 内 top-1（argmax）
        tokens[:, i + 1].copy_(token)
        io.positions.add_(1)

    io.positions.sub_(io.num_steps - 1)          # 恢复 positions，供下一轮 replay

# 4) sampler 变体：分片 top-1 融合进同一个 launch
def _multi_steps(io, steps):
    token, hidden = io.topk_index.view(-1), io.hidden_states
    for i in range(steps):
        hidden = model_step(io, i, fc(token, hidden))
        layer.top1_into(
            parts, hidden, io.draft_tokens_out, i + 1,
            nan_key=NAN_KEY_SPLIT_ARGMAX,        # 与 SGLang 的 NaN 语义对齐
            positions=io.positions,              # 同时写 topk_p = 1.0（占位）
        )
        token = io.draft_tokens_out[:, i + 1]

# 5) host-only：每轮 replay 前补第一 step 的 fc；不得发起 collective
def begin_round(io):
    if no_served_extend_before(io):
        mkd.fill_fc(io.topk_index, io.hidden_states)
```

**关键点**：

1. **工厂只返回 `step_for(bs)`**：bucket 集合、capture、replay 仍由 SGLang 的 draft graph runner 控制；
2. **整个 loop 进一张图**：`step()` 内是 `num_steps - 1` 的循环，host 不在每步之间介入；
3. **多层/多算子合并**：`fc -> layer.layer -> layer.top1` 都在同一张图内，形成跨层、跨算子的执行序列；
4. **sampler 在 loop 内**：stock 用 `layer.top1`；分片场景用 `top1_into` 把 top-1 融合进同一 launch，并保持 NaN/tie 语义；
5. **positions 前进后恢复**：loop 内 `add_(1)`，结束 `sub_(steps)`，保证下一轮 replay 从正确位置开始；
6. **不支持就回退**：`step_for(bs)` 返回 `None`，SGLang 走原生 draft loop。

---

#### 1.4.8 `_Dispatch` / `plan()` 调用频率与语义

> 本节回答三个问题：**`_Dispatch` 是每步都调吗？P7 / P10 是否一直调？`plan()` 到底在干什么？** 结论基于 `binding.py:1593`（`_Dispatch`）、`spec.py:437`（`BuiltMegakernel.plan` 契约）与插件侧 `deepseek_v41/runtime/executor.py:137`（运行期 plan 实现）、`deepseek_v41/plan.py:134`（构建期 slot 规划）。

**1) `_Dispatch` 不是「每步都做决策」，要看是否走 CUDA graph**

`_Dispatch` 就是被替换掉的 `model.forward`（`install_megakernel` 里 `model.forward = _Dispatch(...).wrapped()`，`binding.py:1603-1638`），包装函数第一行就调 `plan()`：

```python
def forward(input_ids, positions, forward_batch, *args, **kwargs):
    step = self.built.plan(input_ids, forward_batch, *args, **kwargs)  # L1607
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        self.captured[int(forward_batch.batch_size)] = step            # L1610 只在捕获期记录
    if step is None:
        return self.original(...)                                       # 回退原生
    return self.built.forward(...)                                      # 接管
```

频率取决于 `model.forward` 何时被调用：

| 路径 | `_Dispatch` / `plan()` 调用频率 |
| --- | --- |
| **CUDA graph 模式（默认性能路径）** | decode 走图重放 `self.backend.replay(...)`（`decode_cuda_graph_runner.py:2129`），**不经 Python `model.forward`**。`_Dispatch` **只在捕获期每个 bucket 调一次**（`self.captured[bs]` 仅在 `is_current_stream_capturing()` 为真时记录），replay 期原样重放图，plan 不重跑 |
| **eager / 图被禁用（`decode.backend="eager"`，NPU 关图路径）** | **每 step 调一次** `model.forward` → 每次 `_Dispatch.plan()` 都执行 |
| **`plan()` 返回 `None`（未命中/回退）** | 图模式下该 bucket 捕获的是 `original(...)`，replay 也走图；eager 模式下每次走到 `self.original` |

**一句话**：`_Dispatch` **不是每步都做 Python 决策**——**图模式下决策只在捕获期固化一次，replay 是图重放**（对应 §1.1.5 原则 5「capture 时的决策在 replay 时原样重放」、§2.3.3 假设 1）。只有 eager / 回退路径才是每 step 调 `plan()`。

**P7（forward 分派）= `_Dispatch` 本身，频率同上**：它是安装的 `_Dispatch`（`binding.py:1593`）。图模式捕获期每 bucket 一次，eager 模式每 step 一次；文档 §1.4.5 的 `DCR->>D: model.forward` 展示的是决策逻辑（capture 语义），不代表 replay 每步都进 Python。

**P10（draft）不是一直调，分三层**（`eagle_megakernel.py`）：

| 层级 | 调用时机 | 频率 |
| --- | --- | --- |
| **工厂类** `_draft_loop` / `_draft_extend`（`eagle_megakernel.py:193`）返回 `step_for(bs)` | `bind_draft_graphs` / `bind_extend_graphs`，capture 前 | **只调一次** |
| **捕获内执行体** `run_draft_loop` / `run_draft_extend`（L205/L326）执行 `graphs.steps[bs](IO)` | draft graph capture 内 | **捕获时运行一次**，固化进图；replay 走图 |
| **host 每轮调用** `begin_draft_round`（L394，`eagle_worker_v2.py:719`） | 每轮 draft graph replay 前 | **每轮一次**（纯 host、不发 collective），仅告知「本轮输入从哪来」 |

**对 P10 的结论**：真正「每轮都调」的只有 `begin_draft_round`（且仅当该 batch 命中 served 集）；工厂与捕获内执行体是「配置/捕获一次」；eager 不融合模式才每 step 调 MK 单步 forward。

**2) `plan()` 在干什么 —— 两个不同层级的「plan」**

`_Dispatch` 调的是**运行期** `plan()`（`BuiltMegakernel.plan`，`spec.py:437`），它和**构建期**的 slot 规划（`deepseek_v41/plan.py:134`）是两回事：

| 层级 | 位置 | 输入 | 输出 | 干什么 |
| --- | --- | --- | --- | --- |
| **构建期 slot 规划** | `deepseek_v41/plan.py:plan(widths, facts)` → `dict[int, Slots]` | 构建时已知的 `widths` + `Facts`（可哪些 kernel 已构建） | 每个 width → 一组 `Slots`（hop_a / fast_gate / routed / embed / engram / two_shot） | **选 kernel 套件**：决定每个 batch 宽度用哪些融合 kernel slot，构建期完成、一次性 |
| **运行期 step 决策** | `deepseek_v41/runtime/executor.py:plan(...)` → `Step \| None` | 每 step 的 `input_ids` / `forward_batch` / `pp_proxy_tensors` | `Step(mode, rows)`（接管）或 `None`（回退） | **每次前向决定是否接管**，只读 host 状态 |

**运行期 `plan()` 的具体决策逻辑**（以 DeepSeek-V4.1 target 为例，`executor.py:137-149`）：

```python
def plan(self, input_ids, forward_batch, input_embeds=None, pp_proxy_tensors=None) -> Step | None:
    mode = forward_batch.forward_mode            # ① 本 step 的 forward mode
    rows = int(input_ids.shape[0])               # ② 本 step 的 token/batch 数
    if pp_proxy_tensors is not None or not mode.is_target_verify():
        return None                              # ③ PP 代理张量 / 非 target_verify → 回退
    if not serves_this_step():
        return None                              # ④ 模型级门控（进程/env）→ 回退
    return Step(mode="target_verify", rows=rows) if rows in self.widths else None
                                                # ⑤ rows 命中构建期覆盖宽度 → 接管，否则回退
```

即 `plan()` 依次检查四点，全部通过才返回一个**不可变的 `Step(mode, rows)`**：

1. **mode 判定**：`forward_batch.forward_mode` 必须是指定模式（DeepSeek target 只接 `target_verify`；GLM draft 按 `plan/forward` 分 `draft_extend`/`draft_decode`，见 `glm5_3/draft_step.py:531`）；
2. **PP 判定**：`pp_proxy_tensors is not None`（pipeline parallel 代理张量）→ 回退，不接管；
3. **模型级门控**：`serves_this_step()` 决定该进程/配置是否服务此 step；
4. **rows / widths 匹配**：`rows = input_ids.shape[0]` 必须落在构建期预置的 `self.widths`（如 DeepSeek {384/48}、Qwen3.5 {896}）内，命中才接管。

**`plan()` 的关键性质**（`spec.py:440-442` 契约原文）：
- **纯 host-only**：只读 host 状态（forward_mode / shape / pp 标志），**不做任何 GPU 计算**；
- **可重放**：capture 时做出的决策在 replay 时原样重放——这就是 `_Dispatch` 在稳态图模式下不必每 step 重跑 plan 的原因；
- **`mode == "prefill"` 恒为 eager、从不从图重放**；
- 命中后返回的 `Step` 携带 `rows`，`_Dispatch` 据此从 `self.slots[step.rows]`（构建期选好的 kernel 套件）取执行器，调用 `forward(step, ...)`。

**对 NPU 方案的启示**：这解释了第 2/3 章为何强调「`plan()` 只读 host 状态、capture 决策可重放」——稳态命中时 `_Dispatch`/`plan()` 不在每 step 的 Python 热路径上，捕获期成本可控、replay 全在图里。方案 3（SGLang 持 bucket/cache + MK 定义图内容、框架触发捕获）成立的前提就是：**稳态命中只做图重放、无逐 step Python 分派开销**；eager/未命中的回退路径才每 step 走 `plan()`，这是回退要承担的成本。NPU 版 `plan()` 需在 host 侧给出等价决策（mode / pp / gate / rows∈widths），且必须保持**构建设计一次、运行期只读**的语义。

---

### 1.5 该方案在现有NPU上的限制

NV 方案是**为 CUDA + SGLang 主仓契约量身定制**的。把它直接搬到 Ascend NPU，限制分五类。

#### 1.5.1 硬性阻塞（直接不可运行）

| # | 限制 | 代码依据 | 对 NPU 的影响 |
| --- | --- | --- | --- |
| N1 | **没有官方「模型 forward 替换」插件契约** | `docs/docs/hardware-platforms/plugin.mdx` | NPU 必须自建 spec 契约，或继续 fork |
| N2 | ISA 探测是 **CUDA-only** | `nvidia/binding.py:1010` 的 `torch.cuda.is_available()` / `get_device_properties`；`amd/binding.py:92` 同 | NPU 上 `device_isa()` 恒为 `None`，`find_spec` 直接拒绝 |
| N3 | `Requirements.isas` 只接受 `sm_*` | `spec.py:58`；各 spec 的 `Requirements(isas=frozenset({"sm_103"}))` | NPU 没有对应 ISA 字符串，启动校验必然失败 |
| N4 | `resident_blocks` 语义是 **SM/CU 数** | `nvidia/binding.py:1582` 的 `multi_processor_count` | Ascend 无此概念，需重新定义为 AI Core / block 上限 |
| N5 | `decode_graph_backends` 只认 `"full"` / `"disabled"` | `spec.py:58` | NPU 的「图」是 ACLGraph 或插件自管理捕获，语义需扩展 |
| N6 | `Feature` 枚举是 NVIDIA/AMD 视角 | `spec.py:33`、`amd/spec.py:23` | 需为 NPU 增补/重解释（如 `PARTITIONED_GPU`、`TWO_BATCH_OVERLAP`） |

#### 1.5.2 图与运行时限制

| # | 限制 | 代码依据 | 对 NPU 的影响 |
| --- | --- | --- | --- |
| N7 | 捕获感知依赖 `torch.cuda.is_current_stream_capturing()` | `binding.py:_Dispatch` L1593 附近 | NPU 需换成 `torch.npu.is_current_stream_capturing()` 或插件自管理捕获标志 |
| N8 | 录制原语是 `torch.cuda.graph` | `DecodeCudaGraphRunner` | NPU 是 `torch.npu.graph`（ACLGraph）或插件自管理捕获，两套机制不可混用 |
| N9 | `graph_variants` 的 runner 名固定 | `GRAPH_VARIANT_RUNNERS = ("target_verify", "draft_loop", "draft_extend")` | NPU 若由插件自管理图，这些入口不再由 SGLang graph runner 调用 |
| N10 | `_seal` 记录 CUDA 张量地址 | `binding.py:_seal` / `assert_live` | 机制本身可复用，但需确认 NPU 张量在 capture/replay 间的地址稳定性 |
| N11 | 跨 GPU 等待用 Lamport/mbarrier + 写 `0x0` fault | `common/sync.py` | Ascend 需换成 HCCL / 事件同步，fault 语义需重新设计 |
| N12 | deadline 取 `min(60s, watchdog/2)` | `binding.py:deadline_s` L1018 | NPU watchdog 行为不同，需重新标定 |

#### 1.5.3 数据 / KV / 算子限制

| # | 限制 | 代码依据 | 对 NPU 的影响 |
| --- | --- | --- | --- |
| N13 | `KvPoolView` 假设 NVIDIA KV pool 布局 | `binding.py:KvPoolView` L135 | NPU 是 `NPUMLATokenToKVPool`，MLA/KDA 布局、packed FP8 行格式不同 |
| N14 | `MlaPoolView` / `KdaPoolView` / `HybridPoolView` 是 NVIDIA 专用 | `binding.py` L189-240 | NPU 需自建对应的 typed view |
| N15 | attention 依赖 FlashMLA / TRTLLM / DSA | `ForwardView.trtllm_attn` 等 | NPU 是 Ascend attention backend，需替换 |
| N16 | MoE 依赖 NVFP4 / MXFP4 打包 | `<model>/moe/`、`kimi_k3` | NPU 是 AscendC / packed FP8，需替换 |
| N17 | embedding 全表复制（地址固化/存活断言在 binding 侧 `_seal`/`assert_live`，非 embedding 内） | `deepseek_v41/runtime/embedding.py:replicate` L85 | NPU 需确认 `data_ptr` 零拷贝语义 |
| N18 | Engram / mHC / DSpark 是模型私有结构 | `deepseek_v41/` | NPU 若不做同模型，可整体不实现 |

#### 1.5.4 插件机制限制

| # | 限制 | 代码依据 | 对 NPU 的影响 |
| --- | --- | --- | --- |
| N19 | 类只能 `REPLACE`；`BEFORE/AFTER/AROUND` 传类直接 `TypeError` | `hook_registry.py:100` 附近 | 换模型类只能整体 REPLACE |
| N20 | 多个 AROUND 时内层可被绕过 | `hook_registry.py:250` 告警 | 多插件 hook 同一 target 需协调 |
| N21 | 同一 target 多个 REPLACE 只有最后一个生效 | `hook_registry.py:120` | 插件间冲突静默覆盖（有 warning） |
| N22 | `_propagate_patch` 修不到已绑定的局部变量/闭包/默认参数 | `_propagate_patch` | 若 SGLang 在 import 时把函数存进类属性/默认参数，hook 可能不生效 |
| N23 | spawn 子进程从空解释器开始 | `plugin.mdx` | 每个 worker 都要重新 `load_plugins()` |
| N24 | 平台插件失败是终止性的；general 插件失败是非终止的 | `srt/platforms/__init__.py:126-202`；`srt/plugins/__init__.py` | general 插件失败会静默降级到原生路径 |
| N25 | `SGLANG_PLUGINS` 白名单会过滤 general 插件 | `srt/plugins/__init__.py:load_plugins_by_group`（L52-55/L68-70；`_get_excluded_dists` 是 SGLANG_PLATFORM 的发行版排除机制） | 部署时需同时设白名单与平台变量 |
| N26 | 平台插件只影响工厂选择，不提供 forward 级钩子 | `srt/platforms/interface.py:332` | 最接近的接缝是 `post_load_model`，但 capture/图要自己做 |

#### 1.5.5 限制汇总与影响等级

| 等级 | 限制 | 结论 |
| --- | --- | --- |
| **P0 阻塞** | N1–N6、N13–N15 | 不改造无法启动；必须自建 NPU spec + typed view + attention/MoE 适配 |
| **P1 需重写** | N7–N12、N16–N18 | 图、同步、KV、算子均需 NPU 版本 |
| **P2 需验证** | N19–N26 | 插件机制本身可用，但可达性与冲突语义需逐点确认 |

一句话：**NV 方案的「契约骨架」可复用，「CUDA 实现」不可复用；NPU 需要一套平行的 spec + binding + 模型执行器。**

---

### 1.6 插桩点的可用性/可达情况

#### 1.6.1 判定方法

一个插桩点在 NPU 上「可用」需要同时满足三个条件：

1. **存在**：SGLang 主仓有该调用点；
2. **在 NPU 代码路径上**：该调用点不被 `if device == "cuda"` / `is_out_of_tree()` 等分支短路；
3. **插件能挂入**：该点通过 registry / hook / 固定 import 暴露给插件。

特别地，**NPU 是 in-tree 平台**（`NPUSRTPlatform._enum = PlatformEnum.NPU`，不是 `OOT`），因此大量用 `is_out_of_tree()` 门控的钩子在 NPU 上**不会被调用**。

#### 1.6.2 NV 插桩点 → NPU 对照表（含阶段 / 插件动作 / 差异类型）

> **差异类型只有两种，必须区分清楚：**
> - **`NPU 路径缺失`**：SGLang 在 NPU 代码路径上**根本没有这个插桩点/契约**，需要**新增**（如 NPU 版 spec registry、NPU 版 fail-fast）。
> - **`平台检查门控`**：插桩点是**公共位置**，代码存在，但被 `if _is_npu` / `is_out_of_tree()` 等平台检查短路，NPU 下**不生效**。处理方式按门控用法分 A/B/C 三档（见 §1.6.5）：**A 类删了是 no-op，B 类删了会关功能，C 类删了会崩**，不能一概「敲掉检查」。
> - **`无差异`**：公共位置且无平台门控，NPU 可直接复用。

| # | 阶段 | 插桩点 | SGLang 机制 | 插件在这里做什么 | NPU 现状 | 差异类型 | 后续动作 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| I1 | S1 参数解析 | ServerArgs 默认值 | `SRTPlatform.apply_server_args_defaults` | **改默认值**：设 `model_execution_backend` 默认；图开关按 `graph_ownership`：方案 3 保留 SGLang 图（backend 交插件），方案 1 兜底才置 `"disabled"` | ✅ 无条件调用 | 无差异 | 直接复用 |
| I2 | S1 参数解析 | 参数校验 / fail-fast | 自建 `config_disable_reasons` | **新增校验函数**：返回 `Requirements` / `Feature` / 模型级拒绝原因，一次列全 | ⚠️ NPU 路径没有对应契约 | **NPU 路径缺失**（NV 的 `handle_nvidia_megakernel` 不认 NPU） | **本方案新增** NPU 版校验入口（形态参考 NV `handle_nvidia_megakernel` / AMD `amd/spec.py`，NPU 独有） |
| I3 | S2 模型加载 | 后端初始化 | `SRTPlatform.init_backend` | **一次性初始化**：`init_shmem`、加载 `native_torch_rt*.so`、初始化 nvidia-mega 运行时；不重写 NPU 后端 | ❌ 不可达（`if _is_npu: ... elif OOT`） | **平台检查门控 · A 类**（`model_runner.py:266-275`） | 见 §1.6.5-B：改为「NPU 初始化后无条件调 `init_backend()`」，或惰性初始化；**只删检查是 no-op** |
| I4 | S2 模型加载 | 模型加载后 | `SRTPlatform.post_load_model` | **挂载对象**：调用 nvidia-mega 的 `runtime/build()` 构造 executor / plan / state，做权重 handoff、装 forward hook；不重写模型加载流程 | ✅ 无条件调用 | 无差异 | 直接复用 |
| I5 | S2 安装 / S5 运行 | 模型 forward | `HookRegistry` REPLACE / 自建 `_Dispatch` | **单 step 分派**：`plan()` 决定接管或回退；命中时 `forward()` 执行 nvidia-mega 的整 step，未命中回原生 forward | ✅ general plugin 可用 | 无差异 | 直接复用 |
| I6 | S3 KV 分配 | KV pool 类（工厂） | `get_kv_pool_cls(kind=...)` | **返回薄子类/包装类**：基类 `NPUMLATokenToKVPool` 在 in-tree `hardware_backend/npu/memory_pool_npu.py`，插件在 `sgl_npu_mega/kv_pool.py` 只包一层 MK KV 视图；不重写 pool 主体 | ✅ 无条件调用 | 无差异（布局需适配） | 直接复用 + 基类 in-tree / MK 视图在插件 |
| I7 | S3 KV 分配 | 分页分配器（工厂） | `get_paged_allocator_cls` | **通常不启用**：基类 `NPUPagedTokenToKVPoolAllocator` 已在 in-tree `hardware_backend/npu/allocator_npu.py`；仅当 MK 的 slot 语义与 SGLang 分页器不一致时，插件才在 `sgl_npu_mega/` 返回一个薄子类，否则沿用原 allocator | ✅ 无条件调用 | 无差异 | 直接复用；基类 in-tree / MK 子类按需在插件 |
| I8 | S1 注册 / S3 声明 | KV dtype 注册/声明 | `register_kv_cache_dtype` + `supports_kv_cache_dtype` | **登记字符串 + 声明支持**：只把 dtype 名字暴露给 `--kv-cache-dtype`，不实现 dtype 本体 | ⚠️ 注册 ✅；声明被 `is_out_of_tree()` 门控 | **部分门控 · A 类**（注册公共、声明门控） | 见 §1.6.5-B：删合取项 + `NPUSRTPlatform` override；**只删检查是 no-op** |
| I9 | S4 图捕获 | 图 runner 类（工厂） | `get_graph_runner_cls` | **通常不启用**：`DecodeCudaGraphRunner` 在 in-tree、已暴露可插拔 `backend`；仅当需改 bucket 行为时才在插件 `sgl_npu_mega/capture_backend.py` 提供 MK backend，否则沿用 in-tree runner | ✅ 无条件调用 | 无差异 | 直接复用；runner in-tree / MK backend 在插件（按需） |
| I10 | S4 图捕获 | 图 backend 类（工厂） | `get_full_graph_backend_cls` | **方案 2/3（形态 D）的核心接入点**：返回插件 backend 子类（触发进入 MK 捕获、`_graphs[shape_key]` 存图单元、replay 分发）；形态 C（图自管理）不需要 | ❌ 不可达（npu 分支提前 return + OOT 门控） | **平台检查门控 · A 类（顺序敏感）**（`runner_backend/utils.py:82-87` 提前 return、`:124` OOT） | 见 §1.6.5-B：先问插件再落 `NPUCudaGraphBackend`；或不用（图自管理） |
| I11 | S6 投机 | 投机 worker（工厂） | `get_speculative_worker_cls` | **通常不启用**：仅当复用 SGLang 投机框架时才返回 worker 子类；否则走自建 `draft_*` 入口 | ❌ OOT 门控（`spec_info.py:302-307`） | **平台检查门控 · A 类** | 见 §1.6.5-B：删守卫是 no-op，要生效需同时 override；或走自建入口 |
| I12 | S6 投机 | 投机图 runner（工厂） | `get_speculative_graph_runner_cls` | **通常不启用**：仅当复用 SGLang 投机图时返回 runner 子类；否则走自建 `draft_*` 入口 | ❌ OOT 门控（`eagle_worker_v2.py:149-159`） | **平台检查门控 · B 类** | 见 §1.6.5-B：**不能直接删**，删了会关闭 NPU draft 图捕获；只能加并列分支或 AROUND |
| I13 | S2 构造 / S5 执行 | MoE executor（工厂） | `get_moe_expert_executor_cls` | **通常不启用**：仅当复用 SGLang MoE 执行路径时才返回 executor 子类；否则 nvidia-mega 内部自带 MoE | ❌ OOT 门控（`ep_moe/layer.py:346`） | **平台检查门控 · A 类** | 见 §1.6.5-B：删合取项是 no-op；或不用（自研 MoE） |
| I14 | S2 模型加载 | compile backend | `get_compile_backend` | **返回字符串**：仅当走 SGLang compile 路径时返回 `"megakernel"`；否则不用 | ❌ OOT 门控（`utils/device.py:1261-1263`） | **平台检查门控 · B 类** | 见 §1.6.5-B：**不能直接删**，会覆盖 NPU torchair backend；只能加并列分支或不用 |
| I15 | S2 模型加载 | attention backend | `get_default_attention_backend` | **改默认值**：默认 `"ascend"`；NPU 侧无需插件替换 | ✅ 无条件 | 无差异 | 直接复用 |
| I16 | S0 进程启动 | kernel spec 注册 | 自建 registry（对标 NV `spec.py`） | **新增注册表条目**：`register(arch, path)` / `find_spec` / `install`；不重写插件加载流程 | ⚠️ NPU 路径没有第三套 spec | **NPU 路径缺失** | **本方案新增** `NpuMegakernelSpec` + registry（形态参考 NV `spec.py` _REGISTRY / AMD in-tree spec，NPU 独有） |
| I17 | S0 注册 / S5 生效 | 通用 hook | `HookRegistry` BEFORE/AFTER/AROUND/REPLACE | **包裹单个调用**：在指定函数/方法/类前后插入逻辑（如 Muse Spark 组件） | ✅ | 无差异 | 直接复用 |
| I18 | S7 请求/性能 | 精度/性能 profile 默认值 | `apply_profile_request_defaults` | **改默认值**：设 profile 字段默认值 | ✅ 无条件 | 无差异 | 直接复用 |

**一句话区分**：
- **I2 / I16 是「NPU 路径缺失」且为本方案新增、NPU 独有** —— 代码里没有 NPU 版契约，必须新增（形态参考 NV/AMD 的 in-tree mega 契约，NV/AMD 各有 spec，NPU 无第三套）；
- **I3 / I8 / I10 / I11–I14 是「公共位置被平台检查门控」** —— 代码存在，但 NPU 下走不到。处理方式**不能一概而论**：I3 / I8 / I10 / I11 / I13 是 **A 类（工厂型）**，删检查等价 no-op；**I12 / I14 是 B 类（语义分叉型），直接删会关掉 NPU 现有能力**。逐点判定见 §1.6.5；
- 其余为**无差异**，可直接复用。

#### 1.6.3 NV 插桩点进入 nvidia-mega 包后的流程

> 本节只描述 **SGLang ↔ sgl-nvidia-mega** 这一对仓。图中所有 `nvidia-mega：` 节点都来自 `sgl-nvidia-mega` 包，不涉及其他 mega 实现。

```mermaid
flowchart LR
    subgraph SGL["SGLang 主仓（宿主）"]
        direction TB
        S0["S0 进程启动<br/>load_plugins()"]
        S1["S1 参数解析<br/>pipeline.run_hook()"]
        S2["S2 模型加载<br/>post_load_model()"]
        S2b["S2 后端初始化<br/>init_backend()"]
        S3["S3 KV 分配<br/>get_kv_pool_cls /<br/>get_paged_allocator_cls"]
        S4["S4 图捕获<br/>DecodeCudaGraphRunner<br/>.capture()"]
        S5["S5 运行期<br/>model.forward()<br/>-> _Dispatch"]
        S6["S6 投机<br/>EagleWorkerV2 / DSpark"]
        S7["S7 请求 / 性能<br/>profile defaults"]

        S0 --> S1 --> S2 --> S2b --> S3 --> S4 --> S5 --> S6 --> S7
    end

    subgraph NV["sgl-nvidia-mega（外置包）"]
        direction TB
        N0["plugin.py<br/>register()<br/>登记 8 个 arch -> path"]
        N1["&lt;model&gt;/spec.py<br/>SPEC / Requirements<br/>Feature / Numerics"]
        N2["&lt;model&gt;/runtime/build()<br/>executor / plan / state<br/>-> BuiltMegakernel"]
        N2b["init_shmem<br/>native_torch_rt*.so"]
        N3["无 pool 改动<br/>forward 内读<br/>SGLang KV 视图"]
        N4["BuiltMegakernel.plan()<br/>按 bs 产出 Step<br/>forward() 执行融合 step"]
        N5["plan() -> Step | None<br/>Step：forward(step, original)<br/>None：回原生 forward"]
        N6["draft_loop / draft_extend<br/>run_draft_loop<br/>run_draft_extend"]
        N7["无专属动作<br/>沿用 SGLang 默认值"]

        N0 --> N1 --> N2 --> N2b --> N3 --> N4 --> N5 --> N6 --> N7
    end

    S0 -->|"I16 spec 注册"| N0
    S1 -->|"I1 默认值 / I2 校验"| N1
    S2 -->|"I4 post_load_model"| N2
    S2b -->|"I3 init_backend"| N2b
    S3 -->|"I6 / I7 / I8"| N3
    S4 -->|"I5 安装 / I9 / I10"| N4
    S5 -->|"I5 每 step 分派"| N5
    S6 -->|"I11 / I12"| N6
    S7 -->|"I18"| N7

    style SGL fill:#eef5ff,stroke:#1565c0,stroke-width:2px
    style NV fill:#fff4e5,stroke:#e65100,stroke-width:2px
```

**包边界**：左列是 `sglang` 主仓，右列是 `sgl-nvidia-mega` 外置包；两列之间的每条横箭头都是一次**跨包调用**。边界只暴露四类契约：entry point（`sglang.srt.plugins`）、`spec.py`、`binding.py`、`HookRegistry`。

**读图方式**：

- **两列各自竖排**：左列是 SGLang 生命周期 S0–S7，右列是 nvidia-mega 包内流程 N0–N7；
- **横向箭头 = 插桩点**：箭头上的 I 编号表示在哪个阶段跨包，箭头指向的节点表示进入 nvidia-mega 包后执行什么；
- 逐段对应：
  - I16 → `plugin.py register()`：登记 8 个 `architecture -> path`；
  - I1/I2 → `<model>/spec.py`：提供 `SPEC / Requirements / Feature / Numerics`，由 SGLang 的 `handle_nvidia_megakernel` 读取校验；
  - I4 → `<model>/runtime/build()`：构造 executor / plan / state，返回 `BuiltMegakernel`；SGLang 的 `install_megakernel` 挂载；
  - I3 → `init_shmem` + 加载 `native_torch_rt*.so`（当前被平台检查门控）；
  - I6/I7/I8 → nvidia-mega **不改 pool / allocator**：forward 内直接读 SGLang 已建好的 KV 视图；
  - I5/I9/I10 → `BuiltMegakernel.plan()` / `forward()`：捕获期产出 `Step`，运行期按 `Step | None` 分派；SGLang 侧由 `_Dispatch` / `_CaptureCheck` 调用；
  - I11/I12 → `draft_loop` / `draft_extend` / `run_draft_*`；SGLang 侧由 `bind_speculative_runtime_hooks` 接入；
  - I18 → 无专属动作，沿用 SGLang 默认值。
- **未画入主链的插桩点**：
  - I13 MoE executor：nvidia-mega 的 MoE 融合在 `<model>/moe` 内，只有复用 SGLang MoE 执行路径时才需要该工厂；
  - I14 compile backend：只有走 SGLang compile 路径时才返回 `"megakernel"`；
  - I15 attention backend：NV 侧不通过该点替换；
  - I17 通用 hook：不绑定单一阶段。

#### 1.6.4 NPU / GPU 差异根因

```mermaid
flowchart LR
    subgraph GPU["GPU / CUDA 事实"]
        G1["平台身份：非 NPU 路径"]
        G2["ISA：sm_103<br/>资源单位 SM"]
        G3["图：torch.cuda.graph"]
        G4["KV：NVIDIA<br/>MLA / KDA 布局"]
        G5["通信：NCCL / mbarrier"]
        G6["算子：CuTe<br/>CUDA / NVRTC"]
    end

    subgraph NPU["NPU / Ascend 事实"]
        N1["in-tree<br/>NPUSRTPlatform<br/>（非 OOT）"]
        N2["AI Core；无 sm_* ISA"]
        N3["ACLGraph<br/>或插件自管理捕获"]
        N4["NPUMLATokenToKVPool<br/>packed FP8"]
        N5["HCCL / 事件同步"]
        N6["AscendC / Triton-Ascend"]
    end

    G1 --- N1
    G2 --- N2
    G3 --- N3
    G4 --- N4
    G5 --- N5
    G6 --- N6

    N1 --> R1["I3 / I8 / I10 / I11–I14<br/>公共位置存在<br/>被平台检查门控"]
    N2 --> R2["I2 新增校验<br/>I3 改惰性初始化"]
    N1 --> R7["I2 / I16<br/>NPU 路径缺失<br/>需新增插桩点"]
    N3 --> R3["I9 / I10 / I12<br/>图生命周期语义变化"]
    N4 --> R4["I6 / I7 / I8<br/>薄子类 / 按需 / 登记"]
    N5 --> R5["插件内部同步原语<br/>需重写（非插桩点）"]
    N6 --> R6["I13 / I14 / I15<br/>按需替换<br/>通常不启用"]
```

| 差异根因 | 差异类型 | GPU 侧事实 | NPU 侧事实 | 受影响的插桩点 | 后续动作 |
| --- | --- | --- | --- | --- | --- |
| 平台身份 | **平台检查门控** | NV 以 general plugin 身份运行，不依赖平台钩子 | NPU 是 in-tree `NPUSRTPlatform`，`is_out_of_tree()` 为 False | I3、I8、I10、I11–I14 | 按 §1.6.5 分档：A 类删合取项 + override，B 类（I12/I14）加并列分支，或 `HookRegistry` / 不用 |
| 设备探测与资源单位 | **NPU 路径缺失 + 门控** | `torch.cuda` + `sm_*` + SM 数 | `torch.npu` + AI Core，无 `sm_*` | I2、I3 | **新增** NPU 版 `Requirements`；I3 敲掉 if/elif 或改惰性初始化 |
| 图原语与所有权 | **平台检查门控 + 语义差异** | `torch.cuda.graph`，SGLang 持图 | ACLGraph，或图由插件自管理 | I9、I10、I12 | I10 为 A 类：先问插件再落 `NPUCudaGraphBackend`；**I12 为 B 类：删检查会关闭 NPU draft 图捕获**；或不用（图由插件自管理） |
| KV 布局 | **无差异（仅布局适配）** | NVIDIA MLA/KDA，`KvPoolView` 专用 | `NPUMLATokenToKVPool`，packed FP8 行 | I6、I7、I8 | 插桩点直接复用：I6 返回 pool 薄子类，I7 按需返回 allocator 薄子类，I8 只登记 dtype |
| 通信与同步 | **无插桩点** | NCCL / Lamport / mbarrier | HCCL / 事件同步 | 插件内部 | `common/sync.py` 的跨 GPU 等待需重写 |
| 算子与编译器 | **平台检查门控 + 实现差异** | CuTe / CUDA / NVRTC / NVFP4 | AscendC / Triton-Ascend / packed FP8 | I13、I14、I15 | I13 为 A 类可删合取项；**I14 为 B 类：删了会用 `"inductor"` 覆盖 NPU torchair**；或不用（自建 MoE / capture） |
| 契约完整性 | **NPU 路径缺失（本方案新增）** | NVIDIA/AMD 各有 in-tree spec（NV `spec.py`/`handle_nvidia_megakernel`、AMD `amd/spec.py`） | 没有 NPU 第三套 spec | I16 | **本方案新增** `NpuMegakernelSpec` + `NpuMegakernelBinding`（形态参考 NV/AMD，NPU 独有） |

**结论**：差异只有两类——**「NPU 路径缺失」(I2、I16) 是本方案新增、NPU 独有**（参考 NV/AMD 的 in-tree mega 契约形态来新增，不照搬 CUDA 语义）；**「公共位置被平台检查门控」(I3、I8、I10、I11–I14) 不能统一「敲掉检查」**：A 类（I3/I8/I10/I11/I13）删了是 no-op，B 类（I12/I14）删了会关掉 NPU 现有能力，须按 §1.6.5 逐点选档。其余插桩点本身无差异，只是 KV/算子实现需要 NPU 版本。

#### 1.6.5 平台门控点及处理方式

> 这里只列**公共位置存在、但被平台检查门控**的点。`I2 / I16` 属于「NPU 路径缺失」，补齐方式见 1.6.6。
>
> **「敲掉检查」不是一个动作，而是三种，风险差三个量级。** 先判定门控属于哪一类，再选处理方式。

**A. 门控用法分类**

| 类型 | 代码形态 | 基类默认 | 直接删 `is_out_of_tree()` 的后果 |
| --- | --- | --- | --- |
| **A 工厂型** | `if OOT: cls = platform.get_xxx(); if cls is not None: return cls` | `None` / `False` / `"inductor"` | **no-op**：等价于从未启用。删了也不会让 NPU 获得能力——`NPUSRTPlatform` 未 override 时仍返回默认值 |
| **B 语义分叉型** | `if OOT: <外部语义> else: <内建语义>` | 保守值 | **改变行为**，通常是「把内建分支关掉」。这与插件是否注册**无关**，不是在等 megakernel |
| **C 硬依赖型** | 直接调基类方法，而基类 `raise NotImplementedError` | 抛异常 | **直接崩** |

`NPUSRTPlatform`（`platforms/npu.py`）目前只 override 了 `get_default_attention_backend` 与 `get_dispatch_key_name`，其余全部继承保守默认值——这是 A 类「删了没事」的前提，也是「删了也没用」的原因。

**B. 逐点处理方式**

| 点 | 门控位置（精确到函数） | 类型 | 直接删检查后 NPU 的实际行为 | 可用处理方式 | 推荐 | 验证点 |
| --- | --- | --- | --- | --- | --- | --- |
| I3 `init_backend` | `model_runner.py:266-275`：`if _is_npu: init_npu_backend() elif is_out_of_tree(): init_backend()` | A（elif 链） | no-op（`init_backend()` 基类 `pass`） | ① 改成「`init_npu_backend()` 之后无条件调 `current_platform.init_backend()`」；② 惰性初始化（I4 `post_load_model` 或 `plan()` 首次调用）；③ 不用 | ②（不改主仓） | NPU 初始化顺序、重复初始化 |
| I8 KV dtype 声明 | `arg_groups/kv_cache_hook.py:125`：`not (is_out_of_tree() and supports_kv_cache_dtype(...))` | A（守卫） | no-op（基类 `False` → 仍然 raise） | ① 删合取项 `is_out_of_tree() and` **且** `NPUSRTPlatform` override `supports_kv_cache_dtype`；② 不走注册 dtype，在 pool 子类内部处理；③ 不用 | ② | dtype 组合校验、pool/attention 是否真支持 |
| I10 `get_full_graph_backend_cls` | `runner_backend/utils.py:82-87` npu 提前 return；`:124` OOT 分支 | A + **顺序敏感** | **只删 `:124` 无效**（NPU 在 `:82` 已 return）；只删提前 return 也不够（NPU 仍非 OOT） | ① 提前 return 改成「先问插件 `get_full_graph_backend_cls()`，为 `None` 再落 `NPUCudaGraphBackend`」；② 图由插件自管理，不用；③ AROUND `resolve_decode_backend` | ② | 图所有权、capture/replay 路径 |
| I11 `get_speculative_worker_cls` | `speculative/spec_info.py:302-307`：`if not is_out_of_tree(): return None` | A | no-op（基类 `None`） | ① 删守卫 **且** `NPUSRTPlatform` override；② AROUND `create_worker`；③ 走自建 `draft_*` 入口 | ③ | worker 接口一致性 |
| I12 `get_speculative_graph_runner_cls` | `eagle_worker_v2.py:149-159` `_select_spec_graph_runner_cls` | **B** | **NPU draft 图捕获被关闭**：删后落到 `if not capabilities.graph_capture: return None`，NPU 的 `graph_capture=True` → 调 `oot_runner_cls()` → 基类 `None` → **skip capture** | ① **不要直接删**；改成「`if not OOT or is_npu: return builtin_runner_cls()`」，或新增 NPU 分支与 OOT 并列；② AROUND `_select_spec_graph_runner_cls`（模块内调用，可 patch）；③ 走自建 runner | ② 或 ① | NPU draft decode/extend 图是否仍在捕获 |
| I13 `get_moe_expert_executor_cls` | `layers/moe/ep_moe/layer.py:346`：`if context is not None and is_out_of_tree()` | A | no-op（基类 `None`） | ① 删合取项 **且** override `get_moe_expert_executor_cls`；② 自研 MoE，不用；③ AROUND `get_moe_impl_class` | ② | 仅 Gemma4 传 `context` |
| I14 `get_compile_backend` | `utils/device.py:1261-1263`：`if is_out_of_tree(): return get_compile_backend(mode)`，NPU 的 torchair 分支在其后 | **B** | **NPU 的 torchair backend 被 `"inductor"` 覆盖**（基类默认），所有 `@torch.compile` 退化 | ① **不要直接删**；把 OOT 分支改成「插件返回值非默认才采用，否则继续走 NPU 分支」；② 不用 compile（多处已有 `disable=_is_npu`）；③ **HookRegistry 无效**——调用发生在模块导入期的装饰器参数里 | ② | 所有 `@torch.compile` 装饰点 |

**C. 通用处理方式（按侵入性排序）**

| 档 | 做法 | 适用条件 | 代价 |
| --- | --- | --- | --- |
| ① 改主仓 | 删合取项 / 加 NPU 并列分支 / 改成显式能力查询 | A 类可精确删；B 类只能加并列分支 | 每次同步 upstream 需回归；B 类改错会**静默关功能** |
| ② HookRegistry AROUND | 包住**运行时**调用点 | 调用点非导入期，且不是 `from x import f` 后被本地引用 | 追不到 import-by-value；对装饰器参数无效 |
| ③ 不用 | 走插件自建入口 / 自管理图 / 自研算子 | 本方案主路线（形态 C）大量采用 | 放弃 SGLang 的对应生命周期 |

**D. 三个必须避开的「假安全」**

1. **「里面本来就没逻辑」只对 A 类成立**。B 类的门控不是在等插件注册，而是在选「外部平台语义 vs 内建语义」；删掉即改变语义，与插件装没装无关。
2. **「删检查」≠「删整段」**。如 `parallel_state.py:2218` 只应删合取项 `is_out_of_tree() and`；删整段会让 `use_pynccl` 默认变 `True`，NPU 上误开 pynccl。
3. **否定守卫不能「放宽」**。`gemma4.py:35`、`speculative_hook.py:1040`、`rotary_embedding/base.py:134` 是 `not is_out_of_tree()`，敲掉等于**反转语义**。

**E. 清单外的 OOT 门控（本次审核补充）**

以下站点不属于 I1–I18，但同样在 NPU 上被 OOT 门控，且**大多是 B/C 类**，会影响投机、profile、权重更新等旁路：

| 位置 | 类型 | 直接删检查后 | 处理方式 |
| --- | --- | --- | --- |
| `arg_groups/speculative_hook.py:301`（DFLASH 支持性） | **B** | in-tree 分支原本 `device == "npu"` → 支持；删后走 `supports_speculative_algorithm` 基类 `False` → **NPU 上 DFLASH 变不支持** | 不要删；保留 in-tree 分支，或让 NPU override `supports_speculative_algorithm` |
| `arg_groups/speculative_hook.py:1194`（`_check_oot_speculative_algorithm`） | **B（守卫反转）** | 变成对所有算法都 raise → **NPU 投机全挂** | 不要删 |
| `arg_groups/mamba_hook.py:108` | **B** | 基类 `False` → NPU 丢失 `platform.is_npu` 给的 True → **mamba extra buffer 被禁用** | 不要删；把 `platform.is_npu` 保留在 in-tree 分支 |
| `model_executor/model_runner_components/weight_updater.py:273` | **B** | NPU 的 `capabilities.graph_capture=True` → **开始执行 `recapture_cuda_graph()`**（当前不执行） | 不要删；改为显式能力查询 |
| `observability/profile_utils.py:250/329`、`managers/scheduler_components/profiler_manager.py:191` | **C** | 基类 `get_torch_profiler_activity_str()` 抛 `NotImplementedError` → **NPU 开 profile 直接崩** | 必须先给 `NPUSRTPlatform` 补 override，再谈放开 |
| `arg_groups/model_override_base.py:313`、`model_overrides/gemma4.py:35/49` | **B** | NPU 开始用 `"ascend"` 覆盖 Gemma4 的 allowlist/默认值 → 可能选出模型不支持的 backend | 不要删；按模型确认 |
| `distributed/parallel_state.py:2218`（pynccl） | **B（合取项）** | 只删 `is_out_of_tree() and` → 恰好等价；删整段 → `use_pynccl` 默认 `True` → **误开 pynccl** | 只删合取项，绝不删整段 |

#### 1.6.6 各类插桩点的补齐方式与方案所需范围

> 本节**不推导「主路线」结论**。1.6 的职责是回答：每一类插桩点该怎么补，以及不同实现方式各自需要哪些插桩点、它们之间是什么子集关系。

**A. 按差异类型给出补齐方式**

| 类别 | 插桩点 | 现状 | 补齐方式 | 改动位置 |
| --- | --- | --- | --- | --- |
| **A1 无差异公共点** | I1、I4、I5、I6、I7、I9、I15、I17、I18 | 公共位置，无平台门控 | **直接复用**；I6 返回 pool 薄子类，I7/I9 通常不启用、按需返回薄子类 | 插件侧 |
| **A2 平台检查门控** | I3、I8、I10、I11、I12、I13、I14 | 公共位置存在，但 NPU 下被 `if _is_npu` / `is_out_of_tree()` 短路 | 三选一：① **改主仓**（A 类删合取项/加 override；B 类加并列分支）；② **外层 `HookRegistry` 包住调用点**；③ **不用**（插件自建路径）。逐点见 §1.6.5-B | ① 主仓；②③ 插件侧 |
| **A3 NPU 路径缺失** | I2、I16 | NPU 路径没有对应契约 | **本方案新增** NPU 版插桩点：`NpuMegakernelSpec` + registry + fail-fast 入口；形态参考 NV/AMD 的 in-tree mega 契约，NPU 独有 | 主仓新增契约 + 插件实现 |

**A2 的逐点补齐位置**：见 §1.6.5-B（含类型判定、删除后果、推荐档位、验证点）。这里只强调结论：

- **I3 / I8 / I10 / I11 / I13 是 A 类**：删检查是 no-op，要真正生效必须同时给 `NPUSRTPlatform` 加 override（或改调用顺序）；
- **I12 / I14 是 B 类**：直接删会**关掉 NPU 现有能力**（draft 图捕获 / torchair compile），只能加并列分支或走插件自建路径；
- 三条通用档位（改主仓 / HookRegistry AROUND / 不用）的适用条件见 §1.6.5-C。

**B. 方案 × 插桩点范围（子集关系）**

先定义**基础集**——「整模型 forward 替换 + 图由插件自管理」所必需的最小集合（I7 是可选薄子类，不计入必需）：

```
Base = {I1, I2, I4, I5, I6, I16, I17}
```

各实现方式是在 Base 上追加不同扩展集：

| 方案 | 插桩点范围 | 与 Base 的关系 | 说明 |
| --- | --- | --- | --- |
| **形态 C：插件自管理图 + 整模型 forward 替换** | `Base`（I7 按需） | **= Base（最小集）** | 不需要 SGLang 的图 runner/backend，不需要 SGLang 投机 worker/MoE/compile |
| **形态 D：SGLang 持 bucket/cache + MK 定义图内容、框架触发捕获（方案 2/3）** | `Base + {I10}`（I7/I8/I9 按需） | **⊃ Base** | 需要 backend 选择点把 runner 接到插件 backend；模型整 step 走 MK，不需要 I15（attention 在 MK 内部） |
| **形态 B：SGLang 持 ACLGraph + 算子级替换** | `Base + {I8, I9, I10, I15}`（I7 按需） | **⊃ Base** | 需要 SGLang 的图生命周期与 attention backend |
| **组合 A：in-tree + general plugin + 局部 hook** | `Base + 按需 {I7, I8, I11, I12, I13, I14}` | **⊃ Base** | 需要 SGLang 的 allocator/dtype/投机/MoE/compile 时才追加 |
| **组合 B：注册成 OOT 平台** | `Base + {I7, I8, I11, I12, I13, I14}` | **⊃ 组合 A 的完整形态** | OOT 身份**一次性**放开所有 `is_out_of_tree()` 分支。代价不只是「13 处 `get_platform().is_npu` 失效」：按 §1.6.5-E，还会同时触发 B/C 类后果——DFLASH 变不支持、mamba extra buffer 被禁用、NPU 开始 recapture 图、**profile 直接崩**（基类 `NotImplementedError`）、Gemma4 默认 backend 被覆盖 |
| **完整集** | `I1–I18` | **⊃ 以上所有** | 包含当前方案不需要的 I3、I18 等 |

**逐点归属表**（每个插桩点单独一行；✅ = 必需，按需 = 仅对应场景启用，— = 不需要）：

| 插桩点 | 动作粒度 | 形态 C | 形态 D（方案 2/3） | 形态 B | 组合 A | 组合 B |
| --- | --- | --- | --- | --- | --- | --- |
| I1 | 改 ServerArgs 默认值 | ✅ | ✅ | ✅ | ✅ | ✅ |
| I2 | 新增 NPU 校验入口 | ✅ | ✅ | ✅ | ✅ | ✅ |
| I3 | 一次性初始化（敲门控） | — | — | — | — | — |
| I4 | 挂载 `runtime/build()` 产物 | ✅ | ✅ | ✅ | ✅ | ✅ |
| I5 | 单 step `plan/forward` 分派 | ✅ | ✅ | ✅ | ✅ | ✅ |
| I6 | KV pool 薄子类 | ✅ | ✅ | ✅ | ✅ | ✅ |
| I7 | allocator 薄子类 | — | 按需 | 按需 | 按需 | ✅ |
| I8 | KV dtype 登记/声明 | — | 按需 | ✅ | 按需 | ✅ |
| I9 | 图 runner 子类 | — | 按需 | ✅ | — | — |
| I10 | 图 backend 子类 | — | ✅ | ✅ | — | — |
| I11 | 投机 worker 子类 | — | — | — | 按需 | ✅ |
| I12 | 投机图 runner 子类 | — | — | — | 按需 | ✅ |
| I13 | MoE executor 子类 | — | — | — | 按需 | ✅ |
| I14 | compile backend 字符串 | — | — | — | 按需 | ✅ |
| I15 | attention backend 默认值 | — | — | ✅ | — | — |
| I16 | NPU spec 注册 | ✅ | ✅ | ✅ | ✅ | ✅ |
| I17 | 通用 HookRegistry | ✅ | ✅ | ✅ | ✅ | ✅ |
| I18 | profile 默认值 | — | — | — | — | — |

> 完整集 = 上表 I1–I18 全部 18 个点。形态 C 的集合就是 `Base`（7 点）；**形态 D = Base + {I10}（8 点必需，I7/I8/I9 按需）**；形态 B = Base + 4 点（11 点）；组合 A = Base + 6 点（13 点）；组合 B = Base + 6 点（13 点）。组合 B 与形态 B 的 I8 重复，完整集去重后为 18 点。

**子集关系图**（每个点单独成节点）：

```mermaid
flowchart TB
    subgraph BASE["Base = 形态 C<br/>所有方案必需<br/>7 个点"]
        direction LR
        B1["I1<br/>ServerArgs 默认值"]
        B2["I2<br/>参数校验"]
        B4["I4<br/>post_load_model"]
        B5["I5<br/>forward 分派"]
        B6["I6<br/>KV pool 薄子类"]
        B16["I16<br/>spec 注册"]
        B17["I17<br/>通用 hook"]
    end

    subgraph FORMD["形态 D 追加（方案 2/3）<br/>SGLang 持 bucket/cache<br/>MK 定义图内容、框架触发<br/>必需 1 点 + 按需 3 点"]
        direction LR
        D10["I10<br/>图 backend 子类"]
        D9["I9 图 runner 子类（按需）"]
        D7["I7 allocator（按需）"]
        D8["I8 KV dtype（按需）"]
    end

    subgraph FORMB["形态 B 追加<br/>SGLang 持 ACLGraph<br/>4 个点"]
        direction LR
        F8["I8<br/>KV dtype 登记"]
        F9["I9<br/>图 runner 子类"]
        F10["I10<br/>图 backend 子类"]
        F15["I15<br/>attention 默认值"]
    end

    subgraph COMBOA["组合 A 按需追加<br/>in-tree + 局部 hook<br/>6 个点"]
        direction LR
        A7["I7<br/>allocator 薄子类"]
        A8["I8<br/>KV dtype 声明"]
        A11["I11<br/>投机 worker"]
        A12["I12<br/>投机图 runner"]
        A13["I13<br/>MoE executor"]
        A14["I14<br/>compile backend"]
    end

    subgraph COMBOB["组合 B 追加<br/>OOT 平台<br/>6 个点"]
        direction LR
        O7["I7<br/>allocator 薄子类"]
        O8["I8<br/>KV dtype 声明"]
        O11["I11<br/>投机 worker"]
        O12["I12<br/>投机图 runner"]
        O13["I13<br/>MoE executor"]
        O14["I14<br/>compile backend"]
    end

    subgraph REST["完整集剩余<br/>当前方案不用<br/>2 个点"]
        direction LR
        R3["I3<br/>init_backend"]
        R18["I18<br/>profile 默认值"]
    end

    BASE --> FORMD
    BASE --> FORMB
    BASE --> COMBOA
    COMBOA --> COMBOB
    FORMD --> FULL["完整集<br/>I1–I18<br/>18 个点"]
    FORMB --> FULL
    COMBOB --> FULL
    REST --> FULL
    BASE -.->|"Base ⊂ 完整集"| FULL
    NOTE["形态 D/B 与组合 A 是兄弟<br/>互不包含；都 ⊃ Base"] -.-> FORMD
    NOTE -.-> FORMB
    NOTE -.-> COMBOA
```

**读图方式**：

- **每个节点就是一个插桩点**，节点内写明编号与动作粒度，不再用「I1,I2,...」合并成一个节点；
- **Base = 形态 C**：7 个必需点；形态 D（方案 2/3）、形态 B、组合 A、组合 B 都从 Base 出发；
- **形态 D（方案 2/3）= Base + {I10}**：backend 选择点是唯一新增必需点，I7/I8/I9 按需——整 step 走 MK，不需要 I15；
- **形态 D/B 与组合 A 是兄弟**：互不包含；形态 D 与形态 B 共享 I9/I10 但形态 B 还需 I8/I15（模型在 SGLang 侧跑）；

**C. 每类插桩点的结论**

| 类别 | 结论 |
| --- | --- |
| 无差异公共点 | 直接复用；实现差异只在插件内部（KV 子类、算子实现） |
| 平台检查门控 | 按 §1.6.5 分三档：A 类删了 no-op（需配 override）、B 类只能加并列分支、C 类须先补 override；或在外层用 `HookRegistry` / 干脆不用 |
| NPU 路径缺失 | 本方案**新增**插桩点（NPU 独有），形态参考 NV/AMD 的 in-tree mega 契约；不能靠「复用 NV 同名函数」解决 |
| 方案范围 | 形态 C 用 `Base`；形态 B 用 `Base + 图扩展`；组合 A/B 用 `Base + 按需扩展`；任何方案都不需要完整集 |

---

### 1.7 其他特性

前六节覆盖方案主体。下面这类特性**不启用时不影响主链路**，启用后只在特定模型、特定 batch size 上改变「捕获几张图 / 重放哪张图」，单列成节，避免与主链路混读。

| 小节 | 特性 | 契约位置 | NV 侧启用情况 |
| --- | --- | --- | --- |
| 1.7.1 | `graph_variants`：同一 runner 下的图变体表 | `BuiltMegakernel.graph_variants`（`spec.py` L430） | **仅 Qwen3.5 填充，且要叠加 slot 条件；其余 model 全为 `None` / `{}`** |

#### 1.7.1 graph_variants：同一 runner 下的图变体表

**A. 它是什么**

`graph_variants` 是 `BuiltMegakernel` 上的可选字段，表达一件事：

> 同一个 graph runner、同一个 batch size 下，这张图**不止一张**，而是按 host 侧可见条件分成若干「变体」；SGLang 逐张捕获，replay 时按条件挑一张。

契约（`sglang/python/sglang/kernels/plugin_kernels/nvidia/spec.py`）：

| 成员 | 行 | 内容 |
| --- | --- | --- |
| `graph_variants: Optional[Mapping[str, Any]]` | L430 | `None`，或 `runner_name -> AttentionGraphVariants` |
| `GRAPH_VARIANT_RUNNERS` | L460 | 允许的 key：`target_verify` / `draft_loop` / `draft_extend` |

`AttentionGraphVariants` 是**宿主定义的 Protocol**（`srt/layers/attention/graph_variants.py` L20-27），不是 NV 自定义接口：

```python
class AttentionGraphVariants(Protocol):
    capture_labels: ClassVar[tuple[str, ...]]      # 要捕获哪几张；顺序有意义
    def select(self, forward_batch) -> str: ...    # replay 时选哪张
```

两条硬约束：

1. **`select` 只读 host 状态**（`ForwardBatch.seq_lens_cpu`、`attention_kv_len_lower_bound` 等）。读 device 值会引入每步 D2H 同步，图就失去意义。
2. **各 rank 必须选出同一个 label**，且各 rank 提供的 runner 集合与 `capture_labels` 序列必须一致。

**B. 解决什么问题**

一张捕获图只能覆盖一种执行路径。典型冲突：

| 冲突 | 不引入 variants 的后果 |
| --- | --- |
| KV 短 → dense attention（跳过 indexer）；KV 长 → sparse（跑完整 indexer） | 只捕一张：长序列错，或短序列白跑 indexer |
| 短序列不该 split-KV；长序列必须 split-KV | 只捕一张：短序列性能亏，或长序列正确性/性能亏 |
| candidate indexer 过滤前 / 过滤后路径不同 | 一张图只能二选一 |

没有该契约时，插件只有两种坏选择：按最坏情况捕一张（短序列为长序列付代价），或自己管理多张图（把宿主的图生命周期搬进插件）。

**C. 捕获与重放**

捕获侧在 SGLang 的 `DecodeCudaGraphRunner`（`:144` `_attention_variant_during_prep`、`:1374-1394`）：

```python
labels = (self.attention_graph_variants.capture_labels
          if self._attention_varies_at(bs) else (None,))
for label in labels:
    with _attention_variant_during_prep(label):   # 写入 CaptureMode
        ...capture one graph...
```

- 只在「该 batch size 的图走 megakernel」时才展开成多张（`_attention_varies_at`，`:839`）；
- 捕获期插件可用 `capture_mode.get_capture_attention_variant()` 读到当前 label，从而在录制时走不同分支；
- **捕获顺序按 `capture_labels`**：变体共享图内存池时顺序有意义（`DsaGraphVariants` 要求 dense 在 sparse 之前，因为 sparse 的峰值包含 dense 的存储）；
- 其它 runner、其它 batch size 不受影响，照常各捕一张。

重放侧（`:832` `_resolve_attention_variant`、`:835-841`）：

```python
if not self._attention_varies_at(capture_batch_size):
    return None
return self.attention_graph_variants.select(forward_batch)
```

选中的 label → 对应那张图 replay。

```mermaid
flowchart LR
    subgraph CAP["捕获期（每个 bs）"]
        C0{"走 megakernel?"}
        C0 -->|否| C1["单图"]
        C0 -->|是| C2["按 capture_labels 展开"]
        C2 --> C3["label = A<br/>get_capture_attention_variant() = A"]
        C3 --> C4["label = B"]
        C4 --> C5["..."]
    end

    subgraph REP["重放期（每 step）"]
        R1["select(forward_batch)<br/>只读 host 状态"] --> R2["label"]
        R2 --> R3["replay 对应图"]
    end

    CAP -.->|"同一图池"| REP
```

**D. 变体只在「megakernel 的 batch size」上生效**

三个 runner 的接入方式不完全相同：

| runner | 入口 | 生效范围 |
| --- | --- | --- |
| `target_verify` | `binding.py:1433 megakernel_verify_variants()` | 仅当 SGLang 自己的 variants 为 `None`、`capture_forward_mode == TARGET_VERIFY`、且不是 draft worker（`decode_cuda_graph_runner.py:430-441`）——即**兜底，不是覆盖**；且只取 `bs * tokens_per_request ∈ built.widths` 的 batch size |
| `draft_loop` | `eagle_draft_cuda_graph_runner.py:318` → `draft_runtime.graph_variants(model, "draft_loop", batch_sizes=specialized_batches)` | 仅 `bind_draft_graphs()` 选出的 specialized batch size |
| `draft_extend` | `eagle_draft_extend_cuda_graph_runner.py:309` 同上 | 仅 `bind_extend_graphs()` 选出的 specialized batch size |

**E. 一致性校验**

`binding.py` 在 build 完成后校验：

| 检查 | 位置 | 不通过 |
| --- | --- | --- |
| 各 rank 的 `widths` 一致 | L1273 | `megakernel_agree` 报错 |
| 各 rank 的 entries 一致 | L1275 | 同上 |
| 各 rank 的 `(runner, capture_labels)` 一致 | L1276-1287 | 同上 |
| runner 名合法 | L1281-1286 | 直接 `_refuse` |

`_offered_graph_variants(built)`（L1461）把 `None` 归一成 `{}`，因此「不填」与「填空」等价。

**F. 与 `ENTRIES` 的分工**

| | 决定什么 |
| --- | --- |
| `ENTRIES`（`draft_sampler` / `draft_loop` / `draft_extend` / `begin_draft_round` / `draft_step_fold`，L451） | 这个 batch size **走哪个 forward** |
| `graph_variants` | 已决定走插件 forward 后，**同一 forward 下捕获哪几张图** |

二者正交：先由 `plan()` 选 step，再由 `select()` 选图。因此 1.4.7 矩阵里「`draft_loop` 有值」并不等于「`graph_variants` 有值」。

**G. SGLang 自身的三个实现**

宿主不是只为插件提供这个 Protocol；它自己的 attention backend 也用同一套（`decode_cuda_graph_runner.py:402-411` 的来源优先级：dllm → `create_attention_graph_variants` → `create_dsv41_candidate_graph_variants` → `attn_backend.get_decode_graph_variants`）。

| 实现 | `capture_labels` | 选择依据 |
| --- | --- | --- |
| `DsaGraphVariants` | `dense` / `sparse` | `max_kv_len <= index_topk` → dense |
| `SeqLenBucketGraphVariants` | 若干 `(label, max_seq_len)` 桶 + fallback | 最长请求落入哪个桶 |
| `Dsv41CandidateGraphVariants` | `candidate_filtered` / `candidate_unfiltered` | 最长序列 + 在途 acceptance |

**H. NV 侧实际启用情况：大部分 model 没开启**

`sgl-nvidia-mega` 的模型包里，**只有 Qwen3.5 填了 `graph_variants`**，其余全为 `None`：

| 模型 / 文件 | `graph_variants` |
| --- | --- |
| DeepSeek-V4.1 `deepseek_v41/draft.py:68` | `None` |
| DeepSeek-V4.1 `deepseek_v41/runtime/executor.py:115` | `None` |
| GLM-5.3 `glm5_3/draft.py:117` | `None` |
| GLM-5.3 `glm5_3/draft_step.py:227` | `None` |
| GLM-5.3 `glm5_3/draft_units.py:723` | `None` |
| GLM-5.3 `glm5_3/runtime/executor.py:125` | `None` |
| Kimi K3 `kimi_k3/spec.py:237` | `None`（测试断言 `_offered_graph_variants(built) == {}`） |
| Qwen3.5 prefill `qwen3_5/runtime/prefill.py:79` | `None` |
| **Qwen3.5 target** `qwen3_5/runtime/executor.py:134` | `{"target_verify": route.verify_variants()}`，**仅当有 slot 开 `skv2`**；否则 `{}` |
| **Qwen3.5 draft** `qwen3_5/draft/__init__.py:151-163` | `draft_loop` 需同时开 `draft_loop` + `draft_q1`；`draft_extend` 需同时开 `draft_extend` + `draft_skv2`；都不满足则 `None` |

也就是说：

- **默认配置下几乎没有模型启用**：GLM / DeepSeek / Kimi 全部为 `None`，Qwen3.5 还要叠加多个 slot 条件才非空；
- 唯一用途是 **split-KV attention 的 KV 长度路由**（`qwen3_5/attention/route.py`）：`split_kv_stock` / `split_kv_long`（slot 再开 `skv2_cp` / `draft_skv2_cp` 时多一个 `split_kv_cp`），按单个请求的 committed KV 长度选图；`max_batch_size = 1`，因为只有 BS=1 时「一个请求的长度」才无歧义；
- `route.py` 注释明确写着：**当前 SGLang 侧还没有 runner 真正消费这些变体**（"where SGLang captures none (no runner takes the variants yet), every covered step takes split-KV attention"）。即插件已声明，宿主接线未完成。

**I. 对 NPU 接入的含义**

1. **不能把「NV 有 `graph_variants`」当成「所有模型都提供图变体」**——只有 Qwen3.5 且叠加 slot 条件时才非空。NPU 方案按模型逐个确认即可，不必为它预先设计通用机制。
2. **图由插件自管时（形态 C）该契约不适用**：SGLang 不捕获图，就没有「每 label 一张图」的循环，`GRAPH_VARIANT_RUNNERS` 也不会被调用（对应 1.5 的 N9）。
3. **若走 SGLang 持图（形态 B/D），NPU fork 当前缺整套机制**：`sglang_npu` 的 `decode_cuda_graph_runner.py` 没有 `attention_graph_variants` / `_attention_varies_at`，`runner_utils/capture_mode.py` 只有 LoRA 用的 `get_capture_lora_variant()`，没有 `get_capture_attention_variant()`。要启用需**新增**，属于「NPU 路径缺失」，不是「平台检查门控」。
4. **Qwen3.5 的 split-KV 路由本身是 CUDA 语义**（split-KV attention / CP-lite），NPU 上不可直接复用；但「按 host 可见长度选图」这个模式与平台无关，可作为 NPU 自己做变体路由的参考。

---

## 2 megakernel已有实现分析

### 2.1 方案整体情况

**定位**：自研 Ascend NPU megakernel（下称 MK）把 decode 的整段执行序列（embedding → 逐层 attention/MoE → final norm → logits）由 MK 自己手写并融合，不再依赖 SGLang 的逐层 eager 调用；图捕获、缓存、预热也由 MK 侧掌握（或与 SGLang 分工，见 2.3）。

**分层组成**（与 `megakernel-plugin-layered-design.md` 一致）：

| 层 | 内容 | 职责 |
| --- | --- | --- |
| L2 对接层 | `plugin.py` 与 `integration/`（`MegaGraphBackend`、公共 `Binding`、部署门控）。`models/glm52/handoff.py` 是模型自己的布局和逐步交接 | 挂载、准入投票、同一 shape 的两份图。不采用 `dispatch.py` / `kv_pool.py` / `capture_backend.py` |
| L3 模型层 | `sgl_npu_mega/models/glm52/`、`layers/`、`operators/{python,triton,ascendc}`。megakernel 仓里仍有一份 `python/blockrt/models/glm_5_2/` | 模型 forward、逐层调用、融合策略。`layers/` 与 `operators/` 不 `import sglang`；`integration/` 会 |
| L4 runtime | 子模块 `sgl-npu-mega/3rdparty/megakernel`，分支 `for-sgl-npu-mega`。源码在 `blade/` 与 `python/blockrt`、`python/megakernel`。没有独立的 `mega_runtime/` 目录 | 录制、执行、通信、kernel。`GraphCache` / `prewarm` 只在方案 1 兜底 |

> 注：当前 L4 代码在 megakernel 仓的 `blade/` 与 `python/blockrt`。按 layered-design 的交付形态，L4 以后可以拆成独立 pip 包；现在还没有 `mega_runtime/` 目录。插件侧当前包结构见 4.2.2。

**执行模型**（这是 MK 模型类自己的旧入口。SGLang 方案 3 不走 `plan()`，也不查 `ModelCache`，见文首和 §3.1）：

1. `plan()` 读 host 状态，决定本 step 是否接管；
2. `forward()` 逐层调 `layers/` / `operators/`，在 `DAGCapture` 上下文里 `record(OpNode)`；
3. 首次 miss 建图并写入 `ModelCache`；命中则 `prewarm.sync_inputs` 后 `Session.run()` 重放；
4. 未命中 / 构建失败 / 形状不支持 → 回 SGLang 原生 forward。

**现状**：

- `Glm52MegaKernel` / `Glm52MTPMegaKernel` 已在 MK 仓验证（含 `tests/models/glm52` 回归；MK 分支 `mega_rebuild_mtp` 等），是首批可复用实现；
- 模型覆盖以 GLM-5.2 / 5.3 为主，其他模型按 registry 扩展；
- draft 侧已有 GLM-5.2 NextN 的 MK 实现；
- **尚未接入 SGLang 主仓**：当前 MK 与 SGLang 各自持有 capture，二者不能在同一段 forward 上同时录制。

**关键结论**：收益上限最高（整模型手写序列 + 融合 kernel），集成改动集中在「准入 + 转发」的套壳层；主要风险是图所有权与地址绑定，必须在接入方案里显式声明（2.3）。

### 2.2 与sgl-nvidia-mega的差异

| 维度 | sgl-nvidia-mega（NV） | 自研 NPU MK | 影响 |
| --- | --- | --- | --- |
| 平台 / 录制原语 | CUDA；`torch.cuda.graph` | Ascend；`DAGCapture` / `Session`（或 ACLGraph，见 2.3） | 捕获感知、地址绑定、variants 全部要换 |
| 集成形态 | 插件包，`MegakernelSpec` + `_Dispatch` | 插件包 + 必要的平台门控 patch | 都需要 L2 对接层；NPU 额外要处理 in-tree 平台门控 |
| 图所有权 | SGLang 持图，NV 参与（定义内容/固化地址/校验） | MK 自持（兜底）或 SGLang 持 bucket + MK 持捕获原语（推荐） | 决定 `plan()` 是否要承担图缓存语义 |
| 模型实现归属 | 插件包内 `qwen3_5` / `glm5_3` / `deepseek_v41` 等 | 插件包内 `models/` / `layers/` / `operators/` | 都是「模型语义在插件」，可互相参考结构 |
| kernel 来源 | CUDA kernel + NVFP4/MXFP4 | `blockrt` NPU kernel + packed FP8 | kernel 不可复用，只能复用接口形状 |
| 模型覆盖 | 8 个注册模型（DeepSeek-V4/4.1、Qwen3.5、GLM-5.3/5.2、Kimi K3、Muse Spark） | GLM-5.2 / 5.3 为主，按 registry 扩展 | NV 覆盖更广，NPU 先收敛 GLM |
| draft 支持 | Qwen3.5 `draft_loop`（loop 融合）、GLM-5.3 单步、DeepSeek DSpark proposal | GLM-5.2 NextN（MK 自有实现） | draft 契约可参考 NV，实现需重写 |
| sampler | loop 内 top-1 子集 / SGLang sampler / plugin sampler | 跟随所选方案（见 3.2） | NPU 需要显式选择 sampler 落点 |
| 缓存 / 预热 | 无统一机制，依赖 SGLang bucket | `ModelCache` / `GraphCacheKey` / `prewarm` 已实现 | NPU 这块已付过成本，是相对优势 |
| 回退 | `plan()` 返回 `None` → 原生 | 同；另需保证图所有权可切回 SGLang | 回退语义要显式声明 |

**可复用 / 不可复用**：

- **可复用**：L2 的「spec 准入 → binding 挂载 → dispatch 分派」形状；`plan/forward` 的 step 语义；draft 的工厂签名与 IO 字段；模型层的目录划分。
- **不可复用**：CUDA 捕获感知与 `graph_variants` / `_CaptureCheck` / `_seal`；NV kernel 与 NVFP4/MXFP4 布局；NV 的图 bucket 生命周期。
- **差异根因**：不是「NV 有、NPU 没有」的功能缺失，而是**图所有权与录制原语不同**；因此 NPU 方案的重点是把「谁持图、谁录图、谁管缓存」讲清楚（2.3）。

### 2.3 CudaGraph vs ACLGraph vs 自管理组图/缓存的影响

#### 2.3.1 四种图所有权（A/B/C/D）

> **口径修正（基于现有代码核查）**：NPU 侧真实存在的是**两条互斥的执行后端**，由 `--model-execution-backend` 二选一，对应下面的 **C（blockrt，`megakernel`）** 与 **D（native，`megakernel-native`）**——**不是同一个实现的两档，而是两个独立的捕获引擎**。C 是**已跑通的主路径**（GLM-5.2 通过 `glm4_moe.py` 委托 blockrt），D 是另一条独立路径（`compiler_backend`/`CaptureCompiler`，走 `megakernel._fixed` 的 native capture）。两者**不在同一模型上叠加**。

| 形态 | 录制原语 | 图内容 | bucket 生命周期 | 后端 / 典型实现 |
| --- | --- | --- | --- | --- |
| **A. SGLang 持 CUDA graph**（NV） | `torch.cuda.graph` | 插件定义（eager forward） | SGLang（`capture_bs` / `DecodeCudaGraphRunner`） | NV 方案 |
| **B. SGLang 持 ACLGraph** | `torch.npu.graph` | SGLang 模型 + 可选算子替换 | SGLang（`NPUCudaGraphBackend`） | `sglang_npu` 其它模型的原生捕获路径 |
| **C. MK 自管理组图/缓存**（blockrt） | blockrt `DAGCapture` → C++ `Session` | blockrt 手写整 step（`Glm52MegaModel`） | MK（blockrt `ModelCache` / `compute_graph_cache_key` / prewarm） | **`--model-execution-backend megakernel`**（GLM-5.2 主路径，现有已验证） |
| **D. SGLang 持 bucket/cache + MK 被动捕获原生算子**（现存 `megakernel-native` 实现） | `CaptureCompiler` / `capture_fixed`（`megakernel._fixed`），由 SGLang `NPUCudaGraphBackend.capture_one` 调用 | SGLang 原生算子自动融合（scope / 算子级） | SGLang（`capture_bs` / graph cache） | **`--model-execution-backend megakernel-native`**（另一条现成路径，要求 `full` decode graph） |

#### 2.3.2 对比

| 维度 | A：CUDA graph（NV） | B：ACLGraph（NPU in-tree） | C：MK 自管理（blockrt，`megakernel`） | D：SGLang 持 bucket/cache + MK 被动捕获原生算子（现存 `megakernel-native`） |
| --- | --- | --- | --- | --- |
| 选择后端 | — | — | `--model-execution-backend megakernel` | `--model-execution-backend megakernel-native` |
| 图的所有者 | SGLang | SGLang | **MK（blockrt 全持，含 cache/prewarm/replay）** | **SGLang（bucket/cache/生命周期）+ MK 原语** |
| 录制原语 | `torch.cuda.graph` | `torch.npu.graph` | blockrt `DAGCapture` → C++ `Session` | MK `CaptureCompiler` / `capture_fixed`（`megakernel._fixed`） |
| 捕获对象模型 | SGLang 模型 | SGLang 模型 | **blockrt 自己的 `Glm52MegaModel`** | SGLang 模型 |
| SGLang 是否还抓 decode 图 | 抓 | 抓 | **不抓**：`capture_decode_cuda_graph=False`（`model_runner.py:1010-1013`），decode 直接 delegate 给 `Glm52MegaKernel` | **抓**：要求 `decode.backend="full"`（`server_args.py:9013-9015`），走 `NPUCudaGraphBackend.capture_one` |
| `_Dispatch` / `plan()` | 有（forward 分派） | — | **无**：blockrt 模型是独立的 `Glm52MegaKernel.forward()`，不走 `_Dispatch`/`plan`/`BuiltMegakernel` | 无 `_Dispatch`；capture 由 `capture_one` 驱动 |
| 缓存/淘汰 | SGLang | SGLang | blockrt `ModelCache`（evict callback） | SGLang graph cache（`_graphs[shape_key]`） |
| 动态输入更新 | graph-static + replay | `replay_with_input_update` | prewarm `sync_inputs`（把本 step 输入拷进 staging） | `graph.update(cpu_update_input)` + replay |
| 每步执行 | graph replay（不经 `_Dispatch`） | graph replay | `ModelCache` hit → `Session.run()` | `_graphs[shape].replay()` |
| 预热 | 无统一机制 | 无统一机制 | `Glm52GraphPrewarmer` / `MK_PREWARM_BATCH_SIZES` | `capture_one` 内的两次 warmup |

> **要点**：C 与 D 是**两个后端、两个不同捕获引擎**。C（blockrt）**完全旁路** SGLang 的图（关 `capture_decode_cuda_graph`），模型计算由 blockrt 独占；D（native）**复用** SGLang 的图 backend 外壳，MK 只提供捕获原语。二者都满足「replay 不走 Python 模型 forward」，但**图的所有权、cache 位置、捕获引擎完全不同**。
>
> **D 的口径注意**：本表 D 描述的是**现存 `megakernel-native` 实现**——它被动捕获的是 **SGLang 原生算子**。3.1 的方案 2/3 只**借用 D 的所有权形态**（SGLang 持 bucket/cache、MK 提供捕获原语），但把**捕获目标换成 MK 整 step forward**（与 C 同一份 forward）——二者是两个不同的方案，不要因同用字母 D 而混用。

#### 2.3.3 对 NV 契约的冲击

NV 的 `_Dispatch` 与 `_CaptureCheck` 隐含了三个假设：

1. **捕获由 SGLang 发起**：`torch.cuda.is_current_stream_capturing()` 为真时，`plan()` 的决策会被记录；
2. **graph-static 张量地址在 capture 后不变**：`_seal` 记录 `(data_ptr, shape, dtype)`，`assert_live` 在每次读取时校验；
3. **bucket 集合由 SGLang 决定**：`megakernel_verify_variants()` 只负责把 `built.widths` 映射到 `capture_bs`。

在 NPU 上：

- 若走 **B（ACLGraph）**：假设 1 需把 `torch.cuda.is_current_stream_capturing()` 换成 NPU 版本；假设 2 需确认 NPU 张量地址在 `replay_with_input_update` 下是否稳定；假设 3 可复用，但 `graph_variants` 的 runner 名需与 `NPUCudaGraphBackend` 对齐。
- 若走 **C（MK 自管理，blockrt `megakernel`，已验证）**：三个假设全部不成立，且 **blockrt 模型根本没有 `_Dispatch`/`plan()`/`BuiltMegakernel` 这一层**——`Glm52MegaKernel.forward()` 直接用 `compute_graph_cache_key` 查 blockrt `ModelCache`，用 `DAGCapture`→`Session` 构图/重放，不复用 NV 契约。SGLang 侧通过 `capture_decode_cuda_graph=False`（`model_runner.py:1010-1013`）关闭自己的 decode 图捕获，decode 直接委托给 `_megakernel_model.forward()`，prefill/采样仍归 SGLang。
- 若走 **D（SGLang 持 bucket/cache + MK 持捕获原语，native `megakernel-native`）**：这是独立路径（`compiler_backend.install_compiler(capture=True)` → `CaptureCompiler` → `megakernel._fixed.capture_fixed`）。捕获上下文由 `NPUCudaGraphBackend.capture_one` 提供（仍是 SGLang 发起），要求 `cuda_graph_config.decode.backend="full"`（`server_args.py:9013-9015`）；`capture_fixed` 自持地址 + `update(cpu_update_input)` 处理动态长度；**`graph_variants`/`_CaptureCheck` 这套 NV 覆盖率检查不适用**，改用 `capture/coverage_*.json` 报告。C 与 D 是两个后端，互斥、不同引擎，不在同一模型上叠加。

#### 2.3.4 NPU 落地含义

| 选择 | 需要改什么 | 收益 | 风险 |
| --- | --- | --- | --- |
| **B：SGLang 持 ACLGraph** | 替换捕获感知、graph variants、seal 校验；算子需 ACLGraph 兼容 | 复用 SGLang bucket 调度；实现量小 | 拿不到 MK 整模型手写序列的收益；算子级融合上限低 |
| **C：MK 自管理** | 新增 `graph_ownership = MEGAKERNEL` 声明；`install` 时强制关图；`plan()` 补图缓存语义；自建 `ModelCache` / prewarm | 收益上限最高；复用已验证的 `Glm52MegaKernel` | 地址绑定风险高；需自己与调度器 batch 形状分布对齐 |
| **D（= 3.1 方案 2/3，新设计）：SGLang 持 bucket/cache + MK 定义图内容、框架触发捕获（推荐）** | 新增 NPU capture backend 子类（`capture_one` 按 bucket 触发 MK 整 step 捕获）；替换捕获感知；variants 路由到插件 | 融合收益与 C 同源（同一份 MK 整 step forward）；省掉 MK 自建 `ModelCache` / prewarm；bucket 决策权留在 SGLang；为「同 step 分段多图」预留扩展位 | 需新增 backend 插桩点；MK 图地址绑定与 SGLang 输入更新要对齐 |

> **口径更新（见 3.1）**：如果在 NPU backend 选择点允许插件化，当前推荐改为 **方案 3：SGLang 持 bucket/cache + MK 定义图内容、框架触发捕获**。注意它与现存的 `megakernel-native`（形态 D 的现成实现，`CaptureCompiler`/`capture_fixed` 捕获**原生算子**）不同：方案 3 捕获的是**与 C 同一份的 MK 整 step forward**，因此融合收益与 C 同源；同时省掉 MK 自建 `ModelCache`/prewarm。下面的 C 作为兜底。

**兜底：C（社区不接受新增 backend 时）**，理由：

1. `Glm52MegaKernel` + `DAGCapture` / `Session` 已在 `GLM5/mtp` 验证；
2. `ModelCache` / `prewarm` 已解决地址绑定这一最难的部分；
3. 插件化只是给它加一个「准入 + 转发」的壳，不改内部；
4. 与 NV 的 `graph_variants` / `_CaptureCheck` 解耦，避免把 CUDA 语义硬套到 NPU。

> 注意：C 是**兜底**，不是主路线。主路线 D（方案 3）的融合收益与 C 同源——**捕获的是同一份 MK 整 step forward**，跑同一套融合 kernel——但 bucket/cache/预热仍归 SGLang，省掉 MK 自建 `ModelCache` 与 prewarm 的工作量。

需要在 P0 冻结的声明：

```python
class NpuGraphOwnership(enum.Enum):
    SGLANG = "sglang"           # 主路线 D：SGLang 持 bucket/cache，MK 定义图内容、框架触发捕获
    MEGAKERNEL = "megakernel"   # 兜底 C：MK 自持图，要求 SGLang 关图
```

spec 声明 `graph_ownership = SGLANG`（主路线）时，`install` 只替换 capture backend（`capture_one` 按 bucket 触发 MK 整 step 捕获），bucket/cache/预热仍由 SGLang 管；声明 `MEGAKERNEL`（兜底）时，`install` 强制 `cuda_graph_config.decode.backend = "disabled"`，MK 自建 `ModelCache`，并在 `_Dispatch` 里接管 `plan` / `forward`。两种声明都必须可回退。

#### 2.3.5 图所有权示意

```mermaid
flowchart TB
    subgraph A["形态 A：SGLang 持 CUDA graph（NV）"]
        A1["DecodeCudaGraphRunner.capture()"] --> A2["torch.cuda.graph"]
        A2 --> A3["_Dispatch.plan() 记录 Step"]
        A3 --> A4["_seal 固化地址"]
        A4 --> A5["replay -> built.forward()"]
    end
    subgraph B["形态 B：SGLang 持 ACLGraph（NPU in-tree）"]
        B1["NPUCudaGraphBackend.capture()"] --> B2["torch.npu.graph"]
        B2 --> B3["capture_bs / shape bucket"]
        B3 --> B4["replay_with_input_update"]
        B4 --> B5["NPU 模型 forward"]
    end
    subgraph C["形态 C：MK 自管理（兜底）"]
        C1["Glm52MegaKernel.forward()"] --> C2["compute_graph_cache_key"]
        C2 -->|miss| C3["DAGCapture -> Session"]
        C2 -->|hit| C4["prewarm.sync_inputs"]
        C3 --> C5["ModelCache 存储"]
        C4 --> C6["Session.run()"]
        C5 --> C6
    end
    subgraph D["形态 D：SGLang 持 bucket/cache + MK 定义图内容（推荐）"]
        D1["NPU capture backend.capture_one()"] --> D2["触发 MK 整 step 捕获<br/>（DAGCapture/Session 家族）"]
        D2 --> D3["SGLang capture_bs / graph cache（按图单元）"]
        D3 --> D4["replay -> MK fused forward"]
    end
    A -.->|"CUDA 语义"| X["不可直接搬到 NPU"]
    B -.->|"可复用 bucket 调度"| Y["算子级融合上限"]
    C -.->|"整模型手写序列"| Z["收益上限最高（兜底）"]
    D -.->|"融合收益同 C，省自建 cache"| W["当前主路线"]
```

#### 2.3.6 小结

| 问题 | 答案 |
| --- | --- |
| NV 接管了图捕获吗？ | **参与了，但不拥有**：定义图内容、捕获期固化地址、捕获后校验；`torch.cuda.graph` 由 SGLang 调用 |
| NPU 能直接复用 NV 的图路径吗？ | ❌ 不能。捕获感知、录制原语、地址绑定、variants 入口均为 CUDA 语义 |
| NPU 应该选哪种图所有权？ | **已选取方案 3**：runner 持有 bucket 和 `_graphs` 里的 NPU graph，Session 在 `MegaGraphBackend._sessions`。方案 1 的自持图不是主路径 |
| 对 NV 契约的复用边界 | 复用 `_Dispatch` 的「plan/forward 分派」思想；不复用 `graph_variants` / `_CaptureCheck` / `seal` 的 CUDA 实现 |



## 3 SGLang修改分析

本章回答「SGLang 侧需要改什么、改到什么程度」：3.1 组图/捕获选型，3.2 投机推理支持，3.3 插桩方案。本章结论直接作为第 4 章接入设计的输入。

### 3.1 组图/捕获

#### 3.1.1 候选方案

> 先澄清三个容易混淆的点：
>
> 1. **方案 2/3 的 backend 并不是「不用 MK 捕获」**。捕获的**图内容由下层 MK 定义**（模型 forward 是 MK 写的整 step，图经 MK 的捕获原语组出），**构建触发与缓存由 SGLang 框架承担**（`capture_one` / bucket / `_graphs[shape_key]`）。
> 2. **图内容 = MK 写的整 step（blockrt 型模型 / MK 手写序）**，不是「捕获 SGLang 原生算子的自动融合」。方案 2/3 与方案 1 捕获的是**同一份 MK forward**，跑的是**同一套融合 kernel**——因此 **1/2/3 的稳态收益一致**，只剩 warmup/cache 可控性、bucket 决策权、接入成本与风险的差异。
> 3. **方案 2/3 的核心动机 = 为「同 step 分段多图（pipeline 化）」预留扩展能力，而不是立刻实现混图**。当前阶段只做**单图**（一个 step 一个整 step 图）；backend 的接口按「图单元 / per-region 原语 / 按单元缓存」预留，保证未来加「分段多图」时**无需推翻 backend 接口**。方案 1（blockrt 整 step 自管）的图闭死成一块、没有「多图单元」概念，**连预留位都没有**——这是方案 2/3 相对方案 1 的决定性优势。

| 编号 | 方案 | 图内容 / 捕获原语 | bucket / cache 归属 | backend 代码位置 | SGLang 图 |
| --- | --- | --- | --- | --- | --- |
| 1 | MK 自管理组图，cache+warmup 插桩 | MK 手写整 step；`DAGCapture`/`Session` | MK（`ModelCache`/prewarm） | 插件包 | 关闭 |
| 2 | 直接新增 backend，MK 只定义图内容 | **MK 整 step**（图结构由下层 MK 定义）；SGLang 框架触发组图/捕获/缓存 | SGLang runner（`_graphs`/bucket） | SGLang 主仓 | 保留 |
| 3 | **插件化 backend** | 同方案 2：**MK 整 step + 框架触发**；图结构归 MK，触发/缓存归 SGLang | SGLang runner（`_graphs`/bucket） | **sgl-npu-mega 包** | 保留 |
| 4 | 基线：SGLang ACLGraph + 内部大颗粒融合算子替换 | SGLang 模型；`torch.npu.graph` | SGLang runner | 无 | 保留 |

> **已选取的方案 3（2026-11-24，按现行实现）。** 捕获的是一次 forward 里的 MK 整 step。runner 仍按 bucket 调用 `capture_one`。同一个 `shape_key` 上，父类把整张 NPU graph 留在 `_graphs`，Session 留在 `MegaGraphBackend._sessions`。同一次 forward 只重放一种。分工和组图见 [backend_plugin.md](backend_plugin.md) §3 和 §6，以及 [megakernel-plugin-layered-design.md](megakernel-plugin-layered-design.md) §5.0。
>
> 早先把方案 3 定义成「`_graphs` 改为 `list[GraphUnit]`、`capture_one` 上留 per-region 原语、按 region 预留分段多图」。那一版没有采用。方案 1（关图、MK 自持 `ModelCache`）也不是当前主路径。

**方案 3 的定义：**

- 挂载是插件 `register()` 里对 `resolve_decode_backend` 的 `HookRegistry.AROUND`。不改 `runner_backend/utils.py` 的源码。NPU、已有 binding、且 `graph_backend` 不返回 `None` 时用插件 backend，否则调用原函数。
- backend 在 `sgl_npu_mega/integration/graph_backend.py`，类名 `MegaGraphBackend`，继承 `NPUCudaGraphBackend`。不新建 `capture_backend.py`。
- 安装在 `ModelRunner.init_attention_backends`，调用 `install_megakernels`。`decode.backend` 保持 `full`。不用 `_Dispatch` 替换 `model.forward`，也不 REPLACE `post_load_model`。
- 捕获循环、bucket 和 `_graphs` 仍由 `DecodeCudaGraphRunner` 驱动。接得住的 shape 再收一张 Session。接不住、记录被拆开，或重放时准入失败，都重放这张 NPU graph。
- 不使用 `capture_fixed` / `megakernel-native` 作为这张整 step 图的录制器。

`DecodeCudaGraphRunner.__init__` 调用 `resolve_decode_backend(self)`。`utils.py` 在 `device == "npu"` 时仍返回 `NPUCudaGraphBackend`。插件不改这几行，用 AROUND 换掉返回值。改源码「先问插件」那三行是早先的候选，没有采用。

> 依据：`megakernel-plugin-layered-design.md` §0.4 与 §5.0。层边界、契约、KV 校验、每步 TP 投票和双份图都写在 §0.4。L4 的 `GraphCache` / `PrewarmDriver` 不在方案 3 上。
>
> 说明：此处**不复用**当前 `megakernel-native` 已存在的 `install_compiler`/`capture_fixed` 那套实现（它捕获 SGLang 原生算子，与本方案的「MK 整 step 图」定位不同）；新 backend 以「MK 定义图内容、框架触发缓存」为设计基线。

> 下面两段伪代码是选取之前的草稿：主仓里改 `resolve_decode_backend`、类名 `NpuMegaKernelGraphBackend`、把记录步骤写进 `_graphs`。已选取的挂载和存储见上一段，不按这两段实现。

**早先的方案 3 插桩草稿**（`BaseGraphBackend` 在 `runner_backend/base_graph_backend.py`，`NPUCudaGraphBackend` 在 `hardware_backend/npu/graph_runner/npu_cudagraph_backend.py`，工厂在 `runner_backend/utils.py`）：

```python
# ── 主仓侧唯一必要改动：I10 backend 工厂先问插件（runner_backend/utils.py）──

def resolve_decode_backend(cuda_graph_runner):
    ...
    if model_runner.device == "npu":
        # --- 方案 3 新增（3 行级）：先问插件，未注册再落原生 backend ---
        for factory in megakernel_plugin_graph_backend_factories():   # I17 注册
            backend = factory(cuda_graph_runner)
            if backend is not None:
                return backend
        from sglang.srt.hardware_backend.npu.graph_runner import NPUCudaGraphBackend
        return NPUCudaGraphBackend(cuda_graph_runner, enable_memory_saver=...)
```

```python
# 插件包 sgl_npu_mega/capture_backend.py：backend 子类 + 图单元

@dataclass
class GraphUnit:
    """图单元：一个可独立 replay 的最小捕获产物。
    当前每个 step 只有一个整 step 图单元（N=1）；
    未来「分段多图」= 一个 step 由 list 的多个 unit 组成，接口不变。"""
    replay: Callable[[], Any]      # Session.run() / graph.replay()
    outputs: Any                   # retain_output 保留输出（地址绑定契约）
    update: Optional[Callable]     # 动态输入更新（cpu_update_input → staging）


class NpuMegaKernelGraphBackend(NPUCudaGraphBackend):
    """bucket 与 can_run 沿用父类。capture_one 与 replay 按
    backend_plugin.md §6.3：warmup 不建图，记录走访才 Session.build。"""

    # per-region 原语注册位：当前只有一条（整模型 = MK 整 step 捕获）；
    # 未来分段多图时按 region 指派不同原语（blockrt / 被动捕获 / ACLGraph），接口不变
    region_primitives = {"model": mk_full_step_capture}


    def capture_one(self, shape_key, forward_fn, capture_inputs=None,
                    post_warmup_hook=None):
        # 1) warmup：真实执行，不打开捕获，不写 ModelCache，不调用 __capture。
        #    详见 backend_plugin.md §6.3。
        for _ in range(2):
            self._device_module.synchronize(); self._tp_group.barrier()
            forward_fn()
            if post_warmup_hook is not None:
                post_warmup_hook()

        # 2) 记录走访：唯一一次 Session.build。
        #    mk_* 与显式 wrapper 用 DAGGraph（只记录）；
        #    其余设备算子用 Eager（执行并记下 launch）。
        #    不用一个 with DAGCapture() 包住整个 forward_fn。
        steps = record_run_once(forward_fn)   # §9.3
        self._graphs[shape_key] = steps
        self._outputs[shape_key] = session_outputs(steps)

    # capture_session / can_run / replay_session 继承不动；
    # cleanup 逐 unit 释放
    def replay(self, shape_key, static_forward_batch, **kwargs):
        # 不调用 run_once，也不查 ModelCache。见 §11.3。
        # 不走 replay_with_input_update。那个方法只给 NPUGraph 重绑 seq_lens。
        # MK 在 Session.run 前调用 GraphUnit.update(forward_batch_info, input_ids, positions)。
        # draft 传入的是 suffix 那组输入。
        for kind, payload in self._graphs[shape_key]:
            if kind == "host":
                payload()
            else:
                payload.update(info, ids, positions)
                payload.run()
        return self._outputs[shape_key]
```

**草稿要点（未采用）**：上面把记录步骤放进 `_graphs[shape_key]`。已选取的做法是 `_graphs` 仍放 NPU graph，Session 放 `_sessions`。捕获循环本身仍然不改，见 [backend_plugin.md](backend_plugin.md) §6.3。

下面两张图仍按草稿画（`capture_backend.py`，Session 写入 `_graphs`）。已选取的存储见 3.1.1 开头。

**方案对比图（草稿）**：

```mermaid
sequenceDiagram
    autonumber
    participant SG as SGLang graph runner<br/>`decode_cuda_graph_runner.py`<br/>(L436 variants / L1519 capture tail)
    participant BK as 图 backend<br/>NV: `binding.py:_Dispatch` L1593<br/>NPU: `sgl_npu_mega/capture_backend.py`
    participant MK as MK 捕获原语<br/>NV: 插件 runtime<br/>NPU: MK 整 step forward + `DAGCapture`/`Session`（图内容归 MK）
    participant CC as 缓存/校验<br/>NV: `binding.py:_CaptureCheck` L1677<br/>NPU: 无（归 SGLang）

    rect rgb(255,244,229)
    Note over SG,CC: NV 方案（SGLang 持 CUDA graph）· 捕获期时序
    SG->>BK: `megakernel_verify_variants()`<br/>`binding.py` L1433 → capture(bs)
    BK->>BK: torch.cuda.graph 上下文
    SG->>MK: forward(ids,pos,fb) → `_Dispatch` L1593<br/>`spec.build` 的 forward 内跑 MK 序列
    MK-->>BK: `_seal` 固化地址（binding.py）
    BK->>CC: `prepare_megakernel()` binding.py L1334<br/>+ `_CaptureCheck` L1677 捕获后校验
    CC-->>SG: 图落入 SGLang `_graphs`
    end

    rect rgb(232,245,233)
    Note over SG,CC: NPU 方案 3（MK 定义图内容 + SGLang 框架触发/缓存）· 捕获期时序
    SG->>BK: 后端选择点解析（`resolve_decode_backend` 敲门控，方案 3 插件 backend）
    BK->>MK: capture_one：两次 warmup，真实执行，不写 ModelCache
    BK->>MK: 记录走访一次（DAGGraph 只记 mk_* / 显式 wrapper，Eager 执行并记其余设备算子）
    MK-->>BK: 一张 Session + 主机步骤
    BK-->>SG: `_graphs[shape_key]` 仍由 DecodeCudaGraphRunner 持有
    Note over SG: replay 不调用 run_once，只 Session.run 与主机步骤
    end
```

**时序与层级差异**：两栏都是「SGLang 发起捕获」。**层级**上无非差异——NV 的捕获上下文走 `torch.cuda.graph`（SGLang 持图），NPU 方案 3 走插件 backend 的 `capture_one`（图原语在插件 L2，bucket/cache 在 SGLang）。**时序**上关键在 **MK 介入点**：NV 在 capture 内由 `_Dispatch`（binding.py L1593）记录 Step 并 `_seal` 固化地址、capture 后 `_CaptureCheck`（binding.py L1677）校验；NPU 方案 3 由 backend（sgl_npu_mega/capture_backend.py）全程驱动，**图内容由 MK 整 step forward 组出**、由框架触发并把图单元存入 SGLang `_graphs`，预热归 SGLang bucket。**当前只实现单图；「per-region 分段多图」仅接口预留、不实现**（见上表扩展预留）。

**谁持图/谁录图的方案谱系**：

```mermaid
flowchart LR
    subgraph L0["L0 SGLang 宿主（触发 / 缓存 / 编排）"]
        A1["capture_session / capture_one / replay<br/>`decode_cuda_graph_runner.py`"]
        A2["bucket 集合 capture_bs<br/>`decode_cuda_graph_runner.py`"]
        A3["graph cache _graphs[shape_key]<br/>（按图单元存）"]
    end
    subgraph L2["L2 插件 / backend 层（定义图内容）"]
        B1["MK 整 step forward_fn<br/>backend 触发进入捕获"]
        B2["图单元 + 地址绑定 / 保留输出<br/>（当前单图）"]
    end
    subgraph L4["L4 runtime（blockrt）"]
        C1["kernel / stream / memory<br/>`blockrt` 包"]
    end

    A1 -->|"框架触发组图/捕获/缓存"| B1
    B1 --> C1
    A1 -.->|"方案 1 改由 MK 自持触发+cache"| MK1["MK 自建 ModelCache / prewarm<br/>（主动 lazy capture）"]
    A2 -.->|"方案 1/2/3 bucket 归 SGLang<br/>（方案 1 归 MK）"| B1
    A3 -.->|"方案 2/3 图单元存 SGLang<br/>方案 1 存 MK ModelCache"| B2
    B2 -.->|"预留：per-region 分段多图<br/>（当前不实现）"| A3

    style L0 fill:#eef5ff,stroke:#1565c0
    style L2 fill:#fff4e5,stroke:#e65100
    style L4 fill:#e8f5e9,stroke:#2e7d32
    style MK1 fill:#ffebee,stroke:#c62828
```

**与 NV 的关键差异**：NV 是「SGLang 持 CUDA graph、插件只定义内容与固化地址/校验」；NPU 方案 1–3 的区别在**图所有权与录制原语**——方案 1 MK 全自持（触发+cache），方案 2/3 SGLang 持 bucket/cache、**MK 定义图内容**（L2 backend 触发进入捕获），差异仅在 backend 代码放主仓还是插件包（方案 3 推荐放插件包）。方案 2/3 与方案 1 捕获的是**同一份 MK 整 step forward**，**稳态收益一致**；方案 2/3 的额外价值是**为「同 step 分段多图」预留扩展位**（方案 1 无此预留位）。

#### 3.1.2 评价维度与对比

| 维度 | 方案 1 | 方案 2 | 方案 3 | 方案 4 |
| --- | --- | --- | --- | --- |
| SGLang 改动量 | 低（关图 + dispatch） | 中（改核心 backend） | **低**（backend 选择点 + 少量 hook） | 无 |
| MK 侧工作量 | 高（自建 cache/prewarm/bucket 对齐） | 中（backend + capture） | **中**（backend + capture） | 低 |
| 图内容 | MK 整 step（MK 自录） | MK 整 step（SGLang 图捕获） | MK 整 step（SGLang 图捕获） | SGLang 模型 + 内部大颗粒融合算子替换 |
| 捕获原语 | MK `DAGCapture`/`Session` | MK 整 step 捕获（`DAGCapture`/`Session` 家族，框架触发进入） | 同方案 2（backend 代码在插件包） | `torch.npu.graph` |
| graph cache 归属 | MK | SGLang | **SGLang** | SGLang |
| warmup/cache 可控性 | 高（MK 自控 prewarm/bucket） | 中（SGLang runner 决定 warmup 时机） | 中（同方案 2） | 中 |
| 是否省 MK 自建 cache | ❌ 需自建 | ✅ 省 | ✅ 省 | ✅ 省 |
| **混图扩展预留** | ❌ **无预留位**（整 step 闭死成一块，加分段=重写构图模型） | ✅ 图单元/per-region 原语/按单元缓存 | ✅ 同方案 2 | ⚠️ SGLang 图 runner 自身无 region 概念 |
| 地址绑定风险 | 高（MK 自己管 bucket/prewarm） | 中 | 中 | 低 |
| 上游可合入性 | 低（要求关图） | 低/中（改核心） | **高**（插件 + 3 行级 hook） | 高 |
| 失败回退 | 需自建 | 可回原生 backend | 可回原生 backend | 原生 |
| 多模型泛化 | 每模型自建 | 每模型 backend | 每模型 backend | 好 |
| 测试成本 | 高 | 中 | 中 | 低 |
| 与 NV 方案相似度 | 低（NV 是 SGLang 持图） | 中 | 中 | **高**（SGLang 持图 + 插件填内容） |
| 融合收益 | **一致（同一 MK forward + 融合 kernel）** | **一致** | **一致** | 参考（受现有图结构约束） |
| 收益确定性 | 高（MK 自控 cache/bucket） | 中/高（warmup 受 SGLang runner 控制） | 中/高（同方案 2） | 中（依赖 SGLang 图结构） |

> 对应关系：方案 1 = 第 2 章形态 C（MK 自管理）；方案 2/3 = **形态 D（SGLang 持 bucket/cache + MK 定义图内容、框架触发捕获）**，其中方案 3 把 backend 实现移出主仓；方案 4 = SGLang 持图 + 内部大颗粒融合替换，最接近 NV 的分工，作为对照参考。

**已选取：方案 3，按上一节的现行实现。** 比较表里「混图扩展预留」一列是选取前的论点，不是现在这版 backend 的接口。

选取理由：

1. runner 继续持有 bucket、warmup 和 `_graphs` 里的 NPU graph。插件只提供 `MegaGraphBackend`。
2. 接得住的 shape 另有一张 Session，放在 `_sessions`。重放失败或记录被拆开时，同一次 forward 改走这张 NPU graph。
3. 不关图，也不再做一套 L4 `GraphCache` / `PrewarmDriver`。
4. 挂载用 `HookRegistry.AROUND`，不改 `resolve_decode_backend` 的源码。backend 放在 `sgl-npu-mega`，不放进主仓。

**其余方案：**

- **方案 2** 是把同一份 backend 写进主仓。当前没有走这条。
- **方案 1** 是关图、由 MK 自持缓存。不是主路径，也不再当作方案 3 的过渡阶段。
- **方案 4** 只作对照，不作为落地路线。

**重议触发**：

1. 上游接受 backend 选择点插桩 → 维持方案 3；
2. 上游不接受插桩，但接受主仓新增 backend → 退方案 2（复用同一份 MK-backend 代码）；
3. 连新增 backend 都不接受 → 退方案 1（MK 自管理）；
4. 1/2/3 的融合收益都低于阈值 → 用方案 4 做对照，重新评估是否值得接入。

#### 3.1.3 方案 1 的组件和方案 3 的关系

方案 3 已经按 3.1.1 落地。方案 1 不再作为过渡阶段。下面保留的是当时对「哪些组件可以留在模型里」的评估；服务路径的重放以 `MegaGraphBackend` 为准。

**逐组件复用评估**（方案 1 → 方案 2/3 切换时）：

| 组件 | 方案 2/3 中的命运 | 复用度 | 依据 |
| --- | --- | --- | --- |
| `Glm52MegaModel` + 全部 mk 算子模块 | 原样复用（图内容本身） | **100%** | 1/2/3 跑的是同一份整 step forward |
| blockrt 捕获原语（`DAGCapture`/`OpNode`/`MegakernelRuntime`/C++ `Session`） | 原样复用 | **100%** | `DAGCapture` 是纯 ContextVar（`tracer.py:74-78`），谁触发都行，不绑定调用方 |
| `Glm52MegaKernel.__capture` 函数体 | 搬家复用：从「miss 自驱」搬进 backend 的 `capture_one` | **~90%** | 捕获步骤本身（进上下文→跑 forward→`retain_output`→`cap.build()`）一致，只是所有者变了 |
| eager 执行路径 | 直接复用 | **100%** | mk 算子自带「无捕获上下文→直接 launch」语义，warmup/未覆盖回退天然满足 |
| 地址绑定 + 保留输出（`retain_output`/`_graph_outputs`） | 直接复用 | **~100%** | 是**图的属性**而非 cache 所有者的属性，`_outputs[shape_key]` 契约直接对接 |
| prewarmer 的 `sync_inputs` staging 逻辑 | 概念 + 大部分代码复用 | **~80%** | 动态输入更新契约不变，触发者从 prewarmer 换成 backend |
| 权重准备 / KV bridge / `ForwardBatchInfo` | 原样复用 | **100%** | 与图归属无关 |
| `ModelCache`（FIFO/pin/evict） | **丢弃**，由 `_graphs[shape_key]` 替代 | 0%（约 100 行） | 纯容器，与图机制解耦（`model_cache.py` 已核实） |
| `forward()` 内 cache 查找 + lazy miss 建图 | **重写**（方案 2/3 的驱动逻辑） | 0%（薄） | forward 收敛为「捕获上下文内→记录；否则→执行」 |
| SGLang 侧胶水（glm4_moe 委托 + `capture_decode_cuda_graph=False`） | 替换为 I5 dispatch + I10 backend | 0%（小） | 这正是要插件化的部分 |

**总量**：被丢弃/重写的只有「`ModelCache` 容器 + forward 驱动逻辑 + SGLang 侧胶水」三块薄层；复用部分（模型、算子、捕获原语、地址绑定）恰是工作量和风险的大头。

**这条过渡路径是干净的**，三个结构性事实保证不返工：

1. **捕获原语天然触发无关**——`DAGCapture` 只设 ContextVar、算子自查，方案 1 在 `Glm52MegaKernel.forward` 里进上下文，方案 2/3 改在 backend `capture_one` 里进，同一份代码换个所有者，零重写；
2. **eager 路径是算子设计自带的**，不是方案 1 私产，方案 2/3 的 warmup/回退天然能跑；
3. **方案 1 已在 GLM5/mtp 验证**——数值正确性、融合 kernel、地址绑定这些最高风险项在过渡期就全部落地，方案 2/3 新增风险收窄到框架接线层。

**方案 1 的 prewarmer 怎么被触发。** 依据是 `blockrt/models/glm_5_2/glm5_2.py` 的 `_maybe_lazy_prewarm`，以及 `megakernel-plugin-layered-design.md` §5.6（谁发起预热）。

现在没有插在 SGLang 的 warmup 上。`Glm52MegaKernel.forward` 在第一次真实请求建完当前形状的图之后，调用 `_maybe_lazy_prewarm`。环境变量 `MK_PREWARM_BATCH_SIZES` 未设置时函数立刻返回。设置了（例如 `8,16,...,128`）才用这次请求的 `ForwardBatchInfo` 当模板，把列表里其余形状交给 `Glm52GraphPrewarmer.prewarm`。设计注释写明选这条路的原因：接入方改不了 SGLang，第一次真实请求自带 KV pool、`num_blocks` 和 mask，建图窗口又落在服务的 warmup 阶段里。约束也写在该函数上：每个实例只做一次；已经 `attach_prewarmer` 就不再做；`warm_run` 强制关掉，因为 replay 是集合通信，懒触发无法保证各 rank 同序，还会把垃圾写入 KV slot；失败只记日志，不让这次 forward 失败。MTP 另有 `_maybe_lazy_mtp_prewarm`，由 `MK_PREWARM_MTP` 驱动，触发点同样在 MTP forward 内部。

SGLang 上层 runner 会调用 `warmup()`，但 NPU 上做不了 P6。`DecodeCudaGraphRunner._capture` 开头就是 `self.warmup()`，NPU 捕获图时也会走到。`BaseRunner.warmup` 进入 `_warmup` 后先把 `_kernel_warmed_up` 设为真，接着 `if mr.device != "cuda": return`。因此 NPU 上 `prepare_megakernel(mr)` 以及后面的 autotune 都不会执行。方案 1 不能假设这次 warmup 会去调 prewarmer。分层设计 §5.6 把发起权放在 L3：L4 的 prewarmer 不订阅事件，只提供 `prewarm(buckets)`；「什么时候、哪些 bucket」由模型决定。目标形态是 L3 拿到 SGLang 的 `decode.bs` 再调用 `prewarm`，这一步还没接到 runner 上。

方案 1 若要改成由上层 warmup 触发，只能挂在 NPU 进程真的会执行到的函数上。`BaseRunner._warmup` 的函数体不行：`device != "cuda"` 时已经 return，`prepare_megakernel` 到不了。下面几处调用本身会在 NPU 上发生。

| 位置 | 文件 | NPU 上是否执行到 | 适合挂 prewarmer 的方式 |
| --- | --- | --- | --- |
| Eager runner 构造末尾的 `self.warmup()` | `runner/eager_runner.py`，`run_warmup` 为真时 | 会调用，但马上进 `_warmup` 后返回 | 不要挂在 `_warmup` 的 CUDA 分支里。若 eager 路径也要预建图，应在这次 `warmup()` 返回之后另加一行，此时还没有 `capture_bs` 循环 |
| Decode 捕获入口的 `self.warmup()` 返回之后、按 batch size 捕获之前 | `runner/decode_cuda_graph_runner.py` 的 `_capture` | 会执行。`warmup()` 在 NPU 上是空返回，下一行起的捕获循环会跑 | **首选。** pool、attention backend、`capture_bs` 都已有。在这里调用一次 `prewarm(capture_bs)`，用 runner 已组好的 dummy batch 当模板 |
| 每个 shape 捕获前的两次 eager forward | `hardware_backend/npu/graph_runner/npu_cudagraph_backend.py` 的 `_capture_one` | 会执行。`for _ in range(2): forward_fn()` 然后才 `torch.npu.NPUGraph()` | 这两次是算子加载，不是按 bucket 建图。prewarmer 不要放进这个循环，否则每个 shape 建两遍。若只给当前 shape 做一次，放在循环结束、`NPUGraph()` 之前，并自己做 one-shot |
| `capture_one(..., post_warmup_hook=)` | 同上；hook 由 `decode_cuda_graph_runner` 从 `attn_backend.on_after_cuda_graph_warmup` 传入 | 会执行，每个 shape 的每次 warmup forward 之后 | 已有回调，现在给 attention 清状态。可以再串一次 prewarm，但每个 shape 会进两次，必须自带「只跑一次」判断 |

不建议新造一个 warmup 入口。方案 1 用上表第二行：`DecodeCudaGraphRunner._capture` 里 `self.warmup()` 返回之后、进入 `capture_bs` 循环之前。eager 算子预热仍由 `_capture_one` 里的两次 `forward_fn()` 完成，与 prewarmer 建图分开。

这一处可以用 `HookRegistry`，不必改 `_capture` 的源码。`_capture` 写的是 `self.warmup()` 然后才进入 `capture_bs` 循环，所以在 `BaseRunner.warmup` 上挂 `AFTER`：钩子返回后，`_capture` 才继续捕获。`register()` 里登记，`load_plugins()` 末尾的 `apply_hooks()` 装上。`EagerRunner` 构造时也会调用同一个 `warmup()`，那次还没有 `capture_bs`。钩子里要判断当前是 decode runner、设备是 NPU、并且 `capture_bs` 已经算好，否则直接返回。不要去 `AROUND` 整个 `_capture`，否则为了插在 warmup 和捕获循环之间，就得重写捕获循环。

eager 算子预热和 prewarmer 建图不是同一步。前者是无捕获上下文时直接 launch，方案 2/3 的 `capture_one` 里仍要跑。后者是按 bucket 把整步图先建进 `ModelCache`。方案 1 过渡期可以继续用第一次 forward 的懒触发；接到上面任一 warmup 之后，`MK_PREWARM_BATCH_SIZES` 只作为没拿到 `capture_bs` 时的后备列表。切到方案 2/3 后，这个触发者删掉，改由 `capture_one` 按 bucket 调用同一份捕获，prewarmer 的 `sync_inputs` 留在 replay 前拷贝动态输入。

**风险与约束（time-box）**：

- **最大风险是「过渡态变永久」**：方案 1 要求 in-tree 改动（glm4_moe 委托、关图），正是方案 3 要消灭的。必须设定明确退出条件——backend 就绪即切，防止沉淀成第二套维护面；
- **过渡期就为搬家塑形**：把 `__capture` 收敛成可被外部调用的 `capture_units(forward_fn) → list[GraphUnit]`。`GraphUnit` 带 `replay` / `outputs` / `update`。backend 直接调用，避免切换时再拆。
- **不往 `ModelCache`/prewarm 投入功能**，也不把 FIFO、pin 或 TinyLFU 做成 megakernel 的库。过渡期可以继续用现有 `ModelCache` 查表；backend 就绪后删除。终态 megakernel 只有单张图，多图在 L2 的 `_graphs`。
- **bucket 覆盖对齐**：方案 1 的 prewarm 形状集合 vs 框架 `capture_bs`，切换时做一次对齐检查（配置问题，非代码问题）。

### 3.2 投机推理支持

#### 3.2.1 候选方案

> 本节只做方案定义与多维度对比，推荐结论见 3.2.2 的 F。选择取决于 decode/extend 的收益测量、接口对齐成本、回退要求和多 rank 一致性。
>
> 口径（重要）：
>
> - **融合** = 多步 draft decode loop（或 draft extend + decode 组合 loop）被合到一个 MK model 内执行；
> - **不融合** = 每个 draft step 仍由 SGLang 的 loop 驱动，只把单步执行体换成 MK model；
> - **单步接入 ≠ 融合**：draft 的某一步跑 MK model，不等于整个 loop 被合进一个 model。

**方案定义**：

| 编号 | draft decode | draft extend | loop 融合范围 |
| --- | --- | --- | --- |
| 1 | SGLang 原生 | SGLang 原生 | 无 MK |
| 2 | MK | SGLang 原生 | **decode loop 融合**（多步 decode 合到一个 MK model） |
| 3 | MK（单步） | SGLang 原生 | 不融合：decode loop 仍由 SGLang 驱动，只换单步 model |
| 4 | MK | MK | **decode loop + extend loop 都融合**（可分别融合，也可合并成一个 model，需在方案内明确） |
| 5 | MK | MK | **decode loop 融合可选**：同时支持融合（多步 decode 合到一个 MK model）与不融合（SGLang 驱动 loop、只换单步 model）两种模式；extend loop 不融合，只换单步 model。融合模式的 sampler 跟随 NV 支持范围（当前仅 topk=1），不融合模式走 SGLang 全功能 sampler |
| 6 | MK（单步） | MK（单步） | 不融合：decode/extend loop 都由 SGLang 驱动，只换单步 model |
| 7a | nvidia-mega `draft_loop`（Qwen3.5） | nvidia-mega `draft_extend`（单步） | **decode loop 融合**；extend 是单步接入，不是 extend+decode 合并（**仅对比**） |
| 7b | nvidia-mega `FusedDraft`（GLM-5.3） | nvidia-mega `FusedDraft`（GLM-5.3） | 不融合：decode/extend 都是单步 `plan/forward` 接入（**仅对比**） |
| 7c | nvidia-mega DSpark（DeepSeek-V4.1） | 无 | 不融合：target_verify + proposal，不是 draft loop 融合（**仅对比**） |

**投机接入覆盖图（decode 融合 / decode 分开 / extend 单步 三路线 —— 按层级 + step 时序）**：

```mermaid
sequenceDiagram
    autonumber
    participant SG as SGLang 调度<br/>`eagle_worker_v2.py` L317 起（loop 驱动）
    participant MK as MK draft model<br/>`sgl_npu_mega/models·layers`（L3）· 同一份单步 model
    participant SMP as sampler<br/>SGLang：`dspark_draft_sampler.py` L302/329<br/>NV：loop 内 top-1
    participant NV as NV megakernel<br/>(对照)

    rect rgb(232,245,233)
    Note over SG,SMP: 路线 A · decode 融合（多步合一 → 兼顾 topk=1 性能）<br/>loop 由 MK 接管，全程一张图；sampler 在 loop 内（仅 top-1）
    SG->>MK: `draft_loop` 工厂<br/>`eagle_worker_v2.py` L317 → step_for(bs)
    loop 每 round（num_steps-1 步，host 不介入）
        MK->>MK: 多层/多算子合并（fc -> layer -> top1）
        MK->>SMP: loop 内 top-1（topk=1，topk_p 固定 1.0）
        SMP-->>MK: 写 draft_tokens_out
    end
    MK-->>SG: 每轮 replay 前 `begin_draft_round`<br/>`eagle_worker_v2.py` L1076（host，不发 collective）
    end

    rect rgb(224,247,255)
    Note over SG,SMP: 路线 B · decode 分开（loop 由 SGLang 驱动 → 支持全功能 sampler）
    loop 每 step（SGLang 驱动）
        SG->>MK: `forward()` 单步<br/>`sgl_npu_mega/dispatch.py`（只换执行体）
        MK-->>SG: 返回 logits / hidden
        SG->>SMP: SGLang 全功能 sampler（top-k / top-p / temperature）<br/>`dspark_draft_sampler.py` L302/329 / `eagle_worker_common.py` L137
        SMP-->>SG: acceptance / top-1
    end
    end

    rect rgb(255,243,224)
    Note over SG,SMP: 路线 C · extend 单步（extend loop 由 SGLang 驱动，MK 只换单步 model）
    loop 每 step（SGLang 驱动）
        SG->>MK: extend 单步 `plan/forward`<br/>（draft_extend 槽；GLM-5.3 模型级 / Qwen 工厂槽）
        MK-->>SG: 返回 logits / hidden（sampler 在 SGLang）
    end
    end

    rect rgb(255,244,229)
    Note over SG,NV: NV 对照（方案 7 三路，非 NPU 路线）
    Note right of NV: 7a Qwen3.5：`draft_loop`/`draft_extend`（eagle_worker_v2.py）decode 融合<br/>7b GLM-5.3：模型级 `plan/forward`（FusedDraft）单步<br/>7c DeepSeek DSpark：target_verify+proposal（`dspark_draft_sampler.py` L302）
    end
```

**三路线读法（方案 5 = 路线 A/B 可切换 + 路线 C 并行）**：

```mermaid
flowchart LR
    subgraph DUAL["decode 双模式（同一份单步 model，配置/运行时切换）"]
        direction TB
        A["路线 A：decode 融合<br/>多步合一 · loop 内 top-1<br/>→ topk=1 场景性能"]
        B["路线 B：decode 分开<br/>SGLang 驱动 loop · 单步 model<br/>→ SGLang 全功能 sampler"]
        A <-->|"共用同一单步 model<br/>按需切换"| B
    end
    subgraph EXT["extend 路径（并行）"]
        C["路线 C：extend 单步<br/>loop 由 SGLang 驱动 · 只换单步 model<br/>sampler 在 SGLang"]
    end
    DUAL --- EXT
    style A fill:#e8f5e9,stroke:#2e7d32
    style B fill:#e3f2fd,stroke:#1565c0
    style C fill:#fff3e0,stroke:#ef6c00
```

**层级 + 时序差异**：

- **时序（loop 谁驱动）**：路线 A 由 MK 接管整个多步 decode loop（host 不在每步之间介入，`begin_round` 仅在每轮前）；路线 B 与路线 C 的 loop 均由 SGLang 驱动，MK 只被单步调用。
- **时序（sampler 落点）**：路线 A 的 sampler 在 loop 内（top-1 子集，topk_p 固定 1.0，**服务 topk=1 场景性能**）；路线 B/C 的 sampler 回到 SGLang（**全功能：top-k / top-p / temperature**）。
- **层级**：路线 A 的融合序列与 sampler 都在 MK 模型层（L3）内，SGLang 只负责 launch 与 replay 边界；路线 B/C 的 MK 只在 L3 做单步计算，sampler/acceptance 留在 SGLang。
- **可切换**：路线 A 与路线 B **共用同一份 decode 单步 model**，按配置/运行时切换——需要 topk=1 的极致性能走 A，需要 top-k>1 / top-p / temperature 时切 B，无需在 MK 内重写 sampler。

**与 NV 的差异**：NV 的 draft 支持按模型分三路（Qwen3.5 工厂槽 decode 融合、GLM-5.3 模型级单步、DeepSeek target_verify+proposal），**且 Qwen3.5 的 `draft_loop` 融合模式无法在不改 kernel 的前提下切到全功能 sampler**。NPU 方案 5 统一为**三路线覆盖**：decode 融合（路线 A，对齐 NV 多步合一 + loop 内 top-1）**与** decode 分开（路线 B，SGLang 驱动 + 全功能 sampler）**双模式共用同一单步 model、按需切换**，再叠加 extend 单步（路线 C）——同时兼顾 topk=1 场景性能与全功能 sampler 支持，这是相对 NV（融合模式只提供 top-1 子集）的增量。

#### 3.2.2 评价维度与对比

**A. 各方案对 SGLang 投机路径的改动 / bypass 差异**

> `不动` = SGLang 原生；`插桩` = 在 SGLang 侧加 hook/factory；`替换` = MK 接管该段执行。`acceptance / verify` 所有方案都不动。

| 方案 | loop 融合 | Worker / 调度 | DecodeRunner | ExtendRunner | DraftModel | acceptance |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 无 | 不动 | 不动 | 不动 | 不动 | 不动 |
| 2 | decode loop | 插桩 `draft_loop` | 替换 MK step | 不动 | 替换 MK forward | 不动 |
| 3 | 无（单步） | 不动 | 不动 | 不动 | 替换 MK forward | 不动 |
| 4 | decode + extend loop | 插桩 `draft_loop` + `draft_extend` | 替换 MK step | 替换 MK step | 替换 MK forward | 不动 |
| 5 | decode loop（可选：融合 / 不融合） | 融合模式插桩 `draft_loop`；不融合模式不动 | 融合：替换 MK step；不融合：不动 | 不动 | 替换 MK forward | 不动 |
| 6 | 无（单步） | 不动 | 不动 | 不动 | 替换 MK forward | 不动 |
| 7a（NV/Qwen3.5） | decode loop | 插桩 `draft_loop` + `draft_extend` + `begin_draft_round` | 替换 MK step | 替换 MK step | 替换 MK forward | 不动 |
| 7b（NV/GLM-5.3） | 无（单步） | 不动 | 不动 | 不动 | 替换 `plan/forward` | 不动 |
| 7c（NV/DeepSeek） | 无（target_verify + proposal） | 插桩 `draft_sampler` | 不动 | 不动 | 替换 target_verify forward | 不动 |

> 关键区别：**方案 3/6 只换 DraftModel.forward，不动 runner；方案 2/4 要在 runner 内插 MK step；方案 5 仅在融合模式插 `draft_loop`，不融合模式等同方案 3 的 decode 路径；方案 7 的 NV 内部又分三路——Qwen3.5 走工厂槽、GLM-5.3 走模型级 `plan/forward`、DeepSeek 走 target_verify + proposal。**

**B. Sampler 支持的工作量 / 风险**

draft decode loop 融合后，sampler 有三种落点：

| sampler 落点 | 需要做什么 | 工作量 | 风险 | NV 对应 |
| --- | --- | --- | --- | --- |
| SGLang sampler | MK 只返回 logits / hidden；SGLang 继续做 top-1 / acceptance | 低 | 中：logits 布局、精度、`select_index` 要对齐 | GLM-5.3（`draft_sampler = None`，`draft_logits` 返回 logits） |
| loop 内写 top-1（NV 仅 top-1 子集） | 在 `draft_loop` 内选 token，写入 `draft_tokens_out`；`topk_p` 固定 1.0 | 中 | 中/高：top-1 tie/NaN、跨 shard 选择、多 rank 一致；无 top-k>1 / top-p / temperature | Qwen3.5（`draft_loop` 内 top-1；`draft_xchg` 时跨 shard 选 token） |
| 全功能 sampler（top-k/top-p/temperature） | 自己实现，或 loop 返回 logits 交给 SGLang sampler | 高 | 高：分布采样语义、acceptance 对齐 | NV decode loop **不支持** |
| plugin `draft_sampler` | 插件提供 proposal sampler，SGLang 调用 | 高 | 高：proposal 语义、acceptance 对齐 | DeepSeek DSpark（Markov proposal） |
| 不替换 sampler | 无 | 无 | 低 | 方案 1/3/6 |

**方案 5 的两种模式**：

- **融合模式**：sampler 落点跟随 NV 支持范围，当前仅 top-1（`topk_p` 固定 `1.0`），不支持 top-k>1 / top-p / temperature；
- **不融合模式**：loop 仍由 SGLang 驱动，sampler 走 SGLang 全功能 sampler（top-k / top-p / temperature），MK 只提供单步 logits / hidden；
- 两种模式共用同一份 decode/extend 单步 model，差别只在「loop 由谁驱动、sampler 落在哪一侧」。

**与 NV 的差异**：

- NV 有 `draft_sampler` 契约，以及 `EagleDraftLoopIO` / `EagleDraftExtendIO` 中的 `draft_tokens_out`、`topk_index_out`、`topk_p_out`、`hidden_out` 等字段；NPU 需要等价 IO。
- **NV 的 decode loop 内 sampler 只是 top-1 子集**：Qwen3.5 用 `torch.argmax` 或分片 argmax，`topk_p` 固定 1.0，没有 top-k>1 / top-p / temperature；它不是全功能 sampler。
- NV 的 sampler 常与 CUDA kernel 绑在一起（如 Qwen3.5 的 loop 内 top-1、DeepSeek 的 Markov sampler）；NPU 不能直接搬，只能复用接口形状。
- NV 的 `draft_sampler` 也不是统一填的：Qwen3.5 / GLM-5.3 都是 `None`，sampler 落在 loop 内 top-1 或 SGLang sampler；只有 DeepSeek DSpark 用 plugin sampler。
- 对 NPU 方案 5：**融合模式**的 sampler 跟随 NV 支持范围，当前仅 top-1（`topk_p` 固定 `1.0`）；**不融合模式**保留 SGLang 全功能 sampler，风险最低。需要 top-k>1 / top-p / temperature 时切不融合模式，而不是在 MK 内重写 sampler。

**C. NV draft 代码复用评估**

> 结论：**可以部分复用，不能整体复用**。可复用的是「契约形状 + host 侧编排」，不可复用的是「kernel + CUDA 图捕获 + NV 布局」。
>
> 复用前先区分粒度：**Qwen3.5 的 `draft_loop` 是 loop 级**（多步 decode 合一个 model），**GLM-5.3 的 `plan/forward` 是单步级**；前者更值得参考「loop 怎么合」，后者更值得参考「单步怎么接」。

| NV 实现 | 可直接复用 | 改写后复用 | 不可复用 |
| --- | --- | --- | --- |
| Qwen3.5 MTP `draft_loop` / `draft_extend` | `step_for(bs)`、`begin_round`、`draft_loop` / `draft_extend` 工厂签名、`EagleDraftLoopIO` / `EagleDraftExtendIO` 字段、proposal 输出形状、`graph_variants` 的 KV-length 路由 | loop/extend 的 host 编排（positions 前进/恢复、top-1 写入、row selection）、`parts` / `layer` 结构 | CUDA kernel、attention/MoE kernel、NVFP4/MXFP4、`torch.cuda` 捕获、CUDA graph variants |
| GLM-5.3 / 5.2 NextN `FusedDraft` | `plan()` 按 `forward_mode` 分派 `draft_extend` / `draft_decode`、`Step(mode, rows)`、`draft_logits` / row-select 逻辑、`megakernel_agree` 模式 | `run()` / `forward_steps()` 的控制流、`draft_extend_select_index` metadata 处理、`attention_for` / `ffn_rows` 选择 | sm103 kernel、`torch.cuda.is_current_stream_capturing()`、CUDA 图捕获、`graph_variants` / `_CaptureCheck`、MLA/KDA 布局 |
| DeepSeek DSpark `draft_sampler` | `draft_sampler` 的 proposal 契约、Markov proposal 的算法形状、`DraftProposal` 的 slot 组织 | `DraftDecode.plan/forward` 的 target_verify 结构、boundary/moe/attention 编排 | CUDA kernel、DSpark 专用模型代码 |
| Kimi K3 / Muse Spark | 无 draft 融合实现可复用 | — | — |

**复用建议**：

1. **直接抄契约**：`draft_loop` / `draft_extend` 的工厂签名、`step_for(bs)`、`begin_round`、`Step(mode, rows)`、proposal 输出字段；
2. **改写编排**：Qwen3.5 的 loop/extend host 流程、GLM-5.3 的 `plan/forward` 模式分派，可改成 NPU 版；
3. **重写 kernel**：attention/MoE/row-select 的 CUDA kernel、`graph_variants` / `_CaptureCheck`、KV 布局适配，不能直接搬；
4. **优先参考对象**：Qwen3.5 的工厂形状（decode/extend 都有）+ GLM-5.3 的模型级 `plan/forward`（spec 槽为 None 也能覆盖 extend）。

**D. 待确认项**

1. decode 与 extend 在目标模型上的实际耗时占比，决定方案 2/5 是否已能覆盖主要收益；
2. decode MK / extend native 的 hidden states、topk、proposal 格式是否可直接对齐；
3. extend loop 融合的额外收益是否足以覆盖其接口与测试成本；
4. 多 rank 下 decode/extend 的决策一致性由哪一侧保证；
5. nvidia-mega 的 draft 契约中，哪些可复用（模型级 `plan/forward` 的 decode/extend 形状），哪些不可复用（`graph_variants` / `_CaptureCheck` 的 CUDA 实现）；同时确认目标模型是否像 GLM-5.3 一样把 `draft_extend` 槽设为 `None`；
6. sampler 落点：decode loop 内写 top-1，还是返回 logits 交给 SGLang sampler；acceptance 语义能否保持一致。

**E. 评价维度与对比（总表）**

| 维度 | 方案 1 | 方案 2 | 方案 3 | 方案 4 | 方案 5（推荐） | 方案 6 | 方案 7（NV，仅对比） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| loop 融合 | 无 | decode loop | 无（单步换 model） | decode + extend loop | **decode loop 可选**（融合 / 不融合两种模式） | 无（单步换 model） | 7a decode loop；7b/7c 无 |
| decode 收益 | 基线 | 高（多步合一个 model） | 低（仅换单步执行体） | 高 | 融合高（多步合一个 model）/ 不融合低（仅换单步） | 低（仅换单步执行体） | 7a 高；7b/7c 单步 |
| extend 收益 | 基线 | 无（仍原生） | 无（仍原生） | 高（extend loop 融合） | 低（extend 仅换单步） | 低（extend 仅换单步） | 7a 单步；7b 单步；7c 无 |
| 综合收益上限 | 最低 | 中/高 | 低 | **最高** | 高 | 低 | 7a 高；7b/7c 参考 |
| sampler 支持方式 | SGLang | loop 内 top-1 或返回 logits | SGLang（单步） | decode + extend 都需处理 | **融合模式 loop 内 top-1（跟随 NV，当前仅 topk=1）；不融合模式 SGLang 全功能 sampler** | SGLang（单步） | 7a loop 内 top-1；7b SGLang；7c plugin sampler |
| sampler 工作量 | 无 | 中 | 低 | 高 | 中（融合模式 top-1）；低（不融合模式） | 低 | 参考 |
| sampler 风险 | 无 | 中 | 低 | 高 | 中（融合模式 top-1 对齐）；低（不融合模式） | 低 | 参考 |
| 接口对齐范围 | 无 | 只需 decode ↔ native extend | 仅 draft decode 模型适配（extend 保持原生） | decode + extend 全对齐 | decode + extend 全对齐 | decode + extend 全对齐 | 7a 工厂槽；7b 模型级 plan/forward；7c sampler |
| 接口不一致风险 | 无 | 中（decode MK / extend native） | 中 | 低（两边都 MK） | 低（两边都 MK） | 低（两边都 MK） | 低（NV 已有契约） |
| 融合失败风险 | 无 | 中（decode loop 融合） | 低（不融合） | 高（两个 loop 都融合） | 中（仅 decode loop 融合，且可切不融合模式） | 低（不融合） | 中（依赖 NV 的工厂/模型级实现） |
| 改动量 | 无 | 中（decode loop 需 `draft_loop` 插桩） | **低**（复用 target-verify 的 MK 模型封装，无 loop 插桩） | 高（decode + extend loop 插桩） | 中/高（decode loop 插桩 + extend 换单步；不融合模式可不插桩） | 中（decode + extend 都换单步，无 loop 插桩） | 参考（不落地） |
| 测试成本 | 低 | 中 | **低/中** | 高 | 中/高 | 中 | 参考 |
| 回退粒度 | — | 可单独回退 decode loop | 可单独回退 decode 单步 | 需整体回退或按 loop 回退 | 可切不融合模式，或单独回退 extend 单步 | 可回退到方案 1 | 可回 SGLang draft |
| 多 rank 一致性 | 原生 | decode 侧需校验 | decode 侧需校验 | decode + extend 都需校验 | decode + extend 都需校验 | decode + extend 都需校验 | NV 有 `megakernel_agree` |
| 适用场景 | 基线 / 完全回退 | 先拿 decode loop 收益、extend 暂不动 | 只验证 decode 单步接口，不追求性能 | 追求 decode + extend loop 融合 | **默认目标形态**：extend/decode 都接入 MK；默认融合 decode loop，sampler 能力不足时切不融合 | 验证单步全链接口、暂不追求 loop 融合 | **仅对比参考** |

**F. 推荐方案**

**推荐方案 5：draft extend / decode 都接入 MK；decode loop 同时支持融合与不融合两种模式。**

方案形态：

- **接入范围**：draft extend 与 draft decode 都接入 MK，extend 只换单步 model，extend loop 仍由 SGLang 驱动；
- **decode loop 双模式**：同一份 decode 单步 model 同时支持「融合」（多步 decode 合到一个 MK model）与「不融合」（SGLang 驱动 loop、只换单步 model），由配置/运行时选择；
- **sampler 跟随模式**：
  - 融合模式：sampler 跟随 NV 支持范围，当前仅 **topk=1**（top-1/argmax，`topk_p` 固定 `1.0`）；
  - 不融合模式：走 **SGLang 全功能 sampler**（top-k / top-p / temperature），MK 只提供单步 logits / hidden。

理由：

1. **收益集中**：draft decode 是多步热路径，loop 融合的收益主要在这里；extend 是单步，loop 融合的边际收益通常小于 decode，因此 extend 只换单步 model。
2. **避免 extend loop 融合风险**：方案 4 要把 extend loop 也合进一个 model，接口、sampler、多 rank 一致性风险都更高；方案 5 保留 SGLang 的 extend loop。
3. **避免方案 2 的接口不一致**：方案 2 是 decode MK / extend native，跨模型边界容易出问题；方案 5 的 decode/extend 都用 MK 单步，接口一致。
4. **sampler 能力可分级**：融合模式复用 NV 已验证的 top-1 路径；当目标模型需要 top-k>1 / top-p / temperature 时，切不融合模式直接复用 SGLang 全功能 sampler，不需要在 MK 内重写 sampler。
5. **回退清晰**：融合模式出问题可切不融合模式（同一份单步 model）；extend 单步失败可单独回退，不影响 decode。

**方案定位**：

- **方案 5：当前推荐**，extend/decode 都接入 MK，decode loop 融合/不融合双模式，sampler 跟随模式（融合仅 topk=1，不融合走 SGLang 全功能 sampler）；
- **方案 4：目标形态**，如果 extend loop 融合的收益被实测证明足够大；
- **方案 2：最小融合**，只拿 decode loop 收益，extend 暂不动；
- **方案 3/6：正确性/可移植性基线**，不追求 loop 融合；
- **方案 1：完全回退**；
- **方案 7：仅对比参考**。

**重议触发**：

1. extend loop 融合收益显著 → 升方案 4；
2. decode loop 融合收益不足 → 切方案 5 的不融合模式（等价方案 3 的 decode 路径）；
3. sampler 语义无法对齐（需要 top-k>1 / top-p / temperature）→ 切方案 5 的不融合模式，走 SGLang 全功能 sampler；
4. decode/extend 单步接口不一致 → 回方案 2 或方案 1。

### 3.3 插桩方案

根据 3.1 + `megakernel-plugin-layered-design.md` 分析。

#### 3.3.1 插桩点总表

| 点 | 阶段 | 类型 | NPU 处理 | 决策 |
| --- | --- | --- | --- | --- |
| I1 | S1 参数解析 | 改默认值 | 设 `model_execution_backend`；方案 3 保留 SGLang 图，方案 1 兜底才强制关图 | 直接复用 |
| I2 | S1 参数解析 | 新增契约 | 新增 NPU 版 `Requirements` / 拒绝原因 | **本方案新增**（形态参考 NV `handle_nvidia_megakernel` / AMD `amd/spec.py`；NPU 独有） |
| I3 | S2 模型加载 | 平台门控 | 敲 `if _is_npu` 或改惰性初始化 | 敲门控 |
| I4 | S2 模型加载 | 挂载 | `post_load_model` 构造 MK / 权重 handoff | 直接复用 |
| I5 | S2/S5 | 分派 | `plan()` 决定接管或回退 | 直接复用 |
| I6 | S3 KV 分配 | 薄子类 | pool 薄子类，只加 KV 视图 | 直接复用 + 薄适配 |
| I7 | S3 KV 分配 | 薄子类 | 通常不启用，按需 allocator 子类 | 可选 |
| I8 | S1/S3 | 登记 + 门控 | 注册 dtype；声明处敲 OOT 检查 | 部分敲门控 |
| I9 | S4 图捕获 | 工厂替换 | 通常不启用，按需 runner 子类 | 可选 |
| I10 | S4 图捕获 | 平台门控 | 敲 npu 提前 return，让插件 backend 可达；方案 3 必需 | 敲门控 |
| I11 | S6 投机 | 平台门控 | 敲 OOT 检查，或不用（自建 draft） | 按方案选择 |
| I12 | S6 投机 | 平台门控 | 敲 OOT 检查，或不用（自建 draft） | 按方案选择 |
| I13 | S2/S5 MoE | 平台门控 | 敲 OOT 检查，或不用（自建 MoE） | 按方案选择 |
| I14 | S2 compile | 平台门控 | 敲 OOT 检查，或不用（自建 capture） | 按方案选择 |
| I15 | S2 模型加载 | 改默认值 | 默认 `"ascend"` | 直接复用 |
| I16 | S0 进程启动 | 新增契约 | 新增 `NpuMegakernelSpec` + registry | **本方案新增**（形态参考 NV `spec.py _REGISTRY` / AMD in-tree spec；NPU 独有） |
| I17 | S0/S5 | 通用 hook | BEFORE/AFTER/AROUND/REPLACE | 直接复用 |
| I18 | S7 请求/性能 | 改默认值 | profile 默认值 | 直接复用 |

方案 1 的 prewarmer **不是**这张表里的已有插桩点。`Glm52GraphPrewarmer.prewarm` 今天由 `Glm52MegaKernel.forward` 里的 `_maybe_lazy_prewarm` 在第一次真实请求之后调用，不经过 SGLang。NPU 捕获时会调用 `BaseRunner.warmup`，但 `_warmup` 在 `device != "cuda"` 处返回，`prepare_megakernel` 不会执行。要在这次返回之后建图，需要新增调用，或把 `prepare_megakernel` 移到这段 CUDA 判断之前。这不是「直接复用」某一个 I 点。方案 2/3 不使用这个 prewarmer，捕获由 `capture_one` 按 bucket 触发。

#### 3.3.2 插桩点分类与补齐方式

| 类别 | 插桩点 | 补齐方式 | 决策 |
| --- | --- | --- | --- |
| 直接复用 | I1、I4、I5、I15、I17、I18 | 不改主仓 | 优先 |
| 薄适配 | I6、I7、I9 | 返回子类/包装，不重写主体 | 按需 |
| 敲门控 | I3、I8、I10、I11–I14 | 改 `if _is_npu` / `is_out_of_tree()`，或外层 `HookRegistry` | 能 hook 不改主仓 |
| 新增契约 | I2、I16 | **本方案新增** NPU spec/registry/校验入口；形态参考 NV/AMD 的 in-tree mega 契约，NPU 独有 | 必须 |

**插桩点分类图（按生命周期位置排列 · S0→S7 + 四类补齐方式）**：

```mermaid
flowchart LR
    subgraph ST["SGLang 生命周期（位置 S0 → S7）· 颜色 = 补齐方式"]
        direction LR
        S0["S0 进程启动<br/>④ 新增契约"]
        S1["S1 参数解析<br/>④ 新增（混 ①/③）"]
        S2["S2 模型加载<br/>③ 敲门控（混 ①）"]
        S3["S3 KV 分配<br/>② 薄适配（混 ③）"]
        S4["S4 图捕获<br/>③ 敲门控（混 ②）"]
        S5["S5 运行期<br/>① 直接复用"]
        S6["S6 投机<br/>③ 敲门控"]
        S7["S7 请求/性能<br/>① 直接复用"]
    end

    S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7

    subgraph CAT["补齐方式（颜色）"]
        R1["① 直接复用"]
        R2["② 薄适配"]
        R3["③ 敲门控"]
        R4["④ 新增契约"]
    end

    style S0 fill:#f3e5f5,stroke:#6a1b9a
    style S1 fill:#f3e5f5,stroke:#6a1b9a
    style S2 fill:#fff3e0,stroke:#ef6c00
    style S3 fill:#e3f2fd,stroke:#1565c0
    style S4 fill:#fff3e0,stroke:#ef6c00
    style S5 fill:#e8f5e9,stroke:#2e7d32
    style S6 fill:#fff3e0,stroke:#ef6c00
    style S7 fill:#e8f5e9,stroke:#2e7d32

    style R1 fill:#e8f5e9,stroke:#2e7d32
    style R2 fill:#e3f2fd,stroke:#1565c0
    style R3 fill:#fff3e0,stroke:#ef6c00
    style R4 fill:#f3e5f5,stroke:#6a1b9a
```

**插桩点 → 生命周期位置 → 补齐方式归属表**（位置决定时序，补齐方式决定改动方式）：

| 生命周期位置 | 插桩点（时序顺序） | 补齐方式 | 是否 NPU 独有 |
| --- | --- | --- | --- |
| **S0 进程启动** | I16 spec 注册 | ④ 新增契约 | ✅ 本方案新增、NPU 独有（NV/AMD 各有 in-tree spec，NPU 无第三套，形态参考之） |
| **S1 参数解析** | I1 默认值 → I2 校验入口 → I8 dtype 登记 | ① 直接复用 / ④ 新增 / ③ 敲门控(I8) | I2 本方案新增、NPU 独有（参考 NV `handle_nvidia_megakernel`/AMD `amd/spec.py`）；I8 声明处需敲门控 |
| **S2 模型加载** | I3 init_backend → I4 post_load_model → I13 MoE → I14 compile → I15 attention 默认 | ③ 敲门控(I3/I13/I14) / ① 直接复用(I4/I15) | I3/I13/I14 需敲 `is_out_of_tree` 门控 |
| **S3 KV 分配** | I6 pool 子类 → I7 allocator 子类 → I8 dtype 声明 | ② 薄适配(I6/I7) / ③ 敲门控(I8) | 仅布局适配，无独有 |
| **S4 图捕获** | I9 runner 子类 → I10 图 backend | ② 薄适配(I9) / ③ 敲门控(I10) | I10 需敲 npu 提前 return（**方案 3 必需**） |
| **S5 运行期** | I5 forward 分派 → I17 通用 hook | ① 直接复用 | 无 |
| **S6 投机** | I11 worker → I12 图 runner | ③ 敲门控（或自建 draft 不走） | 按方案选择 |
| **S7 请求/性能** | I18 profile 默认值 | ① 直接复用 | 无 |

**位置/时序要点**：I16（S0）最先，任何 GPU 操作之前注册；I2（S1）在权重加载前 fail-fast；I4（S2）在**所有 post-load 变换之后、KV 分配之前**；I5/I17（S5）running 期每 step 分派；I10（S4）是方案 3 能接管捕获的关键门控点。**时序先后 = 生命周期顺序，改动方式（①②③④）与位置独立**。

**与 NV/AMD 的差异（新增 vs 参考）**：①直接复用、②薄适配、③敲门控在 NV 中都有对应（NV 也有直接复用点与 `is_out_of_tree` 门控），属于**非本方案新增**；④新增契约（I2/I16）是**本方案在 SGLang 主仓上的新增、NPU 独有**——NV/AMD 各自已有 in-tree 的 megakernel 契约（NV `MegakernelSpec`/`_REGISTRY`、AMD `amd/spec.py`），而 NPU 的 in-tree 平台没有第三套 spec，因此必须**参考 NV/AMD 的 mega 契约形态**在 S0/S1 阶段自建（参考形态、不照搬 CUDA 语义）。

**Patch 策略**：

- 优先 `HookRegistry` 的 AROUND / REPLACE，避免直接改主仓；
- 必须改主仓时，只改门控条件，不复制实现；
- patch 必须幂等、可恢复，并记录上游 diff，升级时逐条核对；
- 每个 patch 绑定一个插桩点编号，便于回退和测试。

**Forward 分派覆盖**：

| 阶段 | 默认路径 | MK 接管条件 | 回退 |
| --- | --- | --- | --- |
| prefill | SGLang 原生 | 不接管 | — |
| decode | SGLang 原生 | `plan()` 返回 `Step` | 返回 `None` 回原生 |
| target_verify | SGLang 原生 | `plan()` 返回 `Step` | 返回 `None` 回原生 |
| draft_loop / draft_extend | 见 3.2 六方案 | 按选定方案接管 decode/extend | 回 SGLang draft |
| sampler / acceptance | SGLang | 仅替换 sampler 时 | 回原生 |

#### 3.3.3 分类示例伪码

下面四段都先写**谁、在哪一步调用**，再给对应的函数。`install`、`HookRegistry.register`、`patch_gate` 不是随时都能调：登记和打补丁只在进程启动的 `load_plugins()` 里做一次；`install_megakernel` 只在模型加载之后做一次；真正换掉的函数要到后面的 KV 分配或每次前向才会被 SGLang 调到。

**1）直接复用（I1/I4/I5/I15/I17/I18）**

进程启动、还没有模型时，`load_plugins()` 调用插件的 `register()`。要包住某个已有函数，就在这个 `register()` 里 `HookRegistry.register`。`register()` 返回后，同一次 `load_plugins()` 马上 `apply_hooks()`，包装从这一刻起生效，一直到进程退出。I17 就是这一类。

I4 不是在 `register()` 里做的。模型权重加载完，SGLang 调用平台的 `post_load_model`。NPU 方案在这个回调里调用 `install_megakernel`（NV 则是 `ModelRunner.initialize` 里调用同名函数）。这里才 `spec.build`，并把 `model.forward` 换成 `_Dispatch`。每个 rank 的 `ModelRunner` 各做一次。

I5 没有单独的注册函数。P4 把 `forward` 换掉之后，SGLang 每次写 `model.forward(...)` 就进入 `_Dispatch`，由 `plan()` 决定这一步走插件还是原函数。

I1、I15、I18 只改默认值，发生在参数解析读到这些字段之前，不包函数。

```python
# S0：load_plugins() 调 register()。钩子在随后的 apply_hooks() 装上。
def register():
    register_spec(...)                         # I16，见第 4 类
    HookRegistry.register(                     # I17
        "sglang.srt.models....MuseSpark1xModel._forward",
        final_norm_hook,
        HookType.AROUND,
    )

# S2：SGLang 在 post_load_model / ModelRunner.initialize 里调一次。
def install_megakernel(model, hf_config, server_args):
    built = spec.build(model, hf_config, ctx) # I4
    model.forward = _Dispatch(built, model.forward).wrapped()  # 此后 I5 才生效
```

**2）薄适配（I6/I7/I9）**

包装必须在 SGLang 去创建 pool / allocator / graph runner **之前**装好。这个时刻仍是 S0 的 `register()`：用 `HookRegistry.REPLACE` 或 `AROUND` 包住工厂函数。S3 划 KV 时，SGLang 照旧调用 `create_pool`，进来的已经是包装，包装再调原来的工厂，把基类实例交给 `NpuKVPool`。插件不在 S3 再调一次 install。

I9 同理：捕获开始前，`DecodeCudaGraphRunner` 读取已经换好的 backend 工厂。没在 S0 包住工厂，S3/S4 就会直接用主仓原类。

```python
# S0 register() 里包工厂。S3 的 create_pool 调用会进到这里。
def register():
    HookRegistry.register(
        "sglang.srt....KVCacheConfigurator.create_pool",
        around_create_pool,          # 里面 return NpuKVPool(original(...))
        HookType.AROUND,
    )

# S3：SGLang 自己调用，插件不再 install。
pool = configurator.create_pool(...)  # 实际是 around_create_pool
```

**3）敲门控（I3/I8/I10–I14）**

运行时打补丁也放在 S0 的 `register()` 里，并且必须在 `apply_hooks()` 之前完成：用 `patch_gate` 换掉函数对象，同时存下原函数，卸载时再写回去。进程起来之后不要再 patch。能改主仓源码时，补丁在进程启动前就已经在文件里，没有运行时的 `patch_gate` 调用。

被换掉的函数要到对应阶段才执行。例如 I10 的 `resolve_decode_backend` 在 S4 选图 backend 时才被调用；S0 只是把函数换成「NPU 且已安装插件则返回插件 backend，否则走原函数」。I3 的 `init_backend` 在 S2，I11/I12 在 S6 建 draft worker 时。

```python
# S0 register() 里调用一次。此时还没有模型。
def register():
    patch_gate(                       # 只换函数对象
        resolve_decode_backend,
        npu_impl=lambda *a, **kw: NpuMegakernelCaptureBackend,
    )

# S4：SGLang 选 decode backend 时才走进被换过的函数。
backend = resolve_decode_backend(server_args)
```

**4）新增契约（I2/I16）**

I16 和 P2 是同一次调用：S0 的 `register()` 把 `NpuMegakernelSpec` 的路径写进 registry，不 import 实现。I2 在 S1 解析参数时：flag 关着，校验函数直接返回；flag 开着，`find_npu_spec` 才 import spec，对照 `Requirements`。对不上就 `ValueError`，不会进入 S2 的 `install_megakernel`。对得上，S2 的 `install_megakernel` 再按同一个 registry 取出 spec，调用 `build`。

```python
# S0
def register():
    npu_spec.register("GlmMoeDsaForCausalLM", "sgl_npu_mega.models.glm52.spec:TARGET")

# S1，pipeline 解析 server_args 时
def handle_npu_megakernel(server_args):
    if not server_args.enable_npu_megakernel:
        return
    spec = find_npu_spec(server_args.architectures)  # 这里才 import
    if spec is None or not spec.requirements.match(server_args):
        raise ValueError("NPU megakernel refused")

# S2，install_megakernel 里
spec = find_npu_spec(type(model).__name__)
built = spec.build(model, hf_config, ctx)
```

四类的关系：**新增契约**在 S0 登记、在 S1 校验；**直接复用**里的 hook 在 S0 登记并 `apply_hooks`，其中的 `install_megakernel` 在 S2 调用一次；**薄适配**的包装在 S0 装上，到 S3/S4 被 SGLang 调到；**敲门控**的 `patch_gate` 在 S0 换掉函数，被挡住的那个调用要到 S2/S4/S6 才发生。

## 4 megakernel接入方案(SGLang/sgl-npu-mega)

本章基于第 2 章的已有实现与第 3 章的 SGLang 修改分析，给出接入的整体设计、选型结论、实施路线与回退验收；重点在 **SGLang 侧的修改方案**（4.3），以图示/时序/伪码表达「插件在 SGLang 侧怎么挂上、数据怎么流」，不展开逐函数实现——逐函数细节见 `megakernel-plugin-layered-design.md`。

### 4.1 方案整体情况

**目标**：用插件方式把 Ascend MegaKernel（下称 MK）接入 SGLang，在 decode / target_verify / draft 阶段用 MK 的整 step 融合实现替换原生 forward，同时复用 SGLang 的调度、KV 存储、权重加载和请求生命周期。

**非目标**：

- 不重写 SGLang scheduler、KV 存储、prefill 主体；
- 不要求 SGLang 主仓合入 MK kernel；
- 不做多后端统一抽象，只服务 Ascend NPU；
- 不在本期解决所有模型，先覆盖 GLM-5.2 NextN，再按 registry 扩展。

**范围**：插件包形态（`sgl_npu_mega` + `blockrt`）；覆盖 decode、target_verify、draft；TP/EP 沿用 SGLang 现有并行方式。

**目标态一览（保留什么、替换什么）**：

```mermaid
flowchart LR
    subgraph KEEP["保留：SGLang 原生"]
        A["调度 / 请求生命周期"]
        B["KV 存储 / 分配"]
        C["权重加载"]
        D["prefill 主体"]
        E["sampler（不融合模式）"]
    end
    subgraph REPLACE["替换：MK 整 step 融合（sgl-npu-mega 插件）"]
        F["decode"]
        G["target_verify"]
        H["draft"]
    end
    RT["mega-runtime（L4）<br/>DAGCapture / Session / kernel"]

    KEEP -. "提供上下文：batch / KV / 权重" .-> REPLACE
    REPLACE --> RT
    REPLACE -. "每一步都可回原生 forward" .-> KEEP

    style KEEP fill:#eef5ff,stroke:#1565c0
    style REPLACE fill:#fff4e5,stroke:#e65100
    style RT fill:#e8f5e9,stroke:#2e7d32
```

> 读法：左侧是**不动**的（SGLang 继续拥有），右侧是**接管计算**的三个阶段；插件只替换这三个阶段的 forward，且每一步都有回原生路径（4.6.2）。

**成功标准**：

| 维度 | 标准 |
| --- | --- |
| 正确性 | 与原生路径逐 token 对齐；draft/acceptance 语义一致 |
| 性能 | decode/verify 有稳定收益；捕获命中率可观测 |
| 可回退 | 任一阶段失败可回原生 forward，不阻塞服务 |
| 可维护 | 主仓改动可枚举、可上游化；插件可独立发版 |

**关键决策摘要**：

| 决策点 | 推荐 | 说明 |
| --- | --- | --- |
| 图所有权 | 方案 3（形态 D）：新增 backend 放插件包，SGLang 持 bucket/cache | 方案 2/3 共用同一份 MK-backend；不接受插桩则方案 2（复制进主仓），连 backend 都不接受则方案 1（MK 自管） |
| 投机推理 | 方案 5：extend/decode 都接入 MK，decode loop 融合可选 | 融合模式 sampler 跟随 NV（当前仅 topk=1）；不融合模式走 SGLang 全功能 sampler；extend 只换单步 model |
| 插桩方式 | 能 hook 不改主仓；必须改只敲门控 | patch 保持最小、幂等、可恢复 |
| KV | SGLang 持有存储，插件只加薄子类/视图 | 不接管 KV 分配 |
| runtime | `mega-runtime` 独立包（自 `blockrt` 仓拆出） | 与插件包解耦，单独发版 |

### 4.2 各层级结构(对比现有sgl-nvidia-mega)

#### 4.2.1 四层职责与所有权
参考 `megakernel-plugin-layered-design.md` 的四层划分。

| 层 | 归属 | 拥有 | 不拥有 |
| --- | --- | --- | --- |
| L1 SGLang 插桩/注册层 | SGLang 主仓 | 生命周期、插桩点、spec/binding 契约、HookRegistry | 模型实现、kernel |
| L2 sgl-npu-mega 对接层 | 插件包 | `plugin.py` 与 `integration/`。`dispatch.py`、`kv_pool.py`、`capture_backend.py` 不采用 | 宿主调度、KV 存储 |
| L3 模型层 | 插件包 | 每模型 build/forward、attention/MoE/engram/logits 组件 | 宿主生命周期 |
| L4 runtime | `mega-runtime` 独立包（自 `blockrt` 仓拆出） | 捕获（`DAGCapture`/`Session`）、kernel、JIT、stream/event、内存/workspace、profiling；`GraphCache`/`prewarm` 仅方案 1 兜底 | 调度、图 bucket 策略（方案 3 下归 SGLang runner） |

**四层结构图**（纵向为依赖方向，层内小框横向排列；实线 = 层间交互，虚线 = 宿主提供上下文，粗线 = 方案 3 backend 主链路；横向差异对照见 4.2.3）：

```mermaid
flowchart TB
    subgraph L0["L0 宿主 · sglang 主干（共用，不在此层做实现）"]
        direction LR
        L0a["调度 /<br/>请求生命周期"] ~~~ L0b["KV 存储 /<br/>分配"] ~~~ L0c["权重加载"]
    end
    subgraph L1["L1 插桩 / 注册层 · sglang 主仓（仅适配修改）"]
        direction LR
        L1a["生命周期时点<br/>post_load_model / 图 runner"] ~~~ L1b["NpuMegakernelSpec 契约<br/>（I2/I16 新增）"] ~~~ L1c["HookRegistry<br/>（I17）"]
    end
    subgraph PKG["sgl-npu-mega 单包（L2 + L3 一起发版）"]
        subgraph L2["L2 对接层 · 当前 integration/"]
            direction LR
            L2a["plugin.py<br/>AROUND 挂载"] ~~~ L2b["integration/<br/>Binding + 门控"] ~~~ L2c["models/glm52/handoff.py<br/>本模型的 KV 与逐步输入"] ~~~ L2d["graph_backend.py<br/>MegaGraphBackend"]
        end
        subgraph L3["L3 模型层 · models/glm52、layers、operators（layers 与 operators 不 import sglang）"]
            direction LR
            L3a["models/<br/>每模型 build / forward"] ~~~ L3b["layers/<br/>attention / MoE / logits"] ~~~ L3c["operators/<br/>GLM 专用算子"]
        end
    end
    subgraph L4["L4 runtime · 3rdparty/megakernel（零 sglang import）"]
        direction LR
        L4a["DAGCapture /<br/>MegakernelRuntime"] ~~~ L4b["kernel / JIT"] ~~~ L4c["stream / workspace<br/>profiling"]
    end

    L0a -.->|"运行上下文 / 生命周期时点"| L1a
    L1a -->|"post_load_model 触发 install"| L2b
    L1b -->|"spec match"| L2a
    L1c -->|"entry point 发现 + hook 挂载"| L2a
    L1a ==>|"图 runner 驱动 capture_one / replay"| L2d
    L2b -->|"plan / forward 分派"| L3a
    L2c -->|"ForwardBatchInfo / KV 视图"| L3a
    L2d ==>|"进入 DAGCapture 捕获上下文"| L4a
    L3a -->|"算子进图 / 执行"| L4a

    style L0 fill:#eef5ff,stroke:#1565c0
    style L1 fill:#e8f5e9,stroke:#2e7d32
    style PKG fill:#fff8e1,stroke:#e65100
    style L2 fill:#fff3e0,stroke:#ef6c00
    style L3 fill:#f3e5f5,stroke:#6a1b9a
    style L4 fill:#e0f2f1,stroke:#00695c
```

**决策**：L2 + L3 合为一个插件包，L4 独立；理由是模型层与对接层一起发版，runtime 可被多个插件复用。

#### 4.2.2 包结构与依赖边界

下面是当前 `sgl-npu-mega` 仓库里已经有的目录，不是 4.2.1 图里的目标拆分。`spec.py`、`registry.py`、`binding.py`、`dispatch.py`、`metadata.py`、`kv_pool.py`、`capture_backend.py` 这些文件现在都不存在。对接逻辑集中在 `integration/`，模型在 `models/glm52/`，算子在 `operators/` 下按封装、Triton、AscendC 分开。runtime 是子模块 `3rdparty/megakernel`（分支 `for-sgl-npu-mega`），不是已经拆出的 `mega_runtime` 包。

```text
sgl-npu-mega/
  pyproject.toml                 # entry point: npu_megakernel = sgl_npu_mega.plugin:register
  CMakeLists.txt                 # 先编 3rdparty/megakernel/blade，再编 operators/ascendc
  launch.sh
  benchmark/                     # README + agentx/ 端到端压测脚本
  docs/
  tests/
  3rdparty/
    megakernel/                  # L4 runtime，分支 for-sgl-npu-mega
    catlass/
    catlass_a5/
  sgl_npu_mega/
    plugin.py                    # 只登记两条 architecture -> module:attr
    integration/                 # 当前的对接层：glm52.py 的 TARGET/NEXTN、prepare、Binding
      audit.py draft.py glm52.py glm52_packed_handoff.py
      packed.py policy.py weights.py
    models/glm52/                # GLM-5.2 / NextN 图配方、adapter、prewarm
    layers/                      # attention、MoE、norm、linear
    operators/
      python/                    # 封装，加载 blockrt_ops.so，注册 torch.ops.mk_ascendc
      triton/                    # Triton kernel，注册 torch.ops.mk_triton
      ascendc/                   # AscendC 源码、register/、CMakeLists.txt
```

`operators/ascendc/<op>/` 多数含 `register/op_kernel`，不一定有 `register/op_host`。`common/` 和 `operator_common/` 是公共头，不是算子。

**依赖方向**：

- 主仓通过 entry point 调用 `plugin.register`；安装发生在 `ModelRunner.init_attention_backends` 里的 `install_megakernels`，不是插件自己拉起。
- `integration/` 和 `models/glm52/` 会 import SGLang（`plugin_kernels.npu.spec`、forward batch、KV pool）。`layers/` 和 `operators/` 不 import SGLang，算子只依赖 `blockrt` 与 torch。
- 主仓不得反向 import `sgl_npu_mega`。它只在 entry point 和 `install_megakernels` 里按登记的路径加载。
- Catlass 头文件来自本仓 `3rdparty/catlass` 与 `catlass_a5`。megakernel 子模块不再自带这两份。

**依赖边界图**：

```mermaid
flowchart TB
    subgraph HOST["sglang 主仓"]
        EP["load_plugins<br/>sglang.srt.plugins"]
        INST["ModelRunner.init_attention_backends<br/>install_megakernels"]
    end
    subgraph PKG["sgl-npu-mega"]
        PL["plugin.py"]
        IG["integration/"]
        MD["models/glm52/"]
        LY["layers/"]
        OP["operators/python · triton · ascendc"]
    end
    L4["3rdparty/megakernel<br/>分支 for-sgl-npu-mega"]

    EP -->|"进程启动 register，只写路径"| PL
    INST -->|"权重和 KV 就绪后 prepare / build"| IG
    IG --> MD
    MD --> LY
    LY --> OP
    OP --> L4
    PKG -. "主仓不反向 import 插件" .-> HOST
```

**决策**：当前包按 `integration`、`models/glm52`、`layers`、`operators/{python,triton,ascendc}` 发版。`dispatch.py`、`kv_pool.py`、`capture_backend.py` 不采用。runtime 用 `3rdparty/megakernel` 的 `codex/npu-graph-runtime`，不另建 `mega_runtime/` 目录。GLM 的布局校验和 `StepInputs` 在 `models/glm52/handoff.py`。

#### 4.2.3 与 sgl-nvidia-mega 逐层对照

| 维度 | sgl-nvidia-mega | NPU 方案 | 复用决策 |
| --- | --- | --- | --- |
| 平台身份 | general plugin，非 OOT | in-tree `NPUSRTPlatform`，平台钩子多为空实现 | **不注册 OOT**，用 REPLACE patch 补空实现 |
| spec | `MegakernelSpec` + 8 个模型 spec | 新增 `NpuMegakernelSpec` + registry | 复用契约形状，不复用 CUDA 字段 |
| binding | `install_megakernel` + `_Dispatch` + `_CaptureCheck` | 自建 binding + dispatch | 复用「plan/forward 分派」思想 |
| 图 | SGLang 持 `torch.cuda.graph` | 主路线 D：SGLang 持 bucket/cache + MK 定义图内容、框架触发捕获；兜底 C：MK 自管理 `DAGCapture`/`Session` | 不复用 CUDA 捕获/校验；复用「谁持 bucket、谁录图」的分工思想 |
| KV | `KvPoolView` 专用视图 | `NPUMLATokenToKVPool` + 薄子类 + RSA | 存储归 SGLang，插件只加视图/校验 |
| 投机 | EagleWorkerV2 / DSpark hooks | SGLang 调度 + MK draft 计算链 | 复用调度/acceptance，替换计算 |
| runtime | CuTe / CUDA / NVRTC | AscendC / Triton-Ascend / packed FP8 | 完全独立实现 |

**决策**：抄 NV 的**契约分层与分派思想**，不抄它的 CUDA 实现；NPU 侧新增 spec/registry，避免把 CUDA 语义带进主仓。

**与 sgl-nvidia-mega 逐层对照图（按 L1→L4 层级排布 · 每层对比 NV 与 NPU 的位置差异）**：

```mermaid
flowchart TB
    subgraph L1["L1 SGLang 插桩 / 注册层（契约 + HookRegistry）"]
        direction LR
        L1nv["NV：MegakernelSpec<br/>`spec.py` L617<br/>handle_nvidia_megakernel `binding.py` L1151<br/>install_megakernel `binding.py` L1235"]
        L1np["NPU：plugin.py + install_megakernels<br/>MegakernelSpec(role, prepare)。不另建 registry.py"]
        L1nv -.->|"仅复用契约形状"| L1np
    end

    subgraph L2["L2 对接层（binding / dispatch / patch）"]
        direction LR
        L2nv["NV：install + _Dispatch `binding.py` L1593<br/>_CaptureCheck L1677 / _seal<br/>KvPoolView L135 专用视图"]
        L2np["NPU：integration/MegaGraphBackend<br/>models/glm52/handoff.py。不采用 dispatch / kv_pool"]
        L2nv -.->|"仅复用 plan/forward 分派思想"| L2np
    end

    subgraph L3["L3 模型层（build / forward / 融合序列）"]
        direction LR
        L3nv["NV：8 个模型 spec<br/>`sgl_nvidia_mega/qwen3_5·glm5_3·deepseek_v41`/spec.py<br/>EagleBinding `eagle_binding.py` / DSpark"]
        L3np["NPU：models/glm52、layers、<br/>operators/python·triton·ascendc"]
        L3nv -.->|"复用目录划分 / 接口形状<br/>重写实现"| L3np
    end

    subgraph L4["L4 runtime / kernel 层"]
        direction LR
        L4nv["NV：CuTe / CUDA / NVRTC<br/>nvFP4 / mxfp4（`sgl_nvidia_mega/<model>/sm103`）"]
        L4np["NPU：3rdparty/megakernel<br/>blade/ + python/blockrt<br/>AscendC / Triton"]
        L4nv -.->|"完全不可复用<br/>仅保持接口形状"| L4np
    end

    subgraph L0["L0 宿主（两者共用，不在此层做实现）"]
        direction LR
        L0a["SGLang 调度 / KV 存储 / 权重加载 / 请求生命周期"]
    end

    L0 --> L1 --> L2 --> L3 --> L4

    style L0 fill:#eef5ff,stroke:#1565c0
    style L1 fill:#e8f5e9,stroke:#2e7d32
    style L2 fill:#fff3e0,stroke:#ef6c00
    style L3 fill:#f3e5f5,stroke:#6a1b9a
    style L4 fill:#e0f2f1,stroke:#00695c
```

**分层位置差异读法**：

- **纵向 = 层级位置**：L0 宿主（共用，不实现）→ L1 契约→ L2 对接 → L3 模型 → L4 kernel，自上而下依赖；
- **横向 = 同一层内 NV vs NPU 的位置差异**：L1 是 NV 与 NPU 差异最大的层（NPU 没有 in-tree spec，必须新增 I2/I16）；L2 复用分派思想、重写捕获/视图；L3 目录与接口形状可参考、实现重写；L4 kernel 完全不可复用。
- **时序上**：接入时 NPU 从 L1 契约层（S0/S1）发起，经 L2（S2/S4/S5）挂载，到 L3（S5 运行）与 L4（kernel）执行。

**差异总结**：NV 六大维度中，**spec / binding 只可复用「形状与分派思想」**；**平台身份、图所有权与录制原语、KV 布局、投机接入、runtime kernel 全部不可复用**，NPU 侧需各自实现——这正是 4.2.1 四层职责划分与 4.3 实现分析要解决的问题。

### 4.3 sgl-npu-mega实现分析

`megakernel-plugin-layered-design.md` 综合前面分析。本节先给出 SGLang 侧修改的端到端时序（谁在什么时点被调用、数据往哪流），再落到逐模块对接与构建流程；每类插桩的写法见 §3.3.3，backend 完整伪码见 §3.1.1。

#### 4.3.1 SGLang 侧修改的端到端时序

**启动 / 加载期（一次性）**：

```mermaid
sequenceDiagram
    autonumber
    participant S as Server 启动
    participant EP as plugin 入口<br/>I16 entry point
    participant SP as spec 校验<br/>I2
    participant PL as post_load_model<br/>I4（REPLACE 空实现）
    participant BG as backend 工厂<br/>I10（敲门控）
    participant RU as decode graph runner

    S->>EP: 发现 sgl_npu_mega，调 register()
    EP->>SP: registry.find_spec(arch, model_type)
    alt 校验失败
        SP-->>S: 拒绝启动（失败前置）
    end
    S->>PL: 模型加载后触发 install
    PL->>PL: spec.build()：MK 模型 + 权重 handoff<br/>+ dispatch 挂载（I5）+ backend 工厂登记（I10）
    S->>BG: resolve_decode_backend 先问插件
    BG-->>RU: NpuMegaKernelGraphBackend<br/>（未注册 → 原生 NPU backend）
    loop 对 capture_bs 的每个 shape
        RU->>RU: 两次 warmup（不建图）→ 记录走访（唯一一次 Session.build）
    end
    Note over RU: 捕获失败的 shape：can_run=False → 回原生
```

**稳态运行期（每 decode step）**：

```mermaid
sequenceDiagram
    autonumber
    participant SCH as Scheduler
    participant RU as DecodeCudaGraphRunner<br/>（bucket/replay 生命周期）
    participant BE as 插件 backend<br/>capture_backend.py
    participant L4 as MK runtime<br/>Session

    SCH->>RU: forward(batch)
    alt shape 已捕获（can_run=True）
        RU->>BE: replay(shape_key, static_batch)
        BE->>L4: GraphUnit.replay()——一次 launch
        L4-->>RU: 输出（地址绑定读回）
    else 未捕获 / 回退
        RU->>RU: model.forward(...)（eager 路径）
        Note over RU: _Dispatch.plan(batch) → Step?
        alt Step 命中
            RU->>L4: MK 整 step forward（无捕获上下文 → 直接 launch）
        else Step 为 None
            RU->>RU: 原生 SGLang forward
        end
    end
```

> 两个时序覆盖了 SGLang 侧的全部改动面：**启动期 4 个点**（I2 校验、I4 安装、I16 注册、I10 工厂）+ **稳态 2 个点**（I9 runner 持 bucket/replay 生命周期、I5 forward 分派）；I1/I15/I18 只是默认值，I6/I7 是 KV 薄子类。图中任何一步失败都有明确回退（见 4.6.2 回退矩阵）。

#### 4.3.2 插桩点对接

| L2 模块 | 对接的 L1 点 | 职责 | 关键决策 |
| --- | --- | --- | --- |
| `plugin.py` | I16 | entry point 注册；REPLACE 空实现 | 只注册，不 import 模型 |
| `spec.py` | I2 | Requirements / Feature / Numerics | 校验前置，失败即拒绝启动 |
| `registry.py` | I16 | 三层键 match | 多模型按 `(architecture, model_type)` 分发 |
| `binding.py` | I3/I4/I6/I8 | 三次校验、安装、patch 分流 | 保存原方法，patch 可恢复 |
| `capture_backend.py` | I9/I10 | NPU backend 子类；`capture_one` 按 bucket 触发 MK 整 step 捕获，`_graphs` 按图单元存取 | 不重写 bucket 生命周期 |
| `dispatch.py` | I5 | 每 step `plan/forward` | 未命中回原生 |
| `metadata.py` | I5 | `ForwardBatch -> ForwardBatchInfo` | D1–D11 缺失字段显式默认（D1–D11 定义见 master plan §3.2 / layered-design §3.7） |
| `kv_pool.py` | I6/I7 | pool 薄子类 + resolver/adapter | 分配归 super，子类只加差异/断言 |

**关键 patch**（NPU 平台钩子为空实现 / 门控的补救）：

1. `resolve_decode_backend` / `get_full_graph_backend_cls` → 让插件 backend 可达（方案 3 必需）；
2. `NPUSRTPlatform.post_load_model` → 补 `install`；
3. `KVCacheConfigurator` 的 ascend 分支 → 补 pool 选择/绑定；
4. `alloc_memory_pool` → 补 prepare 时点。

**决策**：patch 只补「空实现/门控」，不复制 SGLang 原有逻辑；每个 patch 在 `binding.py` 里保存原方法，支持卸载/回退。

**关键序列伪码**（表达「插件在 SGLang 侧怎么挂上」，不绑定最终函数名）：

```python
# 1) 安装序列：I4 post_load_model → binding.install（插件包内）
def install(model, model_runner):
    spec = find_npu_spec(model)                       # I2/I16：三层键 match
    if spec is None or not spec.requirements.ok(model_runner.server_args):
        raise RuntimeError("requirements not met")    # 校验失败 → 拒绝启动
    built = spec.build(model, model_runner)           # 权重 handoff + ForwardBatchInfo 通道
    model.forward = _Dispatch(built, model.forward)   # I5：保存原 forward，可回退
    register_graph_backend_factory(                   # I10：让 resolve_decode_backend 先问插件
        lambda runner: (NpuMegaKernelGraphBackend(runner)
                        if built.covers(runner) else None)
    )

# 2) 每 step 分派：_Dispatch.__call__（插件包内；稳态命中时不在热路径上）
class _Dispatch:
    def __call__(self, batch, *args, **kwargs):
        step = self.built.plan(batch)                 # 只读 host 状态，决策可重放
        if step is not None:
            return self.built.forward(step)           # MK 整 step（eager 直发）
        return self.orig_forward(batch, *args, **kwargs)   # 未命中 → 原生
```

> backend 工厂门控与 `NpuMegaKernelGraphBackend.capture_one/replay` 伪码见 §3.1.1；四类插桩（直接复用/薄适配/敲门控/新增契约）的写法见 §3.3.3，此处不重复。

#### 4.3.3 图 backend（方案 3）的早期草稿

> 下面这张图是选取前的草稿：类名 `NpuMegaKernelGraphBackend`，`_graphs` 存 `list[GraphUnit]`。现行类是 `integration/graph_backend.py` 的 `MegaGraphBackend`。`_graphs` 仍是 NPU graph，Session 在 `_sessions`。见 layered-design §0.4。

§4.3.2 里曾把 `capture_backend.py` 写成方案 3 的接入点。该文件不采用。早期结构如下，只作对照：

```mermaid
flowchart TB
    subgraph RUN["DecodeCudaGraphRunner（SGLang，零改动）"]
        R1["capture_bs bucket 集合"]
        R2["外层捕获循环<br/>capture_session / capture_one"]
        R3["replay 分发<br/>（graph 命中 → 重放）"]
    end
    subgraph BE["NpuMegaKernelGraphBackend（插件包，I10 接入）"]
        B1["region_primitives<br/>per-region 原语注册位<br/>（当前仅 model 一条）"]
        B2["_graphs[shape_key]<br/>→ list[GraphUnit]（N=1）"]
        B3["capture_one / replay<br/>replay_with_input_update"]
    end
    subgraph MK["MK runtime（mega_runtime，L4）"]
        M1["DAGCapture<br/>（ContextVar 捕获）"]
        M2["MegakernelRuntime / Session<br/>retain_output 地址绑定"]
    end

    R2 -->|"逐 shape 调 capture_one"| B3
    R3 -->|"can_run=True 时重放"| B3
    B1 --> B3
    B3 --> B2
    B3 --> M1
    M1 --> M2
    R1 -.-> B3

    style RUN fill:#eef5ff,stroke:#1565c0
    style BE fill:#fff4e5,stroke:#e65100
    style MK fill:#e0f2f1,stroke:#00695c
```

**设计要点**：

1. **只换原语，不换生命周期**：backend 继承 `NPUCudaGraphBackend`，bucket 集合、外层捕获循环、replay 分发全部沿用 SGLang runner 原路径——runner 对 backend 的替换无感知；
2. **`GraphUnit` = 最小可重放单元**（replay / outputs / update 三元组）：`_graphs` 从「`shape_key → 单图`」变为「`shape_key → list[GraphUnit]`」（当前 N=1），是 backend **内部**数据结构，runner 不感知；
3. **`region_primitives` = per-region 原语注册位**：当前仅 `model` 一条（MK 整 step 捕获）；未来「同 step 分段多图」按 region 指派不同原语（blockrt / 被动捕获 / ACLGraph），接口不变；
4. **契约面 = `BaseCudaGraphBackend` 六方法**（`capture_session` / `capture_one` / `can_run` / `replay_session` / `replay` / `cleanup`）：runner 只认契约、不认实现，方案 3 的接入面收敛为 I10 一处门控；
5. **回退**：backend 未注册 / `can_run=False` → 落原生 NPU backend，回退矩阵见 4.6.2。

#### 4.3.4 模型构建

**包结构**：`layers/` 放模型级 forward，`operators/` 放 attention/MoE/engram/logits 组件；`blockrt` 只提供 kernel/runtime。

**构建流程**：

1. `post_load_model` → `spec.build()`；
2. 权重 handoff（尽量零拷贝，必要时做 packed FP8 重排）；
3. 构造 `BuiltMegakernel`（executor / plan / state）；
4. capture 前完成所有 host-only 编译，禁止捕获期懒加载；
5. 多 rank 执行 `megakernel_agree` 类的一致性校验。

```mermaid
flowchart LR
    A["post_load_model<br/>I4 触发"] --> B["spec.build()<br/>MK 模型 + 权重 handoff"]
    B --> C["BuiltMegakernel<br/>executor / plan / state"]
    C --> D["host-only 编译<br/>禁止捕获期懒加载"]
    D --> E["megakernel_agree<br/>多 rank 一致性校验"]
    E --> F["backend 工厂登记<br/>等待 runner 按 bucket 捕获"]
    style A fill:#eef5ff,stroke:#1565c0
    style F fill:#e8f5e9,stroke:#2e7d32
```

**模型覆盖**：

| 模型 | decode | target_verify | draft | 备注 |
| --- | --- | --- | --- | --- |
| GLM-5.2 NextN | ✅ | ✅ | ✅ | 首批 |
| 其他 GLM 变体 | 按 registry | 按 registry | 按 registry | 复用组件 |
| 非 GLM | 暂不支持 | — | — | 后续扩展 |

**关键决策**：

- **build 一次**：所有构建在 `post_load_model` 完成，运行期不再编译；
- **权重 handoff**：优先复用 SGLang 已加载权重，避免重复显存；
- **量化**：packed FP8 布局由插件声明，SGLang 只负责存储；
- **runtime 独立**：`mega-runtime` 单独发版（自现有 `blockrt` 仓拆出），插件包只依赖其稳定 ABI；
- **失败回退**：build 失败 → 拒绝启动；运行期未命中 → 回原生 forward。

### 4.4 方案选型与关键设计决策

#### 4.4.1 选型总表

| 决策点 | 候选 | 推荐 | 依据 | 回退 |
| --- | --- | --- | --- | --- |
| 图所有权 | 方案 1 / 2 / 3 / 4 | **方案 3（形态 D）**：SGLang 持 bucket/cache + MK 定义图内容、框架触发捕获 | 1/2/3 融合收益一致（同一份 MK 整 step forward）；方案 3 主仓改动最小、省 MK 自建 cache，且为「同 step 分段多图」预留扩展位（3.1） | 上游不接受插桩 → 方案 2；连 backend 都不接受 → 方案 1 |
| 投机推理 | 方案 1–6 | **方案 5**：extend/decode 都接入 MK，decode loop 融合可选 | 收益集中在 decode loop；sampler 能力可分级（3.2） | 融合失败 → 不融合模式；再失败 → 方案 3/6 |
| 插桩方式 | 直接复用 / 薄适配 / 敲门控 / 新增契约 | 按类选择：能 hook 不改主仓，必须改只敲门控 | 主仓改动可枚举、可回退（3.3） | patch 卸载 → 回原生 |
| KV | 插件自管 / SGLang 托管 | **SGLang 托管 + 薄子类/视图** | 不重写分配与生命周期，只加逻辑视图/校验 | 禁用薄子类 → 原生 pool |
| 权重 | 复制 / handoff | **handoff 优先，必要时 packed FP8 重排** | 避免重复显存；布局差异收敛在插件 | 重排失败 → 拒绝启动 |
| runtime | 内嵌插件 / 独立包 | **`mega-runtime` 独立包（自 `blockrt` 拆出）** | 多插件复用、独立发版、稳定 ABI | 版本不匹配 → 拒绝启动 |
| 模型覆盖 | 全模型 / GLM 先行 | **GLM-5.2 NextN 先行，按 registry 扩展** | 已有 `GLM5/mtp`、`GLM5/bugfix` 验证 | 未注册模型 → 原生 forward |
| 主仓改动 | 大改 / 最小门控 + 上游 P0 | **最小门控 + 4 项上游 P0 诉求** | 见 [接入实施计划](接入实施计划.md)；2 项是一行字段改动 | 上游拒绝 → 复制函数体（有副作用） |

#### 4.4.2 职责边界

| 能力 | SGLang | 插件 L2/L3 | `mega-runtime` L4 |
| --- | --- | --- | --- |
| 调度 / 请求生命周期 | ✅ 拥有 | 只读 | — |
| KV 存储 / 分配 | ✅ 拥有 | 薄子类 / 视图 / 校验 | — |
| 权重加载 | ✅ 拥有 | handoff / 布局重排 | — |
| 图 bucket / cache（方案 3） | ✅ 拥有（bucket / `_graphs` / replay 生命周期） | backend 定义图内容（MK 整 step）+ GraphUnit / per-region 注册位（4.3.3） | — |
| 融合序列 / 模型 forward | — | ✅ 拥有 | 提供 kernel |
| kernel / JIT / stream / workspace | — | 调用 | ✅ 拥有 |
| step 分派与回退 | 提供入口 | ✅ `plan/forward` | — |
| sampler / acceptance | ✅ 不融合模式 | 融合模式 top-1 | — |

**设计原则**：SGLang 拥有「调度、存储、生命周期」，插件拥有「融合序列、模型语义、捕获原语」，`blockrt` 拥有「kernel 与运行时」；三者之间只通过显式契约交互，不互相反向依赖。

#### 4.4.3 明确不选的路线

| 路线 | 不选原因 |
| --- | --- |
| 单算子原生捕获（`megakernel-native`） | 产物不是整模型 megakernel，拿不到融合序列收益 |
| SGLang 持图 + MK 算子级替换 | 收益受现有图结构约束，拿不到整 step 手写序列的收益 |
| 重写 SGLang scheduler / KV / prefill | 成本远超收益，且破坏 RadixCache 与前缀复用 |
| 多后端统一抽象 | 本期只服务 Ascend NPU，抽象会放大维护面 |
| 直接复用 NV CUDA 实现 | 捕获感知、kernel、布局均为 CUDA 语义，只能复用契约形状 |

### 4.5 实施路线与验收

阶段划分、主仓改动清单和里程碑已移到 [接入实施计划](接入实施计划.md)。

### 4.6 风险、回退与验收

#### 4.6.1 主要风险

| 风险 | 触发信号 | 影响 | 缓解 |
| --- | --- | --- | --- |
| 地址绑定不稳定 | replay 输入地址变化、staging 校验失败 | 结果错误 / 崩溃 | 方案 3 由 SGLang 持 bucket；MK 捕获原语自持地址 + staging 校验（blockrt `retain_output` / prewarmer `sync_inputs` 同款契约） |
| 平台门控漂移 | 升级后插件路径不可达 | 功能静默失效 | 门控 patch 绑定插桩点编号 + 启动自检 |
| 多 rank 不一致 | 各 rank `plan()` 决策不同 | 卡死 / 结果不一致 | 决策只读 host 状态；`megakernel_agree` 类校验 |
| sampler 语义不一致 | acceptance 率异常 | 输出质量下降 | 融合模式仅 top-1；需要全功能时切不融合模式 |
| KV 预留不足 | 写越界 / 崩溃 | 正确性问题 | 上游 `kv_reserve_extra` 或复制预留逻辑 |
| 权重布局不匹配 | 加载后校验失败 | 无法启动 | 布局重排 + 启动校验；失败拒绝启动 |
| 图覆盖率不足 | 大量 step 回原生 | 收益不达预期 | 覆盖率报告 + 捕获后校验 |
| 升级破坏面 | 主仓接口变更 | 插件不可用 | `SGLANG_READS` 清单 + 逐条 diff 核对 |

#### 4.6.2 回退矩阵

| 失败点 | 回退动作 | 影响面 |
| --- | --- | --- |
| 图捕获 / 重放失败 | 回原生 NPU backend | 该 bucket 失去融合收益 |
| 融合 forward 未命中 | `plan()` 返回 `None` | 单 step 回原生 |
| decode loop 融合失败 | 切方案 5 不融合模式 | 保留单步接入收益 |
| draft 单步失败 | 回 SGLang 原生 draft | draft 路径回原生 |
| build / 权重校验失败 | 拒绝启动 | 不影响已运行实例 |
| patch 异常 | `binding` 卸载原方法 | 回主仓原逻辑 |

#### 4.6.3 验收标准

1. **正确性**：decode / target_verify / draft 与原生逐 token 对齐；draft acceptance 语义一致；
2. **性能**：decode/verify 有稳定收益，捕获命中率与回退率可观测；
3. **可回退**：任一阶段失败可回原生 forward，不阻塞服务；
4. **可维护**：主仓改动可枚举、可上游化；插件与 `mega-runtime` 可独立发版；
5. **可扩展**：新模型只新增 registry 与模型实现，不新增主仓插桩点。

## 附录 插桩机制的原理

插桩不是插件去扫描 SGLang 源码再改函数。主仓事先留好调用点。插件只在这些点上登记「以后用我」或者交出一个对象。没登记的点，SGLang 一直走自己的实现。

整个机制只有三种挂法。P1–P14 都是这三种之一。

### 1. 启动时登记名字

SGLang 每个进程启动都会调用 `load_plugins()`。它读已安装包的 entry point `sglang.srt.plugins`，找到 `nvidia_megakernel`，调用 `sgl_nvidia_mega.plugin.register`。

`register` 不加载模型，也不跑 kernel。它只往一张表里写字符串：模型类名对应 `模块:对象`，例如 `GlmMoeDsaForCausalLM` 对应 `sgl_nvidia_mega.glm5_3.spec:SPEC`。对象先不 import。这样没开 `--enable-nvidia-megakernel` 时，进程里只有这张表。

`register` 返回后，`load_plugins` 再调用 `HookRegistry.apply_hooks()`。这是第 3 种挂法的生效时刻，见下文。

### 2. 固定函数里换上插件对象

开了 flag 之后，SGLang 在自己的函数里查询那张表，再调用插件给出的函数。插件不负责「找个地方把自己插进去」。

参数解析时，`handle_nvidia_megakernel` 按类名 `find_spec`。这一步才 import spec。配置对不上就抛 `ValueError`，进程退出。对得上就继续加载模型。

模型加载完、划 KV 之前，`ModelRunner.initialize` 调用 `install_megakernel`。这是唯一一次安装。它调用 `spec.build`，得到 `BuiltMegakernel`，然后把模型的 `forward` 换成包装函数 `_Dispatch`。原来的 `forward` 保存在包装函数里。

之后 SGLang 照旧写 `model.forward(...)`。因为属性已经换了，调用进的是 `_Dispatch`。包装函数先问 `plan`。`plan` 返回 `None`，就调用保存的原 `forward`，这一步和没装插件一样。`plan` 返回 `Step`，就调用插件的 `forward`，不再进 SGLang 的 decoder layer。所以「插桩生效」指的是：SGLang 的调用语句没改，被调用的函数换成了先问 `plan` 的那一层。

KV 预算、pool 上的 `prepare`、CUDA graph 要捕获哪些宽度、捕获完要不要报错，都是同一类：SGLang 在那个步骤调用一个固定函数，函数内部若发现 model 上有 `BuiltMegakernel` 就用它的字段，没有就用原生逻辑。draft 的 `draft_loop` / `draft_extend` 也一样：入口对象是 `None` 就走原来的 draft。

### 3. 用 HookRegistry 包住一个已有函数

这种不换 `model.forward`。插件在 `register()` 里调用 `HookRegistry.register(目标函数的导入路径, 钩子, 类型)`。`load_plugins` 结束时 `apply_hooks()` 按路径找到那个函数，换成包装。类型决定包装怎么包：

- `BEFORE`：先跑钩子，再跑原函数。
- `AFTER`：先跑原函数，钩子可以改返回值。
- `AROUND`：钩子拿到原函数。它可以自己做完直接返回，也可以再调用原函数。Muse Spark 的 `final_norm` 用的是这种。
- `REPLACE`：目标被换成钩子，原函数不再自动被调用。类只能用这种。

钩子注册失败或组件声明不启用时，`apply_hooks` 不会包这个函数，SGLang 仍调用原来的实现。所以组件级插桩是「这个函数被包住或没被包住」，不是整步替换。

### 一次请求实际经过哪里

没开 flag：P1 仍会登记路径，P3 直接返回，不会 `install`，`model.forward` 仍是模型自己的函数。

开了 flag 且检查通过：P4 把 `forward` 换成 `_Dispatch`。之后每个 batch 只经过 P7。`plan` 同意就进插件整步计算，不同意就进原来的 `Model.forward`。draft、sampler、prefill body、单个 norm 只在各自那条调用真的发生时才经过对应插桩点。没实现的入口不会被调用。

门控没过和插桩失败不是一回事。`plan` 或 draft 入口返回 `None`，这一步回原生实现，服务继续。`build`、参数检查或捕获覆盖率失败，抛异常，启动停住。组件 hook 注册失败只跳过该组件，不停下服务器。
