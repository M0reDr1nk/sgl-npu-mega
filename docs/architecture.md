# 重构目录与历史设计

> 本文记录 `3474321` 重构时的目录和旧接口，仅作迁移对照。当前执行契约、构建命令、总开关和 decode 融合开关以 [README](../README.md) 为准。原三模式及禁用宿主图的说明不是当前部署配置。

本文只整理仓库里已经写下来的约定和对应源码，不另起一套目标架构。执行契约以 [README.md](../README.md) 为准，入口和模式以 [launch.sh](../scripts/launch.sh)、[pyproject.toml](../pyproject.toml) 为准，模块职责以各文件开头的说明为准。

## 目录

以下就是当前仓库的目录，不是目标布局。`3rdparty/megakernel`、`3rdparty/catlass`、`3rdparty/catlass_a5` 是子模块，这里不展开它们内部的树。`operators/ascendc/<op>/` 多数带 `register/op_kernel`，多数也带 `register/op_host`。下面这些算子目录没有 `register/op_host`：`dynamic_mx_quant`、`dynamic_quant_v2`、`gmm`、`grouped_matmul`、`grouped_matmul_w4a8`、`grouped_matmul_w8a8`、`matmul_mxfp8`、`matmul_transpose`。`common/` 和 `operator_common/` 是公共头，不是算子目录。

```
sgl-npu-mega/
├── .gitignore
├── .gitmodules
├── CMakeLists.txt
├── README.md
├── pyproject.toml
├── scripts/
│   ├── build.sh
│   ├── launch.sh
│   ├── set_env.sh
│   └── ci/                    # 编排见 docs/ci.md
├── tests/
│   ├── unit/
│   ├── operators/
│   └── models/
├── benchmark/
│   └── README.md
├── docs/
│   └── architecture.md
├── 3rdparty/
│   ├── catlass/
│   ├── catlass_a5/
│   └── megakernel/
└── sgl_npu_mega/
    ├── __init__.py
    ├── plugin.py
    ├── integration/
    │   ├── __init__.py
    │   ├── audit.py
    │   ├── binding.py
    │   ├── draft.py
    │   ├── graph_backend.py
    │   └── policy.py
    ├── layers/
    │   ├── __init__.py
    │   ├── activation.py
    │   ├── communicator.py
    │   ├── elementwise.py
    │   ├── layernorm.py
    │   ├── linear.py
    │   ├── moe.py
    │   └── quant_linear.py
    ├── models/
    │   ├── __init__.py
    │   └── glm52/
    │       ├── __init__.py
    │       ├── adapter.py
    │       ├── build.py
    │       ├── spec.py
    │       ├── handoff.py
    │       ├── glm5_2.py
    │       ├── glm5_2_attention.py
    │       ├── glm5_2_layer.py
    │       ├── glm5_2_model.py
    │       ├── glm5_2_mtp.py
    │       ├── glm5_2_mtp_graph.py
    │       ├── model_args.py
    │       ├── parallel.py
    │       ├── prewarm.py
    │       ├── vllm_debug.py
    │       ├── vllm_handoff.py
    │       └── weight_loader.py
    └── operators/
        ├── __init__.py
        ├── python/
        ├── triton/
        └── ascendc/
            ├── CMakeLists.txt
            ├── registration.cpp
            ├── common/
            ├── operator_common/
            └── <op>/
```

`operators/python/` 当前文件：`__init__.py`、`abs.py`、`add.py`、`add_rms_norm.py`、`all_gather.py`、`allreduce.py`、`argmax_v2.py`、`batchmatmul.py`、`compact_active_experts.py`、`concat_D.py`、`cumsum.py`、`dynamic_mx_quant.py`、`dynamic_quant_v2.py`、`equal.py`、`fai.py`、`gather_v2.py`、`grouped_matmul.py`、`grouped_matmul_mxfp8.py`、`grouped_matmul_w4a8.py`、`grouped_matmul_w4a8_finalize.py`、`grouped_matmul_w4a8_swiglu_quant.py`、`index.py`、`indexer_rope.py`、`kv_quant_sparse_flash_attention.py`、`layer_norm_v4.py`、`mask_embedding.py`、`masked_fill.py`、`matmul.py`、`matmulA5_f32_bf16.py`、`matmul_colmajor.py`、`matmul_mxfp8.py`、`matmul_mxfp8_colmajor.py`、`matmul_rope.py`、`matmul_transpose.py`、`matmul_w4a8.py`、`moe_compute_expert_tokens.py`、`moe_ep.py`、`moe_finalize_routing_v2.py`、`moe_gating_topk.py`、`moe_gating_topk_softmax.py`、`moe_init_routing.py`、`moe_sort_expertidx_and_token_count.py`、`moe_tiling.py`、`quant_lightning_indexer.py`、`reshape_and_cache_nd.py`、`rms_norm.py`、`rms_norm_dynamic_mxfp8.py`、`rms_norm_rope_scatter.py`、`rope.py`、`scatter_update.py`、`scatter_update_scalar.py`、`select_v2.py`、`swiglu.py`、`swiglu_group_quant.py`、`zeros_like.py`。

`operators/triton/` 当前文件：`__init__.py`、`add.py`、`fused_swiglu.py`、`matmul.py`、`paged_gqa.py`、`qk_norm_rope.py`、`rmsnorm.py`、`rope_dynamic_quant.py`、`rope_siso.py`、`silu_mul_up.py`、`utils.py`。

`operators/ascendc/` 当前算子目录：`abs`、`add`、`add_rms_norm`、`all_gather`、`all_reduce`、`arg_max_v2`、`compact_active_experts`、`concat_D`、`cumsum`、`dynamic_mx_quant`、`dynamic_quant_v2`、`equal`、`flash_attention_infer`、`gather_v2`、`gmm`、`grouped_matmul`、`grouped_matmul_w4a8`、`grouped_matmul_w8a8`、`index`、`indexer_rope`、`kv_quant_sparse_flash_attention`、`layer_norm_v4`、`layer_norm_v4_a5`、`mask_embedding`、`masked_fill`、`matmul`、`matmulA5`、`matmulA5_fp8`、`matmulA5_fp8_2d`、`matmulA5_w4a8`、`matmul_mxfp8`、`matmul_rope`、`matmul_transpose`、`moe_combine`、`moe_compute_expert_tokens`、`moe_dispatch`、`moe_finalize_routing_v2`、`moe_gating_topk`、`moe_gating_topk_softmax`、`moe_init_routing`、`moe_init_routing_v3`、`moe_metadata_exchange`、`moe_sort_expertidx_and_token_count`、`quant_lightning_indexer`、`rain_fusion_attention`、`reshape_and_cache_nd`、`rms_norm`、`rms_norm_dynamic_mxfp8`、`rms_norm_rope_scatter`、`rope`、`scatter_update`、`scatter_update_scalar`、`select_v2`、`slice`、`swiglu`、`swiglu_forward`、`swiglu_group_quant`、`zeros_like`。

## 职责

| 路径 | 代码里写明的职责 |
| --- | --- |
| `sgl_npu_mega/plugin.py` | SGLang general-plugin 入口。`register()` 不初始化设备，只登记 spec 路径 |
| `integration/binding.py` | 公共 `Binding` 和 `open_role` |
| `models/glm52/spec.py` | `TARGET` / `NEXTN` 两个 `MegakernelSpec` |
| `integration/draft.py` | TP 投票前的本地模型和布局检查 |
| `models/glm52/build.py` | 量化与权重后处理之后，绑定本 rank 的模型 |
| `models/glm52/handoff.py` | 把 SGLang 持有的 packed MLA/indexer 存储填成 `StepInputs` |
| `integration/policy.py` | draft 模式和部署门控 |
| `integration/audit.py` | 可选的同步数值诊断，计时时不要开 |
| `models/glm52/adapter.py` | Serving ABI 2。capture 和 replay 留在 GLM runtime 内 |
| `models/glm52/glm5_2_model.py` | GLM-5.2 transformer，对应 vLLM 的 DeepseekV2 模型外壳 |
| `models/glm52/glm5_2_mtp.py` | 多步 MTP proposal。`token_ids` 形状是 `[batch, num_spec_steps]` |
| `models/glm52/glm5_2_layer.py` | decoder layer：MLA、dense MLP、MoE。直接 import `operators.python.grouped_matmul_mxfp8` |
| `models/glm52/glm5_2_attention.py` | 使用 `torch.ops.mk_triton` |
| `operators/__init__.py` | 导入即注册 `torch.ops.mk_triton.*` 和 `torch.ops.mk_ascendc.*` |
| `operators/python/` | 加载 `blockrt_ops.so`，包一层 eager 调用和 DAG capture |
| `operators/triton/` | Triton kernel |
| `operators/ascendc/` | AscendC 注册、tiling、kernel 源码和 `CMakeLists.txt` |

下面这张图是模块依赖，不是 `plugin.register()` 的调用栈。`register()` 只发布路径。

```mermaid
flowchart TB
  plugin[plugin.py]
  spec["models/glm52/spec.py TARGET and NEXTN"]
  draft[integration/draft.py]
  weights[models/glm52/build.py]
  handoff[models/glm52/handoff.py]
  adapter[models/glm52/adapter.py]
  model[models/glm52/glm5_2_model.py]
  mtp[models/glm52/glm5_2_mtp.py]
  layer[models/glm52/glm5_2_layer.py]
  py[operators/python]
  tri[operators/triton]
  asc[operators/ascendc]
  plugin --> spec
  spec --> draft
  spec --> weights
  spec --> handoff
  spec --> adapter
  adapter --> model
  adapter --> mtp
  model --> layer
  mtp --> layer
  layer --> py
  layer --> tri
  py --> asc
```

## 插件怎么接到 SGLang

接入分三次，发生在三个不同的时间。前一次只留下一张对照表，后一次才真正调用 megakernel。三次都不是插件自己定时去调用，而是 SGLang 跑到对应步骤时进来。

### 第一次：进程启动，只登记路径

SGLang 在主进程和每个 worker 启动时调用 `load_plugins()`。它读取已安装包的 entry point。本仓 `pyproject.toml` 把组 `sglang.srt.plugins` 里的名字 `npu_megakernel` 指到 `sgl_npu_mega.plugin:register`，所以 `load_plugins()` 会调用 `register()`。

这时还没有模型，也没有 NPU 上下文。`register()` 不加载权重，不编译 kernel。它只把两个字符串放进 SGLang 的表 `_registry`：

| 以后看到的模型类名 | 表里记下的路径 |
| --- | --- |
| `GlmMoeDsaForCausalLM` | `sgl_npu_mega.models.glm52.spec:TARGET` |
| `GlmMoeDsaForCausalLMNextN` | `sgl_npu_mega.models.glm52.spec:NEXTN` |

路径的意思是：到了要用的时候，再去这个模块里取这个对象。`TARGET` 和 `NEXTN` 都是 `MegakernelSpec`，里面带着一个 `prepare` 函数。登记完成之后，SGLang 继续做自己的启动，megakernel 还没有挂到任何 forward 上。

```python
# sgl_npu_mega/plugin.py
# 由 load_plugins() 调用。只写表，不碰设备和模型。
def register():
    register_spec(architecture="GlmMoeDsaForCausalLM",
                  path="sgl_npu_mega.models.glm52.spec:TARGET")
    register_spec(architecture="GlmMoeDsaForCausalLMNextN",
                  path="sgl_npu_mega.models.glm52.spec:NEXTN")
```

### 第二次：attention backend 建好之后，决定装不装

调用点在 `sglang/srt/model_executor/model_runner.py` 的 `init_attention_backends`。SGLang 已经加载了权重、分配了 KV pool，并且建好了 attention backend，还没开始捕获 decode graph。只有设备是 NPU，并且命令行有 `--enable-npu-megakernel` 或环境变量 `SGLANG_ENABLE_NPU_MEGAKERNEL_PLUGIN` 为真，才会调用 `install_megakernels(self)`。插件代码里没有别的地方调用这个函数。

`install_megakernels` 用当前 runner 上的模型类名查第一次留下的表。target worker 上的类名是 `GlmMoeDsaForCausalLM`，对上 `TARGET`。draft worker 上的类名是 `GlmMoeDsaForCausalLMNextN`，对上 `NEXTN`。类名对上了，但 spec 的角色和这个 runner 是不是 draft worker 不一致，就当作没找到，不调用 `prepare`。

找到之后才调用 `spec.prepare`。这是门控，不是执行。`prepare` 看 graph backend 是不是都 disabled、page 是不是 128、量化是不是 modelslim、embedding 是不是已经复制到每个 rank。有一项不符合，它 `return None`。`None` 的意思是这一项条件不满足，请继续用 SGLang 原来的 GLM，不要抛异常。只有 `prepare` 自己抛了异常，才表示这次准备坏了。

八个 rank 做完各自的 `prepare` 之后，用 `all_gather_object` 交换结果：

- 任何一个 rank 的 `prepare` 抛过异常：`install_megakernels` 抛 `RuntimeError`，这一次启动失败。
- 任何一个 rank 得到 `None`：函数打日志并返回 `None`。`ascend_binding` 是 `None`，后面的请求走原来的 `model.forward`。
- 八个 rank 都得到 Binding，而且角色、模式、步数一致：调用 `binding.build(model)`，把 Binding 放进 `runner.ascend_binding`。

`build` 只绑定本 rank 已经加载好的权重和 KV，不替换 `Model.forward`。安装到此结束。

```python
# ModelRunner.init_attention_backends 里，仅 NPU 且开关打开时：
self.ascend_binding = install_megakernels(self)

# install_megakernels 内部：
spec = find_spec(type(runner.model).__name__)   # 查第一次登记的路径
binding = spec.prepare(resources, cfg)           # None：不安装；抛异常：启动失败
if binding is not None:
    binding.build(runner.model)                  # 绑定已有权重和 KV
return binding                                   # 存进 runner.ascend_binding
```

### 第三次：每次前向，才决定这一步用不用 megakernel

Binding 装好之后也不会自动跑。SGLang 每次前向自己来读 `ascend_binding`。

Target worker 的读取点是 `EagerRunner.execute`。它先取 `model_runner.ascend_binding`。下面三个条件都成立才调用 `binding.run_target(forward_batch)`：对象不是 `None`，角色是 `target`，并且 `target_supported` 对这个 batch 返回真。`target_supported` 看的是这一步的 batch，例如是不是 greedy、有没有 grammar。有一个不成立，就调用原来的 `model.forward`。Binding 还留在 runner 上，下一个 batch 可以再用。`run_target` 里面抛出的异常不会回到 `install_megakernels`，安装早已经结束了；异常沿着这次 `execute` 回到 SGLang 的调度，按一次前向失败处理。

Draft worker 的读取点是 `init_eagle_draft_runtime`。它看的是 draft runner 上的同一个字段。角色是 `nextn` 时，SGLang 用 `NpuEagleDraftRuntime` 包住这个 Binding，之后的 draft extend 和 decode loop 调 Binding 上的方法。角色不是 `nextn`，或者字段是 `None`，就继续用 SGLang 原来的 EAGLE runtime。

```python
# EagerRunner.execute，每个 target batch 都会走到这里：
binding = getattr(self.model_runner, "ascend_binding", None)
if binding is not None and binding.role == "target" and binding.target_supported(...):
    return binding.run_target(forward_batch)   # 这一步走 megakernel
return model.forward(...)                      # 这一步仍走 SGLang

# init_eagle_draft_runtime，draft worker 上选一次 runtime：
binding = getattr(draft_worker.draft_runner, "ascend_binding", None)
if binding is not None and binding.role == "nextn":
    return NpuEagleDraftRuntime(draft_worker, binding)
return 原来的 EAGLE runtime
```

```mermaid
sequenceDiagram
  participant Boot as load_plugins
  participant Reg as plugin.register
  participant Runner as ModelRunner.init_attention_backends
  participant Inst as install_megakernels
  participant Prep as glm52.prepare
  participant Exec as EagerRunner.execute
  Boot->>Reg: 进程启动
  Reg-->>Boot: 只写入两条 architecture 到 path
  Note over Runner: 权重、KV、attention backend 已就绪
  Runner->>Inst: 仅 NPU 且开关打开
  Inst->>Prep: 按类名找到 TARGET 或 NEXTN
  alt prepare 返回 None
    Prep-->>Inst: 门控没过
    Inst-->>Runner: ascend_binding 为空
    Exec->>Exec: model.forward
  else prepare 返回 Binding
    Prep-->>Inst: Binding
    Inst-->>Runner: build 后写入 ascend_binding
    Exec->>Exec: target_supported 为真才 run_target
  else prepare 抛异常
    Prep-->>Inst: 异常
    Inst-->>Runner: 八个 rank 汇总后 RuntimeError，启动失败
  end
```

装上之后的分工仍是 README 里的执行契约。SGLang 保留分配器、请求生命周期、dispatch stream、采样、verify 和 bonus token。`binding.build` 只绑定已经加载的权重和 KV。`run_target` 以及 NextN 的 extend / decode 进入 `models/glm52` 和 `layers`，再调用 `operators`。图的 capture、cache、replay 走 bladert。NextN 只做本地资格判断和一次 GLM runner；TP 投票、PD readiness 和选中的 hidden 仍由 SGLang 的 EAGLE runtime 交给它。

## 启动模式

[launch.sh](../scripts/launch.sh) 区分两个独立维度：谁执行 target / draft 的模型计算，以及 draft 的多步是否融合成一次 MK 图。「换模型实现」和「关多步融合」不是一回事。六个模式：`sglang_nospec`、`sglang_spec`、`mega_nospec`、`mega_spec_sglang_draft`、`mega_spec_fused_draft`、`mega_spec_no_fuse_draft`，**默认 `mega_spec_fused_draft`**（MK target + MK 融合 draft）。旧名 `off` / `off_target` / `target` / `native` / `decode_loop` 仍兼容但会提示，`mega_spec` 是 `mega_spec_fused_draft` 的简写；`--print-config` 打印 `target_impl` / `draft_impl` / `draft_fused` / `supported`。除两个 `nospec` 模式外都会带 NextN speculative 参数，默认 `STEPS=7`。脚本把 decode 的 graph backend 设为 `full`，并打开 embed replication。

| 模式 | target / draft 实现 | draft 形态 | `MK_DRAFT` / `FUSE` |
| --- | --- | --- | --- |
| `sglang_spec` | SGLang / SGLang | host EAGLE 逐步 | `0` / `0` |
| `mega_spec_sglang_draft` | MK / SGLang | host EAGLE 逐步 | `0` / `0` |
| `mega_spec_fused_draft` | MK / MK | N−1 步融合成一次 MK 图 | `1` / `1` |
| `mega_spec_no_fuse_draft` | MK / MK | 每步一次 MK 图，loop 由 SGLang 驱动 | `1` / `0` |

两个维度是独立开关：`SGLANG_NPU_MK_DRAFT_DECODE` 决定 MK 是否执行 draft 模型，`SGLANG_NPU_FUSE_DRAFT_DECODE` 决定递推步是否融合。`policy.mk_draft_enabled()` 未设置时跟随融合开关，保持只设旧变量的部署行为；`FUSE=1` 而 `MK_DRAFT=0` 直接报错，因为 MK 不能融合它不执行的模型。`open_role()` 只在 `mk_draft_enabled()` 为假时对 `nextn` 返回 `Decline`。

`mega_spec_no_fuse_draft` 是 `docs/SGLang接入.md` §3.2 方案 5 的不融合模式（场景 B，等价方案 3 的 decode 路径），由 `integration/draft_step.py` 接线，只换单步执行体、不动 runner 源码：

- `HookRegistry.REPLACE` 把 `EAGLEDraftCudaGraphRunner.can_run_graph` 置为 false，SGLang 因此继续用 `draft_forward` 逐步驱动，而不是重放一张整 loop 图。MK 与 SGLang 各持捕获引擎，不能在同一段 forward 上同时录制。
- `HookRegistry.AROUND` 挂在 `ModelRunner.forward`：draft decode、单请求单 query 单写槽、hidden 为 BF16 且形状匹配时，先做 TP `all_admit` 投票，再用 `bridge.build(..., buffer_phase="mtp_decode")` 组 `ForwardBatchInfo`，调 `runtime.forward_mtp_phase` 执行一步，最后用模型自己的 `logits_processor` 出 logits。
- 准入**不查 greedy**：不融合模式的意义就是保留 SGLang 全功能 sampler（top-k / top-p / temperature）；融合模式仍只支持 top-1。
- `Binding.graph_backend()` 在该模式对 nextn 返回 `None`，`NpuEagleDraftRuntime.replay_draft_graph` 也返回 `None`，避免误建/误用融合后缀图。draft extend 仍由 SGLang 执行。

`integration/policy.py` 的 `draft_mode()` 读 `SGLANG_NPU_FUSE_DRAFT_DECODE`：`0` 返回 `native`、`1` 返回 `decode_loop`，这是内部取值，不是启动模式名。`MK_DRAFT=0` 时 `open_role()` 拒绝 nextn，draft runner 的 `npu_binding` 为 `None`，SGLang 用 `NPUCudaGraphBackend` + `STOCK_EAGLE_DRAFT_RUNTIME` 跑原生 draft；MK 侧不会创建 NextN runtime，因此 MK 的 AICore profile 里没有 draft 图。

`mega_spec_fused_draft` 在 README 中的数据约定：独立 extend 返回 global top-1 seed 和 hidden state；一次图调用把 seed 写入第 0 列，并算出其余 N−1 个 global top-1 token，返回全部 N 列。宿主在下一次 replay 前拷贝结果。N=7 时，verify 消费包括 root 在内的 8 行。每步写入宿主给出的物理 slot；第一步本地计算 index，后续步在 IndexShare 下复用。

共同的布局约束也来自 README：indexer 和 MLA pool 都是每页 128 个 token slot，图的 block table 有 128 列 page。每层 MLA、index-K、scale 与 SGLang 共享存储。grammar、logprobs、非 greedy 输入、不兼容布局、被翻译过的 slot 会拒绝准入。不支持的 batch 走宿主实现。`SGLANG_ASCEND_AUDIT_DIR` 打开按 rank 的存储和元数据快照。

`integration/policy.py` 的 `linear_config_failures` 要求没有设置 `disable_overlap_schedule`。`open_role()` 在 decode backend 不是 `full`，或 `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` 为真时返回 `Decline`，不绑定。缺失的 graph 配置与宿主一样视为 `full`。`launch.sh` 把 overlap 变量设为 `0`，decode backend 设为 `full`，同时没有传 `--disable-overlap-schedule`。

## 算子与构建

README 把算子分成三处，和 `operators/__init__.py` 一致：

- `operators/python`：封装和对接，加载 `blockrt_ops.so`，注册 `torch.ops.mk_ascendc.*`。
- `operators/triton`：Triton kernel，注册 `torch.ops.mk_triton.*`。
- `operators/ascendc`：native 注册、tiling、kernel 源码和 CMake。

`operators/python/__init__.py` 按这个顺序找 `blockrt_ops.so`：包目录里的已安装副本，否则 `$MEGA_KERNEL_HOME/lib/blockrt_ops.so`。`MEGA_KERNEL_HOME` 缺省是仓库下的 `output/`。

根 [CMakeLists.txt](../CMakeLists.txt) 的实际设置：

- `MK_SOURCE_DIR` = `3rdparty/megakernel`，并编译其中的 `blade`。
- `MK_OPERATOR_SOURCE_DIR` = `sgl_npu_mega/operators/ascendc`。
- `3RDPARTY_SRC_DIR` = 本仓 `3rdparty`，Catlass 头文件从这里取。
- `MK_OUTPUT_DIR` = 本仓 `output/`。
- `operators/ascendc/CMakeLists.txt` 仍把 kernel 对象安装到 `${MK_OUTPUT_DIR}/examples/operators/<op>/`。这是现有 runtime 查找 `.o` 的路径，源码已经不在 `examples/operators`。

`.gitmodules` 里 megakernel 跟踪分支 `oss-sgl-npu-mega`。该分支以 `megakernel_oss` 为底，callback 在 `blade/callbacks`，算子样例目录已从 runtime 仓去掉。本仓算子 CMake 的 include 使用 `blade/callbacks` 和 `blade/runtime/include`。

```mermaid
flowchart LR
  root[CMakeLists.txt]
  blade[3rdparty/megakernel/blade]
  src[operators/ascendc]
  catlass[3rdparty/catlass]
  so["output/lib/blockrt_ops.so"]
  obj["output/examples/operators/op.o"]
  root --> blade
  root --> src
  src --> catlass
  src --> blade
  blade --> so
  src --> obj
```

模型、层和 Ascend 算子源码的来历，README 写的是 MegaKernel 提交 `c9cf3646627723045887c15323cfe72403a7c6d9`。

## 测试

不占 NPU 的单元测试在 `tests/unit/`。设备上的单算子和 GLM 整网测试见 [ci.md](ci.md)。

| 文件 | 测试 |
| --- | --- |
| `tests/unit/test_decode_loop.py` | `TestDecode.test_one_call_returns_seed_and_suffix`。在 CPU 上跑真实的 recurrent proposer |
| `tests/unit/test_glm52_handoff.py` | `test_cross_page_and_reuse`、`test_extend_and_suffix_physical_metadata`、`test_sampling_admission` |
| `tests/unit/test_graph_ownership.py` | `test_cache_eviction_releases_side_state`、`test_graph_staging_preserves_kv_and_refreshes_slots`、`test_prewarm_update_copies_inputs_and_rejects_pool_move` |
| `tests/unit/test_rank_admission.py` | `RankAdmission.test_tp_vote` |
| `tests/unit/test_weights.py` | `TestWeights.test_live_and_released_kv_b` |

`benchmark/README.md` 只写了 “Benchmarks for operators and end-to-end runs.”，目录里没有脚本。

## 待决策的偏离

这些是 README 和当前代码对不上的地方。原文没有改，也没有替代码选一种说法。

1. **Runtime 的安装名有三套。** README 安装节编译本仓，再 `pip install` `3rdparty/megakernel`。该目录的 `setup.py` 名称是 `blockrt`，版本 `0.1.0`。`pyproject.toml` 依赖的是 `blockrt-runtime==0.3.0`。`operators/python/__init__.py` 找不到 `blockrt_ops.so` 时，仍要求用 `BLOCKRT_PROVIDER_ROOT` 去编 blockrt-runtime。根 `CMakeLists.txt` 不读 `BLOCKRT_PROVIDER_ROOT`。README 执行契约末尾仍写 “The separately installed BlockRT runtime supplies graph execution”。
2. **“scheduling overlap” 和 plan stream 不是同一个开关。** README 写 launcher keeps scheduling overlap enabled。`launch.sh` 把 `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` 设为 `0`。`prepare()` 在该变量为真时不绑定插件。若按 README 这句话打开 plan stream，当前代码不会装上 Binding。
3. **kernel 对象路径仍是旧目录。** 源码在 `sgl_npu_mega/operators/ascendc/`。`operators/ascendc/CMakeLists.txt` 仍安装到 `output/examples/operators/<op>/<op>.o`。megakernel 的 `kernel_object_path` 也按 `MEGA_KERNEL_HOME/examples/operators/<op>/<op>.o` 查找。
4. **日志格式和 README 的检查命令不一致。** README 写检查 `dispatch=decode_loop` 和 `dispatch=target_verify`。`Binding.hit` 打出的是 `Ascend MK dispatch=%s`，取值包括 `target_verify`、`target_decode`、`host_verify`、`host_decode`、`decode_loop`、`fused_extend`。

README 里已经写明、代码也照做、只是还没做完的，不算偏离：PD decode 要先在硬件上验证 host transfer。

## 日志与异常

目标是让 `sgl-npu-mega` 和 megakernel 的日志、调用栈进入 sglang 已经配置的日志，并把执行失败交回 sglang 现有的异常路径。不在这两个仓里另建一套日志收集进程。profile 开关、日志钩子和三仓改动边界见 `docs/dfx_profile_log_design.md`。本节只保留异常怎么交回 sglang。

### 当前路径

sglang 在 `sglang.srt.utils.log_utils.configure_logger` 里对根 logger 做 `logging.basicConfig(..., force=True)`，级别来自 `server_args.log_level`。没有单独挂 handler 的 logger 会冒泡到这个根 logger。

三条现有出口：

| 位置 | 现在怎么做 | 到不到 sglang |
| --- | --- | --- |
| `sglang.srt.kernel_plugins.npu.binding.install_megakernels` | `find_spec` / `prepare` 的异常收成 `类型: 消息`，TP 上 `all_gather_object` 后，任一 rank 失败就 `raise RuntimeError` | 异常能回到 sglang。原始 traceback 被丢掉 |
| `sgl_npu_mega.integration.binding` 的 `Binding.hit` | `logger = logging.getLogger(__name__)`，打 `Ascend MK dispatch=...` | 能进根 logger，只要 import 时没有改根配置 |
| `blade/__init__.py` 的 `init_logging` | 函数体内 `logging.basicConfig(level=DEBUG)`。当前包 import 不调用它 | 一旦在 `configure_logger` 之前被调用，会先占住根 logger。sglang 随后用 `force=True` 覆盖。发生在之后则 `basicConfig` 看到已有 handler，不再改格式 |
| megakernel / `sgl_npu_mega` 的 Python `logging.getLogger(__name__)` | 无独立 handler | 会冒泡到 sglang 根 logger |
| C++ `throw std::runtime_error` / `std::invalid_argument` | pybind11 转成 Python 异常 | 调用方不吞掉就能回到 sglang |
| C++ `throw result`（裸 `int`，如 `requireStaticSuccess`）和 `fprintf(stderr, ...)` | 不是 `std::exception`，或只写 stderr | pybind11 变成信息很少的异常；stderr 不进 sglang 日志，也没有 Python 调用栈 |
| `models/glm52/glm5_2.py` 写 profile 文件 | 失败打到 stderr，并且不抛 | 按该函数自己的说明，profiling 是 best-effort，这条不进请求失败路径 |

`install_megakernels` 是现在唯一明确把插件异常交回 sglang 的边界。forward 路径上，`Binding`、`models/glm52` 里的 `RuntimeError` / `ValueError` 没有在插件内吃掉，会沿 SGLang 的模型调用返回。预检失败和 forward 失败因此不是同一条记录：前者只剩一行 `NPU megakernel preflight failed`，后者才带着 Python traceback。

```mermaid
sequenceDiagram
  participant SG as sglang configure_logger
  participant Bind as npu.binding.install_megakernels
  participant Plug as sgl_npu_mega
  participant MK as megakernel Python or C++
  SG->>Bind: root logger already set
  Bind->>Plug: spec.prepare
  Plug->>MK: runtime or kernel call
  alt Python exception or std::exception
    MK-->>Plug: raise
    Plug-->>Bind: exception
    Bind-->>SG: RuntimeError with rank signatures
  else bare int throw or stderr
    MK-->>MK: fprintf or throw int
    Note over SG: no sglang log and no Python stack
  end
```

### 接法

Python 日志继续用 `logging.getLogger(__name__)`，名字保持 `sgl_npu_mega.*` 和 `blade.*`。这两个仓不调用 `logging.basicConfig`，不给自己的 logger 加 handler，也不改根级别。这样记录格式、级别和输出文件都由 sglang 的 `configure_logger` 决定。`blade.init_logging` 保持在 import 路径之外。

需要记调用栈时用 `logger.exception`。它打在当前 logger 上，经过冒泡进入 sglang 的根 handler，traceback 在日志里。

异常按边界区分，不在插件里换成另一种框架错误：

- 预检：`install_megakernels` 继续负责 TP 汇总和向 sglang 抛 `RuntimeError`，gather 里的错误字段保持今天的 `类型: 消息`。DFX 第一期不改 sglang 这段。栈由 `prepare_target` / `prepare_nextn` 在异常离开插件之前 `logger.exception` 写进 sglang 根日志（见 `docs/dfx_profile_log_design.md` 的 D8-B）。把 `traceback.format_exc()` 放进 gather 字符串是后续可选项，不在第一期。
- forward / replay：`sgl_npu_mega` 和 megakernel 的 Python 不捕获执行异常。让它回到 SGLang 的模型调用方，由 sglang 记日志并走它自己的失败处理。
- C++ 保持现在的分层，不把内层改成抛异常。设备调用和 runtime 内部函数继续 `return` ACL / runtime 错误码，并用 `PK_ERR` 写下文件、行号和返回码。需要释放资源的外层，像 `prepareStaticState` 那样接住错误、清理，再把同一个 `int` 返回出去。跨进 Python 的 pybind 函数是唯一抛 `std::runtime_error` 的地方：它判断返回码，非 0 才抛，消息里带返回码。pybind11 会把它变成 Python 异常。`throw` 裸整数不再穿过 pybind。
- profile 文件写入维持现在的约定：失败不抛，避免诊断把请求打成失败。这条要继续写在函数说明里，不推广到执行路径。

不在 megakernel 里注册一套新的日志回调。Python 侧已经能冒泡。C++ 的请求失败只在 pybind 边界变成异常，栈由该边界上的 Python `logger.exception` 或 sglang 未捕获异常日志补上。`PK_ERR` 仍写 megakernel 自己的日志文件或 stderr，供对照返回码；它不代替交给 sglang 的异常。设备上的 `printf` 仍只用于单算子调试。

### 内部错误怎么抛出去

内层不抛。错误码沿 C++ 调用栈逐层 `return`，中间任何一层丢掉返回值，外面就看不到这次失败。抛异常只发生一次：pybind 里判断这个 `int`，非 0 才 `throw std::runtime_error`。pybind11 把它转成 Python 的 `RuntimeError`，sglang 才能 `except`。

当前已有的一条实链是：`requireStaticSuccess` 抛裸 `int`，`prepareStaticState` 接住后 `return ret`，`prepareStaticRevision` 把这个返回值继续返回。`blade/builder/python/native_bind.cpp` 的 `launch` 调用 `launchStatic`，`if (result)` 时抛 `std::runtime_error("Native static launch failed: " + result)`。内部数字是在这里离开 C++ 的。

中间层的义务只有一句：收到非 0 就返回同一个码，不要改成 `return 0`，也不要在这一层抛裸 `int`。

```cpp
int map_core(uint32_t core)          // 内层
{
    const int ret = hal_map(core);
    if (ret != 0) {
        PK_ERR("hal_map failed: core=%u ret=%d\n", core, ret);
        return ret;
    }
    return 0;
}

int prepare_static(State &state)     // 中间层，只上传错误码
{
    const int ret = map_core(state.core);
    if (ret != 0) {
        release(state);
        return ret;
    }
    return 0;
}

void launch(State &state)            // pybind 边界，唯一的抛点
{
    const int ret = prepare_static(state);
    if (ret != 0) {
        throw std::runtime_error(
            "megakernel prepare_static failed: ret=" + std::to_string(ret));
    }
}
```

```python
def forward(binding, batch):
    # launch() 里的 C++ 异常到这里已经是 RuntimeError。
    # 不捕获，sglang 的模型调用方收到它。
    return binding.run_target(batch)
```

内层不要改成异常。ACL、HAL 和现在的 `prepareStaticState` 都是返回 `int`，资源清理也靠 `catch` 之后 `return ret`。把这些函数改成抛异常，会和现有的错误码返回、`catch (int)` 清理叠在一起，而且设备侧代码不能靠宿主异常穿回去。

`PK_ERR` 和 `MK_ERR_RETURN` 已经把文件、行号、返回码写进 megakernel 日志，但 pybind 抛出的 `Native static launch failed: <ret>` 里没有这段说明。不要为此做一套回调钩子，也不要回头去读 `g_logfp` 或 stderr。那是一条持续追加的日志流，外层无法知道哪一段属于这一次失败。

失败时在写日志的同一处，向线程上的 `std::vector` 追加一帧，然后再 `return` 错误码。数字沿返回值穿出去，说明沿这个 vector 穿出去。vector 不是日志 buffer：一次 pybind 调用一份，按返回顺序从内到外追加。第 0 帧是根因，后面的帧是这条失败经过了哪个分支。外层把整段拼进 `what()`，然后清空。日志本身仍由 `PK_ERR` 照常写出。

只 `return ret`、不调用 `mk_fail` 的那一层不会出现在这个 vector 里。分支处要把路径留住，就在返回前 `mk_fail` 一次。控制流仍然是返回码。成功路径不构造字符串。

这不是 C++ 调用栈，也不是 Python traceback。它只记录实际返回错误码的那些层，所以能看出多分支里走了哪条。Python 侧的 traceback 从 pybind 的 `throw` 开始，由 sglang 的 `logger.exception` 记录。

```cpp
struct MkFrame {
    std::string where;
    std::string detail;
};

inline std::vector<MkFrame> &mk_frames()
{
    thread_local std::vector<MkFrame> frames;
    return frames;
}

inline int mk_fail(int code, const char *file, int line, const std::string &detail)
{
    mk_frames().push_back(
        {std::string(file) + ":" + std::to_string(line), detail});
    PK_ERR("%s:%d ret=%d %s\n", file, line, code, detail.c_str());
    return code;
}

int map_core(uint32_t core)
{
    const int ret = hal_map(core);
    if (ret != 0) {
        return mk_fail(ret, __FILE__, __LINE__,
            "hal_map failed: core=" + std::to_string(core));
    }
    return 0;
}

int prepare_static(State &state)
{
    const int ret = map_core(state.core);
    if (ret != 0) {
        release(state);
        return mk_fail(ret, __FILE__, __LINE__, "prepare_static via map_core");
    }
    return 0;
}

void launch(State &state)
{
    const int ret = prepare_static(state);
    if (ret != 0) {
        std::string text = "megakernel prepare_static failed: ret="
            + std::to_string(ret);
        for (const MkFrame &frame : mk_frames()) {
            text += "\n  at " + frame.where + " " + frame.detail;
        }
        std::runtime_error error(text);
        mk_frames().clear();
        throw error;
    }
}
```

vector 的范围人为定死：

- 初始化：`thread_local` vector 在该主机线程第一次使用时构造为空。不在每次进入 pybind 时 `clear`。
- 写入：每个失败返回点追加一帧。先追加的是内层根因，后追加的是外层分支。
- 清空：外层已经把帧抄进 `std::runtime_error` 之后再 `clear`，然后抛出这个异常对象。成功返回不清。
- 下一次失败接着空 vector 追加。另一条主机线程有自己的 vector。设备核上的 `printf` 不进这份 vector。

不把说明放进返回值。`MkStatus` 会改每一层签名，成功路径也要传 struct。主机侧热路径保持 `return int`。`MK_ERR_RETURN` 继续只返回错误码；要留下这一层的分支信息时，在返回前调用 `mk_fail`。

### 分类处理示例

下面四类是同一条失败从设备调用走到 sglang 的四个位置。每一类都写清谁调用它、失败时它自己做什么、它的调用方接下来拿到什么。

**1. megakernel 内层：只返回错误码，不抛异常。**

这一层直接调用 ACL 或 HAL，例如 `get_register_base_addr_dav3510` 里的 `halResMap`。调用方是上一层的 host 函数，比如准备 static runtime 的 `prepare_static`。HAL 失败时给一个 `int`，不是 C++ 异常。

这一层要做两件事，然后把同一个数字交回去。第一件是 `PK_ERR`，把文件、行号和返回码写进 megakernel 自己的日志。第二件是 `mk_fail`，把「这次为什么失败」追加进当前线程的 vector，再 `return` 这个错误码。成功则 `return 0`，不写 vector。

它不释放别的层申请的资源，也不抛异常。调用方只根据返回值判断要不要继续。如果这里只 `return ret` 而没有 `mk_fail`，外层最后仍能抛出这个数字，但异常文本里没有这一层的原因。

```cpp
// 调用方是 prepare_static。失败时返回 HAL 的错误码，并往线程 vector 追加一帧。
int map_core(uint32_t core)
{
    const int ret = hal_map(core);
    if (ret != 0) {
        return mk_fail(ret, __FILE__, __LINE__,
            "hal_map failed: core=" + std::to_string(core));
    }
    return 0;
}
```

**2. megakernel 资源边界：清理之后仍然返回错误码。**

这一层是 `prepareStaticState`，调用方是 `prepareStaticRevision`。它下面的 `StaticStateBuilder` 会申请设备内存；中途失败时，这些申请不能留着。

今天的写法是内层用 `throw` 裸 `int` 把错误码扔出来，`prepareStaticState` 用 `catch (int ret)` 接住，调用 `releaseStaticState`，然后 `return ret`。`std::exception` 也在这里接住，记一条 `PK_ERR`，再返回一个 ACL 错误码。无论哪种，这一层结束时调用方拿到的仍是 `int`，异常不会继续往 pybind 飞。

接到非 0 之后，这一层同样要 `mk_fail` 一次再返回。这样 vector 里除了内层的根因，还有「是准备 static state 这条分支失败的」。清理本身又失败时，不要把根因那一帧盖掉，只再追加清理这一帧。

```cpp
// 调用方是 prepareStaticRevision。这里负责释放半成品，然后把错误码继续向上 return。
int prepare_static(StaticRuntimeState &state)
{
    try {
        build(state);
        return 0;
    } catch (int ret) {
        release(state);
        return mk_fail(ret, __FILE__, __LINE__, "prepare_static released partial state");
    } catch (const std::exception &error) {
        release(state);
        return mk_fail(ACL_ERROR_INVALID_PARAM, __FILE__, __LINE__, error.what());
    }
}
```

**3. pybind 边界：这里才把错误码变成 Python 异常。**

这一层是 `blade/builder/python/native_bind.cpp` 里的 `launch`。Python 的 `binding.run_target` 通过 pybind 进到这里。它是 C++ 里唯一应该 `throw` 给 Python 的地方。

它不在每次进入时清空 vector。`thread_local` vector 第一次使用时就是空的。它调用第 2 类的 `prepare_static`。返回 0 就正常结束，Python 继续跑这次 forward。返回非 0 时，先把 vector 里已经积好的帧抄进一个 `std::string`，用这份字符串构造 `std::runtime_error`，然后 `clear`，再 `throw` 这个异常对象。顺序不能反：先清空再构造的话，异常里就没有路径了。

pybind11 把 `std::runtime_error` 转成 Python 的 `RuntimeError`。`what()` 里是返回码，以及从内到外的每一帧。这个异常从 `launch` 回到 `run_target`，再回到 SGLang 的前向调用。成功路径不碰 vector。

```cpp
// 由 Python binding.run_target 经 pybind 调用。非 0 时异常离开 C++。
void launch(StaticRuntimeState &state)
{
    const int ret = prepare_static(state);
    if (ret != 0) {
        std::string text = "megakernel prepare_static failed: ret="
            + std::to_string(ret);
        for (const MkFrame &frame : mk_frames()) {
            text += "\n  at " + frame.where + " " + frame.detail;
        }
        std::runtime_error error(text);
        mk_frames().clear();
        throw error;
    }
}
```

**4. 预检和 forward：谁调用、门控怎样生效、异常怎样回到 sglang。**

插件包自己不会调用 `install_megakernels`。调用点在 SGLang 的 `ModelRunner.init_attention_backends`。条件是当前设备是 NPU，并且打开了 `--enable-npu-megakernel` 或环境变量 `SGLANG_ENABLE_NPU_MEGAKERNEL_PLUGIN`。时机是 attention backend 已经建好、KV pool 已经存在，decode graph 还没开始捕获。

```python
# sglang/python/sglang/srt/model_executor/model_runner.py
if self.device == "npu" and (enable_npu_megakernel or SGLANG_ENABLE_NPU_MEGAKERNEL_PLUGIN):
    self.ascend_binding = install_megakernels(self)
```

`install_megakernels` 做三件事，然后返回。它不替换 `Model.forward`。

1. 用当前模型类名查 `plugin.register` 早先登记的路径。`GlmMoeDsaForCausalLM` 对上 `TARGET`，`GlmMoeDsaForCausalLMNextN` 对上 `NEXTN`。角色和这个 runner 是不是 draft worker 不一致，就当作没找到。
2. 调用 `spec.prepare`。这就是门控。`prepare` 逐项检查 graph backend、page、量化、embedding 是否复制等。任何一项不满足就 `return None`，不抛异常。抛异常只留给真正坏掉的情况，例如代码错误。
3. 八个 rank 用 `all_gather_object` 交换结果。有人抛过异常，这里再抛 `RuntimeError`，SGLang 启动失败。有人返回 `None`，函数打一条日志并返回 `None`，服务器继续用原来的模型 forward。大家都成功，才 `binding.build(model)`，把这个 `Binding` 放进 `runner.ascend_binding`。

所以「门控没过」和「预检报错」不是一回事。没过是安静地不安装，请求仍走 SGLang 自己的 GLM forward。报错是某个 rank 的 `prepare` 抛了异常，八个 rank 一起失败退出。

安装成功之后，生效点也在 SGLang，不在插件的 import 里。

- Target：`EagerRunner.execute` 每次前向先看 `model_runner.ascend_binding`。它不是 `None`、角色是 `target`、并且 `target_supported` 对这个 batch 返回真，才调用 `binding.run_target`。否则落到原来的 `model.forward`。一个 batch 太大、不是 greedy、或者带 grammar，就会走原来的 forward，已经安装的 Binding 仍然留在 runner 上，下个 batch 还可以再用。
- NextN：`init_eagle_draft_runtime` 在 draft runner 上读同一个 `ascend_binding`。角色是 `nextn` 时，用 `NpuEagleDraftRuntime` 包住它，后面的 draft extend / decode 调 Binding 上的对应方法。角色不是 `nextn`，就继续用 SGLang 原来的 EAGLE runtime。

forward 期间 Binding 里的 `RuntimeError` 不再被 `install_megakernels` 接住，因为安装已经结束。它沿着 `run_target` 回到 `EagerRunner.execute` 的调用方，由 SGLang 按一次前向失败来记日志和处理。预检阶段的异常则是上面第 3 步收成字符串之后，由 `install_megakernels` 自己抛给启动流程。

```python
# 预检：prepare 返回 None 表示这一项门控没过，不安装。
# prepare 抛异常才是失败，八个 rank 汇总后让启动失败。
binding = spec.prepare(resources, cfg)  # None 或 Binding
if binding is not None:
    binding.build(model)
runner.ascend_binding = binding

# 之后每次 target 前向。没装上，或这个 batch 不支持，就走原来的模型。
binding = getattr(model_runner, "ascend_binding", None)
if binding is not None and binding.role == "target" and binding.target_supported(...):
    return binding.run_target(forward_batch)
return model.forward(...)
```

profile 写入不使用上面的失败路径。它失败时只记日志，不抛，和 `glm5_2.py` 里现有的 best-effort 说明一致。
