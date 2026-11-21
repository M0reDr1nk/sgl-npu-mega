# 当前代码结构与设计

本文只整理仓库里已经写下来的约定和对应源码，不另起一套目标架构。执行契约以 [README.md](../README.md) 为准，入口和模式以 [launch.sh](../launch.sh)、[pyproject.toml](../pyproject.toml) 为准，模块职责以各文件开头的说明为准。

## 目录

以下就是当前仓库的目录，不是目标布局。`3rdparty/megakernel`、`3rdparty/catlass`、`3rdparty/catlass_a5` 是子模块，这里不展开它们内部的树。`operators/ascendc/<op>/` 多数带 `register/op_kernel`，多数也带 `register/op_host`。下面这些算子目录没有 `register/op_host`：`dynamic_mx_quant`、`dynamic_quant_v2`、`gmm`、`grouped_matmul`、`grouped_matmul_w4a8`、`grouped_matmul_w8a8`、`matmul_mxfp8`、`matmul_transpose`。`common/` 和 `operator_common/` 是公共头，不是算子目录。

```
sgl-npu-mega/
├── .gitignore
├── .gitmodules
├── CMakeLists.txt
├── README.md
├── launch.sh
├── pyproject.toml
├── benchmark/
│   └── README.md
├── docs/
│   └── architecture.md
├── tests/
│   ├── test_decode_loop.py
│   ├── test_glm52_handoff.py
│   ├── test_graph_ownership.py
│   ├── test_rank_admission.py
│   └── test_weights.py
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
    │   ├── draft.py
    │   ├── glm52.py
    │   ├── glm52_packed_handoff.py
    │   ├── packed.py
    │   ├── policy.py
    │   └── weights.py
    ├── layers/
    │   ├── __init__.py
    │   ├── activation.py
    │   ├── communicator.py
    │   ├── elementwise.py
    │   ├── glm5_2_attention.py
    │   ├── glm5_2_layer.py
    │   ├── layernorm.py
    │   ├── linear.py
    │   ├── moe.py
    │   └── quant_linear.py
    ├── models/
    │   ├── __init__.py
    │   └── glm52/
    │       ├── __init__.py
    │       ├── adapter.py
    │       ├── glm5_2.py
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

`operators/ascendc/` 当前算子目录：`abs`、`add`、`add_rms_norm`、`all_gather`、`all_reduce`、`arg_max_v2`、`compact_active_experts`、`concat_D`、`cumsum`、`dynamic_mx_quant`、`dynamic_quant_v2`、`equal`、`flash_attention_infer`、`gather_v2`、`gmm`、`grouped_matmul`、`grouped_matmul_w4a8`、`grouped_matmul_w8a8`、`index`、`indexer_rope`、`kv_quant_sparse_flash_attention`、`layer_norm_v4`、`layer_norm_v4_a5`、`mask_embedding`、`masked_fill`、`matmul`、`matmulA5`、`matmulA5_fp8`、`matmulA5_fp8_2d`、`matmulA5_w4a8`、`matmul_mxfp8`、`matmul_rope`、`matmul_transpose`、`moe_combine`、`moe_compute_expert_tokens`、`moe_dispatch`、`moe_finalize_routing_v2`、`moe_gating_topk`、`moe_gating_topk_softmax`、`moe_init_routing`、`moe_init_routing_v3`、`moe_metadata_exchange`、`moe_sort_expertidx_and_token_count`、`moe_token_unpermute`、`quant_lightning_indexer`、`rain_fusion_attention`、`reshape_and_cache_nd`、`rms_norm`、`rms_norm_dynamic_mxfp8`、`rms_norm_rope_scatter`、`rope`、`scatter_update`、`scatter_update_scalar`、`select_v2`、`slice`、`swiglu`、`swiglu_forward`、`swiglu_group_quant`、`zeros_like`。

## 职责

| 路径 | 代码里写明的职责 |
| --- | --- |
| `sgl_npu_mega/plugin.py` | SGLang general-plugin 入口。`register()` 不初始化设备，只登记 spec 路径 |
| `integration/glm52.py` | `TARGET` / `NEXTN` 两个 `MegakernelSpec`，以及 `Binding` |
| `integration/draft.py` | TP 投票前的本地模型和布局检查 |
| `integration/weights.py` | 量化与权重后处理之后，绑定本 rank 的模型 |
| `integration/glm52_packed_handoff.py` | 把 SGLang 持有的 packed MLA/indexer 存储绑到 BlockRT 的 GLM-5.2 ABI |
| `integration/packed.py` | `NextNHandoff`，在 packed handoff 上按 phase 组一次调用 |
| `integration/policy.py` | draft 模式、`blockrt_owns_graphs`、线性配置 |
| `integration/audit.py` | 可选的同步数值诊断，计时时不要开 |
| `models/glm52/adapter.py` | Serving ABI 2。capture 和 replay 留在 GLM runtime 内 |
| `models/glm52/glm5_2_model.py` | GLM-5.2 transformer，对应 vLLM 的 DeepseekV2 模型外壳 |
| `models/glm52/glm5_2_mtp.py` | 多步 MTP proposal。`token_ids` 形状是 `[batch, num_spec_steps]` |
| `layers/glm5_2_layer.py` | decoder layer：MLA、dense MLP、MoE。直接 import `operators.python.grouped_matmul_mxfp8` |
| `layers/glm5_2_attention.py` | 使用 `torch.ops.mk_triton` |
| `operators/__init__.py` | 导入即注册 `torch.ops.mk_triton.*` 和 `torch.ops.mk_ascendc.*` |
| `operators/python/` | 加载 `blockrt_ops.so`，包一层 eager 调用和 DAG capture |
| `operators/triton/` | Triton kernel |
| `operators/ascendc/` | AscendC 注册、tiling、kernel 源码和 `CMakeLists.txt` |

下面这张图是模块依赖，不是 `plugin.register()` 的调用栈。`register()` 只发布路径。

```mermaid
flowchart TB
  plugin[plugin.py]
  spec["integration/glm52.py TARGET and NEXTN"]
  draft[integration/draft.py]
  weights[integration/weights.py]
  handoff[integration/glm52_packed_handoff.py]
  adapter[models/glm52/adapter.py]
  model[models/glm52/glm5_2_model.py]
  mtp[models/glm52/glm5_2_mtp.py]
  layer[layers/glm5_2_layer.py]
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

[pyproject.toml](../pyproject.toml) 把 `sglang.srt.plugins` 组里的 `npu_megakernel` 指到 `sgl_npu_mega.plugin:register`。`register()` 只发布两条路径：

| 架构 | 对象 |
| --- | --- |
| `GlmMoeDsaForCausalLM` | `sgl_npu_mega.integration.glm52:TARGET` |
| `GlmMoeDsaForCausalLMNextN` | `sgl_npu_mega.integration.glm52:NEXTN` |

README 写明：这些路径只在插件启用、且权重处理和 KV 分配完成之后才解析。解析前有一次 TP 范围的 preflight。

README 的执行契约和代码的对应关系：

- `integration` 检查模型、布局、slot 和采样，再绑定宿主已经加载的权重与 KV。分配器、请求生命周期、dispatch stream、采样、verify 和 bonus token 留在 SGLang。
- `models/glm52` 和 `layers` 用 `operators` 实现 GLM 与 NextN。图的 capture、cache、replay 走 BlockRT。算子注册链进 `blockrt_ops.so`，和 runtime 用同一份 registry。
- NextN 绑定做本地资格判断和默认 decode/extend 执行。SGLang 的 EAGLE runtime 拥有 TP 投票、PD readiness、verify 交接、选中的 hidden，以及单消费者链。执行器拿到当前物理 slot 和选中行，准备一次 packed handoff，再调用一次 GLM runner。
- `models/glm52/adapter.py` 要求 NextN 使用 MK 的单层 IndexShare，并且 suffix 的 step 0 必须有本地 indexer。

```mermaid
sequenceDiagram
  participant SG as SGLang
  participant Reg as plugin.register
  participant Bind as integration.glm52.Binding
  participant W as integration.weights
  participant H as packed handoff
  participant Run as models.glm52
  SG->>Reg: enable npu_megakernel
  Reg-->>SG: TARGET and NEXTN paths
  Note over SG: weights and KV allocation
  SG->>Bind: resolve spec
  Bind->>W: bind rank-local weights
  Bind->>H: bind packed MLA and indexer storage
  Bind->>Run: one GLM runner call
  Run-->>SG: logits and hidden copies
```

## 启动模式

[launch.sh](../launch.sh) 接受 `off`、`off_target`、`target`、`native`、`decode_loop`、`fused_extend`。除 `target` 和 `off_target` 外都会带 NextN speculative 参数，默认 `STEPS=7`。插件模式要求已设置 `MEGA_KERNEL_HOME`。脚本把 prefill 和 decode 的 graph backend 都设为 `disabled`，并打开 embed replication。

README 对后三种插件模式的定义：

| 模式 | README 中的含义 |
| --- | --- |
| `native` | MK target，host NextN |
| `decode_loop` | MK target，独立 extend，再一次 MK draft decode |
| `fused_extend` | 可选的 colocated extend 与后缀融合 |

`integration/policy.py` 里，未设置 `SGLANG_ASCEND_DRAFT_MODE` 时默认是 `decode_loop`。`MK_FUSED_DRAFT=0/1` 会分别映射成 `decode_loop` / `fused_extend`，与显式模式冲突则报错。

`decode_loop` 在 README 中的数据约定：独立 extend 返回 global top-1 seed 和 hidden state；一次图调用把 seed 写入第 0 列，并算出其余 N−1 个 global top-1 token，返回全部 N 列。宿主在下一次 replay 前拷贝结果。N=7 时，verify 消费包括 root 在内的 8 行。每步写入宿主给出的物理 slot；第一步本地计算 index，后续步在 IndexShare 下复用。

`fused_extend` 在 README 中的数据约定：A=3 时从 8 行 extend 里取第 2 行，后面 6 个 query 各一行。准入检查整个未来写范围是否还在请求当前分配内。下一轮 draft 只消费已经发布的那条链一次。

共同的布局约束也来自 README：indexer 和 MLA pool 都是每页 128 个 token slot，图的 block table 有 128 列 page。每层 MLA、index-K、scale 与 SGLang 共享存储。grammar、logprobs、非 greedy 输入、不兼容布局、被翻译过的 slot 会拒绝准入。不支持的 batch 走宿主实现。`SGLANG_ASCEND_AUDIT_DIR` 打开按 rank 的存储和元数据快照。

`policy.blockrt_owns_graphs` 只在 prefill 与 decode 的 backend 都是 `disabled` 时返回真。README 要求保留这道门，直到替代 backend 能在写入前选定 bucket，并自己做 capture 和 replay。`launch.sh` 把这两个 backend 都设成 `disabled`。

`integration/policy.py` 的 `linear_config` 要求没有设置 `disable_overlap_schedule`。`integration/glm52.py` 的 `prepare()` 在 `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` 为真时直接返回 `None`，不绑定。`launch.sh` 把这个变量设为 `0`，同时没有传 `--disable-overlap-schedule`。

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

`.gitmodules` 里 megakernel 跟踪分支 `for-sgl-npu-mega`。该分支的 runtime 不再带 `examples/`，callback 在 `blade/callbacks`。本仓算子 CMake 的 include 使用这个路径。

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

`tests/` 现有用例：

| 文件 | 测试 |
| --- | --- |
| `test_decode_loop.py` | `TestDecode.test_one_call_returns_seed_and_suffix`。在 CPU 上跑真实的 recurrent proposer |
| `test_glm52_handoff.py` | `test_cross_page_and_reuse`、`test_extend_and_suffix_physical_metadata`、`test_sampling_admission` |
| `test_graph_ownership.py` | `test_cache_eviction_releases_side_state`、`test_graph_staging_preserves_kv_and_refreshes_slots`、`test_prewarm_update_copies_inputs_and_rejects_pool_move` |
| `test_rank_admission.py` | `RankAdmission.test_tp_vote` |
| `test_weights.py` | `TestWeights.test_live_and_released_kv_b` |

`benchmark/README.md` 只写了 “Benchmarks for operators and end-to-end runs.”，目录里没有脚本。

## 待决策的偏离

这些是 README 和当前代码对不上的地方。原文没有改，也没有替代码选一种说法。

1. **Runtime 的安装名有三套。** README 安装节编译本仓，再 `pip install` `3rdparty/megakernel`。该目录的 `setup.py` 名称是 `blockrt`，版本 `0.1.0`。`pyproject.toml` 依赖的是 `blockrt-runtime==0.3.0`。`operators/python/__init__.py` 找不到 `blockrt_ops.so` 时，仍要求用 `BLOCKRT_PROVIDER_ROOT` 去编 blockrt-runtime。根 `CMakeLists.txt` 不读 `BLOCKRT_PROVIDER_ROOT`。README 执行契约末尾仍写 “The separately installed BlockRT runtime supplies graph execution”。
2. **“scheduling overlap” 和 plan stream 不是同一个开关。** README 写 launcher keeps scheduling overlap enabled。`launch.sh` 把 `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` 设为 `0`。`prepare()` 在该变量为真时不绑定插件。若按 README 这句话打开 plan stream，当前代码不会装上 Binding。
3. **kernel 对象路径仍是旧目录。** 源码在 `sgl_npu_mega/operators/ascendc/`。`operators/ascendc/CMakeLists.txt` 仍安装到 `output/examples/operators/<op>/<op>.o`。megakernel 的 `kernel_object_path` 也按 `MEGA_KERNEL_HOME/examples/operators/<op>/<op>.o` 查找。
4. **日志格式和 README 的检查命令不一致。** README 写检查 `dispatch=decode_loop` 和 `dispatch=target_verify`。`Binding.hit` 打出的是 `Ascend MK dispatch=%s`，取值包括 `target_verify`、`target_decode`、`host_verify`、`host_decode`、`decode_loop`、`fused_extend`。

README 里已经写明、代码也照做、只是还没做完的，不算偏离：`blockrt_owns_graphs` 只接受 disabled graph backend；PD decode 要先在硬件上验证 host transfer。

## 日志与异常

目标是让 `sgl-npu-mega` 和 megakernel 的日志、调用栈进入 sglang 已经配置的日志，并把执行失败交回 sglang 现有的异常路径。不在这两个仓里另建一套日志收集进程。

### 当前路径

sglang 在 `sglang.srt.utils.log_utils.configure_logger` 里对根 logger 做 `logging.basicConfig(..., force=True)`，级别来自 `server_args.log_level`。没有单独挂 handler 的 logger 会冒泡到这个根 logger。

三条现有出口：

| 位置 | 现在怎么做 | 到不到 sglang |
| --- | --- | --- |
| `sglang.srt.kernel_plugins.npu.binding.install_megakernels` | `find_spec` / `prepare` 的异常收成 `类型: 消息`，TP 上 `all_gather_object` 后，任一 rank 失败就 `raise RuntimeError` | 异常能回到 sglang。原始 traceback 被丢掉 |
| `sgl_npu_mega.integration.glm52` 的 `Binding.hit` | `logger = logging.getLogger(__name__)`，打 `Ascend MK dispatch=...` | 能进根 logger，只要 import 时没有改根配置 |
| `megakernel/python/blockrt/__init__.py` 的 `init_logging` | import 时 `logging.basicConfig(level=DEBUG)` | 若发生在 `configure_logger` 之前，会先占住根 logger；sglang 随后用 `force=True` 覆盖。发生在之后则 `basicConfig` 看到已有 handler，不再改格式 |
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

Python 日志继续用 `logging.getLogger(__name__)`，名字保持 `sgl_npu_mega.*`、`megakernel.*`、`blockrt.*`。这两个仓不调用 `logging.basicConfig`，不给自己的 logger 加 handler，也不改根级别。这样记录格式、级别和输出文件都由 sglang 的 `configure_logger` 决定。`blockrt.init_logging` 里的 `basicConfig` 需要从 import 路径去掉，否则它仍然会抢在 sglang 配置之前改根 logger。

需要记调用栈时用 `logger.exception`。它打在当前 logger 上，经过冒泡进入 sglang 的根 handler，traceback 在日志里。

异常按边界区分，不在插件里换成另一种框架错误：

- 预检：`install_megakernels` 继续负责 TP 汇总和向 sglang 抛 `RuntimeError`。各 rank 在收成字符串之前先 `logger.exception`，并把 `traceback.format_exc()` 放进 gather 的 error 字段。sglang 收到的 `RuntimeError` 里就有原始类型、消息和栈，同时本 rank 的 sglang 日志里也有一份。
- forward / replay：`sgl_npu_mega` 和 megakernel 的 Python 不捕获执行异常。让它回到 SGLang 的模型调用方，由 sglang 记日志并走它自己的失败处理。
- C++ 保持现在的分层，不把内层改成抛异常。设备调用和 runtime 内部函数继续 `return` ACL / runtime 错误码，并用 `mk_err` 写下文件、行号和返回码。需要释放资源的外层，像 `prepareStaticState` 那样接住错误、清理，再把同一个 `int` 返回出去。跨进 Python 的 pybind 函数是唯一抛 `std::runtime_error` 的地方：它判断返回码，非 0 才抛，消息里带返回码。pybind11 会把它变成 Python 异常。`throw` 裸整数不再穿过 pybind。
- profile 文件写入维持现在的约定：失败不抛，避免诊断把请求打成失败。这条要继续写在函数说明里，不推广到执行路径。

不在 megakernel 里注册一套新的日志回调。Python 侧已经能冒泡。C++ 的请求失败只在 pybind 边界变成异常，栈由该边界上的 Python `logger.exception` 或 sglang 未捕获异常日志补上。`mk_err` 仍写 megakernel 自己的日志文件或 stderr，供对照返回码；它不代替交给 sglang 的异常。设备上的 `printf` 仍只用于单算子调试。

### 内部错误怎么抛出去

内层不抛。错误码沿 C++ 调用栈逐层 `return`，中间任何一层丢掉返回值，外面就看不到这次失败。抛异常只发生一次：pybind 里判断这个 `int`，非 0 才 `throw std::runtime_error`。pybind11 把它转成 Python 的 `RuntimeError`，sglang 才能 `except`。

当前已有的一条实链是：`requireStaticSuccess` 抛裸 `int`，`prepareStaticState` 接住后 `return ret`，`prepareStaticRevision` 把这个返回值继续返回。`blade/builder/python/native_bind.cpp` 的 `launch` 调用 `launchStatic`，`if (result)` 时抛 `std::runtime_error("Native static launch failed: " + result)`。内部数字是在这里离开 C++ 的。

中间层的义务只有一句：收到非 0 就返回同一个码，不要改成 `return 0`，也不要在这一层抛裸 `int`。

```cpp
int map_core(uint32_t core)          // 内层
{
    const int ret = hal_map(core);
    if (ret != 0) {
        mk_err("hal_map failed: core=%u ret=%d\n", core, ret);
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

`mk_err` 和 `MK_ERR_RETURN` 已经把文件、行号、返回码写进 megakernel 日志，但 pybind 抛出的 `Native static launch failed: <ret>` 里没有这段说明。不要为此做一套回调钩子，也不要回头去读 `g_logfp` 或 stderr。那是一条持续追加的日志流，外层无法知道哪一段属于这一次失败。

失败时在写日志的同一处，向线程上的 `std::vector` 追加一帧，然后再 `return` 错误码。数字沿返回值穿出去，说明沿这个 vector 穿出去。vector 不是日志 buffer：一次 pybind 调用一份，按返回顺序从内到外追加。第 0 帧是根因，后面的帧是这条失败经过了哪个分支。外层把整段拼进 `what()`，然后清空。日志本身仍由 `mk_err` 照常写出。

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
    mk_err("%s:%d ret=%d %s\n", file, line, code, detail.c_str());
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

同一条链上的四层职责不同。内层返回错误码，资源边界负责清理并继续返回错误码，语言边界负责抛异常。

**1. megakernel 内层：返回数字，不抛。** 和 `get_register_base_addr_dav3510` 一样，ACL / HAL 的返回值原样往上传，同时用 `mk_err` 留下位置。

```cpp
int map_core(uint32_t core, int raw)
{
    if (raw != 0) {
        mk_err("halResMap failed: core=%u ret=%d\n", core, raw);
        return raw;
    }
    return 0;
}
```

**2. megakernel 资源边界：判断数字或接住内部异常，清理后仍返回数字。** `prepareStaticState` 今天会 `catch (int ret)` 再 `return ret`。内部如果还需要 `throw`，只允许抛 `std::exception`，由这一层转回错误码，不要把裸 `int` 继续抛出这一层。

```cpp
int prepare_static(StaticRuntimeState &state)
{
    try {
        build(state);
        return 0;
    } catch (const std::exception &error) {
        release(state);
        mk_err("Static prepare: %s\n", error.what());
        return ACL_ERROR_INVALID_PARAM;
    }
}
```

**3. pybind 边界：判断返回码后抛异常。** 这是 megakernel 进入 Python 的唯一抛点。抛出前把 `mk_frames()` 里从内到外的帧拼进消息，然后清空。sglang 的日志和上层 `except` 看到的是返回码加上这条传播路径。

```cpp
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

**4. sgl-npu-mega / sglang：Python 不再把执行失败收成错误码。** 插件日志用 sglang 已经配置的根 logger。预检是 sglang 侧的汇总边界，先记完整栈，再把栈放进抛回 sglang 的 `RuntimeError`。forward 不捕获。

```python
import logging
import traceback

logger = logging.getLogger(__name__)

def install_megakernels(runner):
    error = None
    try:
        binding = spec.prepare(resources, cfg)
    except Exception:
        logger.exception("NPU megakernel prepare failed")
        error = traceback.format_exc()
    # TP all_gather 之后，任一 rank 的 error 非空：
    if error:
        raise RuntimeError(f"NPU megakernel preflight failed:\n{error}")

def forward(binding, batch):
    # 不捕获。pybind 抛出的 RuntimeError 直接回到 sglang。
    return binding.run_target(batch)
```

profile 写入不使用第 4 类。它失败时只记日志，不抛，和 `glm5_2.py` 里现有的 best-effort 说明一致。
