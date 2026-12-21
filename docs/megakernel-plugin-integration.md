# Ascend MegaKernel Plugin Integration with SGLang

This document describes the current design of the `sgl-npu-mega` plugin integration with SGLang. It covers layered ownership, the host contract, lifecycle, graph execution and routing, data ownership, operator and model extension, and configuration and delivery boundaries.

The body follows a “design decision → execution flow → implementation mapping” structure. Code paths locate design contracts and implementation entry points without expanding into line-by-line analysis. See the [README](../README.md) for installation and launch commands, [Environment Variables](envs_list.md) for the complete variable inventory, and [Graph Backend Design](graph_backend_mixed_graph.md) for graph capture and mixed-graph details. The authoritative host-side general contracts are SGLang's `kernels/plugin_kernels/README.md` and `plugin_kernels/npu/README.md`; BladeRT's internal design is documented in the `Blade-private` repository.

## 1. Design Goals and Delivery Baseline

### 1.1 Design Goals

The plugin integration is designed around the following goals:

- **Explicit integration**: Discover the provider through SGLang's generic plugin entry point, with the host invoking the plugin at well-defined lifecycle points.
- **Resident native path**: Retain the host NPU graph for every captured shape; MegaKernel takes over only execution paths that satisfy admission requirements.
- **Separation of single-graph and multi-graph responsibilities**: BladeRT provides single-graph construction and execution, while the plugin backend owns the cross-shape graph collection and its lifecycle.
- **Zero-copy data**: The host continues to own model weights and the KV pool; the plugin creates runtime views and validates addresses and layouts.
- **Layered models and shared mechanisms**: Model semantics, host adaptation, generic operators, and the device runtime evolve independently.
- **Consistent distributed behavior**: Installation, capture publication, and replay paths that require voting remain consistent across TP ranks, with fail-fast behavior for abnormal states.

### 1.2 Three-Repository Delivery Baseline

| Repository | Deliverable | Design responsibility | Current baseline |
| --- | --- | --- | --- |
| `sglang` | Host framework and NPU plugin contract | Scheduling, KV pool, graph runner, plugin discovery, installation pre-checks, native graphs, and Draft lifecycle | Use the NPU contract branch from [sgl-project/sglang#51708](https://github.com/sgl-project/sglang/pull/51708), with periodic merges from upstream `main` |
| `Blade-private` | `bladert` wheel | Graph IR, single-graph capture and execution, Session, native sub-function compilation, compilation cache, device scheduling, and AICPU payload | Python package `bladert`, version `0.3.2` |
| `sgl-npu-mega` | `sgl-npu-mega` wheel | L2 host adaptation, L3 models and generic layers, operator contracts, and hand-written operator payloads | Version `0.3.2`, depending on `bladert==0.3.2.*` |

The NPU host contract and call sites are delivered with the sglang NPU contract branch ([sgl-project/sglang#51708](https://github.com/sgl-project/sglang/pull/51708)). This branch is the deployment baseline and contains `plugin_kernels/npu/spec.py`, `srt/kernel_plugins/npu/`, and the Target, Draft, and graph backend consumers.

`bladert==0.3.2.*` matches both the `0.3.2` release and `0.3.2.devYYYYMMDD` dated development releases. All three repositories use the same Python interpreter and CANN installation.

### 1.3 Layering Criteria

Dependency type determines logical ownership:

1. Logic that depends on SGLang types or lifecycle belongs to L1/L2.
2. Logic containing model semantics such as layer count, head count, packed layout, or fusion order belongs to L3 `models/`; layers and operators reused across models belong to L3 `layers/` and `operators/`.
3. Execution primitives such as graph capture, Session, compilation cache, and device scheduling belong to L4; collective operator implementations remain in the plugin operator layer.

## 2. Overall Architecture and Ownership

### 2.1 Four-Layer Responsibilities

| Layer | Delivery location | Owned design and state | Responsibility boundary | Primary implementation |
| --- | --- | --- | --- | --- |
| **L1 Host** | `sglang` | Buckets, warmup, NPU graphs in `_graphs`, plugin installation and TP pre-checks, Target/Draft lifecycle, and capture hooks | Does not implement MegaKernel model semantics or Session internals | `kernels/plugin_kernels/npu/spec.py`, `srt/kernel_plugins/npu/`, `model_runner.py`, `runner_backend/utils.py`, `speculative/eagle_megakernel.py` |
| **L2 Integration** | `sgl_npu_mega/integration/` | Installation and hot-path admission, `Binding`, `MegaGraphBackend`, cross-shape graph collections, TP voting, tensor binding, and profile/PD/Draft hooks | Does not define a specific model's `ForwardBatchInfo`, weight layout, or fusion scheme | `binding.py`, `graph_backend.py`, `draft.py`, `policy.py`, `routing.py` |
| **L3 Model** | `sgl_npu_mega/models/<arch>/` | Model admission, weight and KV views, batch-to-runtime input conversion, single-graph capture and replay ABI, and Target/NextN fusion | Does not own cross-shape graph collections or generic installation and voting skeletons | `models/glm52/` |
| **L3 Generic** | `layers/`, `operators/`, `parallel.py` | Cross-model layers, Native/AscendC/collective operators, parallel coordinates, and expert partitioning | Does not depend on SGLang host objects or single-model semantics | `layers/*.py`, `operators/{native,ascendc,collectives}/` |
| **L4 Runtime** | `bladert` wheel | `MegaCapture`, `GraphUnit`, Session, dependency graphs, compilation cache, static/dynamic scheduling, and single-graph `update`/`replay` | Does not own host batches, shape keys, multi-graph containers, or model semantics | `bladert/graph/{capture,compile,ops,cache,native}` |

L4 is a runtime foundation reusable across frameworks. L3 generic layers and operators can be reused with model adaptation layers; L1/L2 carry SGLang types and timing. The plugin path does not use BladeRT `ModelCache` to store serving graphs; `MegaGraphBackend` is the sole owner of cross-shape graphs.

### 2.2 Core Design Choices

**Explicit host invocation.** The host calls `npu_binding.graph_backend()` on the NPU branch to obtain the graph backend. The plugin does not replace the platform factory or modify the global behavior of `resolve_decode_backend`, so integration is scoped to admitted binding and runner instances.

**Coexistence of native graphs and MK Sessions.** `MegaGraphBackend` extends `NPUCudaGraphBackend` and holds both native graphs and MK Sessions. Target and fused Draft use `_sessions`, short-context variants use `_short_sessions`, and stepwise Draft uses `_step_sessions`. Each forward selects exactly one execution artifact.

**Separation of expected fallback and abnormal failure.** Unsupported configurations or layouts produce `Decline` and return to the native path. Installation exceptions, inconsistent TP signatures, address drift, and `unit.update`/`unit.replay` exceptions propagate directly, preventing ranks from entering different execution states.

**Orthogonal Draft execution and fusion.** `SGLANG_NPU_MK_DRAFT_DECODE` determines whether MK executes Draft, while `SGLANG_NPU_FUSE_DRAFT_DECODE` determines whether recurrent steps use whole-round fusion or step-by-step replay. The two modes share the graph backend and model bridge but have different sampling boundaries.

**TP consistency selected by data source.** Capture and publication are always collective decisions. Replay selects `replicated`, `auto`, or `always` according to whether inputs are replicated across ranks. PD decode forces per-step voting, while transport and the suffix protocol continue to reuse host capabilities.

### 2.3 Package Structure and Dependency Guards

```text
sgl_npu_mega/
├── __init__.py                 # Generic plugin entry point register()
├── paths.py                    # AscendC payload resolution and BladeRT configuration injection
├── parallel.py                 # Parallel coordinates and expert partitioning
├── integration/                # L2: host contract, graph backend, routing, gates, and shared hooks
├── layers/                     # L3 generic: communicator / layernorm / linear / moe / quant_linear
├── operators/
│   ├── native/                 # TiledOperator contracts for CANN Native operators
│   ├── ascendc/                # Hand-written AscendC contracts, sources, and payload loading
│   └── collectives/            # Collective operators
└── models/glm52/               # L3 model: GLM-5.3/5.2 Target and NextN
```

Dependencies remain unidirectional: `integration/` does not import `models/`, `layers/` does not depend back on `models/` or `integration/`, and `operators/` does not depend back on higher layers. `routing.py` retains only lightweight dependencies, while `binding.py` moves Draft and graph backend imports into function bodies to avoid circular dependencies.

The implementation guard is `tests/unit/test_layer_boundaries.py`. `tests/unit/test_arg_gate.py` further ensures that the supported-model table, spec constraints, and registered architectures use the same definitions.

## 3. L1 ↔ L2 Host Contract

### 3.1 Registration and Lazy-Loading Design

The plugin registers as `npu_megakernel` through the `sglang.srt.plugins` entry point. When `SGLANG_PLUGINS` sets a whitelist, it must include this name.

`register()` only publishes architecture-to-`module:attr` string mappings and installs the profile-follow and argument-parsing hooks. Model imports, BladeRT initialization, and device resource allocation are deferred until the host looks up a spec by architecture. The supported-model table provides both spec paths and `ModelConstraints`, so registration, argument warnings, and formal admission share one source of truth.

Two providers are currently published:

| Architecture | Spec | Role |
| --- | --- | --- |
| `GlmMoeDsaForCausalLM` | `sgl_npu_mega.models.glm52.spec:TARGET` | Target |
| `GlmMoeDsaForCausalLMNextN` | `sgl_npu_mega.models.glm52.spec:NEXTN` | NextN |

Implementation: `pyproject.toml`, `sgl_npu_mega/__init__.py`, `integration/supported_models.py`, and `models/glm52/spec.py`.

### 3.2 Contract Type Design

| Type | Contract members | Design semantics |
| --- | --- | --- |
| `PreparationView` | `model`, `token_to_kv_pool`, `physical_slots` | Provides the model, KV pool, and request-slot type to `prepare`; physical slots are a prerequisite for MK address binding |
| `Decline` | `reason`, `expected=False` | Represents expected or unexpected admission refusal; the host logs `expected=True` at info level and other refusals as warnings |
| `MegakernelSpec` | `role`, `prepare` | Declares the Target/NextN role and admission function; the registry stores only lazy import paths |
| `NpuBinding` | `role`, `draft_mode`, `build()`, `graph_backend()` | Exposes build and graph backend capabilities to the host after successful installation |

The argument gate and `prepare` both read SGLang's resolved configuration. The host compares `Binding.draft_mode` across TP ranks during preflight. Without speculative decoding, Target uses the string `"none"` and skips Draft environment variables. With speculation enabled, Target and NextN use the same `"fused"` or `"stepwise"` mode.

The host contract is implemented in `sglang/python/sglang/kernels/plugin_kernels/npu/spec.py`; the plugin implementation is in `integration/binding.py`.

### 3.3 Installation and TP Pre-check Design

Installation occurs after weights and the KV pool are ready and before graph capture. The host performs the cross-rank pre-check, while the plugin's `prepare` performs only rank-local, pure admission computation and does not initiate TP collectives.

The installation sequence is:

1. The host checks for an NPU device and `--enable-npu-megakernel`.
2. It looks up the spec by model architecture and validates the spec role against `runner.is_draft_worker`.
3. It calls `spec.prepare(PreparationView(...), resolved_view(...))`, which runs the common configuration gate followed by the model's `accept`.
4. It aggregates each rank's architecture, role, mode, speculative step count, draft token count, refusal, and error.
5. Any rank exception or signature mismatch terminates startup; any rank refusal leaves all ranks on the native path; after all ranks pass, the host calls `Binding.build(model)`.

The contract has four invariants: `prepare` contains no TP collective; refusal uses a `Decline` return value; bare `None` is treated as an unexpected refusal and logged as a warning; and ranks must not select different roles, modes, or speculative shapes.

The host entry points are `ModelRunner._init_post_memory_pool_components` and `srt/kernel_plugins/npu/{__init__,binding}.py`. The plugin implements admission in `integration/binding.py`, `integration/policy.py`, and `models/glm52/spec.py`.

### 3.4 Host Consumer Design

| Consumer | Host invocation | Plugin return | Design purpose |
| --- | --- | --- | --- |
| Build | `npu_binding.build(model)` | `None` | Builds and saves the runtime inside `Binding`, completes zero-copy weight handoff, and verifies that host storage has not moved or been released |
| Decode/Draft graph backend | `npu_binding.graph_backend(runner, enable_memory_saver)` | `MegaGraphBackend` or `None` | Takes over graph capture and replay on matching Decode/EAGLE runners; `None` selects the host backend |
| Draft runtime | `npu_binding.draft_runtime(worker)` | `NpuEagleDraftRuntime` | Integrates MK Draft selection into the existing EAGLE lifecycle |
| Target capture batch | `capture_head_hooks` | Temporary batch observation hook | Obtains the real `ForwardBatch` during host capture |
| NextN capture batch | `capture_tail_hooks` | Temporary batch observation hook | Obtains the real `ForwardBatch` after Draft capture completes |

`hit`, `target_route`, and dispatch statistics are internal to the plugin. Implementation: host `runner_backend/utils.py` and `speculative/eagle_megakernel.py`; plugin `integration/binding.py`, `integration/graph_backend.py`, and `integration/draft.py`.

## 4. Lifecycle Design

### 4.1 End-to-End Sequence

| Phase | Host responsibility | Plugin responsibility | Result |
| --- | --- | --- | --- |
| Plugin loading | Scan entry points and apply the whitelist | Register spec paths, profile-follow, and argument-parsing hooks | No model import or NPU initialization |
| Argument parsing | Complete `ServerArgs` parsing | Report unsupported configurations early for matching architectures | Warnings do not block startup |
| Installation and build | Look up specs, perform TP pre-checks, and call `build` | Admit configurations and models, build the runtime, and validate weights | All ranks install or all retain the native path |
| Graph backend creation | Create Decode/Draft graph runners | Return `MegaGraphBackend` and install the Draft runtime as needed | Bind the graph backend to the binding lifecycle |
| Graph capture | Drive warmup and native capture by bucket | Observe real batches, record MK Sessions, prewarm, and publish collectively | Native graphs are always retained; Sessions are published by shape |
| Replay | Provide shape keys and live batches | Route to MK or native graphs, update inputs, and copy outputs | Each forward executes exactly one graph |
| Cleanup | Destroy graph runners | Close all Sessions, clear output buffers, and call parent cleanup | Release resources with the backend |

### 4.2 Argument Warnings and Formal Admission

The argument-parsing gate handles only configurations that use NPU, explicitly enable MegaKernel, and have an architecture in the supported-model table. It reuses `serving_config_failures` and warns once per process for each distinct set of reasons. Missing host hooks or an unreadable configuration view only produce logs; formal admission still runs in `prepare`.

Expected unsupported configurations produce warnings and `Decline`. With speculative decoding enabled, deprecated switches `MK_FUSED_DRAFT` and `SGLANG_ASCEND_DRAFT_MODE`, invalid Boolean values, and the contradictory combination `FUSE=1` with `DRAFT=0` are configuration errors that raise `ValueError` directly.

Implementation: `integration/arg_gate.py`, `integration/policy.py`, and `integration/binding.py`.

### 4.3 Build and Runtime Handoff

The build phase runs only after all ranks install successfully. The plugin first validates that vote modes and PD states match across ranks, then creates the Target or NextN runtime. Weight handoff follows the ownership constraints in Section 6. Host parameter storage is snapshotted before and after the build; any address or byte-count change terminates installation.

Implementation: `integration/binding.py`, `integration/routing.py`, `models/glm52/build.py`, and `models/glm52/adapter.py`.

### 4.4 Capture, Prewarm, and Publication

The host's `capture_native()` runs exactly once per shape and produces `_graphs[shape_key]`. When the host does not provide `capture_inputs`, the plugin temporarily uses the Target head hook or NextN tail hook to obtain the real capture batch, removing the hook after capture.

MK capture follows this sequence:

1. Compute the local route from the real batch and obtain the collective route through a MIN vote.
2. For any route other than HOST, have the model bridge prepare isolated capture inputs and temporary KV.
3. Record a single-segment MK Session with `open_native_capture()`; for short-context Target, record the short graph before the generic graph to reuse the workspace.
4. Use `all_admit` to confirm collectively that every rank has produced a usable Session. If any rank has not, all ranks abandon the MK Session for that shape.
5. After collective confirmation, run `warmup_static()` in static scheduling mode, then prewarm real replay and serving staging according to configuration.
6. Save the Session after prewarm; when recapturing the same shape, close the old Session before storing the new instance.

A refused capture, multi-segment graph, or unsupported Native capture discards only the corresponding MK Session; the host NPU graph remains available. Implementation: `integration/graph_backend.py`, `integration/policy.py`, and `models/glm52/sglang_bridge.py`.

## 5. Execution Paths and Routing Design

### 5.1 Graph Artifacts and Target Routing

| Artifact | Storage location | Execution path served |
| --- | --- | --- |
| Host NPU graph | Parent `_graphs[shape_key]` | All captured batches that do not select MK, including fallback after MK capture failure |
| Generic MK Session | `_sessions[shape_key]` | Admitted Target decode/verify and fused Draft |
| Short-context Session | `_short_sessions[shape_key]` | Verify or fused Draft satisfying the model's short-context conditions |
| Single-step Draft Session | `_step_sessions[shape_key]` | One recurrent step of stepwise Draft |

Target routing has three states:

- **HOST**: The forward mode is not decode/target verify, a matching Session is missing, `input_embeds` is used, plain greedy is not satisfied outside capture, the batch is empty, KV write-slot width is incompatible, the model layout is unsupported, or the context window is exceeded.
- **GENERIC**: No HOST condition holds, and the actual batch size exactly matches the capture bucket.
- **SHORT**: GENERIC is satisfied, a short-context Session exists, and the model bridge's short-context check passes. GLM Verify requires `rows == bs * (steps + 1)` and, during replay, also requires `max(seq_lens) + steps + 1 <= index_topk`.

Capture does not check greedy sampling because the capture batch lacks complete `sampling_info`; replay recomputes the route. The parent's `can_run()` continues to use native `_graphs`, so a HOST route still replays the native graph within the same backend.

Implementation: `integration/binding.py`, `integration/graph_backend.py`, `integration/policy.py`, and `models/glm52/sglang_bridge.py`.

### 5.2 TP Routing and Voting

Route enumeration is ordered `HOST < GENERIC < SHORT`. `agree_target_route` performs a MIN `all_reduce` on `tp_group.cpu_group`, and `all_admit` uses the same primitive to express collective admission. Before the build, `all_gather_object` separately validates consistent vote modes and PD states.

| Mode | Replay strategy | Prerequisite |
| --- | --- | --- |
| `replicated` | Use the local route without per-step voting | Default outside PD; scheduler batches and published graph sets are replicated across TP ranks |
| `auto` | Skip voting only when the HOST conclusion derives entirely from replicated inputs | Voting remains necessary when local shape, handoff, or other conditions may diverge |
| `always` | Vote on every step | Forced for PD decode, ignoring the environment variable |

Skipping a vote requires a bidirectional invariant: the decision inputs are identical on all ranks, and `replicated_*_decline=True` necessarily makes the local route HOST or leaves no usable graph. Any new admission condition that may hold on only some ranks must enter the `auto`/`always` voting path. Model hooks must not add collectives inside rank-local branches.

Implementation: `integration/routing.py`, `integration/binding.py`, `integration/draft.py`, and `integration/graph_backend.py`.

### 5.3 Fused Draft

Fused mode records recurrent steps as one suffix Session, with MK performing the entire recurrence and sampling round while native Verify continues to handle candidate acceptance. This mode requires plain greedy, `hot_token_id is None`, valid seeds, matching write slots and context windows, and an actual batch size equal to the capture shape.

`NpuEagleDraftRuntime.begin_draft_round()` performs admission, shape-key computation, and Session selection before each round. The shape key consists of actual batch size, sampling variant, and attention variant; generic long-context graphs must also match the seed-topk contract captured with the graph. The selected backend, shape key, and Session are passed together to `MegaGraphBackend.replay()` for a final check and replay, returning candidate tokens shaped `(bs, steps)` and the structures required by native Verify.

Short-context Draft uses `_short_sessions`. When long-context Draft reuses the first-step QLI, `fixed_prefix` preserves the visible length of first-step KV. PD decode additionally requires the Draft KV handoff generation of every request in the current round to be verified.

Implementation: `integration/draft.py`, `integration/graph_backend.py`, `integration/pd_decode.py`, `models/glm52/adapter.py`, and `models/glm52/sglang_bridge.py`.

### 5.4 Stepwise Draft

Stepwise mode retains the host Draft loop and complete sampler, replacing only selected single-step forwards with MK Session replay. Each round first uses `_prepare_stepwise()` to check decode mode, non-capture state, context window, model layout, and actual batch size, then selects a single-step Session according to the vote mode.

PD decode additionally requires the number of requests in the round to equal the batch size and every request's `npu_draft_kv_generation` to match the current handoff generation. A missing or stale generation prevents Session selection on that rank, and the result enters the existing `all_admit` collective admission.

On a hit, instance-level dispatch wraps `draft_forward` and `draft_runner.forward` only for that batch. Each step uses `execute_draft_step()` to obtain recurrent hidden states and passes them to the host logits processor and sampler, so stepwise mode does not require a greedy batch. On a miss or missing Session, native `can_run_graph()` chooses between the native graph and eager execution.

Implementation: `integration/draft.py`, `integration/graph_backend.py`, `models/glm52/adapter.py`, and `models/glm52/sglang_bridge.py`.

### 5.5 Fallback and Failure Semantics

| Situation | Design result |
| --- | --- |
| No spec matches the architecture, or configuration, pool layout, or switches fail admission | All ranks retain the native path, and the host records the decline |
| Any rank's `prepare` raises, or TP signatures or vote configurations are inconsistent | Startup fails with an error |
| Any rank cannot produce a Session for the current shape | No rank publishes an MK Session for that shape; the native graph remains |
| A Session is refused or forms a multi-segment graph | Discard that Session and log a warning |
| Sampling, window, layout, or exact batch shape does not match during replay | Use the native graph for that shape or the native Draft path |
| Fused or stepwise Draft selects no Session | Continue with the native Draft graph or eager execution |
| `unit.update`, `unit.replay`, persistent-address validation, or output-contract validation fails | Propagate the exception without silent per-rank fallback |

## 6. Data Ownership and Tensor Binding

### 6.1 Weight Ownership

The host model continues to own the original weights. `build_runtime` uses `state_dict(keep_vars=True).detach()` to create shared views and passes the host storage address set to `mark_host_owned_storages`. Runtime preprocessing may transform runtime-owned storage but must not release or resize host storage. Shared embeddings, Q-A weights, and shareable `w_vc` use address assertions or audits to confirm zero-copy relationships.

When the KV-B loader has split and released the original `kv_b_proj.weight`, the plugin reconstructs runtime-owned storage from `w_kc`/`w_vc` for subsequent preprocessing to release. With the current GLM TP8 layout, this additional storage is approximately `289.93 MB/rank` for Target and Draft combined.

After the build, runtime-derived weights and original host weights form a fixed snapshot relationship, so online weight updates are refused. A storage snapshot mismatch before and after the build, different shared-embedding addresses, or an unexpected Q-A weight copy terminates installation.

Implementation: `integration/binding.py`, `models/glm52/build.py`, and `models/glm52/glm5_2_attention.py`.

### 6.2 KV Pool Ownership

SGLang allocates and owns the KV pool. The plugin validates the model and pool layout once in `accept`, then creates per-layer zero-copy views with `detach()` and `view()` without calling `contiguous()`, which would allocate a second cache. The bridge records pool identity, and replacing the pool at runtime raises an error.

The packed-layout contract for GLM-5.3/5.2 includes:

- `NPUMLATokenToKVPool`, `modelslim` quantization, complete decoder layers, and physical request slots;
- `page_size == 128`, matching MLA and indexer page ranges, `index_kpool == 1`, and neither `use_fia_nz` nor post-capture state enabled;
- FP8 E4M3 KV storage, packed `kv_cache_dim == 656`, `kr_cache_dim == 0`, and FP32 indexer scales;
- `(kv_lora_rank, qk_rope_head_dim, index_head_dim) == (512, 64, 128)`, using interleaved RoPE;
- Replicated embeddings; NextN uses a single layer with `num_nextn_predict_layers == 1`.

Temporary capture KV is borrowed by the backend and released after prewarm. Persistent replay inputs and capture buffers are address-checked by `tensor_bind`; detected drift terminates replay.

Implementation: `models/glm52/sglang_bridge.py`, `integration/tensor_bind.py`, and `integration/graph_backend.py`.

### 6.3 Output Ownership

Session-internal outputs are not handed directly to the host. The backend maintains two alternating buffers per output key: the tensor returned by one replay remains valid after the next replay and is reused by the replay after that. Any output shape, dtype, or device mismatch with the capture contract raises an error. The installation gate also excludes `SGLANG_ENABLE_OVERLAP_PLAN_STREAM`, fixing the usage boundary of the output buffers.

Implementation: `integration/graph_backend.py` and `integration/binding.py`.

## 7. Operator and Model Extension Design

### 7.1 Operator Implementation Layers

Native contracts are the primary serving path, while hand-written operators target specific windows with clear benefits. The three existing implementation types remain independent and are extended as needed:

| Implementation | Current responsibility | Capture and fallback design | Code location |
| --- | --- | --- | --- |
| Native | Register `aten::`/`npu::` overloads as `TiledOperator`, forming a single Session together with `mk_*` | Capture through `TORCH_CAPTURE` and `MegaCapture(native_ops=...)`; additional supported overloads can be handled on an export-cache hit or when `MK_AUTO_COARSE_COLD` is explicitly enabled | `operators/native/`, `integration/policy.py` |
| AscendC | Small-batch direct routing with `moe_init_routing`, and KV pack/scatter fusion with `pack_scatter_dsa_c8_kv` | Enter the graph only when each operator's layout and window conditions hold; otherwise return to the generic SDK path. Missing payloads do not block serving | `operators/ascendc/`, `models/glm52/` |
| Collectives | Provide AllReduce/AllGather and other collective operators used by plugin models | Explicit operators inside model graphs, retained outside the BladeRT package | `operators/collectives/` |

`open_native_capture()` creates Native capture when the device name starts with `Ascend950` and `SCHEDULING_MODE` is `static` or `dynamic`. Other combinations raise `UnsupportedNativeCapture`; the graph backend logs a warning and retains the host graph.

AscendC payloads are declared through `AscendCOp` and `@register`. The `moe_init_routing` direct window is bounded by `DIRECT_ROUTE_MAX_ROUTES = 128` and validates alignment, dtype, and contiguous layout; a missing payload produces one additional warning per process when the window is hit. `pack_scatter_dsa_c8_kv` fuses only capture paths matching the C8 KV layout and row-count limit. Both are capture-only, and eager execution continues to use the SDK.

Triton is an extension form for future on-demand hand-written operators; its directory and production use cases have not been introduced.

### 7.2 Payload Resolution and In-Package Addressing

Payloads inside the wheel are resolved first from `sgl_npu_mega/operators/runtime`, with source development trees falling back to `output/ascendc`. `ensure_operator_home()` publishes the payload root through `bladert.graph.constants.set_operator_home()` and registers the mapping from kernel names to absolute `.o` paths through `bladert.graph.artifacts.declare()`; it does not use the `MK_OPERATOR_HOME` environment variable.

`ascendc_ops.so` is the current payload name, with `blockrt_ops.so` retained as a compatibility alias. `artifacts.json`, the actual `.so`, and `kernels/*.o` must come from the same resolved root, preventing the Python extension and BladeRT from using different payloads.

Implementation: `paths.py`, `operators/ascendc/_payload.py`, and `scripts/build.sh`.

### 7.3 New Model Integration Contract

New models are added as the following design units, with L2 remaining unchanged:

| Design unit | Responsibility | Implementation location |
| --- | --- | --- |
| Supported-model table | Register `ModelProvider(spec_path, constraints)` for Target/NextN architectures; Target-only models do not register NextN | `integration/supported_models.py` |
| Spec | Create `MegakernelSpec(role, prepare)` and pass shared constraints, `accept`, and `build_runtime` to `open_role` | `models/<arch>/spec.py` |
| Host bridge | Validate the model and KV pool, and provide batch layout, short-context checks, capture staging, input updates, and replay ABI | `models/<arch>/sglang_bridge.py` |
| Runtime build | Hand off weights with zero copy, mark host storage, and process necessary derived weights | `models/<arch>/build.py` |
| Model adaptation | Provide Target/NextN `capture_target_graph`, `capture_suffix_graph`, `capture_step_graph`, and sampling boundaries | `models/<arch>/adapter.py` |
| Argument mapping | Map HF configuration and host batches to model parameters and `ForwardBatchInfo` | `models/<arch>/model_args.py` |

`ModelBridge` is L2's minimal model interface and includes `supports_batch_layout`, `can_use_short_context`, `stage_capture_batch`, `make_capture_recorder`, and `replay`. Optional `binding_layout` supports audit snapshots, and `prewarm_serving_staging` prewarms input preparation.

A new model must also declare the host surface it depends on: runner configuration and KV pool, capture head/tail hooks, EAGLE `bind_draft_graphs`/`begin_draft_round`, Draft shape-key helpers, and batch mode, sequence lengths, write slots, spec information, request indices, tokens, and positions. PD scenarios use `Req.npu_draft_kv_generation` to store handoff generations.

Model changes should add shape, voting, and bridge-layout tests while keeping `test_layer_boundaries.py`, `test_arg_gate.py`, and the clean-environment import checks in `scripts/build.sh` passing.

## 8. Configuration and Delivery Design

### 8.1 Deployment Gates

Common gates are parameterized by `ModelConstraints`; models declare constraint values while comparison logic remains in L2. Current GLM-5.3/5.2 constraints are:

| Configuration | Admission requirement |
| --- | --- |
| Plugin and device | `--enable-npu-megakernel`, `device=npu`, and physical request slots |
| Parallelism | `tp_size=8`; `pp/dp/ep/attn_dp/attn_cp/moe_dp/dcp_size=1` |
| KV | `page_size=128`, `kv_cache_dtype=fp8_e4m3`, and replicated embeddings |
| Graph | `cuda_graph_config.decode.backend=full`; missing configuration is treated as `full`; memory saver is disabled |
| Scheduling and PD | SGLang uses overlap scheduling by default. Pass `--disable-overlap-schedule` to run synchronously with MegaKernel. Keep `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0` and use `disaggregation_mode=null` or `decode`. |
| Speculation | Disabled, or `NEXTN`/`EAGLE` with `topk=1`, `num_steps>1`, and `num_draft_tokens=num_steps+1` |
| Excluded capabilities | Keep `return_hidden_states_mode=None`. Disable routed expert and indexer top-k outputs, HiSparse, hierarchical cache, LoRA, two-batch overlap, adaptive speculation, multi-layer EAGLE, and rejection sampling. |

SGLang checks the device before installation and rejects watermarking on NPU. The plugin checks the resolved configuration. DWDP sets `attn_dp_size` and `ep_size` above one, and hidden-state flags set `return_hidden_states_mode`. Both configurations still fall back to native execution.

### 8.2 Behavior Switches

| Variable | Design purpose | Default |
| --- | --- | --- |
| `SGLANG_NPU_MK_DRAFT_DECODE` | Whether MK executes Draft | `1` |
| `SGLANG_NPU_FUSE_DRAFT_DECODE` | `1` selects fused and `0` selects stepwise | `1` |
| `SGLANG_NPU_MK_TP_VOTE` | `replicated`/`auto`/`always` | `replicated`; PD decode forces `always` |
| `SGLANG_NPU_MK_STAGE_PREWARM` | Prewarm serving staging | `1` |
| `SGLANG_NPU_MK_SESSION_WARMUP` | Prewarm Session replay before publication | `1` |
| `SGLANG_NPU_MK_SESSION_WARMUP_COUNT` | Prewarm replay count per graph | `1` |
| `SCHEDULING_MODE` | BladeRT scheduling mode, read at import time | `static`; supports `static`/`dynamic` |
| `SGLANG_PLUGINS` | Generic plugin whitelist | Unrestricted; when set, must include `npu_megakernel` |
| `MK_PROFILE_FOLLOW_SGLANG` | MK profiling follows the host profiler | Enabled |
| `MK_PROFILE_DIR` | DAG dump and profile directory | `operator_home()/tools/profile`, then `<cwd>/tools/profile` |
| `MK_PROFILE_MAX_STEPS` | AICore collection steps per graph in the follow window | `2`; explicit `0` means unlimited |
| `MK_PROFILE_WINDOW_ID` | Internal ID of the follow window | Generated automatically |
| `MK_PROFILE_STRICT` | Raise on device profile export or validation failure | Disabled |
| `MK_HOST_PROFILE_MAX_MB` | Host profile buffer limit | `1024 MiB`, hard cap `16384 MiB` |
| `MK_CACHE_DIR` | BladeRT compilation cache root | `${XDG_CACHE_HOME:-~/.cache}/megakernel` |

The in-graph page-table width is derived by `page_slots()` from context length and page size, rounded up to a power of two with a lower bound of 128. `graph_registry.profile_dir()` resolves `MK_PROFILE_DIR` uniformly. When `SGLANG_PROFILE_V2` is enabled, profile-follow is not installed and logs an error; the current follow capability supports only the non-V2 profiler. See [Environment Variables](envs_list.md) and [Debugging](debug.md) for complete definitions of profile, dump, debugging, and audit variables.

### 8.3 Dual-Wheel Package Boundary

| Package | Owns | Build and runtime dependencies |
| --- | --- | --- |
| `bladert` | Graph construction and execution, `libbladert.so`, `libbladert_builder.so`, Python extensions, callbacks, AICPU tar, public headers, and `megakernelConfig.cmake` | CANN, torch, torch_npu, and pybind11; CANN and `bladert/lib` must be discoverable at runtime |
| `sgl-npu-mega` | Plugin entry point, models, Native and collective contracts; platform packages additionally contain AscendC sources, `ascendc_ops.so`, `kernels/*.o`, and `artifacts.json` | Pure Python builds require only Python/setuptools; platform packages additionally require installed `bladert` and CANN |

The packages intersect at exactly three points: plugin CMake obtains `megakernelConfig.cmake` from installed `bladert`; the runtime injects operator directories and `.o` mappings through BladeRT configuration APIs; and `ascendc_ops.so` depends on `bladert/lib` through `libbladert_builder.so`. Deployment therefore runs `eval "$(python -m bladert.env)"` to add the runtime library directory to `LD_LIBRARY_PATH`.

### 8.4 Build and Deployment Forms

The delivery order is **sglang → bladert → sgl-npu-mega**. The host provides the plugin contract, BladeRT provides the CMake package and runtime libraries, and the plugin is built last and validated in a clean environment.

This repository currently uses no Git submodules for third-party source trees. Existing operators require neither Catlass nor SHMEM and do not resolve `MK_CATLASS_ROOT` or `SHMEM_HOME_PATH`. Adding CUBE/MIX operators that depend on these headers requires the delivery design to provide both a version-controlled header source and include resolution.

| Build form | Command | Content and purpose |
| --- | --- | --- |
| Pure Python wheel | `python -m pip wheel --no-deps .` | No AscendC payload; for development validation without hand-written operators. Direct routing and pack/scatter fusion are unavailable |
| Platform wheel | `PYTHON="$PY" JOBS=32 bash scripts/build.sh -c` | Builds and packages the AscendC payload, installs the wheel, and validates the payload plus imports of operators, the graph backend, and model adapters from the wheel directory |

Platform builds fix A5, `AICORE_ARCH=c310`, and `BUILD_OPERATOR_EXAMPLES=OFF`, and assert the presence of artifacts including `ascendc_ops.so`, `moe_init_routing.o`, and `pack_scatter_dsa_c8_kv.o`. BladeRT runtime libraries and the AICPU tar come from the `bladert` wheel.

Deployment machines do not manually preset `MEGA_KERNEL_HOME`, `MK_SOURCE_DIR`, or operator-root override variables. Load the CANN environment and `bladert.env` before startup; the `SGLANG_PLUGINS` whitelist includes `npu_megakernel`. See the [README](../README.md) for detailed commands and self-checks.

### 8.5 Launch Modes

`scripts/launch.sh` combines Target/Draft implementation ownership and Draft fusion into a canonical mode:

| MODE | Target | Draft | MK Draft | Fused |
| --- | --- | --- | --- | --- |
| `sglang_nospec` | SGLang | None | `0` | `0` |
| `sglang_spec` | SGLang | SGLang | `0` | `0` |
| `mega_nospec` | MK | None | `0` | `0` |
| `mega_spec_sglang_draft` | MK | SGLang | `0` | `0` |
| `mega_spec_fused_draft` (default) | MK | MK | `1` | `1` |
| `mega_spec_no_fuse_draft` | MK | MK | `1` | `0` |

The launch script accepts only the canonical modes in the table; any other value exits with `Unknown launch mode`. It defaults `SCHEDULING_MODE=static` and sets embedding replication, overlap plan stream, and the parameters corresponding to Section 8.1. `MAX_RUNNING_REQUESTS` and `CUDA_GRAPH_BS` must be adjusted together so every serving batch has a corresponding capture configuration. `--print-config` only prints the resolved result.

### 8.6 Validation Layers

`scripts/ci/ci.sh` organizes validation into four independently runnable stages: build, unit, operators, and forward; `ops` combines unit and operators. The CPU unit gate uses `scripts/ci/unit_tests.py`, while Native operator and full-network validation require devices. Forward validation supports synthetic and real weights. See the [CI documentation](ci.md) for complete commands.

Contract guards have three categories: AST tests fix package dependencies and host method surfaces; unit tests fix gates, routing, tensor addresses, prewarm, and Draft behavior; and post-build clean-environment checks fix wheel contents. Device-side full-network and end-to-end validation covers actual serving paths.

## 9. Reserved Extension Points and Compatibility Constraints

The following boundaries are part of the current design, and their prerequisites must be preserved during extension:

- **`capture_inputs` extension point**: The graph backend accepts an explicit capture batch; the current host path uses capture hooks to provide the real batch.
- **Captured launch**: BladeRT retains `record_captured_launch`, but the serving path has no caller and Session construction still rejects `provider == "captured"`. Enabling it requires defining length, flag, and tensor-pointer classifications and relocation rules for 8-byte slots.
- **Paged Draft KV**: `draft_kv_ring` remains a reserved capability, and PD readiness currently requires it to be disabled.
- **Weight preprocessing order**: `mark_host_owned_storages` must precede `preprocess_weights()` when preprocessing may release the original KV-B, preventing host-shared weights from being resized with `resize_(0)`.
- **Online weight updates**: Runtime-derived weights do not automatically refresh after in-place host updates, so this capability is currently refused after installation.
- **Legacy payload name**: `blockrt_ops.so` is only a compatibility alias; new builds and checks use `ascendc_ops.so`.

## Appendix: Key Implementation Index

| Topic | Implementation location |
| --- | --- |
| Plugin registration and supported-model table | `pyproject.toml`, `sgl_npu_mega/__init__.py`, `integration/supported_models.py` |
| Host NPU contract | `sglang/python/sglang/kernels/plugin_kernels/npu/spec.py`, `sglang/python/sglang/srt/kernel_plugins/npu/` |
| Installation, gates, and routing | `integration/binding.py`, `policy.py`, `routing.py`, `arg_gate.py` |
| Graph capture, replay, and outputs | `integration/graph_backend.py`, `tensor_bind.py` |
| Draft and PD | `integration/draft.py`, `pd_decode.py` |
| Profile and graph registry | `integration/profile_follow.py`, `graph_registry.py` |
| GLM model integration | `models/glm52/{spec,build,adapter,sglang_bridge,model_args,target_metadata}.py` |
| Generic layers and operators | `layers/`, `operators/{native,ascendc,collectives}/`, `parallel.py` |
| BladeRT single-graph runtime | `Blade-private/bladert/graph/{capture,compile,ops,cache,native}` |
| Build, launch, and validation | `scripts/build.sh`, `scripts/launch.sh`, `scripts/ci/ci.sh`, `tests/unit/` |
