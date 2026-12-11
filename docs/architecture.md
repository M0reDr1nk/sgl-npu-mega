# A5 native fused architecture and layer boundaries

This document merges the former `architecture.md` and `layer_boundaries.md`; it describes the A5 native fused architecture, the layering across and within the three repos, the SGLang boundary, the Blade boundary, graph and data ownership, compilation caching and the performance validation boundary. Judgments are based on imports, entry points and runtime objects, not on historical design documents.

Dependency declaration: `pyproject.toml` pins `blade==0.3.2` and registers `npu_megakernel = "sgl_npu_mega:register"` under `sglang.srt.plugins`.

## 1. The three repos and the layering within this repo

| Repo | Owns | Does not own |
|---|---|---|
| **SGLang** | Scheduling, buckets, warmup, sampler, KV / request pools, the NPU graph lifecycle (`_graphs`), plugin discovery and `HookRegistry` | Session internals, tile contracts, how GLM's packed batch is filled |
| **sgl-npu-mega** | Plugin registration, admission, `MegaGraphBackend`'s three kinds of MK Session (general `_sessions` / short-context `_short_verify_sessions` / stepwise single-step `_step_sessions`) and the host NPU graph (`_graphs`), GLM weight/KV zero-copy handoff, model group graphs, `TiledOperator` contracts | Scheduler, sampling policy, graph compiler, device static scheduling, sub-function binaries |
| **megakernel / blade (bladert)** | Common graph capture, tensor and dependency graphs, native sub-function compilation and caching, device static/dynamic scheduling, AICPU payload, SDK communication, blade's internal `ModelCache` (no call site in the plugin) | SGLang's batch semantics, which model should go into MK |

The call direction is one-way: SGLang discovers the plugin, the plugin calls Blade; Blade does not import `sgl_npu_mega`, and does not import `sglang` either.

```text
SGLang
  entry point sgl_npu_mega:register
  spec paths, HookRegistry, NPUCudaGraphBackend._graphs
        │
        ▼
sgl-npu-mega
  integration/   admission, Binding, MegaGraphBackend's Sessions, profile / draft hooks
  models/glm52/  spec, sglang_bridge, group graphs, ForwardBatchInfo
  operators/native/  aten / npu → TiledOperator
        │  blade.graph.*
        ▼
megakernel / blade
  MegaCapture, GraphUnit, Session, compilation and device replay
```

Inside this repo there are four more layers, and dependencies never go backwards: `models/` may import `integration/`, `layers/`, `operators/`, `blade`; `integration/`, `layers/`, `operators/` must not import `models/`. `tests/unit/test_layer_boundaries.py` statically locks down the latter three rules with an AST.

## 2. The boundary with SGLang

### 2.1 Discovery and installation

`register()` does only three things; it does not load models and does not touch the NPU:

1. `sglang.kernels.plugin_kernels.npu.spec.register` registers two string paths:
   - `GlmMoeDsaForCausalLM` → `sgl_npu_mega.models.glm52.spec:TARGET`
   - `GlmMoeDsaForCausalLMNextN` → `sgl_npu_mega.models.glm52.spec:NEXTN`
2. `install_profile_follow()`: AFTER hooks on `SchedulerProfilerManager._start_profile` / `_stop_profile`.
3. `install_arg_gate()`: uses `register_resolution_hook("handle_other_validations")` to run a pure-configuration gate at argument-parsing time (warning + fall back to native, no exception raised).

Stepwise draft needs no hooks installed: the host calls the provider's two declarative slots `owns_draft_round` / `run_draft_step` on `EagleDraftRuntime`.

The host lazily imports the spec by architecture. `spec.prepare_*` calls `integration.binding.open_role`, passing in the model's own `accept`, `shape_ok`, `build_runtime` and `ModelConstraints`. `open_role` first runs the common gates (`decode.backend == full`, `linear_config_failures`, physical request id), then calls the model's `accept`. On rejection it returns SGLang's `Decline`, and the server keeps running the host's original path.

### 2.2 Runtime objects

| SGLang object | How the plugin uses it | What the plugin does not change |
|---|---|---|
| `NPUCudaGraphBackend` | `MegaGraphBackend` inherits from it. `capture_one` first calls `super().capture_one`, leaving the NPU graph in `_graphs` | Does not replace the runner lifecycle, does not write Sessions into `_graphs` |
| `DecodeCudaGraphRunner` / `EAGLEDraftCudaGraphRunner` | `Binding.graph_backend` returns `MegaGraphBackend` only when the runner type matches and the memory saver is off | Does not modify the source of these two runners |
| `ForwardBatch`, KV pool, `req_to_token` | `sglang_bridge` reads the pool and uses `target_metadata.stage_target` to write this step into MK's fixed buffers | Does not own pool allocation and eviction |
| `LogitsProcessor` / `ModelRunnerOutput` | Stepwise draft hands MK's hidden back to the host logits, which then go to the host sampler | The fused suffix path replays tokens itself; the stepwise path does not sample |
| `get_parallel()` | Takes the tp group and performs the all-reduce vote at install time and capture time | Does not create parallel groups |
| `HookRegistry` | profile and PD decode handoff hooks | Does not wrap `resolve_decode_backend`; stepwise draft no longer goes through HookRegistry (it uses the host's declarative slots instead). The host calls `npu_binding.graph_backend()` directly |

### 2.3 The host graph and the three kinds of MK Session on one shape

`MegaGraphBackend.capture_one` does the following for each bucket:

1. All ranks run one `MIN` vote on the route (`agree_target_route`).
2. Always capture the host NPU graph (`_graphs[shape_key]`), which serves sampling, layout, out-of-window and non-admitted batches.
3. When the route is not HOST, capture MK Sessions by role: the general `_sessions`; short-context verify additionally captures `_short_verify_sessions`; stepwise draft (`mode=native`) captures `_step_sessions`, and has no short variant.

Replay only reads the batch that the scheduler has already replicated to each rank. Ordinary decode / verify no longer votes on the CPU step by step; PD decode's KV readiness is rank-local state and still goes through `all_admit`.

The Session outputs read during replay are copied into the plugin's own double buffers before being handed to the host. The host only consumes these tensors for the current step and must not hold them long-term. `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` is rejected at install time.

### 2.4 The three execution seams

| Path | Who drives the loop | What MK does | Fallback |
|---|---|---|---|
| Target decode / verify | SGLang runner | `sglang_bridge` fills `ForwardBatchInfo`, `capture_target_graph` / Session `replay` | `NPUCudaGraphBackend.replay` when the route is HOST |
| Fused draft (`SGLANG_NPU_FUSE_DRAFT_DECODE=1`) | `MegaGraphBackend.execute_draft_graph` | Captures the whole suffix once, replays tokens | The host draft backend when there is no fused graph |
| Stepwise draft (MK draft on, fusion off) | SGLang's draft loop and sampler | The host calls `NpuEagleDraftRuntime.owns_draft_round` / `run_draft_step`; `draft_step.eligible` decides, `recorded_step` takes the single-step Session from `MegaGraphBackend._step_sessions`, and `run_step` replays it | When `owns_draft_round` is false the host uses its own draft graph; when there is no matching single-step Session or `eligible` is not satisfied, `run_draft_step` returns `stock()` |

The stepwise path allows batch>1, but requires one token per request, physical slots, bf16 hidden, and the current stream not being inside an NPU graph capture.

## 3. Operators and graph capture: the boundary with Blade

`operators/native/` holds one `TiledOperator` contract per CANN operator and is the default operator contract directory for the serving path; the model explicitly uses native Torch/TorchNPU calls, and Blade finds the contract by overload, compiles it and reuses the sub-function. Communication belongs to Blade's general SDK integration, which preserves ordering according to the actual ProcessGroup and does not depend on hand-written operators in the plugin.

The model only queries or annotates graph capture through `blade.graph.capture.current_capture()` and `layer_scope()`. Context tokens, tensor identity implementations and private registries stay inside Blade. The plugin enters the lower layer only through the public surface of `blade.graph`:

| Blade module | Call site on the plugin side | Boundary |
|---|---|---|
| `blade.graph.capture` | `MegaCapture`, `current_capture`, `layer_scope`, `UnsupportedNativeCapture` | The model writes the computation with native `torch` / `torch_npu`; Blade matches contracts by overload. The plugin does not maintain an operator pointer table |
| `blade.graph.ops` | `TiledOperator`: `operators/native/*.py`, hooked up by `TORCH_CAPTURE` keyed by `aten::` / `npu::`; `AscendCOp` + `@register`: `operators/ascendc/moe_init_routing.py` (hand-written, regressed per window) | The contract describes tile, dtype and axes; compilation and sub-function caching live in Blade |
| `blade.graph.compile` | `capture_units`, `GraphUnit`, `moe_callback_options` | The plugin provides record / build callbacks and `GraphUnit.update`; compilation, static queues and the MoE callback live in Blade |
| `blade.graph.cache.ModelCache` | No call site in the plugin; the target / MTP side cache and the offline `forward` have both been deleted | blade's own L4 cache; serving Sessions are managed per shape by `MegaGraphBackend._sessions` / `_short_verify_sessions` / `_step_sessions` |
| `blade.graph.native` | `load_native`, `load_pybind_module("ascendmk_rt")` | The plugin is responsible for `ensure_operator_home()`; the device runtime lives in Blade |
| `blade.graph.profiling` | `convert_profile_dir` at profile stop | The plugin only toggles environment variables and writes the graph registry into SGLang's capture directory |

`open_native_capture()` is the only construction point of the native capture gate: it requires `SCHEDULING_MODE == "static"` and a device name starting with `Ascend950`, and then builds `MegaCapture(native_ops=TORCH_CAPTURE)`. When the requirements are not met it raises `UnsupportedNativeCapture`, `MegaGraphBackend._capture_unit` drops that Session, and the NPU graph already captured remains usable.

**On-demand hand-written AscendC / Triton** is a supported form: it is not "not yet added", but regressed per operator and per window. The only one landed today is `operators/ascendc/moe_init_routing`, registered with `AscendCOp` + `@register` from `blade.graph.ops`, and called by `models/glm52/glm5_2_layer.py` inside the capture context through `try_direct_route` (window `DIRECT_ROUTE_MAX_ROUTES = 128`, outside the window it falls back to the SDK path). Therefore serving capture **also** loads `ascendc_ops.so` in addition to the contracts in `operators/native/` (the old name `blockrt_ops.so` is still accepted; `operators/ascendc/_payload.py` loads it at import time and only logs a warning on failure; when the window is hit but there is no payload, `try_direct_route` logs one warning and falls back, without blocking the server). Triton currently has no directory and no operators; when needed, add it in the same shape as `ascendc/`. Communication goes through `torch.ops._c10d_functional`, ordered by Blade's SDK communication according to the current ProcessGroup; the plugin does not write another set of all-reduce operators.

SHMEM and Catlass inputs have been removed entirely and are no longer needed for building or running; `operators/python/` has been withdrawn. The release package is prepared in the shape that carries the AscendC payload; the server only imports `operators.ascendc` when it hits the direct-route window and does not load it otherwise — this is only a load-timing detail and is not claimed externally as a "native-only deployment form".

## 4. Replay, output ownership and cross-boundary data

`integration/graph_backend.py` reuses the `NPUCudaGraphBackend` lifecycle. At capture time the whole TP group confirms the readiness of each Session; ordinary replay only reads the scheduler batch that is consistent across ranks and does not vote on the CPU step by step; PD Draft's KV readiness is local state and still requires all ranks to admit.

Each bucket keeps the host NPU graph and the general MK Session, and conditionally captures a short-context Session as well; stepwise draft additionally captures single-step Sessions per shape. These four kinds of graph/session carry extra startup and device memory cost; the capture log records per-bucket duration, the allocated device memory increment and whether the host / general / short-context graphs exist; the increment is an allocator statistic, not the bytes exclusively owned by graph objects. There is currently no deployment mode guaranteed never to fall back, so the native graph or the general Session cannot be removed unconditionally.

Short context uses a per-token sequential `position + 1` prefix, whose range is bounded by `index_topk` and the number of MTP steps; long-context Draft keeps the first step's visible KV length when reusing the first-step QLI. The two topologies and their cache keys are separate; once the threshold is crossed it switches back to the general graph, and the short graph must not keep being used for long requests.

Session outputs are handed to the host through pre-allocated double buffers, which preserves isolation and avoids per-call allocation; admission still rejects `SGLANG_ENABLE_OVERLAP_PLAN_STREAM`. The returned tensors may only be used according to the runner's per-step consumption contract and must not be held long-term.

| Data | Where it comes from | Where it goes | Ownership |
|---|---|---|---|
| Weight storage | SGLang `state_dict` | `build_runtime` hands it to the runtime zero-copy and calls `mark_host_owned_storages` | The addresses still belong to the host. The plugin's preprocessing must not free or modify these storages; assert with before/after pointers after installation |
| KV / request tables | `get_token_to_kv_pool`, `get_req_to_token_pool` | `sglang_bridge` writes MK's slot, page and RoPE buffers | The pools belong to the host. MK graphs bake the buffer addresses into the Session; an address change must raise an error rather than replay silently |
| This step's token / position | `ForwardBatch` | `ForwardBatchInfo` + `GraphUnit.update` copy it into the capture-time buffers | The plugin owns the capture-time buffers; the host supplies new tensors every step |
| logits / hidden | Session output | `MegaGraphBackend._copy_output` double buffer | The plugin owns the copies; the host only consumes the current step |
| Graph metadata | `record_graph` in-process table | Written as `graph_registry_*.jsonl` at profile stop, placed alongside SGLang's `*_ascend_pt/bladert` | The plugin writes the files; SGLang only provides the directory and start/stop |
| Admission constraints | `GLM52_CONSTRAINTS` in `models/glm52/spec.py` | `open_role(..., constraints=)` | The values belong to the model; the comparison logic is in `integration/policy.py` |

The field classification of `ForwardBatchInfo` (token / request / persistent / ignored / override) stays in `models/glm52/model_args.py`. `integration/tensor_bind.py` only does copying, address snapshots and three-state binding, and does not know the meaning of this batch's fields.

## 5. Compilation and caching

`MK_CACHE_DIR` specifies the process-wide absolute cache root; when unset, `${XDG_CACHE_HOME:-~/.cache}/megakernel` is used. The configuration is read once when the common cache module is first loaded; CANN / Triton / SDK communication / native runtime all share that root, and changing the CWD does not move the cache.

Identical static requests are deduplicated across nodes and compiled in parallel; results are only published after all outputs validate successfully. Each rank uses at most four workers, with the budget further divided by CPU affinity and the number of local ranks; when `LOCAL_WORLD_SIZE` is not provided, the communication group size is used for conservative throttling.

## 6. Performance validation boundary

MlaPrologV3 and the interleaved decomposition path follow the host's MLA/RoPE layout choice; you cannot unilaterally flip MK switches in a way that makes the KV layout mismatch on native fallback. Normalization weight conversion is done in preprocessing, and the Indexer coefficients are written once by the metadata kernel and read directly inside the graph. The projection Gather on the decomposition path still materializes contiguous storage; before removing it, the general stride integration must be completed and numerically validated.

Verify → host Draft Extend → MK Draft Suffix is the current execution boundary. Bringing Extend into a Session requires separately validating sampling, hidden-state handoff and KV lifetime; it cannot be done by restoring old switches.

The hardware synchronization direction and consumer prewait must be decided by single-variable measurement on A5, after the same tile layout and precision pass. Source simplification and CPU regression cannot replace the TP8 Verify / TPOT / accept length / precision comparison.

## 7. What explicitly does not cross the boundary

- The plugin does not modify SGLang source, and does not wrap `resolve_decode_backend` with AROUND inside `register()`.
- The plugin does not implement L4's `PrewarmDriver`, `GraphCache` or `capture_backend.py`. `MK_PREWARM_*` lazy prewarm and `execute_only` have been deleted from the model package.
- The plugin no longer has `Glm52MegaKernel.model_cache` or the offline `forward`; serving Sessions are managed per shape by `MegaGraphBackend._sessions` / `_short_verify_sessions` / `_step_sessions`.
- Blade does not interpret speculative verify, short-context `index_topk` or GLM's page layout; those decisions stop at `Binding.target_route` and `sglang_bridge`.
- A second model should add `models/<arch>/{spec,sglang_bridge,build}.py` and call `register_spec`, rather than adding a model directory or GLM constants into `integration/`.
