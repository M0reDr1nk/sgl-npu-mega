# Architecture, Plugin Boundary, and Mixed-Graph Backend

This document describes the layering between SGLang, `sgl-npu-mega`, and BladeRT (`bladert`), the plugin integration contract, mixed-graph capture/replay, and data ownership.

## 1. Repository and internal layering

| Layer | Owns | Does not own |
| --- | --- | --- |
| **SGLang (L1)** | Scheduling, graph buckets, warmup, sampler, KV / request pools, native NPU graphs (`_graphs`), plugin discovery (`sglang.srt.plugins`) and `HookRegistry` | BladeRT Session internals, operator tile contracts, GLM packed batch staging |
| **sgl-npu-mega (L2/L3)** | Plugin registration, admission gates, `MegaGraphBackend` Session tables (`_sessions`, `_short_sessions`, `_step_sessions`), zero-copy GLM weight/KV handoff, `TiledOperator` contracts (`operators/native/`), SDK/P2P collectives (`operators/collectives/`), on-demand AscendC kernels (`operators/ascendc/`) | Scheduler, sampling policy, graph compiler, device static/dynamic scheduling |
| **BladeRT (`bladert`, L4)** | `MegaCapture`, `GraphUnit`, native sub-function compilation/caching, device static/dynamic scheduling, AICPU runtime | SGLang batch semantics, multi-graph container / eviction policy, model admission |

Dependencies are strictly one-way (`sglang` → `sgl_npu_mega` → `bladert`). Inside `sgl_npu_mega`, `models/` may import `integration/`, `layers/`, and `operators/`, while `integration/`, `layers/`, and `operators/` never import model implementations (enforced statically by `tests/unit/test_layer_boundaries.py`). The one exception is `integration/supported_models.py`, which indexes each model's pure-data `models/<arch>/constraints.py`.

## 2. Plugin registration and admission

`pyproject.toml` pins `bladert==0.3.2.*` and exposes entry point `npu_megakernel = "sgl_npu_mega:register"` under `sglang.srt.plugins`.

`register()` keeps model modules and NPU device initialization deferred (importing
only `sglang.kernels.plugin_kernels.npu.spec` and lightweight hooks) and performs
three actions:

1. Registers lazy spec paths via `sglang.kernels.plugin_kernels.npu.spec.register`:
   - `GlmMoeDsaForCausalLM` → `sgl_npu_mega.models.glm52.spec:TARGET`
   - `GlmMoeDsaForCausalLMNextN` → `sgl_npu_mega.models.glm52.spec:NEXTN`
2. Installs `integration.profile_follow.install_profile_follow()` so SGLang's `/start_profile` / `/stop_profile` automatically opens BladeRT profiling windows and flushes in-memory graph metadata (`integration.graph_registry`).
3. Installs `integration.arg_gate.install_arg_gate()` to warn on unsupported server configurations during argument resolution without raising.

At model initialization (`init_attention_backends`), the host calls `spec.prepare_*` → `integration.binding.open_role(...)`, which checks common deployment gates (`serving_config_failures`, covering `decode.backend == "full"` and the overlap plan stream switch, plus physical request slots and memory saver disabled) and model-specific KV/layout checks (`sglang_bridge.accept`). Expected unsupported configurations return SGLang's `Decline`, leaving the host on its native NPU graph path. Each model declares its serving constraints, including MTP step bounds and batch/verify-token limits, in `models/<arch>/constraints.py`; batches above those limits fall back to the host graph.

## 3. Mixed-graph backend (`MegaGraphBackend`)

`MegaGraphBackend` subclasses SGLang's `NPUCudaGraphBackend` and overrides `capture_one`, `can_run`, `replay`, and `cleanup`. `prepare_replay` lets an admitted Target step skip the stock `load_batch` preparation. Models may supply optional strategies from `integration/protocols.py`; `integration/replay_admission.py` resolves pre-replay failures across TP ranks.

### Capture (`capture_one`)

1. Captures the native NPU graph via `super().capture_one(...)` so every shape keeps its native fallback in `_graphs[shape_key]` (running before the vote when `capture_inputs` is `None` so capture hooks can observe the batch, or after the vote when `capture_inputs` is provided).
2. Checks local admissibility (`target_route` for Target, `supports_batch_layout` for Draft) and runs a cross-rank `MIN` vote (`agree_target_route`).
3. For admitted shapes, records one or more BladeRT `GraphUnit` sessions using `open_native_capture()` and publishes them only if all TP ranks succeed (`all_admit`):
   - `_sessions`: general Target decode/verify or fused Draft sessions.
   - `_short_sessions`: short-context Target verify or fused Draft sessions (bypassing QLI when visible sequence length fits `index_topk`).
   - `_step_sessions`: single-step Draft sessions when `SGLANG_NPU_FUSE_DRAFT_DECODE=0` (`stepwise` mode).
4. Optional capture-time warmup (`SGLANG_NPU_MK_SESSION_WARMUP=1`, default) calibrates static queues and replays each session once on temporary borrowed KV slots before publication.

### Replay and execution seams

Each forward replays either one MK Session or the native `_graphs[shape_key]`:

| Path | Driver | MK action | Fallback |
| --- | --- | --- | --- |
| Target decode / verify | `DecodeCudaGraphRunner` | `sglang_bridge` stages `ForwardBatchInfo`, `unit.update()` → `unit.replay()` → double-buffered output copy | `NPUCudaGraphBackend.replay` on `TargetRoute.HOST` |
| Fused Draft (default) | `EAGLEDraftCudaGraphRunner` + `EagleDraftWorker` (`begin_draft_round`) | `NpuEagleDraftRuntime` wraps `runner.can_run_graph` idempotently to observe the unpadded `ForwardBatch`, selects the general or short Session in `begin_draft_round`, and replays it inside `MegaGraphBackend.replay` | Host draft graph / eager |
| Stepwise Draft (`SGLANG_NPU_FUSE_DRAFT_DECODE=0`) | `EAGLEDraftCudaGraphRunner` + `EagleDraftWorker` | `NpuEagleDraftRuntime` installs idempotent per-instance wrappers on `runner.can_run_graph`, `worker.draft_forward`, `draft_runner.forward`, `draft_attn_backend.init_forward_metadata`, and (under PD decode only) `worker.draft`, replaying `_step_sessions` per step while SGLang keeps the loop and sampler | Host draft graph / eager |

In the default `replicated` vote mode (`SGLANG_NPU_MK_TP_VOTE=replicated`), Target decode/verify uses replicated scheduler inputs without per-step CPU votes. Disaggregated PD decode forces `always` voting and checks per-request KV handoff readiness.

## 4. Operators and collectives

- **`operators/native/`** (31 modules): explicit `TiledOperator` contracts keyed by Torch/TorchNPU overloads in `TORCH_CAPTURE`. `aten::cat` is dispatched by tensor-list length and dtype (2-way bf16 only). FP8 `dst_type` maps accept `torch.float8_e4m3fn`, `torch_npu.float8_e4m3fn`, and the legacy ScalarType 24. Unregistered ops stay outside the graph unless an export cache entry exists or `MK_AUTO_COARSE_COLD=1`.
- **`operators/collectives/`**: captures `_c10d_functional` `all_reduce` (P2P IPC OneShot/TwoShot fast path for small/medium BF16 payloads with HCCL AIV fallback; GLM-5.2 ceilings come from `models/glm52/glm5_2_collectives.py`), `all_gather_into_tensor` (auto-tiered CCU domains, used by TP `ParallelLinear` LM head), and `wait_tensor`.
- **`operators/ascendc/`**: capture-only handwritten AscendC kernels (`moe_init_routing` for direct-route windows, `pack_scatter_dsa_c8_kv` for C8 KV packing, `pack_scatter_dsa_index_k` and `pack_scatter_dsa_index_k_fold` for indexer key writes, `split_last_dim` for MLA projections), built into `ascendc_ops.so` + `.o` files and bundled in the platform wheel under `sgl_npu_mega/operators/runtime/`. The opt-in `expert_pool` children are compiled on demand from the bundled `src/expert_pool/expert_pool.cpp`.

## 5. Data ownership

| Data | Source | Ownership & safety invariant |
| --- | --- | --- |
| Model weights | SGLang `state_dict` | Passed zero-copy via `build_runtime`; `mark_host_owned_storages` prevents preprocessing from freeing host memory, verified by before/after pointer checks in `Binding.build`. |
| KV / request pools | `get_token_to_kv_pool`, `get_req_to_token_pool` | Owned by SGLang. `FieldBinder` (`integration/tensor_bind.py`) snapshots persistent pool addresses and raises on pool swap instead of replaying against stale memory. |
| Per-step metadata | `ForwardBatch` | Staged into fixed capture buffers (`target_metadata.stage_target` on NPU) and copied/verified via `GraphUnit.update`. |
| Session outputs | BladeRT `Session` | Copied into preallocated double buffers (`MegaGraphBackend._copy_output`) before returning to SGLang; `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` is rejected at install time. |

## 6. Extending to a second model

Add a new package under `sgl_npu_mega/models/<arch>/` implementing `spec.py`, `sglang_bridge.py`, `build.py`, and a pure-data `constraints.py`, then index its `ModelProvider` in `sgl_npu_mega/integration/supported_models.py`.
