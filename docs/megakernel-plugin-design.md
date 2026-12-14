# Ascend MegaKernel Plugin Integration with SGLang: Unified Design

> This document describes the current design of the sgl-npu-mega plugin integration with SGLang: four-layer ownership, the L1 ↔ L2 contract, lifecycle and timing, execution paths and routing, data ownership, the operator layer, deployment gates and packaging.
>
> Division of labor with `README.md`: the README covers "how to install, how to run, which switches exist"; this document covers "why it is designed this way and which layer owns what".
>
> Every conclusion in this document carries an evidence level: **【code】** verified in code down to file and line; **【doc】** a documentation claim only, not verified in code; **【derived】** inferred from 【code】/【doc】, not validated on device.
>
> This document does not replace upstream SGLang's `kernels/plugin_kernels/README.md` and `plugin_kernels/npu/README.md` — those two are the authoritative description of the L1 contract; this document only compares and supplements.

---

## 0. Positioning and Criteria

The megakernel repo's `docs/megakernel_oss_sync_adaptation.md` is the authoritative document for L4 base sync; this document does not repeat its content.

### 0.1 Three criteria that run through the whole document

To decide which layer a piece of logic belongs to, use these three (the four-layer boundary):

1. **Does it depend on SGLang types or timing points?** Yes → L1/L2; no → L3/L4.
2. **Does it contain model-specific semantics (layer count, head count, packed layout, fusion order)?** Yes → L3; no → L2 or `layers/`/`operators/`.
3. **Does it contain device execution primitives (graph capture, Session, collective, compile cache)?** Yes → L4; no → it does not belong in L4.

---

## 1. Current-State Fact Baseline

### 1.1 The three repos and the dependency shape

| Repo | Local branch | Key facts | Evidence |
| --- | --- | --- | --- |
| `sglang` | `sgl_mega_npu_dev` | NextN integrates with Draft through the existing EAGLE lifecycle | See §3.4 and §3.5 |
| `megakernel` | `oss-sgl-npu-mega` | The top-level Python package is `blade/` (not `python/blockrt`), `setup.py` version `0.3.2` | 【code】`megakernel/setup.py:249`, `megakernel/blade/graph/native.py` |
| `sgl-npu-mega` | `develop` | `version = "0.3.2"`, `dependencies = ["blade==0.3.2"]`, entry point `npu_megakernel = "sgl_npu_mega:register"` | 【code】`pyproject.toml:7-13` |

**L4 ships as the `blade` wheel**: `CMakeLists.txt:8-13` states that operators are compiled into the blade wheel.

**This repo has no submodules**: `.gitmodules` is only a 0-byte file and the `3rdparty/` directory does not exist; the build needs only CANN and the installed `blade`, with no Catlass or SHMEM input.

### 1.2 The L1 contract lives on the fork branch (deployment baseline)

【code】In the fork's `main` of `sglang`:

- `python/sglang/kernels/plugin_kernels/` has `nvidia/` and `amd/`, **but no `npu/`**;
- `python/sglang/srt/kernel_plugins/` has `amd/` and `nvidia/`, **but no `npu/`**.

The two NPU contract files (`plugin_kernels/npu/spec.py`, 64 lines, and `srt/kernel_plugins/npu/binding.py`, 76 lines), the install entry point (`srt/kernel_plugins/npu/__init__.py:install_npu_megakernel`) and the three call sites (`model_runner.py:1261`, `runner_backend/utils.py:111`, `speculative/eagle_megakernel.py:194-199`) exist only on `sgl_mega_npu_dev`.

This is the deployment baseline: the NPU contract exists only on the fork branch and **there is no plan to merge it into SGLang mainline directly**; deployments use `sgl_mega_npu_dev` and periodically merge upstream main.

### 1.3 Actual plugin package structure

```text
sgl_npu_mega/
├── __init__.py            # register(): register two spec paths + install profile_follow / arg_gate
├── _runtime_env.py
├── paths.py               # AscendC payload resolution and blade config injection
├── parallel.py            # ParallelTopology / ExpertPartition (no upper-layer dependencies)
├── integration/           # L2: cross-model shared seams (importing models/ is forbidden)
│   ├── binding.py         # Binding, open_role, replicated_target_decline
│   ├── policy.py          # ModelConstraints, deployment gates, greedy, page_slots, window_fits
│   ├── routing.py         # TargetRoute, agree_target_route, all_admit (no intra-package imports)
│   ├── graph_backend.py   # MegaGraphBackend (subclass of NPUCudaGraphBackend)
│   ├── graph_registry.py  # record_graph / flush_graph_registry / dump_dag_nodes_to_file
│   ├── tensor_bind.py     # address snapshot, copy_into, three-state FieldBinder
│   ├── draft.py           # NpuEagleDraftRuntime (fused draft replay + EAGLE lifecycle)
│   ├── draft_step.py      # Stepwise Draft admission, instance wrappers, and step replay
│   ├── arg_gate.py        # argument-parsing-time warning gate (warn only, does not block startup)
│   ├── supported_models.py # supported model table: arch → ModelConstraints (the arg-time gate consults it; specs reference the same entry)
│   ├── env.py             # plugin-layer environment variable parsing (env_flag / env_int)
│   ├── pd_decode.py       # PD draft KV readiness hook
│   ├── profile_follow.py  # follow the SGLang profiler switch for MK profiling
│   ├── audit.py           # optional numeric audit persisted to disk
│   └── preflight_log.py
├── layers/                # communicator / layernorm / linear / moe / quant_linear
├── operators/
│   ├── native/            # TiledOperator contract with 32 modules and 46 register() sites (TORCH_CAPTURE)
│   └── ascendc/           # moe_init_routing (BaseOp/@register) + src/ + _payload.py
└── models/glm52/          # L3: GLM-5.3/5.2 private
    ├── spec.py            # TARGET / NEXTN + GLM52_CONSTRAINTS
    ├── sglang_bridge.py   # accept / target_shape_ok / Glm52PackedDecodeBridge / NextNBridge
    ├── build.py           # build_runtime (zero-copy weights + host_owned marking)
    ├── adapter.py         # Target = Glm52MegaKernel; NextN + SuffixProposer
    ├── model_args.py      # ModelArgsGLM5 / ForwardBatchInfo
    ├── target_metadata.py # NPU-side stage_target
    ├── glm5_2*.py         # the model itself (kernel / layer / attention / mtp / mtp_graph / mtp_runtime / model / weights / state_dict / dump)
    └── weight_loader.py
```

### 1.4 Dependency direction and guards

【code】`tests/unit/test_layer_boundaries.py` statically locks three rules with AST: `integration/` must not have a `models/` subdirectory and must not import `sgl_npu_mega.models`; `layers/` must not import `models`/`integration`; `operators/` must not import `models`/`integration`/`layers`.

【code】There is one more self-imposed constraint inside `integration/`: `routing.py` deliberately does no intra-package import, so that `binding` / `draft` / `graph_backend` do not form a cycle (`routing.py:1-4`). The imports of `draft` and `graph_backend` in `binding.py` are likewise pushed down into function bodies (`binding.py:196-197`, `216-217`).

---

## 2. Four-Layer Architecture and Ownership (current)

### 2.1 Ownership of the four layers

| Layer | Deliverable | Owns | Does not own | Actual code location |
| --- | --- | --- | --- | --- |
| **L1** host | `sglang` (fork branch) | bucket, warmup, the NPU graph in `_graphs`, `install_npu_megakernel` → `install_megakernels` and the TP pre-check, the `NpuBinding` contract, the three consumption points, the two capture hook lists | Any MK logic, model fusion, Session internals | `kernels/plugin_kernels/npu/spec.py`, `srt/kernel_plugins/npu/{__init__,binding}.py`, `model_runner.py`, `runner_backend/utils.py`, `speculative/eagle_megakernel.py` |
| **L2** integration | `sgl_npu_mega/integration/` | Install gating, hot-path admission, `MegaGraphBackend`, cross-rank voting, tensor binding primitives, profile / draft hooks | How `ForwardBatchInfo` is filled, kernel implementations, C++ Sessions, a specific model's layout | `integration/*.py` |
| **L3** model | `sgl_npu_mega/models/<arch>/` | This model's fusion, layers, `accept`, filling `ForwardBatchInfo` from the host batch and KV pool, how a single graph is captured | Cross-model graph registration, warmup skeleton, parallel coordinates, generic tensor binding | `models/glm52/*.py` |
| **L3** generic | `layers/`, `operators/` | Cross-model layers; operator contracts split by implementation | Any one decoder / attention, SGLang types | `layers/*.py`, `operators/{native,ascendc}/*` |
| **L4** runtime | `blade` wheel (`megakernel` repo) | `MegaCapture`, `GraphUnit`, Session, dependency graph, native sub-function compilation, device static scheduling, SDK communication, `ModelCache` | Any model semantics, any host semantics | `blade/graph/{capture,compile,ops,cache,native}` |

**What can be carried away when changing frameworks is L4.** L3's `models/` is bound to the model, and `layers/`/`operators/` can be plugged in externally; L1/L2 are bound to SGLang and reuse is not a goal.

**L4 has no dependency on `ModelCache`.** Target capture uses `runtime.capture_target_graph` (`capture_units`). Fused Draft uses `adapter.capture_suffix_graph` → `record_suffix`, and stepwise Draft uses `adapter.capture_step_graph` → `record_step`. `MegaGraphBackend` manages the Sessions.

---

### 2.2 Key design decisions

**The plugin route.**

Adopt "explicit host call + `MegaGraphBackend` holding both the NPU graph and the Session". The host calls `npu_binding.graph_backend()` directly on the NPU branch, and the plugin neither patches `resolve_decode_backend` nor REPLACEs platform methods: this keeps host behavior unchanged and does not affect other NPU models.

**Graph ownership.**

The same `shape_key` keeps three artifacts: the parent class's NPU graph in `_graphs` (for fallback), the target Session in `_sessions`, and the short-context verify Session in `_short_verify_sessions`; stepwise draft additionally uses `_step_sessions`. Only one of them is replayed per forward, and when the route is HOST the parent class is used.

**KV and weights.**

The KV pool is allocated by SGLang; the plugin only builds zero-copy per-layer views, with no subclassing and no pool swap; dimensions, dtype, page size and layer count are validated once in `accept`, and swapping the pool raises. Weights go through a zero-copy handoff, with a storage snapshot assertion both before and after the build; only MLA absorption splitting needs an explicit copy (`w_kc` / `w_vc` rebuilt).

**draft.**

Two orthogonal switches control Draft execution. `SGLANG_NPU_MK_DRAFT_DECODE` enables MK Draft, and `SGLANG_NPU_FUSE_DRAFT_DECODE` fuses the recursive steps. The backend replays the whole round in fused mode. In stepwise mode, the native loop replays one step at a time and handles sampling.

**Failure semantics.**

Expected unsupported cases: warn during argument parsing, `prepare` returns `Decline`, the host keeps the native NPU path. Only abnormal arguments (the unsupported variables, illegal switch combinations) and unexpected states (`prepare` raising, signatures inconsistent across ranks, `unit.update` / `replay` exceptions) fail fast; there is no silent per-rank downgrade.

**Scheduling mode.**

Currently `SCHEDULING_MODE=static` is required; `dynamic` is a mode to be supported later, and neither the design nor the code blocks it. When it is not `static`, `open_native_capture()` raises `UnsupportedNativeCapture`, `_capture_unit` logs a warning and discards that Session, and serving falls back to the host NPU graph.

**Package boundary.**

Two wheels: `blade` (L4: graph building, Session, compile cache, AICPU tar) and `sgl-npu-mega` (plugin entry point, models, operator contracts; the package with payload additionally contains `ascendc_ops.so` and `kernels/*.o`). There are only three crossing points: CMake reading the blade config, `set_operator_home()` injecting the operator directory, and the `DT_NEEDED` dependency of `ascendc_ops.so` on `blade/lib`.

**Parallelism and communication.**

The first version supports TP only; cross-rank routing and voting use MIN `all_reduce` / `all_gather_object` on `tp_group.cpu_group`. PD disaggregation reuses the host's existing transport and suffix protocol; the plugin does not build its own communication layer.

**Contract guards.**

`tests/unit/test_layer_boundaries.py` locks the dependency direction with AST; `tests/unit/test_arg_gate.py` locks the fact that "the supported model table = the spec's constraints + the registered architectures"; `scripts/build.sh` imports the plugin entry point and the model adapter layer in a clean environment, to prevent missing pieces in the wheel.

## 3. The L1 ↔ L2 Contract (down to the code)

### 3.1 Registration and discovery

【code】`sgl-npu-mega/pyproject.toml` registers `npu_megakernel = "sgl_npu_mega:register"` in the **`sglang.srt.plugins`** group. This is SGLang's **generic plugin group** (`srt/plugins/__init__.py:29` `GENERAL_PLUGINS_GROUP`), whitelisted with the `SGLANG_PLUGINS` environment variable.

【code】`register()` does only three things; it does not load models and does not touch NPU (`sgl_npu_mega/__init__.py:5-26`):

1. `register_spec(architecture="GlmMoeDsaForCausalLM", path="sgl_npu_mega.models.glm52.spec:TARGET")`
2. `register_spec(architecture="GlmMoeDsaForCausalLMNextN", path="sgl_npu_mega.models.glm52.spec:NEXTN")`
3. `install_profile_follow()` and `install_arg_gate()`. `Binding.graph_backend()` installs the NextN runtime when it creates the Draft graph backend (§5.5).

【code】`find_spec(architecture)` (`plugin_kernels/npu/spec.py:46-64`): empty registry → `RuntimeError` (telling you to install a provider and check `SGLANG_PLUGINS`); multiple paths for the same architecture → `RuntimeError` (the conflict is reported by the TP pre-check); the object the path points to is not a `MegakernelSpec` → `TypeError`.

### 3.2 Contract types (actual members)

【code】`sglang/python/sglang/kernels/plugin_kernels/npu/spec.py`:

| Type | Members | Semantics |
| --- | --- | --- |
| `PreparationView` (frozen dataclass) | `model`, `token_to_kv_pool`, `physical_slots: bool` | The first argument of `prepare`. `physical_slots = not runner.runner_ids.is_translating and not allocator.hands_out_virtual_ids` |
| `Decline` (frozen dataclass) | `reason: str`, `expected: bool = False` | A refusal from `prepare`. `expected=True` means a deliberate close, which the host logs at info level; everything else is logged as a warning |
| `NpuBinding` (Protocol) | `role: str`, `mode: str`, `build(model) -> None`, `graph_backend(runner, enable_memory_saver) -> Any`, `draft_runtime(worker) -> Any` | The object returned when `prepare` succeeds |
| `MegakernelSpec` (frozen dataclass) | `role: Literal["target","nextn"]`, `prepare: Callable[[PreparationView, Any], Union[NpuBinding, Decline, None]]` | The registry stores only the `module:attr` string and imports at lookup time |

**The second argument of `prepare` is `resolved_view(runner.server_args)`**, i.e. the resolved configuration view, not `ServerArgs` itself (`srt/kernel_plugins/npu/binding.py:29`).

**Members the plugin-side `Binding` has beyond the Protocol** (not read by the host, internal to the plugin): `steps`, `bridge`, `pd_decode`, `constraints`, `vote_mode`, `runtime`, `hits`, `audit`, `counters`, `dispatch_counts`, `target_route()`, `record()`, `hit()`.

### 3.3 Install and TP pre-check

【code】The entry point is `srt/kernel_plugins/npu/__init__.py:install_npu_megakernel` (gate: `runner.device == "npu"` and `get_exec().kernel.enable_npu_megakernel`), which in turn calls `binding.install_megakernels` (`srt/kernel_plugins/npu/binding.py:14-76`); the call site is `model_runner.py:1261` (inside `init_attention_backends`, **after the attention backend is built and before graph capture**):

```
architecture = type(runner.model).__name__
group = get_parallel().tp_group.cpu_group          # outside the try: a broken parallel state lets this rank raise
try:
    spec = find_spec(architecture)                 # no spec → decline
    (spec.role == "nextn") != runner.is_draft_worker → decline
    cfg = resolved_view(runner.server_args)
    outcome = spec.prepare(PreparationView(...), cfg)
    Decline → decline; otherwise npu_binding = outcome
    signature = (architecture, role, mode, speculative_num_steps, speculative_num_draft_tokens)
except Exception as exc:
    error = f"{type(exc).__name__}: {exc}"

ranks = all_gather_object((signature, error, decline))
any rank has an error            → RuntimeError (startup fails)
some rank's signature is None    → all return None (log info/warning)
signatures are inconsistent      → RuntimeError
otherwise                        → npu_binding.build(runner.model)
```

**Four invariants**:

1. **There must be no TP collective during `prepare`** — voting is done uniformly by the host's `all_gather_object`.
2. A refusal must go through the `Decline` return value, not through raising or a message substring (the host decides `expected` with `isinstance`).
3. A bare `None` is treated as an "unexpected refusal" and logged as a warning.
4. Inconsistent signatures (ranks choosing different role/mode/step counts) fail startup outright, with no silence.

### 3.4 The three consumption points

| Consumption point | Host code | Plugin implementation | Semantics |
| --- | --- | --- | --- |
| decode graph backend | `runner_backend/utils.py:111` | `Binding.graph_backend(runner, enable_memory_saver)` | Returning `None` makes the host use `NPUCudaGraphBackend` |
| Draft runtime | NextN graph backend initialization | `Binding.draft_runtime(worker)` | Installs `NpuEagleDraftRuntime` during initialization |
| build | `srt/kernel_plugins/npu/binding.py:74` | `Binding.build(model)` | Zero-copy weight handoff + pointer assertions before and after |

**The host does not call `hit` / `record` / `target_route`**; those are the plugin's own instrumentation and routing.

### 3.5 Draft replay entry point

`NpuEagleDraftRuntime.begin_draft_round()` selects the Session for fused Draft. `MegaGraphBackend.replay()` checks the selected backend, shape key, and actual batch size before replay.

`_draft_shape_key()` constructs the shape key from the actual batch size, sampling variant, and attention variant. A batch without a matching Session uses the native graph or native eager execution.

---

## 4. Lifecycle and Host Integration Timing

| Timing point | Trigger | What the plugin does | Failure semantics |
| --- | --- | --- | --- |
| **T0 process start** | SGLang `load_plugins()` → entry point | `register()`: register two string paths; install the profile follow hook; install the argument-parsing-time warning gate (`arg_gate`). The stepwise draft slots are called by the host on the runtime and need no installation | Hook installation failure is only logged and does not affect startup |
| **T1 after attention is ready** | `ModelRunner.init_attention_backends` → `install_npu_megakernel` → `install_megakernels` | `spec.prepare`: `open_role` runs the common gating + the model `accept` (validating weight and KV pool layout) | `Decline` → everyone falls back to native; exception → startup fails |
| **T2 build** | End of `install_megakernels` | `Binding.build(model)`: snapshot weight storage → `build_runtime` → assert that host weights were not moved/released | Assertion failure → `RuntimeError` |
| **T3 graph capture** | The bucket loop of the decode / draft graph runner → `MegaGraphBackend.capture_one` | First obtain the capture batch: use `capture_inputs` directly if non-empty; otherwise temporarily attach a hook to the host's `ModelRunner.capture_head_hooks` (target) or `capture_tail_hooks` (nextn) to remember the real batch. All ranks do one MIN vote on the route; the host NPU graph is **always** captured; when the route is not HOST an MK Session is captured as well; short-context verify captures a third one | `UnsupportedNativeCapture` / `rejected` / multi-segment → drop that Session, the NPU graph is still usable |
| **T4 replay** | graph runner → `MegaGraphBackend.replay` | `target_route()` selects the Session; `unit.update(info, ids, positions)` → `unit.replay()`; the output is copied into the plugin's double buffer | Route is HOST → `super().replay()` |
| **T5 Draft replay** | `NpuEagleDraftRuntime` selects a Session once per round | The backend replays the whole round in fused mode, or one step at a time from the native loop in stepwise mode | Use native Draft if no Session is selected |

---

### 4.1 Registration and discovery

The host's `load_plugins()` scans the entry point group `sglang.srt.plugins`, filters by the `SGLANG_PLUGINS` whitelist and then loads `npu_megakernel = "sgl_npu_mega:register"`. `register()` does only three things: register two `module:attr` paths (`TARGET` / `NEXTN` in `models/glm52/spec.py`), install `profile_follow` (AFTER hooks on `_start_profile` / `_stop_profile`), and install `arg_gate` (an argument-parsing hook). It does not import models and does not initialize NPU; model import is deferred until the host looks up the spec by architecture.

The host-side contract is only two files: `python/sglang/kernels/plugin_kernels/npu/spec.py` (`PreparationView` / `Decline` / `NpuBinding` / `MegakernelSpec` / `register` / `find_spec`) and `python/sglang/srt/kernel_plugins/npu/{__init__,binding}.py` (install and TP pre-check).

### 4.2 Argument-parsing time

`arg_gate` runs while the host parses `ServerArgs`:

1. `resolved_view(server_args)` yields the same resolved view as `prepare`;
2. the architecture name is taken from the host memo's `hf_config.architectures`;
3. look up that architecture's `ModelConstraints` in `SUPPORTED_MODELS` in `integration/supported_models.py`; if not found, return silently (not this plugin's model);
4. run pure configuration checks with `linear_config_failures`; a hit only logs a warning (once per process per set of reasons) and **does not block startup**.

Only "abnormal arguments" fail immediately: `MK_FUSED_DRAFT` / `SGLANG_ASCEND_DRAFT_MODE` raise `ValueError` directly in `policy.draft_mode()`; `FUSE=1` with `DRAFT=0` likewise raises.

Expected "unsupported" cases do not block startup: the real admission is in `prepare` in §4.3, and when it returns `Decline` the host logs info/warning and keeps the native NPU graph; only unexpected states (`prepare` raising, signatures inconsistent across ranks) raise `RuntimeError`. The NV-style semantics of "list all disable reasons at once and block at startup" are not adopted — this is a deliberate contract.

### 4.3 Install, build and admission

After building the attention backend, `ModelRunner.init_attention_backends` calls `install_npu_megakernel` (`model_runner.py:1261`), which in turn enters `install_megakernels`. The flow is fixed as:

| Step | Content | Failure semantics |
| --- | --- | --- |
| Gate | `runner.device == "npu"` and `enable_npu_megakernel` | If not satisfied, return directly and the host keeps the native path |
| Lookup | `find_spec(architecture)`; raises if the registry is empty or paths conflict | `RuntimeError` / silent decline |
| Role | Decline when `(spec.role == "nextn") != runner.is_draft_worker` | Log info/warning |
| Admission | `spec.prepare(PreparationView(...), resolved_view(...))`: common gating + model `accept` (weight and KV pool layout) | Returns `Decline` → fall back to native; exception → startup fails |
| Aggregate | Each rank `all_gather_object`s the signature and error | Any rank raising or inconsistent signatures → `RuntimeError` |
| Build | `Binding.build(model)`: snapshot host storage → `build_runtime` → assert addresses/byte counts unchanged | Assertion failure → `RuntimeError` |

The build stage also completes three things: zero-copy weights (`state_dict(keep_vars=True).detach()`), `host_owned` marking (preprocessing must not release these storages), and the identity assertion for the shared embedding. If the loader has split the KV-B absorbed weights into `w_kc` / `w_vc`, `build.py` rebuilds a storage owned by the runtime from them, for `preprocess_weights` to release.

### 4.4 The host data plane for capture

`MegaGraphBackend.capture_one(shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None)` has two sources for the batch:

- When `capture_inputs` is non-empty, use it directly (a host contract extension point; both runners currently pass `None`);
- otherwise temporarily attach a "remember the batch" hook to the host: target uses `ModelRunner.capture_head_hooks` (`hook(runner, forward_batch)`), nextn uses `capture_tail_hooks` (`hook(runner, out, forward_batch, num_tokens)`), and it is removed after the host capture finishes.

Routing and capture: `target_route` first gives a local conclusion from replicated inputs (`forward_mode`, batch size, `greedy`, `window_fits`, shape), and `agree_target_route` closes it with a TP MIN `all_reduce`; the host NPU graph is **always** captured (`capture_native()`), an MK Session is captured when the route is not HOST, and short-context verify captures a third one. `UnsupportedNativeCapture`, `rejected` or a multi-segment graph all discard that Session and keep the NPU graph.

`capture_native()` runs exactly once and cannot be skipped: it is the only call that produces `_graphs[shape_key]`, which the fallback, the draft main path and `can_run()` all depend on; what is extra are 1–2 MK-side `record()` forwards. When the same shape is captured again, the previous Session is closed before the new one is written (`_capture_session`'s `previous` handling + `_close_unit`). At the end of each bucket capture, the elapsed time and the allocated-memory delta are logged (`graph_backend.capture_one`).

### 4.5 Replay and the draft entry points

- target: `MegaGraphBackend.replay(shape_key, batch)` calls `target_route` to pick a Session or fall back to the parent class; exceptions from `unit.update(...)` / `unit.replay()` propagate directly (no silent per-rank fallback), and the output is copied to the host via the double buffer.
- Fused Draft (`decode_loop`). `begin_draft_round()` selects a Session by actual batch size, and `MegaGraphBackend.replay()` checks the shape before replay.
- Stepwise Draft (`native`). `_prepare_stepwise()` selects one single-step Session per round. `run_step()` replays each step from the native loop and returns logits. A round without a matching Session uses the native path.

### 4.6 No patching of platform methods on the host side

`NPUSRTPlatform` exposes device attributes and has no factory hooks such as `post_load_model`, `get_kv_pool_cls`, or `get_graph_runner_cls`. The integration uses the plugin entry point, a direct host call, AFTER hooks, and the EAGLE lifecycle.

- the entry point only has `register()` registering strings and does no patching;
- the install point is consolidated in `init_attention_backends`, completing admission and build in one go;
- observability capabilities (profile, PD handoff) use AFTER hooks from `HookRegistry`;
- Draft uses the EAGLE lifecycle. In stepwise mode the plugin binds single-step execution on the current worker instance.

This does not affect other NPU models and does not rely on `_propagate_patch` to fix stale bindings; the cost is that the plugin must follow the host's explicit call sites, and on upgrade the boundary tests in §1.4 and the three consumption points in `§3.4` are the reference.

## 5. Execution Paths and Routing

### 5.1 Target: at most three graphs per shape

【code】`MegaGraphBackend` (`integration/graph_backend.py`):

| Artifact | Where it lives | Coverage |
| --- | --- | --- |
| Host NPU graph | Parent class `_graphs[shape_key]` | Batches with non-greedy sampling, out-of-window, layout mismatch or no admission; **always captured** |
| Generic MK Session | `self._sessions[shape_key]` | Admitted decode / verify |
| Short-context Session | `self._short_verify_sessions[shape_key]` | verify with `rows == bs * (steps+1)` and `max(seq_lens) + steps + 1 <= bridge.index_topk` |

`uses_capture_batch = True` is kept as a host contract extension point: the host does not currently read this flag, and both runners pass `capture_inputs=None`; when `capture_inputs is None`, `capture_one` temporarily attaches a "remember the batch" hook to `runner.model_runner.capture_head_hooks` (target) or `capture_tail_hooks` (nextn), removes it after the host capture finishes, and uses that real batch for the admission decision.

Host call signatures (the plugin hooks must match): head is `hook(runner, forward_batch)` (`decode_cuda_graph_runner.py:1523`), tail is `hook(runner, out, forward_batch, num_tokens)` (`decode_cuda_graph_runner.py:1582`, `eagle_draft_cuda_graph_runner.py:422-427`). `plugin_kernels/npu/README.md` has written these two hook lists into the contract.

**Only one is replayed per forward.**

### 5.2 Target routing

【code】`Binding.target_route(batch, *, generic_ready, short_ready, capture=False)` (`binding.py:218-266`):

```
forward_mode is not decode / target_verify           → HOST
generic_ready and input_embeds is None
  and (capture or greedy(batch))
  and batch_size > 0
  and out_cache_loc.numel() == rows
  and bridge.supports_batch_layout(batch, mode, steps=steps, capture=capture)
  and window_fits(batch, rows // bs)                → GENERIC
      and additionally meeting the short conditions  → SHORT
otherwise                                            → HOST
```

The model bridge's `supports_batch_layout` checks the input layout. `can_use_short_context` checks the short-context variant after layout admission. **`greedy` is not checked during capture** (the capture batch has no `sampling_info`); it is only checked at replay time.

### 5.3 Cross-rank voting

【code】`routing.py` uses a **MIN `all_reduce`** on `tp_group.cpu_group`: `agree_target_route(local)` takes the minimum route over all ranks, `all_admit(local)` takes whether all ranks are non-zero.

`vote_mode` is decided by `SGLANG_NPU_MK_TP_VOTE` (`binding.py:128-141`):

| Mode | Behavior | Default |
| --- | --- | --- |
| `replicated` | **No per-step voting.** Premise: the scheduler's batch and the availability of captured graphs are replicated across TP ranks, so each rank reaches the same conclusion locally | Default for non-PD deployments |
| `auto` | Skips the collective only when "the HOST conclusion follows solely from replicated inputs (forward mode, batch size, `greedy`, `window_fits`)"; votes only when divergence could arise from rank-local conditions (shape, handoff, PD readiness) | Must be set explicitly |
| `always` | Votes every step | **Forced for PD decode**, and the environment variable is ignored (with a warning) |

**The safety condition for skipping the vote** is guaranteed by `replicated_target_decline` (`binding.py:41-66`) and `replicated_draft_decline` (`draft.py:11-29`): every branch that returns `True` also makes some condition of the GENERIC route fail, so "True implies every rank's route is HOST" and all ranks can skip the collective together without deadlocking. This invariant is the entire basis on which the replicated mode holds and **must be written into the contract**: any newly added admission condition that might hold on only some ranks must go through the `auto`/`always` voting path.

### 5.4 Fused draft (`decode_loop`)

【code】Switches: `SGLANG_NPU_MK_DRAFT_DECODE=1` and `SGLANG_NPU_FUSE_DRAFT_DECODE=1` (the latter defaults to `0`).

- Capture. `NextNBridge.prepare_capture()` prepares the recursive inputs and provides the `adapter.capture_suffix_graph()` callback. The backend stores the fused Session.
- Replay. `begin_draft_round()` uses `can_decode()` to check greedy sampling, `hot_token_id`, seed, KV write slots, and the window. TP admission follows the configured mode. On a hit, `MegaGraphBackend.replay()` replays the Session and returns a proposal containing token IDs shaped `(bs, steps)`.
- Selection builds the shape key from the actual batch size (§3.5). Replay also checks `runner.raw_bs == shape_key.size`.
- **MK handles sampling** (`SuffixProposer.identity_recurrent_sampling = True`), so the batch must be greedy. Fused replay returns the candidate tokens and tree structure. Native Verify still handles acceptance.
- When the long-context Draft reuses the first-step QLI, `NextNBridge.suffix` keeps the visible length of the first-step KV through `fixed_prefix`.

### 5.5 Stepwise Draft (`native`)

【code】Stepwise Draft uses `SGLANG_NPU_MK_DRAFT_DECODE=1` and `SGLANG_NPU_FUSE_DRAFT_DECODE=0`. `Binding.graph_backend()` creates a `MegaGraphBackend` for NextN.

| Entry point | Purpose |
| --- | --- |
| `NpuEagleDraftRuntime._prepare_stepwise()` | Checks admission once per round inside `can_run_graph()`. A selected step Session sends execution through the native Draft loop. Without a matching Session, the original `can_run_graph()` decides. |
| `draft_step.install_forward_dispatch()` | Wraps `draft_forward` and `draft_runner.forward` on the current worker. The replacement runs only for the batch that selected a Session for the round. |

`draft_step.eligible()` checks Decode mode, capture state, and the window. The model bridge checks the seed tokens `(bs, 1)`, positions `(bs,)`, write slots `(bs * steps,)`, and compatible bf16 hidden-state shape. The actual batch size must match the capture shape. TP admission uses the local result in `replicated` mode and `all_admit()` in the other modes.

`draft_step.run_step()` uses `execute_draft_step()` to replay the single-step Session and passes the hidden states to the logits processor. The native loop handles sampling, including non-greedy batches.

The single-step Session is recorded by `MegaGraphBackend.capture_one()` alongside the native capture and stored in `_step_sessions[shape_key]`; `cleanup()` closes it as well, and the three replay paths share `_replay_session()`.

### 5.6 Fallback matrix

| Situation | Falls back to | Visibility |
| --- | --- | --- |
| `find_spec` has no matching architecture | Fully native path | The host logs a decline |
| Gate not passed (config / pool layout / switch) | Fully native path | `Decline`, `expected` decides info or warning |
| Any rank's prepare raises | Startup fails | `RuntimeError` (listing all ranks) |
| Signatures inconsistent across ranks | Startup fails | `RuntimeError` |
| Some rank refuses graph capture | All ranks discard that shape's Session | The NPU graph is still usable |
| Session `rejected` or multi-segment | Discard that Session | warning |
| Non-greedy / out-of-window / shape mismatch at replay | That shape's NPU graph | `hit("host_*")` counter |
| No matching fused Draft Session | Native Draft graph or native eager execution | Use the native path |
| `unit.update` / `unit.replay` raises (address drift, etc.) | **No fallback, the exception propagates to the host** | No silent per-rank fallback |
| Stepwise Draft round fails `eligible()` or has no matching Session | Native graph or native eager execution | The original `can_run_graph()` decides |

---

## 6. Data Ownership: Zero-Copy Weights and KV

### 6.1 Weights

【code】`build.py:4-49` `_rank_local_weights(model)` returns `(weights, host_owned)`: `weights` is the `detach()` view of `state_dict(keep_vars=True)`; `host_owned` is the set of `data_ptr`s of those storages. On the runtime side, `mark_host_owned_storages(host_owned)` marks "these addresses still belong to the host; preprocessing must not release or resize them".

【code】`Binding.build` (`binding.py:184-192`) takes a `_weight_storages` snapshot both before and after `build_runtime`, and raises `RuntimeError` if an address or byte count changes. Reason: the host model keeps using these addresses for eager prefill and its own NPU graph; if the storage is released it becomes reclaimed device memory and the native path silently reads dirty data.

【code】`build.py:92-99` additionally asserts that BlockRT did not copy the shared embedding (the `data_ptr` of `runtime` and of the host's `embed_tokens.weight` must be identical).

【code】KV-B absorbed weights: if the loader has already released `kv_b_proj.weight`, `build.py:22-48` rebuilds a storage owned by BlockRT from the host's `w_kc`/`w_vc` (which `preprocess_weights` may release). The measured cost of that rebuild is `3,670,016 B` per layer per rank at TP=8 (`w_kc` 1,572,864 + `w_vc` 2,097,152), about `286.26 MB` over 78 layers, plus `3.67 MB` for the MTP layer, roughly `289.93 MB/rank` for target+draft.

### 6.2 KV

**SGLang allocates and owns the pool; the plugin does not subclass it, does not swap it and does not manage device memory on its own.** 【code】After `sglang_bridge.accept()` validates, `Glm52PackedDecodeBridge._get_shared_cache(pool)` (`sglang_bridge.py:302-364`) takes `pool.get_key_buffer(layer_id)`, `pool.get_index_k_buffer(owner)` and `pool.get_index_k_scale_buffer(owner)` for each layer, builds **zero-copy** per-layer views with `detach()` + `view(-1, width)`, and asserts `view.data_ptr() == tensor.data_ptr()`.

What `accept` validates (`sglang_bridge.py:76-139`, `_validate_pool` 203-257):

- `model_type == "glm_moe_dsa"`, quantization `modelslim`, the pool is `NPUMLATokenToKVPool`;
- `page_size == 128`, `index_page_size == page_size`, `index_size == size`, `index_kpool == 1`, `use_fia_nz` is false;
- `dsa_kv_cache_store_fp8` is true, `dtype == float8_e4m3fn`, `store_dtype` consistent, `kv_cache_dim == 512 + 4*4 + 64*2 == 656`, `kr_cache_dim == 0`;
- dimensions `(kv_lora_rank, qk_rope_head_dim, index_head_dim) == (512, 64, 128)`; `rope_interleave` is true;
- the embedding must be replicated (otherwise `SGLANG_ENABLE_EMBED_REPLICATION=1` is required); draft requires `num_nextn_predict_layers == 1`;
- the pool must contain the complete decoder (`layer_num == num_hidden_layers`).

**Pool-swap protection**: `_shared_cache` remembers `id(pool)`, and raises if the pool changes (`sglang_bridge.py:305-310`). Capture-time buffers are held by the plugin and the host hands over new tensors every step; address drift is reported by `tensor_bind.verify_persistent_addrs` / `verify_bound_tensor` rather than silently replayed.

### 6.3 Output

【code】`MegaGraphBackend._copy_output` (`graph_backend.py:344-362`) uses a **double buffer** to copy the Session output out before handing it to the host: two buffers per key are used alternately, so the returned tensor survives the next replay and is overwritten by the replay after that; a change in shape/dtype/device raises and requires rebuilding the graph. `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` is already rejected at install time, so the combination "replay output competing with the overlap plan for the same buffer" does not exist.

---

## 7. The Operator Layer

### 7.1 Three implementation styles coexist

| Directory | Shape | Serving path | Evidence |
| --- | --- | --- | --- |
| `operators/native/` | The `TiledOperator` contract with 32 modules and 46 `register()` sites, keyed by `aten::` / `npu::` overloads; hooked into `MegaCapture(native_ops=...)` by `TORCH_CAPTURE` | **Main path** | 【code】`operators/native/__init__.py:35+`, `policy.open_native_capture` |
| `operators/ascendc/` | One operator, `moe_init_routing`, using `AscendCOp` + `@register` from `blade.graph.ops`; C++ sources in `ascendc/src/`; `_payload.py` calls `ensure_operator_home()` and then loads `ascendc_ops.so` at import time | **On the serving path** | 【code】`models/glm52/glm5_2_layer.py:489-491` `from ...ascendc.moe_init_routing import try_direct_route` |
| `operators/triton/` | The directory and operators do not exist yet; add them in the same shape as `ascendc/` when needed (this is a supported direction, not the current state) | None | 【code】`sgl_npu_mega/operators/` currently has only `native/` and `ascendc/` |

`open_native_capture()` (`policy.py:24-33`) is the only construction point for native graph capture: it requires `SCHEDULING_MODE == "static"` and a device name starting with `Ascend950`, otherwise it raises `UnsupportedNativeCapture`, `MegaGraphBackend._capture_unit` drops that Session, and the already captured NPU graph stays usable. `SCHEDULING_MODE=dynamic` is a mode to be supported later and is not blocked today: MK does not capture, logs a warning and falls back to the host NPU graph (§10.7 D1). `open_glm_capture` is kept as a compatibility alias (locked by `tests/unit/test_policy_constraints.py`).

The semantics of `try_direct_route` are "narrow to the small-batch window where direct ranking beats the generic SDK routing, otherwise fall back" (`moe_init_routing.py` docstring, `DIRECT_ROUTE_MAX_ROUTES = 128`). A failed `_payload.py` load only logs a warning and returns `None`; hitting the window without a payload logs **one** warning and falls back (`_warn_missing_payload`), and the server keeps running. A hand-written operator is therefore a **per-operator, per-window targeted optimization**, not a wholesale fallback of the operator layer to the hand-written route.

Division of labor in the operator layer: `operators/native/` is the operator contract on the serving path; `operators/ascendc/` holds hand-written AscendC sources (only `moe_init_routing` today) plus the packaged runtime payload; `operators/triton/` has no directory yet and would get on-demand hand-written Triton operators in the same shape when needed.

`paths.py` also keeps the old payload name `blockrt_ops.so` as an alias of `ascendc_ops.so` (`LEGACY_PAYLOAD_SO_NAME`, locked by `tests/unit/test_paths.py`). Neither repo resolves `MK_CATLASS_ROOT` / `SHMEM_HOME_PATH` any more: a future hand-written CUBE/MIX operator that needs Catlass headers must reintroduce a header source (a submodule or the version bundled with CANN) and restore the include resolution.

---

## 8. Deployment Gates and Switch Inventory

### 8.1 Server arguments

| Argument | Requirement | Where it is checked |
| --- | --- | --- |
| `--enable-npu-megakernel` | Must be true (default `False`) | `srt/kernel_plugins/npu/__init__.py:5` (reads `get_exec().kernel.enable_npu_megakernel`); field definition `arg_groups/fields/exec_.py:279` |
| `device` | `npu` | `policy.linear_config_failures` |
| `page_size` | `128` (GLM-5.3/5.2's `ModelConstraints`) | Same as above |
| `kv_cache_dtype` | `fp8_e4m3` | Same as above |
| `tp_size` | `8` | Same as above |
| `disaggregation_mode` | `null` or `decode` | Same as above |
| `disable_overlap_schedule` | Must be false | Same as above |
| `attn_dp_size` / `dwdp_size` / `pp_size` / `dp_size` / `ep_size` / `attn_cp_size` / `moe_dp_size` / `dcp_size` | All 1 | Same as above |
| `cuda_graph_config.decode.backend` | `full` (treated as `full` when the config is missing) | `binding.open_role` |
| `enable_return_hidden_states` / `enable_return_routed_experts` / `enable_return_indexer_topk` / `enable_hisparse` / `enable_hierarchical_cache` / `enable_watermark` / `enable_lora` / `enable_two_batch_overlap` / `speculative_adaptive` / `enable_multi_layer_eagle` / `speculative_use_rejection_sampling` | All false | `policy.linear_config_failures` |
| `return_hidden_states_mode` | Must be `None` | Same as above |
| `speculative_algorithm` | `None`, or `NEXTN`/`EAGLE` with `topk == 1`, `num_steps > 1`, `num_draft_tokens == num_steps + 1` | Same as above |
| `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` | Must be false | `binding.open_role` |
| request id | Must be a physical slot (`physical_slots`) | `binding.open_role` |
| embedding | Must be replicated (otherwise `SGLANG_ENABLE_EMBED_REPLICATION=1`) | `sglang_bridge.accept` |

**The model-dependent constants of the gates have been parameterized**: `ModelConstraints(page_size, kv_cache_dtype, tp_size, max_window)` is passed into `open_role` by `GLM52_CONSTRAINTS` in `models/glm52/spec.py`, and the comparison logic stays in `integration/policy.py`. A second model will no longer be blocked by GLM constants.

### 8.2 Environment variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `SGLANG_NPU_MK_DRAFT_DECODE` | Whether MK executes the draft model | Follows `SGLANG_NPU_FUSE_DRAFT_DECODE` when unset |
| `SGLANG_NPU_FUSE_DRAFT_DECODE` | Whether the recurrence steps are fused (`1` → `decode_loop`, `0` → `native`) | `0` |
| `SGLANG_NPU_MK_TP_VOTE` | `replicated` / `auto` / `always` | `replicated`; PD decode forces `always` |
| `MK_PROFILE_FOLLOW_SGLANG` | profile follows the SGLang profiler | On |
| `SGLANG_PROFILE_V2` | profile-follow does not support v2 | — |
| `MK_PROFILE_DIR` | DAG dump directory | `operator_home()/tools/profile`, then falling back to `<cwd>/tools/profile` |
| `MK_PROFILE_MAX_STEPS` | Number of AICore collection steps per graph in the follow window; an illegal value only closes this MK window | `2`; explicit `0` means unlimited |
| `MK_PROFILE_WINDOW_ID` | Internal ID of the follow window, used by C++ to reset the per-graph step counter | Generated automatically for the window; manual setting is not recommended |
| `MK_PROFILE_STRICT` | Return upward when the device profile export/validation fails | Off |
| `MK_HOST_PROFILE_MAX_MB` | Upper bound of the host profile buffer (MiB) | `1024`; hard cap `16384` |
| `SGLANG_PLUGINS` | SGLang generic plugin whitelist (must include `npu_megakernel`) | Unrestricted |
| `MK_CACHE_DIR` | L4 compile cache root | `${XDG_CACHE_HOME:-~/.cache}/megakernel` |

The operator payload root is not passed through an environment variable: `paths.ensure_operator_home()` calls `blade.graph.constants.set_operator_home()`, and the C++ side reads it from `SessionDesc.megaKernelHome`. No `MK_OPERATOR_HOME` override is provided.

The in-graph page table width is derived automatically by `page_slots()`: `context_length/page_size` rounded up to a power of 2, with a lower bound of 128; no environment variable override is provided. For dump, debugging and audit variables (`MK_DUMP_*`, `MK_GLM52_MTP_DEBUG`, `MK_GLM52_WEIGHT_DEBUG`, `MK_DISPATCH_LOG_EVERY`, `MK_VOTE_TIMING`, `MK_AUDIT_*`) see [debug](debug.md).

**`MK_PROFILE_DIR` is resolved uniformly by `graph_registry.profile_dir()`**: `MK_PROFILE_DIR` → `blade.graph.constants.operator_home()/tools/profile` → `<cwd>/tools/profile`. Both the DAG dump at graph build time and copying the old DAG dump into the capture directory when closing the window share this chain.

When troubleshooting "where did the DAG dump get written", you only need to look at `MK_PROFILE_DIR` and `profile_dir()`.

**Variables that raise on sight**: `MK_FUSED_DRAFT`, `SGLANG_ASCEND_DRAFT_MODE` — `policy.py:41-47` raises `ValueError` when it sees them.

**Switch consistency**: `SGLANG_NPU_FUSE_DRAFT_DECODE=1` with `SGLANG_NPU_MK_DRAFT_DECODE=0` → `ValueError` (MK cannot fuse the draft steps of a model it does not execute).

---

## 9. Open Questions

### 9.1 Known issues

Items not verified on the device side are tracked only in [known_issues.md](known_issues.md) and are not registered again here.

### 9.2 Reserved extension points and hidden risks

The following capabilities currently have no production user; the code is kept and they are only noted in the documentation:

- **The captured-launch path** (`note_opaque_launch` / `bindCapturedIo`): the entry point is explicitly
  rejected by `Session::build()`. Before reviving it, the overlap check between the two slot tables
  and the 8-byte alignment check of `writeCapturedU64` must be added; `note_opaque_launch` has zero calls and waits for the producer to come back and reuse it.
- **`uses_capture_batch` and the `capture_inputs is not None` branch**: host contract extension points. The host currently
  does not read that flag, and both runners pass `capture_inputs=None`; `capture_one` uses the capture hook to get the real batch.
- **`_capture_inputs`** (write-only): an extension point, cleared before every shape, and possibly re-enabled during performance tuning.
- **`draft_kv_ring` paged draft KV**: an extension point only, not implemented today; the readiness condition still requires `draft_kv_ring is None`.
- **`fused_extend` (`sglang_fused_extend_abi` / `forward_mtp_sequence`)**: the code is kept in `glm5_2_mtp_runtime.py` and `clear_graph_cache` still clears `_fused_extend_graph_runner`, but there is no serving call site in the three repos or the plugin, so it is not open today.
- **The lazy `preprocess_weights()` in `glm5_2_attention.py`**: currently unreachable (`build.py:87-103` guarantees
  `mark_host_owned_storages` runs first), but if the order is broken it would `resize_(0)` the host's live weights, which is
  a use-after-free-shaped hazard; this constraint must be preserved when changing the initialization order.

## 10. Wheel Packaging and Deployment

### 10.1 Three-repo packaging order

**sglang → blade (megakernel) → sgl-npu-mega**; all three must use the same Python interpreter and the same CANN.

Why the order cannot change:

1. Install sglang first: the plugin is discovered through the generic entry point `sglang.srt.plugins`, so the host side must have the NPU contract (§1.2); also, the clean-environment check in this repo's `scripts/build.sh` imports the SGLang plugin path (it validates `MegaGraphBackend` only when sglang is installed).
2. Then install `blade`: `sgl-npu-mega/pyproject.toml` depends on `blade==0.3.2`; the plugin's CMake uses `blade/cmake/megakernelConfig.cmake` from the installed blade to do `find_package(megakernel)`. **The source tree does not contain this cmake file, so the source tree cannot be used as the blade for building**.
3. Install the plugin last.

【code】The "three-repo order" section of `sgl-npu-mega/README.md` states exactly this order and points to `../megakernel/README.md` for the complete steps (including sglang wheel packaging, blade wheel packaging and AICPU registration).

Common environment (given by the README; recommended before deployment):

```bash
export ROOT=/path/to/mega_oss
export PY=/path/to/python3
export CANN_DIR=/usr/local/Ascend/cann-9.2.0
source "$CANN_DIR/set_env.sh"
export PATH="$(dirname "$PY"):$PATH"
unset PYTHONPATH MEGA_KERNEL_HOME MK_SOURCE_DIR
```

### 10.2 Package boundary (dual wheel)

| | `blade` (PyPI name, repo `megakernel`) | `sgl-npu-mega` (import name `sgl_npu_mega`) |
| --- | --- | --- |
| Version | `0.3.2` | `0.3.2` |
| Owns | Graph building, `libpkruntime.so`, `libbuildGraph.so`, `libmk_system_builder.so`, `blade_rt` / `blade_schema`, callback, AICPU tar, public headers, `megakernelConfig.cmake` | Plugin entry point, models, Native operator contracts; the package with payload additionally contains hand-written AscendC sources, `ascendc_ops.so`, `kernels/*.o`, `artifacts.json` (with `operator_so`) |
| Does not own | Operator `.o`, `ascendc_ops.so`, SGLang models | Blade runtime libraries, CANN |
| Build dependencies | CANN (`ASCEND_TOOLKIT_HOME`), torch, torch_npu, pybind11 | A pure Python package needs only Python / setuptools; the package with payload additionally needs `blade` and CANN |
| Runtime dependencies | CANN's `libascendcl.so` and friends must be findable before process start | `blade==0.3.2`; `blade/lib` must be findable before process start |

**There are only three crossing points**:

- The plugin's CMake imports the installed `blade` to get the cmake config;
- the hand-written operator path hands the operator directory to blade through `blade.graph.constants.set_operator_home()`, and hands the absolute path of each `.o` to `blade.graph.artifacts.declare()`;
- the `DT_NEEDED` of `ascendc_ops.so` includes `libmk_system_builder.so`, which lives in `blade/lib` and not in the operator directory, so `blade/lib` must be put into `LD_LIBRARY_PATH` before process start (`python -m blade.env` takes care of this).

The authoritative list of L4's external interfaces is the megakernel repo's `docs/blade算子开发指南.md` and `blade/graph`; this document does not copy it. The plugin depends on only four kinds of entry points: `blade.graph.constants.set_operator_home()` (injecting the operator payload root), `blade.graph.artifacts.declare()` (registering `.o`), `blade.graph.native.load_native()` (loading the native execution layer) and `blade.graph.capture.MegaCapture` (native operator graph capture).

### 10.3 Two build paths

【code】`scripts/build.sh` and `README.md` describe **two different paths**; the choice depends on whether the on-demand hand-written AscendC operator is needed (currently only `moe_init_routing`).

#### Path A: pure Python wheel (no payload, for development builds only)

```bash
cd sgl-npu-mega
python -m pip wheel --no-deps .
```

- Contains only the plugin entry point, the models and the `operators/native/` contract.
- **Does not contain** `ascendc_ops.so` or `kernels/*.o`.
- This path is only for development builds that do not enable hand-written operators, and is **not a deployment form**. Consequences: `operators/ascendc/_payload.py` fails to load at import time, only logs a warning and returns `None`; `try_direct_route` returns `None` as soon as it sees `ASCENDC_OPS is None`, **silently falling back to generic SDK routing** (`moe_init_routing.py:155-157`). Functionally correct, but the small-batch benefit of direct-route is lost; when the window is hit, the log has one `_warn_missing_payload` warning and serving continues.

#### Path B: platform wheel with payload (`scripts/build.sh`)

```bash
cd sgl-npu-mega
PYTHON="$PY" JOBS=32 bash scripts/build.sh -c   # -c clears build/ output/ dist/
```

【code】What it does, in order:

1. `source scripts/set_env.sh`, requiring `ASCEND_TOOLKIT_HOME`.
2. Fixes `ENABLE_PLATFORM_A5=ON`, `ENABLE_PLATFORM_A3=OFF`, `ENABLE_PRE_DISPATCH=ON`.
3. `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAICORE_ARCH=c310 -DBUILD_OPERATOR_EXAMPLES=OFF` → `cmake --build` → `cmake --install` into `output/ascendc/`.
4. **Asserts that the artifacts exist**: `output/ascendc/ascendc_ops.so` and `output/ascendc/kernels/moe_init_routing.o`; it exits if either is missing.
5. `pip wheel --no-build-isolation --no-deps` (with `MEGA_KERNEL_HOME` cleared) → `pip install --force-reinstall --no-deps`.
6. **Runs a clean-environment check from the wheel directory** (without the development tree `PYTHONPATH` and without payload override environment variables): `load_native()` → `packaged_ascendc_root()` is non-empty → the value `ensure_operator_home()` injects through `set_operator_home()` matches the resolution → `ascendc_payload_so()` is `ascendc_ops.so` and belongs to that directory → `operator_so` in `artifacts.json` is `ascendc_ops` and `kernels` contains `moe_init_routing` → import `sgl_npu_mega.operators` / `MegaGraphBackend` (if sglang is installed) / `Target` and `NextN` of `glm52.adapter`.
7. Copies the whl to `dist/`.

`libpkruntime.so`, `libbuildGraph.so` and the AICPU tar come from the blade wheel and **are not produced by this build**.

The AscendC payload in the wheel lives at `sgl_npu_mega/operators/runtime`; `packaged_ascendc_root()` probes `operators/runtime`, `operators/ascendc` and `ascendc` in that order.

### 10.4 Deployment machine

```bash
source "$CANN_DIR/set_env.sh"                       # LD_LIBRARY_PATH / ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME
pip install --force-reinstall --no-deps sglang-*.whl blade-*.whl sgl_npu_mega-*.whl
eval "$(python -m blade.env)"                       # prepends blade/lib to LD_LIBRARY_PATH (required)
# then start the server
```

**`mk-env` must be kept**: the `$ORIGIN` RPATH of `ascendc_ops.so` cannot find `libmk_system_builder.so` in the other whl (`packaging_and_wheel_build.md` P5, verified).

**Do not source** `megakernel/set_env.sh` or `sgl-npu-mega/scripts/set_env.sh`; **do not preset** `MEGA_KERNEL_HOME` / `MK_SOURCE_DIR` / `SCHEDULING_MODE`.

**Deployment self-check** (given by the README; it confirms the three repo versions and plugin discovery in one go):

```bash
cd /tmp
python - <<'PY'
import importlib.metadata as m
import sglang, blade, sgl_npu_mega
from sgl_npu_mega import operators
from sgl_npu_mega.integration.graph_backend import MegaGraphBackend
print(m.version("sglang"), m.version("blade"), m.version("sgl-npu-mega"))
print([e.name for e in m.entry_points(group="sglang.srt.plugins")])
PY
```

If `SGLANG_PLUGINS` sets a whitelist, it must include `npu_megakernel`, otherwise the plugin will not be loaded.

Variables written by code at import time:

| Variable | Written by | Value |
| --- | --- | --- |
| `MK_SOURCE_DIR` | `blade/__init__.py` | `setdefault` to the package root; an explicit export takes precedence, and a `RuntimeWarning` is raised when the paths differ |

### 10.5 Launch modes (`scripts/launch.sh`)

【code】A single MODE expresses two **independent** dimensions at once: who executes the target/draft computation (`sglang` | `mega`), and whether the recurrence draft steps are fused into one graph.

| MODE | plugin | spec | `MK_DRAFT_DECODE` | `FUSE_DRAFT_DECODE` | target | draft | fused |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sglang_nospec` | 0 | 0 | 0 | 0 | sglang | none | 0 |
| `sglang_spec` | 0 | 1 | 0 | 0 | sglang | sglang | 0 |
| `mega_nospec` | 1 | 0 | 0 | 0 | mega | none | 0 |
| `mega_spec_sglang_draft` | 1 | 1 | 0 | 0 | mega | sglang | 0 |
| **`mega_spec_fused_draft`** (default) | 1 | 1 | 1 | 1 | mega | mega | 1 |
| `mega_spec_no_fuse_draft` | 1 | 1 | 1 | 0 | mega | mega | 0 |

Only the canonical names in the table above are accepted; any other value reports `Unknown launch mode` directly, with no mapping from old names.

`--print-config` only prints the resolved flags (`target_impl` / `draft_impl` / `draft_fused` / `supported`) and exits, without starting the server.

【code】The environment and arguments exported by `launch.sh`:

```bash
export SCHEDULING_MODE="${SCHEDULING_MODE:-static}"
export SGLANG_NPU_MK_DRAFT_DECODE=$mk_draft
export SGLANG_NPU_FUSE_DRAFT_DECODE=$fuse_draft
export SGLANG_ENABLE_EMBED_REPLICATION=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
# at runtime the plugin injects the payload root through set_operator_home() via ensure_operator_home()

python -m sglang.launch_server --model-path "$MODEL" --trust-remote-code \
  --device npu --tp-size 8 --pp-size 1 --attention-backend ascend --quantization modelslim \
  --kv-cache-dtype fp8_e4m3 --page-size 128 --context-length "${CONTEXT_LENGTH:-16384}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS:-1}" \
  --chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static "${MEM:-0.67}" \
  --cuda-graph-config '{"decode":{"backend":"full","bs":['"${CUDA_GRAPH_BS:-1}"']}}' \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-18333}" \
  [--enable-npu-megakernel] \
  [--speculative-algorithm NEXTN --speculative-eagle-topk 1 \
   --speculative-num-steps "${STEPS:-7}" --speculative-num-draft-tokens "$((STEPS+1))" \
   --speculative-draft-model-quantization modelslim --speculative-draft-kv-cache-dtype fp8_e4m3]
```

**These arguments correspond one by one to the gates in §8.1**: `--page-size 128`, `--kv-cache-dtype fp8_e4m3`, `--tp-size 8`, `decode.backend=full`, speculative `topk=1` and `draft_tokens == steps+1`. `--enable-npu-megakernel` is added only when `use_plugin=1`.

**Concurrency and capture must be tuned together**: the comment in `launch.sh` states "a batch size that is served but never captured runs eager, which is an order of magnitude slower and not comparable to the captured lane". So `MAX_RUNNING_REQUESTS` and `CUDA_GRAPH_BS` must be changed together.

### 10.6 CI and validation

【code】`scripts/ci/ci.sh` is the unified entry point, and its three stages can be run separately:

```bash
bash scripts/ci/ci.sh                                   # build + ops + forward
bash scripts/ci/ci.sh -c                                # clear build/output/dist, then rebuild
bash scripts/ci/ci.sh build                             # run only scripts/build.sh
bash scripts/ci/ci.sh ops                               # run only the single-operator tests
bash scripts/ci/ci.sh forward weights=synthetic         # build weights in-process, no checkpoint needed
bash scripts/ci/ci.sh forward model=/path/to/GLM 0 1    # real weights, full-network forward + MTP
bash scripts/ci/ci.sh --devices 3,4 ops forward         # specify cards, skip the idle wait
```

Without a stage name all three stages run; `scripts/build.sh` installs the wheel first and then returns.

【code】The `ops` stage is actually `python3 -m unittest discover -s tests/unit -p "test_*.py" -v`, then `discover -s tests/operators -p "test_native_*.py" -v`; the `forward` stage runs `tests/models/test_glm52_forward.py` with one process per rank through `scripts/ci/run_glm52.sh`, then `tests/models/test_glm52_mtp.py` through `run_glm52_mtp.sh`, with environment variables such as `NUM_LAYERS` (15), `ITERATIONS` (100), `BATCH_SIZE` (8), `MTP_TEST_ARGS`, `FORWARD_TIMEOUT` (300), `FORWARD_STALL_SEC` (180), `CI_DEVICE_POLL_SEC` (8) and `OUTPUT_DIR` (default `<repo>/report`).

For details, `docs/ci.md` and `ci.sh -h` are authoritative.

### 10.7 Deployment pitfalls

| # | Item | Evidence | Impact | Recommendation |
| --- | --- | --- | --- | --- |
| D1 | **`SCHEDULING_MODE` currently supports only `static`** | 【code】`policy.open_native_capture` requires `SCHEDULING_MODE == "static"` and a device name starting with `Ascend950`, otherwise it raises `UnsupportedNativeCapture`; `graph_backend._capture_unit` only logs a warning and returns `None` after capture | Under `SCHEDULING_MODE=dynamic` no MK Session is captured and serving falls back to the host NPU graph. `dynamic` is a mode to be supported later; the design neither blocks nor errors, and handles it as "warn + fall back" | The `:-static` fallback in the launch script is enough; re-evaluate whether a new gate is needed once the `dynamic` mode lands |
| D2 | **A missing payload only logs one warning** | 【code】`_payload.py` only warns when loading fails; when the window is hit and `ASCENDC_OPS is None`, `_warn_missing_payload` logs one warning and falls back | When packaging via path A the direct-route benefit disappears, but there is a one-time hint in the log and serving is not interrupted | Handled as "do not block serving"; search for this warning when troubleshooting |
| D3 | **These two variables make startup fail** | 【code】`policy.draft_mode()` raises `ValueError` as soon as it sees `MK_FUSED_DRAFT` or `SGLANG_ASCEND_DRAFT_MODE` | Having them in the environment errors out directly | Confirm before deployment that these two variables are not in the environment |
| D4 | **Do not preset `MEGA_KERNEL_HOME`** | `packaging_and_wheel_build.md` §4.5 | It is only the build output root; the plugin does not treat it as a payload candidate | Keep it unset |

---

## Appendix A: Key File Index

| Topic | File |
| --- | --- |
| L1 contract (provider side) | `sglang/python/sglang/kernels/plugin_kernels/npu/spec.py`, `.../npu/README.md` |
| L1 integration | `sglang/python/sglang/srt/kernel_plugins/npu/{__init__,binding}.py` |
| L1 consumption points | `install_npu_megakernel` (installation), `Binding.graph_backend()` (graph backend and NextN runtime) |
| L1 capture hooks | `ModelRunner.capture_head_hooks` (target, `hook(runner, forward_batch)`), `capture_tail_hooks` (nextn, `hook(runner, out, forward_batch, num_tokens)`) — the plugin uses them to get the real capture batch |
| L1 contract documentation | `sglang/python/sglang/kernels/plugin_kernels/npu/README.md` (declarative draft entry point + two hooks); the hardware table in `plugin_kernels/README.md` already lists the `npu/` row, and "How a plugin runs" has also been extended with NPU's warn + prepare-decline form |
| L1 server arg | `sglang/python/sglang/srt/arg_groups/fields/exec_.py:279` |
| L2 install and binding | `sgl_npu_mega/integration/binding.py`, `policy.py`, `routing.py`, `preflight_log.py` |
| L2 graphs and replay | `sgl_npu_mega/integration/graph_backend.py` |
| L2 draft | `sgl_npu_mega/integration/draft.py` (fused), `draft_step.py` (stepwise), `pd_decode.py` |
| L2 shared facilities | `sgl_npu_mega/integration/tensor_bind.py`, `graph_registry.py`, `profile_follow.py`, `audit.py` |
| L3 GLM-5.3/5.2 | `sgl_npu_mega/models/glm52/{spec,sglang_bridge,build,adapter,model_args,target_metadata}.py` + `glm5_2*.py` |
| L3 generic | `sgl_npu_mega/layers/*.py`, `sgl_npu_mega/operators/{native,ascendc}/*`, `sgl_npu_mega/parallel.py` |
| L4 runtime | `megakernel/blade/graph/{capture,compile,ops,cache,native}` |
| L4 sync documentation | `megakernel/docs/megakernel_oss_sync_adaptation.md` |
| Boundary guards | `sgl-npu-mega/tests/unit/test_layer_boundaries.py` |

## Appendix B: How to Verify

The 【code】 conclusions in this document can be re-checked with the following commands (run in each repo root):

```bash
# plugin package structure
ls sgl-npu-mega/sgl_npu_mega/{integration,layers,operators,models/glm52}

# whether hand-written AscendC is on the serving path
grep -rn "operators.ascendc" --include="*.py" sgl-npu-mega/sgl_npu_mega
```

## Appendix C: Integrating a New Model

### C.1 Support list and constraints

Add the model's architecture key (one entry each for target and nextn) and a `ModelConstraints` to `integration/supported_models.py`; the model's `spec.py` references the entry in the table directly and does not write its own copy of the values. `arg_gate` only recognizes the architectures in the table, and models outside it are silently skipped.

### C.2 Files and responsibilities

| File | Responsibility |
| --- | --- |
| `models/<arch>/spec.py` | `MegakernelSpec(role, prepare)`; `prepare` calls `open_role(...)` and hands in `accept` / `build_runtime` / `constraints` |
| `models/<arch>/sglang_bridge.py` | `accept(model, pool, *, draft)` validates the model and KV pool layout; `target_shape_ok`; the bridge for fused/stepwise draft (decode view, suffix inputs, step inputs) |
| `models/<arch>/build.py` | `_rank_local_weights` (zero-copy + `host_owned` + the necessary absorbed-weight rebuild) and `build_runtime` |
| `models/<arch>/adapter.py` | `Target` / `NextN` adapter layer: `capture_target_graph` / `capture_suffix_graph` / `capture_step_graph`, and the sampler boundary |
| `models/<arch>/model_args.py` | HF config → MK hyperparameters + `ForwardBatchInfo` field mapping |

### C.3 Registration

In `register()` of `__init__.py`, add one `register_spec(architecture=..., path="models.<arch>.spec:...")` each for target and nextn. `find_spec` only does a string import and does not preload the model.

### C.4 The host surface the plugin reads

Before integrating, list clearly which host objects the plugin will read; a change to any of these names is a contract break:

- `ModelRunner` / graph runner: `device`, `is_draft_worker`, `server_args`, `model`, `token_to_kv_pool`, `runner_ids`;
- Draft runner key selection helpers `_make_graph_key`, `_sampling_variant`, `_resolve_attention_variant`, and `capture_bs`.
- capture hooks: `capture_head_hooks` (target) and `capture_tail_hooks` (nextn);
- `EagleDraftRuntime` lifecycle entry points `bind_draft_graphs()` and `begin_draft_round()`.
- KV pool: `get_key_buffer`, `get_index_k_buffer`, `get_index_k_scale_buffer` and the layer count / page size;
- batch: `forward_mode`, `seq_lens_cpu`, `out_cache_loc`, `spec_info` (`topk_index` / `hidden_states`), `req_pool_indices`, `input_ids`, `positions`.
- a dynamic attribute the plugin writes on the batch: `Req.npu_draft_kv_generation` (written in `pd_decode.py`, read with `getattr` in `draft.py`) — it relies on the host `Req` being a plain class (`schedule_batch.py:443`, not a dataclass/slots).

### C.5 Tests and gates

- `tests/unit/test_layer_boundaries.py`: AST locks that `integration/` does not import `models/`, and that `layers/` and `operators/` have no reverse dependency;
- `tests/unit/test_arg_gate.py`: `SUPPORTED_MODELS` and the spec's constraints are the same object, and the set of registered architectures matches the table;
- on the model side, add shape / voting / bridge layout tests (see `test_draft_step.py` and `test_glm52_bridge.py`);
- the clean-environment check in `scripts/build.sh` imports `Target` / `NextN`, and a new model must pass at that step.

### C.6 Common constraints

- The TP constraint is decided by `ModelConstraints.tp_size`; GLM-5.3 is 8 (dictated by the weight scale, with TP<8 a single card cannot hold it);
- the KV layout's dimensions, scale and page size are validated only in `accept`, so change that place first when switching models;
- the embedding must be replicated (the bridge layer raises outright when it is not);
- Stepwise Draft requires an exact captured batch size. Other batches use the native graph or native eager execution.
- there must be no TP collective during capture; voting is done uniformly by the host's `all_gather_object`.
