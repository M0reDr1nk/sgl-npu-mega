# blockrt graph capture/replay as a backend + single-operator mixed graph mixed run design

This document covers graph capture, replay, and the mixed-graph design between MegaKernel (`blade`) and the SGLang NPU host. §1–§6 are the current design; §7 lists optional extensions.

For the package structure and installation points that interface with the host, see [megakernel-plugin-design.md](megakernel-plugin-design.md) §2 / §3; for wheel packaging, environment variables, and loading conventions, see [packaging_and_wheel_build.md](packaging_and_wheel_build.md).

## 1. Design decisions

The current design wants the SGLang runner shell: shapes that MK can handle use one Session from §3, shapes it cannot handle use the parent class's whole NPU graph. The plugin class is `MegaGraphBackend`, which inherits `NPUCudaGraphBackend` and overrides `capture_one`, `replay`, and `cleanup`, while `can_run` is inherited from the parent class. The backend is returned by `Binding.graph_backend()` and installed by the host's `install_npu_megakernel` (§6).

There is only one path: `capture_one` first records the parent class's whole NPU graph, then decides by routing whether to record a Session (§3, §5).

| ID | Decision | Landing point |
| --- | --- | --- |
| D1 | The SGLang runner holds the buckets and `_graphs`, and the plugin's `capture_one` records the whole MK step. | `MegaGraphBackend` (§6) |
| D2 | Do not change the source of `resolve_decode_backend`, and register no AROUND hook: return the plugin backend when on NPU and the plugin is enabled, otherwise call the original function. | `install_npu_megakernel` installs `runner.npu_binding`, and `resolve_decode_backend` calls `npu_binding.graph_backend()`; returns `None` when the memory saver is on or the runner type does not match |
| D3 | Collect the whole step's `mk_*` and the native operators registered into `TORCH_CAPTURE` into the same Session within a single `capture_one`, with no separate device graph stored. | See §5 for how; automatic capture of arbitrary native launches is an optional extension (§7) |
| D4 | There is no backend-name switch at this layer, and the host does not turn capture off. | The host's `init_cuda_graphs` |

The plugin class is `MegaGraphBackend`. The same `shape_key` keeps both the Session and the parent class's NPU graph, for batches whose route falls to `HOST`; a single forward replays only one of them. A shape that cannot be handled has only that NPU graph.

How the graph is built inside this step: the policy is in §3, the diagrams and pseudocode in §5.

## 2. Layering: blade as a passive library / the engine backend holds the graphs

A single graph belongs to blade, multiple graphs belong to the backend, and control stays with the inference engine. The current code follows this layering.

| Layer | Responsibility | What it must not have | Current landing point |
| --- | --- | --- | --- |
| blade (passive library) | Graph IR, graph building, fusion, execution, replay / update of a single `GraphUnit` | Multi-graph containers, FIFO, pin, buckets, capture timing, `ShapeKey` | `blade/graph/compile/graph_unit.py`: `GraphUnit` holds only `replay` / `outputs` / `update` / `runtime` (plus `segment_runtimes` for multiple segments), and the docstring states "keeps no cache, picks no batch, evicts nothing"; `capture_units(record, build, outputs=, update=, replay=, capture_cls=)` computes no key and inserts into no table |
| Engine backend (thin) | Graph ownership, lifecycle, shape key, batch → raw tensor translation, fallback | Any graph-building / fusion / execution logic | `MegaGraphBackend` holds the three tables `_sessions` / `_short_verify_sessions` / `_step_sessions` plus `_output_copies`, keyed by the runner's `ShapeKey`, and `cleanup` calls `_close_unit` on each |

`update` is injected by the caller: target uses `bind_captured_update` (`FieldBinder` copies this step's tensors into the buffers captured at capture time), MTP uses the staging `sync_inputs`. blade does not take batch semantics and does not decide the lifecycle itself. The docstring of `Glm52MegaKernel.build_graph_for` states "the caller owns the units; there is no shape→graph table here".

The multi-graph container lives in the backend: there is no shape→graph cache on the plugin side, and `Glm52MegaKernel` holds no graph table. `blade/graph/cache/model.py` (`ModelCache` / `GraphCacheKey`) in the blade repo takes part in no graph-building path.

## 3. Mixed graph policy

This section is the current policy; the capture and replay diagrams and pseudocode are in §5.

One decode step, one `shape_key`, and a single forward replays only one kind of graph.

- The route yields a Session: replay that Session. What goes into the graph is the in-model `mk_*` and the native operators registered into `TORCH_CAPTURE`. This replay does not call `torch.npu.graph`, nor does it wrap the Session in an NPU graph.
- The route yields HOST: replay the whole NPU graph kept under the same `shape_key`. A shape for which no Session is built has only this one graph.

**Admission is a three-state route, not a boolean check.** target goes through `Binding.target_route(batch, *, generic_ready, short_ready, capture=False)`, which returns a `TargetRoute`:

| Route | Condition |
|---|---|
| `HOST` | Not decode / target_verify; `supports_batch_layout` or `window_fits` not satisfied; carries `input_embeds`; non-greedy when not capturing; `out_cache_loc` width does not match `input_ids` |
| `GENERIC` | All of the above pass, and that `shape_key` already has a Session in `_sessions` |
| `SHORT` | `GENERIC` passes, plus `is_target_verify()`, `rows == batch_size * (steps + 1)`, `bridge.short_verify`, capturing or `max(seq_lens_cpu) + steps + 1 <= bridge.index_topk`, and that key already has a Session in `_short_verify_sessions` |

Cross-rank consistency is guaranteed by `routing.py`: `agree_target_route` does a MIN all-reduce over the local routes (`HOST < GENERIC < SHORT`), and `all_admit` votes with the same MIN. `Binding.vote_mode` decides whether to vote: `replicated` (the default, pure TP) uses the local decision directly, because the inputs of `replicated_target_decline` / `replicated_draft_decline` are identical on every rank; `auto` skips the vote only when the local decision is HOST and the inputs are fully replicated; `always` votes every step, and PD decode forces `always`. Capture publication is likewise a collective decision: `_capture_session` uses `all_admit(unit is not None)` to decide whether to publish this Session, and if any rank declines it is dropped on all ranks (including the old cache entry), so replay needs no second vote.

`shape_key` contains neither greedy, embedding, proxy, nor the draft's scheduler batch, so after capture passes the replay may still fall to `HOST`. Therefore, whenever this capture builds a Session, the NPU graph left by the parent class's `capture_one` is kept as well and not overwritten. The Session and the NPU graph are stored separately, and a single forward replays only one of them.

**What goes into the graph is explicitly registered operators.** `open_native_capture()` builds `MegaCapture(native_ops=TORCH_CAPTURE)`, and `CaptureAux` (`TorchDispatchMode`) records nodes at the dispatch layer for registered Torch overloads; `mk_*` goes through its own `KernelBundle`, and its nodes enter the `GraphBuilder` via `addOpWithShapeInfer`. An unregistered device launch does not go into the graph and stays outside it, executed by the original function; there is no launch observation layer, `record_captured_launch` has no caller, and `Session::build()` throws directly when it meets `provider == "captured"`. "Automatic capture of arbitrary native launches" is an optional extension, see §7.

The `DAG` / `EAGER` members of `CaptureMode` behave identically when recording, and the enum is used to distinguish dumps. Nested capture only changes the current capture and does not open a new node list. Replay is a single `Session.run`.

**Three Session tables.** `_sessions` (generic), `_short_verify_sessions` (short verify), `_step_sessions` (step-wise draft); there is also `_output_copies` for output double buffering. `cleanup` closes every unit in the three tables and clears `_output_copies`.

**draft has two paths.**

- Fused (`mode == "decode_loop"`): `NpuEagleDraftRuntime.replay_draft_graph` calls `get_draft_graph` with the `ShapeKey` the runner gives (padded batch width, sampling variant, attention variant), then `execute_draft_graph` does `unit.update` → `unit.replay` and returns `unit.outputs.token_ids`. Without that key it returns empty, and the same `execute` then replays the step-wise NPU graph under that key; it does not use the one left by the last capture.
- Step-wise (`mode == "native"`): the host drives the loop and MK only swaps in the single-step execution body. `owns_draft_round` decides whether this round is run by MK, and `run_draft_step` runs one step; `draft_step.eligible` checks shape, window, and capture mode, `recorded_step` matches the bucket exactly to fetch the Session in `_step_sessions` (returns `None` if padding is needed, and the batch stays with the host), and `run_step` calls `execute_draft_step` and then hands hidden to the host's `logits_processor` and sampler.

target and draft are separate; every `shape_key` that passes the route gets its own Session, and one is not skipped just because the same role has already been captured. `build_batch_info` before the model and the output assembly after the model are host steps that stay before and after `Session.run` and produce no OpNode. Reading a scalar back from the device ends the current node group; when `capture_units` splits one capture into multiple segments, `MegaGraphBackend._session_or_none` requires `len(capture.segments()) <= 1` and `not capture.rejected`, otherwise it closes all runtimes, writes no table, and that `shape_key` replays the whole NPU graph already left behind. blade's `capture_units` itself supports multiple segments plus host steps replayed in order (`segment_runtimes`, `replay_all`); the serving path does not use that today.

---

## 4. Conclusions on the two design points

### Design point: the whole graph is recorded by `MegaGraphBackend`

**The whole-step graph is recorded by `MegaGraphBackend.capture_one`.** The whole graph goes through `open_native_capture()` → `capture_units` → `GraphUnit` (§3, §5).

### Design point: there is only one graph cache layer, the backend

**Conclusion: the only graph cache is the three Session tables of `MegaGraphBackend`; blade holds no cross-step graph table.** `Glm52MegaKernel` only provides `capture_target_graph` / `build_graph_for` / `replay_unit` (offline callers hold the unit themselves), with no shape→graph table. The docstring of `blade/graph/compile/graph_unit.py` states that it "keeps no cache, picks no batch, evicts nothing".

The dependency direction is one-way: the backend holds the graphs and manages the lifecycle, and calls blade to build and execute graphs; blade is the library being called. What is reused across engines is the capture, execution, and `update` of a single graph, not the multi-graph container; each engine's backend holds its own table with its own key (§7).

## 5. Current graph building

First decide, by the three-state route of §3, which graph this `shape_key` uses. When the route yields a Session, `capture_one` calls the parent class to leave a whole NPU graph and then `_capture_session` records a Session; when the route falls to `HOST`, there is only the parent class's NPU graph. Capture and publication are both collective decisions (`agree_target_route` / `all_admit`).

Locating operator objects does not go through environment variables: the payload root is given by `blade.graph.constants.set_operator_home()`, and the name → absolute `.o` binding from `artifacts.declare()` is passed to the C++ planner through `SessionDesc.declaredObjects` and read on every graph build.

| Call | During capture | How it enters the graph |
| --- | --- | --- |
| `mk_*` operators (with a `KernelBundle`) | Record only, do not run the kernel | `addOpWithShapeInfer` into `GraphBuilder` |
| Native operators registered into `TORCH_CAPTURE` | `CaptureAux` records nodes at the dispatch layer | Into the same Session as `mk_*` |
| Unregistered device launch | Executed as usual | Not in the graph; stays outside it and runs the original function |
| view / in-place write | Handled by each operator wrapper inside `record` | Recorded as an alias or written back to the original storage; no graph split |
| Assembling the batch, `mark_complete`, assembling `LogitsProcessorOutput` | Executed as usual | Produces no OpNode; at replay it is still called in the original order before and after `Session.run` |
| `.item()` and using that value to select the following Python | Actually executed | `note_scalar_read` ends the current node group; with multiple segments this Session is not published and the NPU graph is replayed |

## 6. Plugging the plugin backend into SGLang

The graph-building approach is §3. This section only describes how this Session is wired into SGLang's decode graph runner. The mounting points follow [megakernel-plugin-design.md](megakernel-plugin-design.md) §2.2 / §4; whether a method can still use the parent class implementation is checked against the existing code of `NPUCudaGraphBackend`.

### 6.1 Mounting points already settled on the SGLang side

The current design (unified design §2.2) keeps the buckets, the capture loop, and `_graphs` in `DecodeCudaGraphRunner`. The plugin does not change the source of `resolve_decode_backend`, and registers no AROUND hook:

1. `model_runner.py:1261` calls `install_npu_megakernel(self)` (`srt/kernel_plugins/npu/__init__.py:4`). It continues only when `runner.device == "npu"` and `enable_npu_megakernel` is true, and then does `runner.npu_binding = install_megakernels(runner)`.
2. `install_megakernels` (`srt/kernel_plugins/npu/binding.py:14`) does `find_spec` by architecture name, validates the role and `is_draft_worker`, runs `spec.prepare(resources, cfg)`, and aggregates the signature within the TP group; if any rank declines or errors out, nothing is installed at all, and once it passes it calls `npu_binding.build(runner.model)` (builds the runtime and verifies that the host weight storages were not moved or freed).
3. `resolve_decode_backend` at `runner_backend/utils.py:109-111` reads `model_runner.npu_binding`, and when it is not `None` uses the return value of `npu_binding.graph_backend(cuda_graph_runner, enable_memory_saver)`. When the memory saver is on, or the runner is not decode / EAGLE draft, `graph_backend` returns `None` and the host keeps using `NPUCudaGraphBackend`.
4. On the draft side, `srt/speculative/eagle_megakernel.py:197-199` calls `npu_binding.draft_runtime(draft_worker)` and gets `NpuEagleDraftRuntime` (`replay_draft_graph` / `owns_draft_round` / `run_draft_step`).

The plugin class is `sgl_npu_mega.integration.graph_backend.MegaGraphBackend`, which inherits `NPUCudaGraphBackend`. The `_native_compiler` branch in the parent class's `capture_one` has no caller, and the plugin does not hook into it.

### 6.2 Which methods must be replaced

The parent class's `replay` (`npu_cudagraph_backend.py:486`) calls `.replay()` on `_graphs[shape_key]`; without `_native_compiler` that object is a `torch.npu.NPUGraph`. `_graphs[shape_key]` keeps that NPU graph and the Session is stored separately. Inheriting the parent class's `replay` would only replay the NPU graph and would never run `Session.run`.

On non-DSA models the parent class's `replay` calls `replay_with_input_update` (line 577 of the same file), using `NPUGraph.update(cpu_update_input=...)` to rebind `seq_lens`. MK's graph does not go through that interface: `_replay_target` first rebuilds the step from this step's batch, then `unit.update(info, ids, positions)` writes into the buffers captured at capture time, and then `unit.replay()`. The draft's arguments are the suffix or that set of single-step inputs, not `cpu_update_input`.

`can_run` is inherited from the parent class and only checks `shape_key in self._graphs`. The NPU graph is under that key, so batches whose route falls to `HOST` still enter `replay`, and `replay` switches them to the NPU graph instead of exiting to eager.

`capture_one` (parent class, line 418) first does two warmups and then records `forward_fn()` with `torch.npu.graph`. The plugin calls it every time, leaving the NPU graph in `_graphs[shape_key]`; when `capture_inputs` is `None` it uses `capture_head_hooks` / `capture_tail_hooks` to remember this batch. When the route yields a Session it records one more, stored separately from the NPU graph and not overwriting `_graphs[shape_key]`. What the parent class records is the SGLang model forward, which does not enter `Glm52MegaKernel.forward`.

| Method | Plugin |
| --- | --- |
| `capture_one` | Overridden. Always calls the parent class to leave a whole NPU graph; decides whether to `_capture_session` by `target_route` / `forward_ready` and `agree_target_route`; the short verify variant records another one |
| `replay` | Overridden, serves target only. When `target_route` yields a Session it goes through `_replay_target`: `unit.update` → `unit.replay` → `_copy_output`; otherwise it calls the parent class to replay the NPU graph. draft does not fetch a Session here |
| `can_run` | Inherited from the parent class. As long as the key is in `_graphs` it can enter `replay`, and `replay` chooses between the Session and the NPU graph |
| `get_draft_graph` / `execute_draft_graph` | Fused draft: fetch the Session from `_sessions` / `_short_verify_sessions` by `ShapeKey`, `unit.update` → `unit.replay`, return `unit.outputs.token_ids` |
| `get_draft_step_graph` / `execute_draft_step` | Step-wise draft: fetch the single-step Session from `_step_sessions`, replay it and return `final_hidden_states` |
| `cleanup` | Overridden. Closes every unit in the three tables (for multi-segment graphs, closes the remaining Sessions in `segment_runtimes`), clears `_output_copies`, then calls the parent class |

The loop in the runner that calls `capture_one` is unchanged; both `uses_capture_batch` and `capture_inputs` are kept as host contract extension points, and both runners currently pass `capture_inputs=None`. The target success path is `load_batch` and then `backend.replay(shape_key, forward_batch)`. draft does not go through this entry: the fused path has `NpuEagleDraftRuntime.replay_draft_graph` call `execute_draft_graph`, and the step-wise path has the host's `owns_draft_round` / `run_draft_step` call `execute_draft_step` (§3).

### 6.3 warmup and capture

`capture_one` first calls the parent class, leaving the NPU graph. The Session is recorded once more only when the route yields it; the parent class's warmup has already run, so no second pair of rounds is done. Every shape is `build()`-ed again, and the previous one's `_capture_inputs` is not reused.

| Stage | Number of calls | Capture mode | Output |
| --- | --- | --- | --- |
| warmup | Twice, done by the parent class's `capture_one` | Off. Operators really execute and record no `OpNode` | No Session. A whole NPU graph is recorded at the same time |
| Record | The host's `forward_fn` is outside `MegaCapture`; `_capture_unit` uses `open_native_capture()` to wrap only the model build (`capture_target_graph` / `capture_suffix_graph` / `capture_step_graph`) | `DAG` / `EAGER` of `CaptureMode` record identically | `GraphUnit` and the NPU graph are stored separately. With multiple segments or `rejected`, `_close_unit` and nothing is written to the tables |
| Publish | One `all_admit(unit is not None)` | None | Only when all ranks pass is `_sessions` / `_short_verify_sessions` / `_step_sessions` written; if any rank declines, all ranks drop it (including the old entry) |
| replay | Does not call `run_once` | None | If the route yields a Session, `unit.update` → `unit.replay` → `_copy_output`; an address mismatch throws `AddressChangedError` and does not fall back to the NPU graph |

After each execution in warmup, the `post_warmup_hook` passed in by the runner is still called, to restore the attention state that warmup changed. The recording pass no longer calls it.

dump does `.item()` on `kv_seq_len`. The recording stage does not wrap that part; it stays in the real execution of warmup, and if the recording stage reads it, the current node group is ended per §5.

### 6.4 Sequence

```mermaid
sequenceDiagram
    participant MR as ModelRunner
    participant H as install_npu_megakernel
    participant R as DecodeCudaGraphRunner
    participant B as MegaGraphBackend
    participant M as model build

    MR->>H: install_npu_megakernel(runner)
    H->>H: install_megakernels: find_spec / prepare / TP aggregation / build
    H-->>MR: runner.npu_binding
    R->>R: resolve_decode_backend reads npu_binding
    R->>B: npu_binding.graph_backend(runner, enable_memory_saver)
    R->>B: capture_one(shape_key, forward_fn, capture_inputs)
    B->>B: parent capture_one: warmup + whole NPU graph
    B->>B: target_route / forward_ready, agree_target_route
    alt route yields Session
        B->>M: _capture_session: open_native_capture() records model build
        B->>B: write _sessions / _short_verify_sessions / _step_sessions after all_admit
        Note over B: Session and NPU graph stored separately<br/>does not overwrite the NPU graph in _graphs
    end
    R->>B: replay(shape_key, forward_batch)
    alt target and route yields Session
        B->>B: unit.update → unit.replay → _copy_output
    else other
        B->>B: parent replay: NPUGraph.replay
    end
```

## 7. Optional extensions (not done at the current stage)

The current stage follows the code: only operators registered into `TORCH_CAPTURE` go into the graph, and the remaining device launches stay outside it and run the original function. The items below are **optional extensions**, not current design goals; the design analysis for cross-engine extension is in §7.1.

| Extension | Current stage | Preconditions for enabling | Cost |
|---|---|---|---|
| Automatic capture of native launches into the graph (the default wrapper described in §3, §5) | Not done. The 31 operators in `sgl_npu_mega/operators/native` are registered into `TORCH_CAPTURE` through `_helpers.register(...)`, and `CaptureAux` records nodes at the dispatch layer; unregistered launches do not go into the graph | Rebuild the launch observation layer: the `libmk_capture` host hook and the native function-info table, so that `DAG` / `EAGER` of `CaptureMode` again distinguish "record only" from "record and launch", and remove the guard in `Session::build()` against `provider == "captured"` | One more implicit dependency: whether an unregistered operator goes into the graph depends on the coverage of the observation layer, and the boundary is no longer decided by the operator list; `record_captured_launch` and the C++ `provider == "captured"` branch would again have producers, the 8-byte slot problem in the second row of this section would then become reachable, and a slot classification rule must be given first |
| Relocation of the argument-pack slots of captured launches (§3, layered-design §0.4.7) | Not done, **not supported in the current scenario**: `node.provider = "captured"` is set only in `record_captured_launch` (`dag.py:365`), which has no caller at all; `Session::build()` throws directly when it meets `provider == "captured"` (`session.cpp:656-665`); the builder's captured branch and `bindCapturedIo` have no test coverage | Remove the guard in `Session::build()` and give a slot classification rule: which 8-byte slots are lengths / flags, which are tensor pointers, and whether an unmatched pointer slot should be relocated or rejected | `bindCapturedIo` currently rewrites only placeholders and matched slots, and the remaining 8 bytes keep the bytes captured at capture time; an unrecognized pointer slot would keep using the captured address at replay, and silently read wrong data after the KV pool changes storage |

---

### 7.1 Multi-engine extension: how much must be rewritten to support vLLM

**Conclusion: one more backend has to be written, but only a thin adaptation layer (lifecycle glue, a few hundred lines); capture, graph building, fusion, and the replay core are all reused. The premise is that the layering in §2 is strictly enforced.**

The implementation location of the shared part is unified into blade, which is the natural home for code shared by the two engines; but two easily confused dimensions must be separated:

| Dimension | Owner | Explanation |
| --- | --- | --- |
| Implementation location (where the code lives) | The blade repo | Graph IR, Session, replay / update of a single `GraphUnit`. No multi-graph container, FIFO, pin, or warmup loop |
| Control (who drives it) | The inference-engine-side backend | When to capture / replay / evict, which key to use, and how to fall back are all decided by the SGLang / vLLM backend; the state (the cache instance) is also held by the backend |

This does not contradict "managed entirely by blade"; the criterion is the direction of control flow: fully blade-managed means blade is the active owner (absorbing runner semantics and deciding the lifecycle itself); the library unified into blade is a passive provider that exposes only the capture, execution, and `update` of a single graph, while the multi-graph table is held by each engine's backend and blade's eviction policy is not instantiated.

The engine-agnostic core (implemented once, reused by both engines):

| Component | Location | Why it is engine-agnostic |
| --- | --- | --- |
| Capture engine | `MegaCapture` in `blade/graph/capture/dag.py` | It only recognizes torch ops and contextvars, and is unaware of the engine |
| Node → Session build | `MegakernelRuntime.build` in `blade/graph/compile/runtime.py` | The input is a list of OpNodes, which is engine-agnostic |
| Single operators into the Session | The `KernelBundle` of `mk_*`, plus the native operators registered into `TORCH_CAPTURE` (§3) | Both go through `addOpWithShapeInfer` into the same `GraphBuilder` |
| Replay primitive | `run_with_static_tuning` / `run` | Raw tensors + fixed buffers |
| Address update of a single graph | `GraphUnit.update` (target injects via `bind_captured_update`, MTP injects via the staging `sync_inputs`) | The binding table is a parameter and is unaware of batch semantics; the warmup loop is not in blade |

What must be rewritten per engine (the thin adaptation layer):

| Component | SGLang side | vLLM side |
| --- | --- | --- |
| Graph lifecycle interface | `BaseCudaGraphBackend` (`capture_one` / `can_run` / `replay`) | vLLM's CUDAGraphRunner / compilation interface |
| shape / batch key | `ShapeKey` ← `ForwardBatchInfo` | vLLM batch metadata → its own key |
| Capture trigger point | The runner iterates over `capture_bs` | vLLM's capture_one_batch_size flow |
| KV / input binding | SGLang KV layout, slot allocation | vLLM KV layout |
| eager fallback | The runner's `can_run` → eager | vLLM's equivalent path |

Working backwards from the current design:

1. The multi-graph container does not go into blade: the multi-graph tables and keys are all in the engine backend; blade does not take batch / seq / mask.
2. The model layer exposes only "raw tensors + binding table": `Glm52MegaKernel` provides `capture_target_graph` / `build_graph_for` / `replay_unit`, and the batch → raw tensor translation is done by each engine itself.
3. "Managed entirely by blade" does not hold: that plan absorbs runner semantics into blade, and supporting vLLM would mean maintaining two parallel sets of runner semantics inside blade; the backend plan keeps engine differences on the engine side, so the multi-engine cost is one thin adaptation layer per engine.
