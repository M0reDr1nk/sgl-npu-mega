# blockrt graph capture/replay as a backend + single-operator mixed graph mixed run plan

This document covers graph capture, replay, and the mixed-graph design between MegaKernel (`blade`) and the SGLang NPU host. §1–§7 are the current measurement definition; Appendix A lists the current code locations; Appendix B is the historical record of how the design was tightened, keeping the original section numbers for traceability only.

For the package structure and installation points that interface with the host, see [megakernel-plugin-design.md](megakernel-plugin-design.md) §2 / §3; for wheel packaging, environment variables, and loading conventions, see [packaging_and_wheel_build.md](packaging_and_wheel_build.md).

## 1. Refinement of plan 3 and settled decisions

Plan 3 wants the SGLang runner shell: shapes that MK can handle use one Session from §3, shapes it cannot handle use the parent class's whole NPU graph. The plugin class is `MegaGraphBackend`, which inherits `NPUCudaGraphBackend` and overrides `capture_one`, `replay`, and `cleanup`, while `can_run` is inherited from the parent class. The backend is returned by `Binding.graph_backend()` and installed by the host's `install_npu_megakernel` (§6).

There is currently only one path: `capture_one` first records the parent class's whole NPU graph, then decides by routing whether to record a Session (§3, §5). The old multi-entry design is in Appendix B.

Settled decisions and current status:

| ID | Decision | Current status |
| --- | --- | --- |
| D1 | Do plan 3: the SGLang runner holds the buckets and `_graphs`, and the plugin's `capture_one` records the whole MK step; keep the two old paths for now. | Implemented; neither old path exists any more |
| D2 | Do not change the source of `resolve_decode_backend`. Wrap it with `HookRegistry.AROUND` inside the plugin's `register()`. Return the plugin backend when on NPU and the plugin is enabled, otherwise call the original function. | Implemented: `install_npu_megakernel` installs `runner.npu_binding`, and `resolve_decode_backend` calls `npu_binding.graph_backend()`; no AROUND hook is registered; returns `None` when the memory saver is on or the runner type does not match |
| D3 | In this phase, collect the whole step's `mk_*` and native operators into the same Session within a single `capture_one`. See §5 for how; no separate device graph is stored. | Partial: `mk_*` and the native operators registered into `TORCH_CAPTURE` go into the same Session; automatic capture of arbitrary native launches is an optional extension (§7) |
| D4 | — | Obsolete: there is no longer a backend-name switch at this layer, and the host's `init_cuda_graphs` does not turn capture off either |

`capture_backend.py` has still not been created; the plugin class is `MegaGraphBackend`. The same `shape_key` keeps both the Session and the parent class's NPU graph, for batches whose route falls to `HOST`; a single forward replays only one of them. A shape that cannot be handled has only that NPU graph.

How the graph is built inside this step: the policy is in §3, the diagrams and pseudocode in §5. Appendix B §8 holds the candidates that were compared and the tightening process, of which "leave Eager outside the graph and replay it with the original function", "wrap multiple segments with `torch.npu.graph`", and "store the native operators' `_Scope` as a separate graph" are no longer adopted.

## 2. Layering: blade as a passive library / the engine backend holds the graphs

A single graph belongs to blade, multiple graphs belong to the backend, and control stays with the inference engine. This layering has not changed, and the current code follows it.

| Layer | Responsibility | What it must not have | Current landing point |
| --- | --- | --- | --- |
| blade (passive library) | Graph IR, graph building, fusion, execution, replay / update of a single `GraphUnit` | Multi-graph containers, FIFO, pin, buckets, capture timing, `ShapeKey` | `blade/graph/compile/graph_unit.py`: `GraphUnit` holds only `replay` / `outputs` / `update` / `runtime` (plus `segment_runtimes` for multiple segments), and the docstring states "keeps no cache, picks no batch, evicts nothing"; `capture_units(record, build, outputs=, update=, replay=, capture_cls=)` computes no key and inserts into no table |
| Engine backend (thin) | Graph ownership, lifecycle, shape key, batch → raw tensor translation, fallback | Any graph-building / fusion / execution logic | `MegaGraphBackend` holds the three tables `_sessions` / `_short_verify_sessions` / `_step_sessions` plus `_output_copies`, keyed by the runner's `ShapeKey`, and `cleanup` calls `_close_unit` on each |

`update` is injected by the caller: target uses `bind_captured_update` (`FieldBinder` copies this step's tensors into the buffers captured at capture time), MTP uses the staging `sync_inputs`. blade does not take batch semantics and does not decide the lifecycle itself. The docstring of `Glm52MegaKernel.build_graph_for` states "the caller owns the units; there is no shape→graph table here".

The multi-graph container did not stay in blade: the shape→graph cache on the plugin side has been deleted, and `Glm52MegaKernel` no longer holds a graph table. The blade repo still keeps `blade/graph/cache/model.py` (`ModelCache` / `GraphCacheKey`), which has zero production consumers across the three repos, is referenced only by megakernel's own tests, and takes part in no graph-building path.

## 3. Mixed graph policy

The current policy is the one in this section; the capture and replay diagrams and pseudocode are in §5. Plans S / N / M / G in Appendix B §8 were candidates during tightening and are no longer adopted.

One decode step, one `shape_key`, and a single forward replays only one kind of graph.

- The route yields a Session: replay that Session. What goes into the graph is the in-model `mk_*` and the native operators registered into `TORCH_CAPTURE`. This replay does not call `torch.npu.graph`, nor does it wrap the Session in an NPU graph.
- The route yields HOST: replay the whole NPU graph kept under the same `shape_key`. A shape for which no Session is built has only this one graph.

**Admission is a three-state route, not a boolean check.** target goes through `Binding.target_route(batch, *, generic_ready, short_ready, capture=False)`, which returns a `TargetRoute`:

| Route | Condition |
|---|---|
| `HOST` | Not decode / target_verify; `shape_ok` or `window_fits` not satisfied; carries `input_embeds`; non-greedy when not capturing; `out_cache_loc` width does not match `input_ids` |
| `GENERIC` | All of the above pass, and that `shape_key` already has a Session in `_sessions` |
| `SHORT` | `GENERIC` passes, plus `is_target_verify()`, `rows == batch_size * (steps + 1)`, `bridge.short_verify`, capturing or `max(seq_lens_cpu) + steps + 1 <= bridge.index_topk`, and that key already has a Session in `_short_verify_sessions` |

Cross-rank consistency is guaranteed by `routing.py`: `agree_target_route` does a MIN all-reduce over the local routes (`HOST < GENERIC < SHORT`), and `all_admit` votes with the same MIN. `Binding.vote_mode` decides whether to vote: `replicated` (the default, pure TP) uses the local decision directly, because the inputs of `replicated_target_decline` / `replicated_draft_decline` are identical on every rank; `auto` skips the vote only when the local decision is HOST and the inputs are fully replicated; `always` votes every step, and PD decode forces `always`. Capture publication is likewise a collective decision: `_capture_session` uses `all_admit(unit is not None)` to decide whether to publish this Session, and if any rank declines it is dropped on all ranks (including the old cache entry), so replay needs no second vote.

`shape_key` contains neither greedy, embedding, proxy, nor the draft's scheduler batch, so after capture passes the replay may still fall to `HOST`. Therefore, whenever this capture builds a Session, the NPU graph left by the parent class's `capture_one` is kept as well and not overwritten. The Session and the NPU graph are stored separately, and a single forward replays only one of them.

**What goes into the graph is explicitly registered operators.** `open_native_capture()` builds `MegaCapture(native_ops=TORCH_CAPTURE)`, and `CaptureAux` (`TorchDispatchMode`) records nodes at the dispatch layer for registered Torch overloads; `mk_*` goes through its own `KernelBundle`, and its nodes enter the `GraphBuilder` via `addOpWithShapeInfer`. An unregistered device launch does not go into the graph and stays outside it, executed by the original function — the layer that observed raw launches was removed along with the native execution layer (Appendix B), `record_captured_launch` has no caller, and `Session::build()` throws directly when it meets `provider == "captured"`. "Automatic capture of arbitrary native launches" is an optional extension, see §7.

The `DAG` / `EAGER` members of `CaptureMode` behave identically when recording today — the distinction between "record only" and "record and launch" belongs to the removed observation layer, and the enum is kept only so that behavior and dump distinctions can be re-attached later. Nested capture only changes the current capture and does not open a new node list. Replay is still a single `Session.run`, with no FixedGraph attached.

**Three Session tables.** `_sessions` (generic), `_short_verify_sessions` (short verify), `_step_sessions` (step-wise draft); there is also `_output_copies` for output double buffering. `cleanup` closes every unit in the three tables and clears `_output_copies`.

**draft has two paths.**

- Fused (`mode == "decode_loop"`): `NpuEagleDraftRuntime.replay_draft_graph` calls `get_draft_graph` with the `ShapeKey` the runner gives (padded batch width, sampling variant, attention variant), then `execute_draft_graph` does `unit.update` → `unit.replay` and returns `unit.outputs.token_ids`. Without that key it returns empty, and the same `execute` then replays the step-wise NPU graph under that key; it does not use the one left by the last capture.
- Step-wise (`mode == "native"`): the host drives the loop and MK only swaps in the single-step execution body. `owns_draft_round` decides whether this round is run by MK, and `run_draft_step` runs one step; `draft_step.eligible` checks shape, window, and capture mode, `recorded_step` matches the bucket exactly to fetch the Session in `_step_sessions` (returns `None` if padding is needed, and the batch stays with the host), and `run_step` calls `execute_draft_step` and then hands hidden to the host's `logits_processor` and sampler.

target and draft are separate; every `shape_key` that passes the route gets its own Session, and one is not skipped just because the same role has already been captured. `build_batch_info` before the model and the output assembly after the model are host steps that stay before and after `Session.run` and produce no OpNode. Reading a scalar back from the device ends the current node group; when `capture_units` splits one capture into multiple segments, `MegaGraphBackend._session_or_none` requires `len(capture.segments()) <= 1` and `not capture.rejected`, otherwise it closes all runtimes, writes no table, and that `shape_key` replays the whole NPU graph already left behind. blade's `capture_units` itself supports multiple segments plus host steps replayed in order (`segment_runtimes`, `replay_all`); the serving path does not use that today.

Two approaches written earlier are no longer adopted:

- Keeping FixedGraph next to the Session, with one forward doing `Session.run` and then `NativeCall.run`. The launch description goes into the Session's own `GraphBuilder`, and replay is still a single `Session.run`.
- Plan N: the backend replays shard by shard along regions drawn in advance (Session, native region, and the original function each run once). Native operators must go into the same graph rather than being run again outside it.

---

## 4. Conclusions on the two design points

### Design point: the whole graph is recorded by `MegaGraphBackend`

**Conclusion: the whole-step graph is recorded by `MegaGraphBackend.capture_one`, not through Dynamo / a compile backend.** There is no compile backend path in the current code (Appendix B); the whole graph goes through `open_native_capture()` → `capture_units` → `GraphUnit` (§3, §5).

### Design point: there is only one graph cache layer, the backend

**Conclusion: the only graph cache is the three Session tables of `MegaGraphBackend`; blade holds no cross-step graph table.** `Glm52MegaKernel` only provides `capture_target_graph` / `build_graph_for` / `replay_unit` (offline callers hold the unit themselves), with no shape→graph table. The docstring of `blade/graph/compile/graph_unit.py` states that it "keeps no cache, picks no batch, evicts nothing".

The dependency direction is one-way: the backend holds the graphs and manages the lifecycle, and calls blade to build and execute graphs; blade is the library being called. What is reused across engines is the capture, execution, and `update` of a single graph, not the multi-graph container; each engine's backend holds its own table with its own key (§7).

## 5. Current graph building

This section replaces the approaches in Appendix B §8 that were tightened away: do not leave native operators as a separate `_Scope`, do not wrap multiple segments with `torch.npu.graph`, and do not split graphs by the number of `with` blocks.

First decide, by the three-state route of §3, which graph this `shape_key` uses. When the route yields a Session, `capture_one` calls the parent class to leave a whole NPU graph and then `_capture_session` records a Session; when the route falls to `HOST`, there is only the parent class's NPU graph. Capture and publication are both collective decisions (`agree_target_route` / `all_admit`).

Locating operator objects does not go through environment variables: the payload root is given by `blade.graph.constants.set_operator_home()`, and the name → absolute `.o` binding from `artifacts.declare()` is passed to the C++ planner through `SessionDesc.declaredObjects` and read on every graph build; `MK_OPERATOR_HOME` and `MK_KERNEL_MANIFEST` have been removed (see [packaging_and_wheel_build.md](packaging_and_wheel_build.md) §4.2).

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

The current plan 3 (unified design §2.2) keeps the buckets, the capture loop, and `_graphs` in `DecodeCudaGraphRunner`. The plugin does not change the source of `resolve_decode_backend`, and registers no AROUND hook:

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
| Automatic capture of native launches into the graph (the default wrapper described in §3, Appendix B §8.13, §5) | Not done. The 31 operators in `sgl_npu_mega/operators/native` are registered into `TORCH_CAPTURE` through `_helpers.register(...)`, and `CaptureAux` records nodes at the dispatch layer; unregistered launches do not go into the graph | Rebuild the launch observation layer: the `libmk_capture` host hook and the native function-info table, so that `DAG` / `EAGER` of `CaptureMode` again distinguish "record only" from "record and launch", and remove the guard in `Session::build()` against `provider == "captured"` | One more implicit dependency: whether an unregistered operator goes into the graph depends on the coverage of the observation layer, and the boundary is no longer decided by the operator list; `record_captured_launch` and the C++ `provider == "captured"` branch would again have producers, the 8-byte slot problem in the second row of this section would then become reachable, and a slot classification rule must be given first |
| Relocation of the argument-pack slots of captured launches (§3, Appendix B §8.12, layered-design §0.4.7, historical B8) | Not done, **not supported in the current scenario**: `node.provider = "captured"` is set only in `record_captured_launch` (`dag.py:365`), which has no caller at all; `Session::build()` throws directly when it meets `provider == "captured"` (`session.cpp:656-665`); the builder's captured branch and `bindCapturedIo` have no test coverage | Remove the guard in `Session::build()` and give a slot classification rule: which 8-byte slots are lengths / flags, which are tensor pointers, and whether an unmatched pointer slot should be relocated or rejected | `bindCapturedIo` currently rewrites only placeholders and matched slots, and the remaining 8 bytes keep the bytes captured at capture time; an unrecognized pointer slot would keep using the captured address at replay, and silently read wrong data after the KV pool changes storage |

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

## Appendix A: current code locations

Current tree (2026-12-09):

- blade capture: `megakernel/blade/graph/capture/dag.py` (`MegaCapture` L44 / `record` L181 / `segments` L293 / `record_captured_launch` L346 / `build` L439)
- blade capture modes and dispatch hooks: `megakernel/blade/graph/capture/registry.py` (`CaptureMode` L96), `megakernel/blade/graph/capture/aux_mode.py` (`CaptureAux` L57)
- blade build and replay: `megakernel/blade/graph/compile/runtime.py` (`MegakernelRuntime`)
- blade single graph: `megakernel/blade/graph/compile/graph_unit.py` (`GraphUnit` L31 / `capture_units` L50)
- blade operator object binding: `megakernel/blade/graph/artifacts.py` (`declare` / `declared_objects`), passed to C++ through `SessionDesc.declaredObjects`
- Plugin backend: `sgl_npu_mega/integration/graph_backend.py` (`MegaGraphBackend` L25 / `capture_one` L39 / `_capture_session` L122 / `replay` L305 / `execute_draft_graph` L410 / `execute_draft_step` L423 / `cleanup` L451)
- Plugin admission and routing: `sgl_npu_mega/integration/binding.py` (`Binding` L102 / `graph_backend` L205 / `target_route` L219), `sgl_npu_mega/integration/routing.py` (`TargetRoute` L23 / `agree_target_route` L45 / `all_admit` L50)
- Plugin draft: `sgl_npu_mega/integration/draft.py` (`NpuEagleDraftRuntime` L33 / `replay_draft_graph` L40 / `owns_draft_round` L104 / `run_draft_step` L120), `sgl_npu_mega/integration/draft_step.py` (`eligible` / `recorded_step` / `run_step`)
- Plugin capture entry: `sgl_npu_mega/integration/policy.py` (`open_native_capture` L21)
- Plugin model layer: `sgl_npu_mega/models/glm52/adapter.py` (`Target` / `NextN` / `capture_suffix_graph` / `capture_step_graph`), `glm5_2_kernel.py` (`capture_target_graph` L426 / `build_graph_for` L507 / `replay_unit` L532)
- Plugin native operator registry: `sgl_npu_mega/operators/native/_helpers.py` (`TORCH_CAPTURE` L93)
- Host installation point: `sglang/srt/kernel_plugins/npu/__init__.py:4` (`install_npu_megakernel`), called by `srt/model_executor/model_runner.py:1261`
- Host backend resolution: `sglang/srt/model_executor/runner_backend/utils.py` (`resolve_decode_backend`)
- Host NPU backend: `sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py` (`NPUCudaGraphBackend` L53 / `capture_one` L418 / `can_run` L479 / `replay` L486 / `replay_with_input_update` L577 / `cleanup` L617)

For historical paths and modules that no longer exist, see the beginning of Appendix B.

---

## Appendix B: historical design changes (original section numbers kept)

This appendix records how the design was tightened. Most of the mechanisms it describes no longer exist: `ModelCache`, `Glm52MegaKernel.forward`, `prewarm`, `execute_only`, `ObserveLaunches`, `libmk_capture.so`, the semantics of `mode=DAGGraph` / `mode=Eager`, `compiler_backend`, `DirectGraph` / `PackedGraph` / `_PLANS`, `model_execution_backend=megakernel` / `megakernel-native`, `LowerCopies`, `SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE`, and the paths `megakernel/python/blockrt`, `python/megakernel`, `sglang_npu/`. The numbering follows the section numbers of the time, and references inside the appendix are self-consistent; the original §7 (multi-engine extension) has been promoted to §7.1 in the main text, and the original §12.2, §13.1, §13.2 have been deleted and are no longer referenced by the main text.

## 0. Terminology and the two status-quo paths

The current repo has **two mutually independent capture systems**, and choosing between them is exclusive (decided by `model_execution_backend`):

| Path | Trigger | Capture engine | Graph ownership | Architecture |
| --- | --- | --- | --- | --- |
| **blockrt whole graph** | `--model-execution-backend megakernel` | blockrt `DAGCapture` → C++ `Session` | blockrt `ModelCache` | Whole model (`Glm52MegaKernel`) |
| **compile_graph single operator** | `--model-execution-backend megakernel-native` or torch.compile | megakernel `_direct.capture` → `DirectGraph`/`PackedGraph` | `_PLANS` (`megakernel/_runtime.py`) | FX single region / single operator |

The two paths **share no graph, no cache, and no capture engine**. The core work of this document is to unify them under one
backend abstraction and make mixed graphs run together.

The figure below gives the **position and ownership** of the two status-quo paths in the SGLang runtime stack (each chain is annotated with the file:line of the function):

```mermaid
flowchart TB
    subgraph SGLang["SGLang runtime stack sglang_npu"]
        MR["model_runner.py:666 maybe_init_megakernel_compiler"]
        GPR["decode graph runner / NPUCudaGraphBackend npu_cudagraph_backend.py:41"]
    end

    subgraph B1["path 1 —— blockrt whole graph (megakernel)"]
        M1["glm4_moe.py:1829 forward_megakernel"]
        M2["glm5_2.py:469 __capture"]
        M3["tracer.py:20 DAGCapture → OpNode"]
        M4["runtime/__init__.py:297 MegakernelRuntime.build → C++ Session"]
        M5["model_cache.py:162 ModelCache"]
        C1[["C++ Session (dependency scheduling/static fusion)"]]
    end

    subgraph B2["path 2 —— compile_graph single operator (megakernel-native / torch.compile)"]
        N1["model_runner.py:672 install_compiler(capture=True)"]
        N2["compiler_backend.py:32 MegaKernelBackend.__call__"]
        N3["backend.py:76 compile_backend (Dynamo)"]
        N4["_direct.py:455 capture → DirectGraph"]
        N5["_runtime.py _PLANS cache"]
    end

    MR -- "the old tree model_runner.py:1003-1013 used to turn off the SGLang graph; the current init_cuda_graphs is at line 1265 and has no such block" --> B1
    MR -- "model_execution_backend=megakernel-native → driven by the SGLang runner" --> B2
    B1 -. "NPUCudaGraphBackend._graphs has no effect" .- GPR
    B2 --> GPR
```

The conclusion on graph ownership (detailed in §1.5): the graph of path 1 **belongs entirely to blockrt** (C++ Session + ModelCache),
and SGLang turns off its own `capture_decode_cuda_graph`; the graph of path 2 belongs to the
DirectGraph/`_PLANS` driven by the SGLang runner. `model_execution_backend` picks one of the two, and **they are not stacked on the same model**.

---

## 1. Status quo one: capture/replay/cache of the blockrt whole graph

### 1.1 Capture (`DAGCapture`)

- Entry point: `Glm52MegaKernel.__capture` (`blockrt/models/glm_5_2/glm5_2.py:469`)
  `with DAGCapture() as cap:` wraps `self.model.model(...)` and `lm_head(...)`,
  runs one forward, then `cap.build(device_id=..., **moe_callback_options)`.
- Interception mechanism: `DAGCapture.__enter__` (`blockrt/runtime/tracer.py:74`) writes `self` into
  the contextvars `_capture_ctx`. In the implementation of every custom op (`torch.ops.mk_ascendc.*`/`mk_triton.*`),
  `ctx = _get_capture_context()` (`blockrt/runtime/registry.py:21`) — **when active it only records and does not execute**,
  otherwise it runs the kernel through pybind (see `ops/ascendc/abs.py:33`).
- What is recorded: `DAGCapture.record` (`tracer.py:85`) assembles an `OpNode`, **implicitly building producer→consumer edges by tensor identity**;
  intermediates consumed downstream are returned with `storage.resize_(0)` (`tracer.py:111`); `cap.retain_output(...)`
  (`tracer.py:144`) keeps the graph outputs alive. Every op also carries a `kernel_bundle` (precompiled `.o`/schema).

### 1.2 Build (DAG → C++ Session)

- `cap.build` → `MegakernelRuntime.build(dag)` (`blockrt/runtime/__init__.py:297`):
  1. Walk the OpNodes, `GlobalKernelCache` compile cache + `aclrt_registry_triton_op` to register schema/tiling (L307/L135);
  2. Aggregate all input/output tensors into a `SessionDesc` (`_extract_session_desc`, L172), with addresses split by "inside the graph / on the boundary" —
     intermediates freed by `resize_(0)` get `addr=0` (recycle pool), retained outputs use the real `data_ptr` (External);
  3. `create_session(desc)` + `session.build()` (L312-318): **graph building, dependency scheduling, static fusion, and MoE tile scheduling on the C++ side** all happen in the C++ `Session`.

### 1.3 Cache (`ModelCache`)

- `Glm52MegaKernel.forward` (`glm5_2.py:637`): `compute_graph_cache_key(forward_batch_info, input_ids)`
  → `model_cache.get_graph(key)`; on MISS `build_graph_for` (capture + compile + insert), on HIT replay directly.
- `GraphCacheKey` (`blockrt/models/model_cache.py:47`): **static fields** (model structure) + **runtime-varying fields**
  (batch_size / seq_len / num_blocks / mask_type / num_tokens); a change in the latter two kinds triggers a rebuild — this is caching by **shape**.
- FIFO eviction + `pin()` to pin after warmup + eviction callback (`model_cache.py:162`, capacity 16).
- Output handles: `_graph_outputs[key.hash()] = (outs, last_hidden_states)` (`glm5_2.py:567`).

### 1.4 Replay

- `graph._run_with_static_tuning()` (`glm5_2.py:685`): under static scheduling, the first call calibrates the static queue with `_warmup_static()`
  (taking the slowest across TP, `runtime/static_tuning.py`), then calls `run()`.
- `run()` (`runtime/__init__.py:341`) = `self._session.run(current_stream)`: **the model's Python forward is no longer run**.
- Dynamic inputs: the prewarmer's `sync_inputs` copies this step's KV/slot into the fixed staging buffer and then replays
  (`glm5_2.py:666` / `prewarm.py`).

### 1.5 Status-quo summary (blockrt)

- **Graph ownership is on the blockrt side** (C++ Session + ModelCache + fixed buffers + replay); SGLang takes no part at all.
- The old workspace used to set `capture_decode_cuda_graph` to `False` at `model_runner.py:1003-1013`. The current `init_cuda_graphs` in `npu-mega-oss/sglang` is at `model_runner.py:1265` and has no such block.
- Limitations: the whole graph is coupled to the model (the model forward is hand-written with blockrt ops), so a local region cannot be replaced by a single MK operator,
  and it cannot run mixed with SGLang eager operators.

The complete sequence of blockrt's "capture → graph build → cache → replay" (key nodes annotated with file:line):

```mermaid
sequenceDiagram
    participant R as SGLang model_runner
    participant F as Glm52MegaKernel.forward (glm5_2.py:637)
    participant DC as DAGCapture (tracer.py:20)
    participant RT as MegakernelRuntime (runtime/__init__.py:62)
    participant MC as ModelCache (model_cache.py:162)
    participant RK as C++ Runtime/Session

    R->>F: forward(fbi, input_ids, positions)
    F->>MC: compute_graph_cache_key(fbi, ids) → key
    alt key hit
        MC-->>F: get_graph(key) HIT
        F->>RK: _run_with_static_tuning() (glm5_2.py:685)
        RK-->>R: output (no longer runs the Python forward)
    else key miss (MISS)
        F->>DC: with DAGCapture(): run model.forward + lm_head (glm5_2.py:469)
        DC->>DC: record() builds an OpNode per op / intermediates resize_(0) (tracer.py:85/111)
        F->>DC: cap.build() (tracer.py:163)
        DC->>RT: MegakernelRuntime.build(dag) (runtime/__init__.py:297)
        RT->>RT: _extract_session_desc (L172) + register kernel/schema
        RT->>RK: create_session(desc) + session.build() (L308/312)
        RT-->>F: MegakernelRuntime(graph)
        F->>MC: insert(key, graph) + _maybe_lazy_prewarm (glm5_2.py:574)
        MC-->>F: return the current step's output
    end
```

---

## 2. Status quo two: compile_graph single operators into the blockrt graph

### 2.1 Trigger chain

- `--model-execution-backend megakernel-native` → `model_runner.py:667`
  `install_compiler(self.model, capture=True)` (`hardware_backend/npu/megakernel/compiler_backend.py:99`)
  → `CaptureCompiler` (whole-model native) — this is "whole-model native" and has nothing to do with blockrt.
- **The single-operator / single-region path is the Dynamo backend of torch.compile**:
  `megakernel.backend.compile_backend(gm, example_inputs)` (`megakernel/backend.py:76`), registered as a
  `torch_dynamo_backends` entry point (`megakernel/setup.py:93`).
  The SGLang-side wrapper: `MegaKernelBackend.__call__` (`hardware_backend/npu/megakernel/compiler_backend.py:32`)
  → `megakernel.compile_backend(graph, example_inputs)`.

### 2.2 DirectGraph capture (single region)

- `backend.py`: `specialize_inputs` splits the FX graph + examples (L79), `pack_swiglu`/`PackedGraph` (fusion, L91-92),
  `_Graph` wraps it (L28). The first call does `capture(self.forward, args)` (`megakernel/_direct.py`) → `DirectGraph`.
- `DirectGraph` (`_direct.py:313`): records the actual Torch dispatch/launch (reusing `_trace.CallGraph`),
  and folds it by dependency into a `_Scope` (`_direct.py:205`, one native launch) — **the operators inside a single region are recorded as the
  DAG of one MK native launch**.
- SDK resources / global attributes: `_launch_capture.observe_launches`, `compile_static_capture` (prepares descriptor/bin).
- Cache: `_PLANS[(cache_id, stream)]` (`megakernel/_runtime.py`, `backend.py:54/61`) — cached by region + stream.

### 2.3 PackedGraph fusion

- `megakernel/fusion.py:81`: packs a batch of operators (such as SwiGLU + residual) into a single launch (`pack_swiglu`).
- `_fx.py`, `_triton_mixed.py` and others do FX rewriting and Triton mixing.

### 2.4 Status-quo summary (compile_graph)

- The granularity is **FX region / single operator**, so it can act on a local part of any model (through torch.compile), but **it has no whole-model graph ownership**
  and no whole-graph cache on the shape dimension (`_PLANS` is at region+stream level).
- It is **isolated from the blockrt whole graph system**: one manages the whole model (C++ Session), the other manages FX single regions (DirectGraph).

---

## 3. Direction of the change: turn the blockrt whole graph into backend form

Goal: align blockrt's "capture/replay/cache" with SGLang's
`BaseCudaGraphBackend` abstraction (`sglang_npu/.../runner_backend/base_cuda_graph_backend.py:28`),
so that: there is one set of `model_execution_backend` switches, SGLang's decode graph runner drives everything, and blockrt is called as
a backend plugin.

The core principles of the change (throughout the document; the multi-engine argument is in §7.1):

> **Implementation location: a single graph belongs to blockrt, multiple graphs belong to the backend. Control belongs to the inference engine.**
> blockrt keeps the graph IR, the execution engine, and one graph's `GraphUnit` (`replay` / `outputs` / `update`) and `capture_units`.
> Do **not** leave the multi-graph container, FIFO, pin, or warmup loop in blockrt. The multi-graph dict is held by the backend, and the buckets, capture timing, and `cleanup` are driven by the engine.
> The model's own `ModelCache` in plan 1 is only a transition before the backend is ready; it is deleted on exit and is not generalized into a blockrt cache library.

### 3.1 Target backend abstraction (aligned with base_cuda_graph_backend.py)

```
BaseCudaGraphBackend (ABC)
 ├─ capture_session(stream)          # blockrt: DAGCapture entry right / capture context
 ├─ capture_one(shape_key, forward_fn, capture_inputs, post_warmup_hook)
 │                                    # backend holds _graphs; blockrt only provides capture_units
 ├─ can_run(forward_batch, shape_key) # backend: whether shape_key already has list[GraphUnit]
 ├─ replay_session()                  # backend: call GraphUnit.update before replay
 ├─ replay(shape_key, static_forward_batch, **kwargs)
 │                                    # GraphUnit.replay (Session.run)
 ├─ replay_with_input_update(...)     # replay after GraphUnit.update
 └─ cleanup()                         # backend drops the corresponding list[GraphUnit], not a blockrt FIFO
```

### 3.3 Key mapping (blockrt internal today → backend method)

| blockrt today | Location | Backend method | Explanation |
| --- | --- | --- | --- |
| `DAGCapture.__enter__/__exit__` | tracer.py:74/78 | `capture_session` | Entry/exit right of the capture context |
| `cap.build(...)` | tracer.py:163 | `capture_one` | DAG→Session→cached by `shape_key` |
| `ModelCache.get_graph(key)` | model_cache.py:201 | `can_run` | Uses `GraphCacheKey` == `shape_key` |
| `compute_graph_cache_key(fbi, ids)` | model_cache.py:117 | shape_key construction | Fold in the runner's `ShapeKey` |
| `forward` hit branch `_run_with_static_tuning` | glm5_2.py:657/685 | `replay` | Replay only, no Python |
| `prewarmer.sync_inputs` | glm5_2.py:666 | `replay_with_input_update` | Dynamic KV/slot written into the fixed staging |
| `clear_graph_cache` / eviction callback | model_cache.py:286 | `cleanup` | Release the C++ Session + output buffers |

The **implementation ownership** of each row after mapping (§3.2): the capture context, graph building, `_run_with_static_tuning`, and the `update` of a single graph stay in blockrt. The multi-graph storage, eviction timing, and key stay in the backend. `GraphCacheKey` retires and is replaced by the runner's `ShapeKey`; dimensions that `ShapeKey` cannot cover go into the backend's private index, not into blockrt. FIFO and pin are not abstracted into a blockrt library.

### 3.4 Effects after turning it into a backend

- **SGLang's decode graph runner drives everything**: blockrt no longer manages the cache branch of `forward` itself,
  but implements the backend's `capture_one/can_run/replay`; the runner iterates over `shape_key` to capture, calls `can_run` to decide each step, and `replay` to execute.
- **The `capture_decode_cuda_graph=False` hack can be removed**: it is no longer "two mutually exclusive sets with one turned off",
  but blockrt's backend, like `NPUCudaGraphBackend`, being instantiated as one optional backend of the runner.
- **Structurally identical to the existing `NPUCudaGraphBackend`**: the native capture used by `megakernel-native` should also plug into the same interface,
  forming a unified abstraction of the "blockrt whole-graph backend" and the "native/single-operator backend".
- **Multi-engine comes for free (§7)**: because the capability has been layered into a passive library per §3.2, supporting vLLM only requires writing another
  thin adaptation layer, reusing the graph IR / fusion / execution / cache policy with zero changes.

---

### 4.7 Comparison: if instead "everything is managed by blockrt", can mixed graphs run together?

**Conclusion: the graph-content layer can, the orchestration layer cannot — and there are several structural unreasonable points. This plan (backend form) does not conflict with it on "merging graphs"; the disagreement is about "who holds the graph lifecycle".**

#### 4.7.1 What it cannot do

"Managed entirely by blockrt" = keeping the current architecture untouched (ModelCache/DAGCapture/Session all in blockrt,
and the SGLang side continuing with `capture_decode_cuda_graph=False`), and extending mixed-graph capability on that basis.

- **Not feasible**: running mixed is not just merging graphs; it also includes shape dispatch, capture timing, the draft/target distinction, and the prefill/decode runner distinction. These are SGLang runner semantics. If everything is managed by blockrt, the runner has to be implemented a second time inside blockrt. Merging graphs itself follows §4: calls that can be recorded as nodes go into the same Session, and DirectGraph is not left as another graph.

#### 4.7.2 Unreasonable points (compared with this plan)

| # | Unreasonable point | Explanation | How this plan (backend form) avoids it |
| --- | --- | --- | --- |
| 1 | **Layer inversion** | blockrt is positioned as an engine-agnostic "graph IR + execution library" (tracer/runtime). Letting it hold `GraphCacheKey`, prewarm, and the eviction policy means SGLang's batching semantics (batch/seq/mask/num_blocks, `model_cache.py:47`) must be **pushed down and duplicated** into blockrt, and blockrt has to change in step every time a new model / new runner is supported | The cache key uses the runner's unified `ShapeKey` and the batching semantics stay in SGLang; blockrt is stateless (§4.6 final state) |
| 2 | **Cache semantics duplicated and permanently split** | `GraphCacheKey` vs `ShapeKey` are two sets of keys and two sets of eviction (ModelCache FIFO vs the runner's capture policy). The old tree used `capture_decode_cuda_graph=False` (once written at `model_runner.py:1013`) for mutual exclusion; the current `init_cuda_graphs` is at line 1265 and has no such line | A single cache + a single key; the mutual-exclusion switch is removed with Phase 1 |
| 3 | **Control flow inverted** | Region-level fallback requires "the C++ Session calling back into Python/SGLang to execute the eager segment" — across a language boundary, hard to debug, and costly on every step | The runner naturally falls back in the `can_run` → graph / eager order, so the control flow is one-way |
| 4 | **Evolution coupling** | SGLang `runner_backend/` already has several implementations — full / piecewise / breakable / dedup — and every time it evolves, the blockrt side has to follow in parallel | blockrt implements the `BaseCudaGraphBackend` interface once, and runner evolution does not affect it |
| 5 | **Duplicated implementation for draft/target** | The graph management differs between the EAGLE draft worker and the target worker. The old tree had a `SGLANG_MEGAKERNEL_TARGET_ONLY` branch at `model_runner.py:1004-1012`; the current file's `init_cuda_graphs` starts at line 1265 and has no such branch | Reuse the worker distinction logic the runner already has |
| 6 | **Observability/regression split** | The SGLang-side graph capture metrics, logs, and regression assets such as `test_native_backend.py` do not apply to blockrt's internal paths, so a separate set has to be built | Once blockrt is inserted as a backend, it is naturally covered by the runner's statistics/regression |

#### 4.7.3 When "managed entirely by blockrt" is reasonable after all

- The mixed-graph scope is **closed**: a single model, decode-only, a single runner, and a team that fully controls both the blockrt and SGLang repos;
- Its advantage then is **fewer changes to the SGLang core** (`runner_backend/` untouched), a small interface change, and fast landing.
- But as soon as new runner semantics (piecewise, MTP extend), multiple models, or open-source collaboration must be supported, the maintenance cost immediately overtakes —
  which is exactly why §3 chooses the backend form as the target shape: the graph content is collected into one Session per §4, and the graph lifecycle belongs to the SGLang runner.

---

## 5. Implementation roadmap

This document keeps only the target shape: the backend holds `_graphs`, and blockrt only provides a single `GraphUnit`. `ModelCache` is not generalized into a blockrt cache library with FIFO / pin.

---

## 6. Risks and items to confirm

This section is the record from before plan M was tightened. Checked item by item against the current code:

| Risk item at the time | Current status |
| --- | --- |
| Whether the C++ Session accepts single-operator nodes (`provider=captured` / native) | Obsolete: `provider=captured` has no producer and `Session::build()` rejects it outright; native operators go through `TORCH_CAPTURE` and the `KernelBundle` path into the same `GraphBuilder` |
| Dependency identification across regions (DirectGraph uses `_capture_access.dependencies`, blockrt uses tensor identity) | Obsolete: `DirectGraph` does not exist; dependencies are built as edges by tensor identity inside `record`, and a scalar read-back ends the current node group with `note_scalar_read` |
| A single MoE operator inside the whole graph: whether the SkipInactive callback contract applies to a single-operator region that goes straight in | Still valid: `capture_target_graph` uses `moe_callback_options(num_experts)`, and MTP uses `moe_callback_options(self.num_experts, self.skip_steps)` |
| Performance: plan N (sharding) cannot reach kernel-level fusion | Obsolete: plan N is not adopted, and mixed graphs go through a single Session |
| Regression during the coexistence of two implementations (`megakernel` and `megakernel-native` mutually exclusive) | Obsolete: only the `MegaGraphBackend` path remains |

## 8. How to build the graph inside one step

This section records the tightening process. Plans S / N / M / G were not adopted. The current policy is §4, with diagrams and pseudocode in §9.

### 8.1 How native operators go into the graph today

`compile_backend` (`backend.py:76`) first takes Dynamo's FX graph, and `pack_swiglu` only changes metadata on the FX. Entering the graph happens on the first real call: `_Graph.__call__` (`backend.py:45`) calls `_direct.capture` (`_direct.py:455`).

This forward really executes under `observe_launches`. `capture_calls` (`_trace.py:223`) records every call by Torch dispatch and attaches the CANN launches between two checkpoints to that call.

`DirectGraph` (`_direct.py:313`) then processes them in call order:

- `_pure` (`_direct.py:47`) requires this call to have a schema, its arguments to have no write aliasing, its return value not to be a view, and the tags to contain none of `nondeterministic`, `dynamic_output_shape`, `data_dependent_output`.
- `_children` (`_direct.py:80`) collects the launches of one pure call into cube/vector child nodes. Tensors must be contiguous ND, the pointers must match the ABI, and every output must be written by a supported launch.
- Consecutive successful child nodes are collected into the same `_Scope` (`_direct.py:205`), corresponding to one `NativeCall`.
- Any of the following triggers a `flush`: the current scope ends first, and this call stays in `steps`, still calling the original function at replay.
  - The call does not satisfy `_pure` (view, in-place write, stateful).
  - `_children` throws `NotImplementedError` (no recognizable launch, ABI mismatch, shape changed during execution).
  - The cube block widths are inconsistent, or the number of vector blocks is more than twice the minimum cube width (`_direct.py:361`).
- Whole-graph `eager_only` (`_direct.py:329`): a scalar read back from the device appears in the output, there is a launch outside Torch dispatch, or the input/output tree is not static. In that case no scope is built and the whole segment goes through the original forward.

Replay (`DirectGraph.__call__`, `_direct.py:411`) walks down `steps`. `_Scope` does the MK launch, and the remaining steps call the original functions. When a scope's input signature does not match, only that scope falls back to eager and the following scopes continue.

What native operators enter is this `steps` list: consecutive launches that can be lowered are merged into one `_Scope`, and the computation in between stays in place. There is no blockrt `Session` here, and no `torch.npu.graph`. When the current stream is already doing NPU graph capture, `_Graph` refuses to warm up outright (`backend.py:55`).

### 8.2 Where the DAGCapture boundary is drawn

The boundary is the single context `with DAGCapture()` (`tracer.py:74`). Only `torch.ops.mk_ascendc.*` and `mk_triton.*` look it up (`blockrt/runtime/registry.py:21`). While the context is open, an operator records an `OpNode` and returns a placeholder tensor without launching the kernel (`abs.py:40`). Ordinary Torch operators do not look up this context, execute as usual, and the Session cannot see them.

Intermediate tensors consumed by downstream MK operators get `resize_(0)`. Their address is recorded as 0 in the SessionDesc, and C++ puts them into the recyclable pool (`runtime/__init__.py:198`). A tensor that still has to be read outside the segment must be `retain_output`-ed before it is first consumed. `glm5_2.py:486` does exactly that for `hidden_states`: it both goes into `lm_head` and has to be left for SGLang. The Session marks these tensors as External and verifies the device addresses after building the graph (`_validate_retained_output_addresses`).

Today `__capture` wraps `model.forward` and `lm_head` in a single `with`, and the whole step is one Session. As long as the context is not closed midway, there is no second segment.

Within one call, the same operator can enter only one kind of capture. DAGCapture skips the launch, while DirectGraph has to see the real launch to accept the child nodes. Mixed graphs are split into segments by operator kind, and each segment uses only one kind of capture.

### 8.3 Which artifact "one graph" refers to

| Artifact | What exists under one shape | Who does it today | When there is other computation in between |
| --- | --- | --- | --- |
| Ordered plan | Segments arranged in call order | `DirectGraph.steps` | The intermediate computation becomes the next segment and is replayed in order |
| One device graph | One `torch.npu.NPUGraph` | The non-native branch of `NPUCudaGraphBackend.capture_one`. `capture_fixed` is another set of fixed-address graphs | What is recorded is the launch order. Intermediate computation is not fused into MK's DAG |
| One Session, or one `_Scope` | The nodes one C++ schedule can see | `DAGCapture` → Session; one `_Scope` inside DirectGraph | Only when the intermediate computation also becomes nodes can it be collected into this graph |

The table above lists the three artifacts that already exist today. What the current plan wants is the single Session in the third row, with native operators also recorded as nodes of this Session, without `torch.npu.NPUGraph`. The approach is in §8.5.

### 8.4 When merging graphs is legal

The three items below are the limits written before tightening, under "native launches stay in `_Scope`". The current plan no longer follows the exclusion of in-place writes in item 1: views and in-place writes are both recorded into the current Session (§8.5). Launches without a `KernelBundle` go into the same Session by the default path of §4, one OpNode per launch. The limit that is still valid is item 3.

1. There is no computation in between that this graph cannot see. Computation it cannot see includes ordinary eager, in-place writes, stateful calls, scalars read back from the device, launches outside Torch dispatch, and shapes that vary with data.
2. If there is computation in between, that computation itself must be able to become nodes. DirectGraph uses `_pure`, `_children`, and block widths to decide whether it can stay in the current `_Scope`. DAGCapture only sees custom ops that looked up the context. An op that never looked up the context cannot be glued into the same Session after the fact just because the tensor identity matches.
3. Tensors that cross out of this segment and are still read outside it keep their real addresses (`retain_output`). Storage that has already been `resize_(0)`-ed can no longer serve as an inter-segment boundary.

When a segment of eager sits between two segments of MK operators, pulling both sides into the same Session and letting C++ do static fusion across that eager segment does not satisfy item 1. The Session schedules by the dependencies it can see, and the side effects of the middle segment are not in the graph.

Adjacent blockrt ops are already inside the same `with DAGCapture()`, which is today's whole-step graph. Adjacent native launches are already collected into one `_Scope` by the `flush` rule (`_direct.py:350`). Both kinds of merging are in the existing code.

The `definitions` on a `_Scope` (name, inputs, outputs, blocks, provider) and the `KernelBundle` used by `OpNode.make_session_op_desc` are not the same description. `provider=captured` is the pointer ABI of a CANN launch, while `provider=registered` is a registered kernel. The ops the Session has today come from blockrt's `.o` and schema. Putting a `_Scope` into the Session means adding a new source of ops to the Session.

### 8.5 Implementation path

The implementation path is settled: it is the policy of §4. It is not implemented as forks along plans S / N / M / G.

`capture_one` walks the whole `run_once`, and calls that can be recorded as OpNodes are collected into the same Session:

1. Operators with a `schema_builder` record OpNodes on the designated path. Under `mode=DAGGraph` they only record and do not run the kernel. 〔R1〕 The `mk_*` on the serving path go here. `aten.copy_` is not recorded as a node in this capture.
2. Device operators without a schema take the default path. Under `mode=Eager` they really execute. One OpNode per launch, and multiple launches are not merged into one.
3. Views are recorded as aliases and in-place writes as nodes that write back to the original storage. Neither kind splits the graph.
4. The OpNodes above are `build`-ed together into one Session, stored separately by `shape_key`. `_graphs[shape_key]` is still the NPU graph left by the parent class. Host steps do not go into this graph.
5. replay runs `build_batch_info` and the assembly of `LogitsProcessorOutput` before and after `Session.run`. The graph itself calls `Session.run` only once. This replay does not call `torch.npu.graph`.
6. The five steps above apply only to shapes MK can handle and whose recording was not split. A shape it cannot handle keeps only the parent class's NPU graph. When the recording is split by a scalar read-back or by kind 1, this Session is not saved and replay goes through the NPU graph under the same key. A single forward runs only one kind. See §4 for the decision.

Switching the mode of `MegaCapture` does not create a new graph, and does not merge OpNodes after they have entered the graph.

The path is chosen automatically by whether there is a schema. `add`, `mul`, and `index` take item 2 until a schema is added.

### 8.6 Comparison with the several earlier paths

The current plan is §8.5. The table below shows how it differs from the four paths from before the tightening.

| | Current plan (§8.5) | Plan S | Plan N | Plan M | Plan G |
| --- | --- | --- | --- | --- | --- |
| What is inside one step | One Session. The nodes of `mk_*`, the explicit wrapper, and the default wrapper are all in it | Session, native `_Scope`, and eager are cut automatically into multiple segments by call | The same three kinds, along regions written in advance | Only segments that can be merged within themselves are merged; crossing engines relies on M3 | The multiple segments of S or N wrapped in one more `NPUGraph` |
| Capture mode | `DAGGraph` only records and does not execute; `Eager` executes and records nodes. Both go into the same graph | Does not distinguish the two modes. Native launches are collected into a `_Scope`, the rest is replayed by the original function | Does not distinguish. The region list decides which graph each call goes into | Same as S or N, plus a check whether adjacent segments can be merged | Cut by S or N first, then record the replay with `torch.npu.graph` in a second pass |
| Other computation in between | What can be recorded as nodes (including views, in-place writes, and device operators under Eager) stays in this Session | Becomes the next segment, replayed in order | Falls between regions, replayed in order | Cannot be merged when the Session cannot see the intermediate computation; falls back to segments | Becomes the next launch segment inside the device graph |
| When this Session is not used | A scalar is read back and the following Python is chosen by it, or kind 1 falls between two groups of tensor operators. This shape switches to the NPU graph under the same key | Every time the operator kind changes, or at a `_Scope` `flush` | Every additional region written | When it cannot be merged into the Session | Does not reduce the number of segments, only adds one more device graph outside |
| Replay | Host steps are before and after a single `Session.run`. `_graphs` still holds the NPU graph | `Session.run`, `_Scope`, and the original function alternate | Replayed segment by segment along the region list | The merged segment does one `Session.run`, the rest stay segmented | One `NPUGraph.replay` |
| What existing code can be reused | `DAGCapture`→Session; the explicit wrapper uses the lowering that already exists in `ops/tensor_copy.py`, `tensor_arithmetic.py`, `tensor_index.py` | `DirectGraph.steps`; DAGCapture is currently one whole-step segment | There is no such orchestration | M2 exists; M1 is today's whole step; M3 does not | `NPUCudaGraphBackend` records `torch.npu.graph`, not a Session |

The differences concentrate in three places. The current plan collects calls that can be recorded as nodes into one Session, while S and N split them into multiple segments and replay each on its own. `Eager` still goes into the graph in the current plan, while in S it would become replay by the original function. G wraps one more `torch.npu.graph` layer around the segments already cut; the current plan does not wrap that way. A shape MK cannot handle takes another path: the whole forward records only the parent class's NPU graph, no Session is built, and it is not G's "one more layer outside the Session" either.

### 8.7 Graph-building design points

The current conclusions on graph building are in §4 and §9. This section rewrites the three questions from the tightening process as design points and marks the current implementation.

| Design point | Current implementation |
| --- | --- |
| Record the whole step as one Session | `MegaGraphBackend._capture_session` records only the model's own build: target goes through `capture_target_graph`, draft through `_suffix_build` (fused) or `_step_build` (step-wise), and the host forward is outside `MegaCapture`. It is published only when there is a single segment and it is not `rejected`; with multiple segments or `rejected`, all runtimes are closed and this `shape_key` replays the NPU graph already left. A single forward does not mix them |
| Capture mode does not split the graph | `DAG` / `EAGER` of `CaptureMode` record identically today (the observation layer has been removed); nested capture only changes the current capture and does not open a new node list |
| Route by registry, do not maintain an operator list | Operators registered into `TORCH_CAPTURE` have their nodes recorded by `CaptureAux` at the dispatch layer, and `mk_*` go through their own `KernelBundle`; unregistered device launches do not go into the graph. `operators/native` currently has 31 operators, among which there is no `copy_` and no `index` |

### 8.8 Establishing the baseline from the current forward shape (tightening process)

§8.8 is a record made against the forward shape of the time. The graph-building conclusions follow §4 and §8.5.

What `capture_one` records is the `run_once` of `DecodeCudaGraphRunner` (`decode_cuda_graph_runner.py:1104`). In megakernel mode it enters `Glm4MoeForCausalLM.forward_megakernel`. This function has host logic before and after, and the MK model in the middle:

- Before the model: `build_batch_info` and the optional dump. The dump does `.item()` on `kv_seq_len` and then `index_select` / `torch.cat` (from `glm4_moe.py:1976`). This is host synchronization and indices that change per step, which cannot be collected into a Session nor into a DirectGraph.
- The model: `Glm52MegaModel.forward`, embed → the layers → norm → `lm_head`. The embed at TP=1 is one `gather_v2` (`glm5_2_model.py:77`). The layers and norm go through `mk_ascendc` / `mk_triton`. Today's `__capture` wraps this part in a single `with DAGCapture()`.
- After the model: `mark_complete`, per-layer dump, and assembling `LogitsProcessorOutput`. This is Python, using the logits and `last_hidden_states` left by `retain_output`.

The embed at TP>1 is a ready-made counterexample. The comment at `glm5_2_model.py:73` states: applying an ordinary PyTorch mask to the capture placeholder of `gather_v2` evaluates outside the graph and disconnects the embedding from the tensor it is meant to be the residual for. That is why TP=1 deliberately collects it into one mk op. There is no such sandwich inside the decoder layers.

The MTP draft (`glm5_2_mtp.py`) has a Python loop that does `argmax` and then `scatter`, and its output contains scalars read back from the device. DirectGraph would mark such a graph as `eager_only`. It is not the second segment of this phase's target decode.

Four facts relevant to the decision follow:

1. For the verified target decode, the inside of the MK model is one continuous run of mk ops. Plan S walking over this part still cuts out a single Session, the same as today's `__capture`.
2. If plan S cuts the whole `run_once`, it runs into `.item()`, dump, and `mark_complete`. These either turn the graph into `eager_only` or require `retain_output` at every handoff. The segments cut out are not fusable operator segments.
3. Plan N's first list can have only one segment, named `mk_model`, with a range equal to today's `__capture`. The replay list of `capture_one` has length 1. When DirectGraph has to be mixed in, one more segment is added to this list, stating clearly which External tensors it reads. Without that declaration, there is no second-segment address contract to test.
4. What plan G wraps is the replay, not the capture. There is currently only one `Session.run` (`runtime/__init__.py:341`) in the list, and C++ already schedules the whole segment within that call. Wrapping it in `torch.npu.graph` would remove only that one host launch. At the same time both `_warmup_static` and DirectGraph warmup refuse a capturing stream (`backend.py:55`, `_direct.py:293`). The MoE callback and the `sync_inputs` before replay also have to stay outside the graph. Evaluate G again when the number of segments grows to 2 or more and each segment consists of many small launches.

M1/M2 are not another baseline. M1 is simply that one `with` of `mk_model`. M2 is DirectGraph's existing `flush`, which is not called while the list has no native region. Both stay enabled so that the existing intra-segment fusion does not regress.

The four items above do not yet count the "operators outside the model forward". What `capture_one` records is `run_once`, which calls `ForCausalLM.forward`, not `Glm52MegaModel.forward`.

`Glm4MoeForCausalLM.forward` (`glm4_moe.py:1390`) first runs `self.model` and then `self.logits_processor`. The latter is outside the model and contains pruning, `_compute_lm_head`, an optional TP all-gather, and writing the logits buffer (`logits_processor.py:332`, `646`). `run_once` also runs `capture_tail_hooks` after this forward returns (`decode_cuda_graph_runner.py:1110`).

The two MK paths treat this part differently:

- target decode's `forward_megakernel` does not call `logits_processor`. `lm_head` is inside `Glm52MegaModel`, and before returning it only packs the existing logits into `LogitsProcessorOutput` (`glm4_moe.py:2078`). Before the model there is also `build_batch_info`, which runs on every step.
- draft's `forward_megakernel_mtp` explicitly calls `self.logits_processor` after MK produces the hidden (`glm4_moe.py:2405`). The matmul, gather, and copies here are all outside the model.

Plan 3's replay only replays the graph stored by `capture_one` and does not execute the Python forward again. Operators outside the model that did not go into this graph will not run at replay.

| Path | What happens to the operators outside the model |
| --- | --- |
| S, scanning the whole `run_once` | The order is preserved. `build_batch_info`, the `.item()` in dump, and the branches on `LogitsMetadata` stay in the original function. If `_compute_lm_head` satisfies `_pure`, it is collected into a `_Scope`. It is not merged into the Session. The device scalars of dump may turn the whole tail into `eager_only`; execution still follows the original function, just without a graph. |
| N, list contains only `mk_model` | Cannot handle it. Replay runs only the Session. draft's `logits_processor` and `capture_tail_hooks` will not execute again. On target there happens to be no second segment of kernels today, but this hole is real on draft. |
| N, list is `mk_model` + `after_model` | Can handle it. `after_model` holds `logits_processor` and `capture_tail_hooks`. On target this segment currently only hands over the logits the Session already computed. On draft this segment is real computation: matmuls that can be lowered use M2, and the remaining calls are replayed by the original function. |
| G | Wraps only the segments already cut. The Python branches inside `logits_processor` do not go into the device graph. It cannot make up for "the list missed the outside of the model". |

`build_batch_info`, dump, `logits_processor`, and `capture_tail_hooks` are all in the same walk. What can be lowered is collected into a `_Scope` or a Session, and what cannot stays as a segment of the original function. Indices that depend on this step's batch are not frozen into the Session; at replay that segment is run again with this step's inputs.

### 8.9 Multiple segments and merging, without assuming a segment count

Plan N's container is an ordered list. Its length can be 0, 1, or many segments; the plan itself does not prescribe a segment count. "Two segments: `mk_model` + `after_model`" and "there are no operators before the model" are one list filled in against the current GLM calls, not the ceiling of N's capability.

N does not merge by itself. Two adjacent segments on the list stay as two replays. Merging is plan M:

- M1: adjacent blockrt ops are collected into one Session. If there is computation in between that the Session cannot see, the context is closed and the two sides are one segment each.
- M2: adjacent native launches that can be lowered are collected into one `_Scope`. After a `flush` comes the next segment.
- M3: collect a `_Scope` and a Session into the same Session. Not done in this phase.

So "multiple segments + merging" is N's list plus M1/M2, not something N accomplishes alone. Merging happens only on adjacent segments that are legal, and the list gets shorter after merging. Before the model, inside the model, and after the model are all handled by the same rule, without separately assuming that one side is empty.

A list written in advance cannot do this. Calls not written in the list will not run at replay. For the segment count and positions to vary with the forward, the walk must cover every call in `run_once`.

The following is the recommendation of the time, superseded by §9: Eager also goes into the same Session, native operators are no longer left as a separate `_Scope`, and `torch.npu.graph` is not wrapped around either.

~~**Recommendation (to be confirmed): one `capture_one` walks the whole `run_once`. Adjacent legal segments are merged with M1/M2. `_graphs[shape_key]` stores the merged ordered list, of no fixed length. Regions written in advance serve only for verification. No G, no M3.**~~

Tensors read by the next segment at a handoff get `retain_output`. On `.item()` followed by choosing subsequent calls by that value, the Session breaks there. "aten becomes a separate `_Scope` and is replayed by the original function outside the graph" in §8.10 to §8.12 is the analysis from before the tightening; the current approach is in §9.

### 8.10 Why N was once recommended, and S with entry/exit markers

N was once recommended because the forward seen at the time had only one continuous block of MK, so a list written in advance could keep the existing `__capture` as is, with no new walk to write. N also does not run into the matter of "within the same call DAGCapture does not launch the kernel while DirectGraph has to see the real launch": the MK segment keeps using the current `with`, and the functions outside are captured once more separately.

This reason depends on two things: that the number and positions of segments are known in advance, and that the list misses no calls. Neither holds for `run_once`. Before the model, after the model, and draft's `logits_processor` all change. Calls the list misses will not run at replay.

S is the more general way to cut. It prescribes neither the segment count nor the position of the MK segment in the list. The entry and exit of the MK segment are still marked by the model, which is today's `with DAGCapture()`. When the walk sees a marker it collects the segment into one Session (M1), and calls outside the markers are cut into segments by DirectGraph's `flush` (M2). Markers can appear zero or many times. When there is computation before the model, it naturally becomes a segment before the marker.

### 8.11 Does the choice change when more native operators are mixed in

The baseline does not change; it is still S. More native operators change how many segments one block of MK is cut into, how much M2 merges away, and whether M3 is needed later for fusion and G for submission overhead.

There are four shapes by how densely they are interleaved, and the walk rule is the same:

| Shape | What the walk produces | Effect on the choice |
| --- | --- | --- |
| native only before or after the whole MK block (the current target packaging, draft's `logits_processor`) | One Session, with several original-function segments or `_Scope`s before and after | Same as the current conclusion |
| A few blocks of continuous native (one layer, the mask of the TP embedding, lm_head left in SGLang) | Each native block splits MK apart. If the inside of a block is a run of lowerable launches, M2 collects it into one `_Scope` | The baseline is still S. The hand-written markers change from "one `with` before and one after the model" to "one `with` per continuous MK block" |
| Operator-level interleaving: mk, aten, mk, aten | Every aten is a boundary. M1 cannot produce a Session that crosses it. An aten that can be lowered becomes its own `_Scope`; one that cannot stays the original function | The execution order is still correct. MK-side static fusion falls back to the inside of each of the two MK segments. Only M3 would be needed to cross this aten and merge into one Session |
| Data-dependent or communication (`argmax` then `scatter` in MTP; Torch's HCCL) | The scalar read-back makes that segment `eager_only` (`_direct.py:329`). HCCL in DirectGraph is a host submission package, not an AICore child node (start of `_hccl.py`). Unknown collective communication stays in the original call. blockrt's own `allreduce` becomes an OpNode only inside `DAGCapture` | These calls stay in the list and are replayed by the original function. G cannot record `.item()` and Python branches. M3 cannot take unmodeled collective communication either |

TP>1 embedding is already an example of operator-level interleaving. `glm5_2_model.py:73` explains: once the placeholder tensor of `gather_v2` is used for `torch.where` and multiplication, the evaluation happens outside the graph, and the embedding is disconnected from the tensor that is meant to be the residual later. A `with DAGCapture()` wrapping the whole model cannot cover such a hole. The two sides of the hole need an entry and an exit each, or the walk ends the current Session first when it meets a non-mk call.

Therefore:

- The trade-off between S and N does not change. The more holes, the easier it is for a list written in advance to miss one. The walk is still the source of the segmentation.
- M1/M2 continue to stack on top of the walk. If native comes in blocks of pure launches, M2 collects them into a small number of `_Scope`s, and the segment count will not equal the number of aten calls.
- Native launches that can go into a Session take M3 and are in the same graph as the adjacent blockrt ops. Calls that cannot stay outside the graph and are replayed by the original function. Legality is still §8.4: when there is computation in between that the Session cannot see, the two sides cannot be pulled together just to make one graph.
- G is not used. Submission overhead is not solved with `torch.npu.graph`.

The granularity of the markers has to follow the holes. One `with DAGCapture()` per continuous MK block. When a native call appears inside a marked block, the walk first checks whether this call can become a Session node. If it can, it stays in the current Session. If it cannot, the current Session ends, this call stays as the original function, and the following MK opens another block.

### 8.12 Native operators into MK's graph, without wrapping in an NPU graph

For shapes MK can handle, the target is one Session. blockrt's `mk_*` operators and lowerable native launches are all nodes of this graph, and replay calls `Session.run` only once. Do not wrap this Session with `torch.npu.graph`, and do not use `NPUCudaGraphBackend`'s `NPUGraph` as its shell. A shape that cannot be handled does not enter this Session, and the whole forward records a separate NPU graph.

Recording native launches follows the observation of `capture_fixed`: `observe_launches` sees the function, blocks, kind, argument pack, and address slots. One OpNode per launch, without collecting consecutive launches into one node. Replay no longer builds a separate FixedGraph. `Session::buildOpGraph` uses the coarse-grained schema `NativeCall` already has and `CAPTURED_NATIVE_FLAG` for nodes with `provider=captured`, inserting them into the same `GraphBuilder` as `mk_*`. `KernelBundle` nodes still go through `addOpWithShapeInfer`. One `Session.run` per forward. target and draft are separate, one Session per `shape_key`.

The walk still runs first. Calls that can be recorded as nodes stay in the current Session, including launches really executed and observed under `mode=Eager`. When a scalar is read back and the following Python calls are chosen by it, the current Session ends. Host steps stay before and after `Session.run`. The final state does not keep the two graphs of "one Session segment and one FixedGraph segment".

### 8.13 Explicit wrapper and default wrapper

Two kinds of wrapper go into the same Session, and the explicit one takes precedence.

**Explicit wrapper (fine-grained).** Hand-written for one Torch operator, with the call site changed to use this op. The form is the same as today's `mk_ascendc`: when `DAGCapture` is open, `OpNode.from_capture` and then `record`; when it is closed, the original implementation is called. The node carries its own `KernelBundle`, schema, and tiling, so `make_session_op_desc` can describe it directly.

**Default wrapper (by observed launch).** The call site is still the original aten. When the explicit wrapper did not take this call, the operator really executes under `mode=Eager` and `observe_launches` records this device launch. One aten can correspond to several launches, one OpNode per launch. The node fields are name, inputs, outputs, blocks, and `provider=captured`, each carrying the function of this time; the Python function is not saved, and several launches are not merged into one OpNode. These OpNodes go into the same Session as the surrounding `mk_*` and explicit wrappers, inserted into the same `GraphBuilder` by `Session::buildOpGraph`. Launches that do not match a call, and scalars read back from the device, are not collected into this graph.

Plan S's walk rule then becomes:

- The walk records in the call order of `run_once`.
- The explicit wrapper, the nodes collected by the default wrapper, and the existing `mk_*` are all `OpNode`s within the same `DAGCapture`, collected into one Session.
- The mode of `MegaCapture` only decides whether the operators are really executed during this capture pass; it does not decide whether this segment is in the graph. `mode=DAGGraph` equals today's `DAGCapture`: record `OpNode`s, do not run kernels. `mode=Eager` really executes during capture and at the same time records this call as a node of the same Session. Code without a `with` is captured as `Eager`: it really executes and goes into the graph.
- Eager nodes and the surrounding `mk_*`, explicit wrappers, and default wrappers are collected into one Session. Replay goes through `Session.run` and no longer falls back to the Python original function for the Eager part. Switching mode back and forth does not split the graph.
- Only calls that cannot be recorded as nodes make this Session unusable, for example reading a scalar back from the device and taking a different Python branch by it, or kind 1 falling between two groups of tensor operators. In that case the later nodes are not opened as another Session for replay; this shape switches to the NPU graph already left.
- Within the same recording pass, `DAGGraph` produces no real values. If a later `Eager` reads its output in this pass, it reads a placeholder tensor. When real values are needed, do a real-execution warmup first and then the record-only pass. This does not split the graph additionally.

When an explicit wrapper covers an aten, the default wrapper no longer records a second node for this call. What the default wrapper records is every device launch that `observe_launches` sees, one OpNode per launch. These OpNodes land in this Session; no FixedGraph is built and no merging happens.

### 8.14 Graph-building choice

U1 and U4 are settled by the two paths. U2 and U5 were tightened to "Eager also goes into the same Session and replay goes through one `Session.run`" (2026-11-23). Routing is automatic by whether a schema exists, and an operator list no longer decides who goes into the graph. U3 only records which operators already carry a schema and which still take the default path.

| ID | Status | Item |
| --- | --- | --- |
| U1 | Confirmed | Operators without an explicit wrapper take the default wrapper. Every device launch seen by `observe_launches` is recorded, one OpNode per launch, merged into the current Session. Several launches are not merged into one OpNode. The Python function is not recorded, and no FixedGraph is built. |
| U2 | Tightened | The nodes of the default wrapper are emitted at `Session.run` according to the captured launch, without calling back into Python. The fields are the same as `NativeCall`'s `provider=captured`. The explicit wrapper still uses its own `KernelBundle`. |
| U3 | The current validation set is settled, and the list keeps growing | See §8.16. Currently only operators that megakernel already has a native implementation for and that appear outside the GLM5.2 model forward are made into explicit wrappers. The rest take the default wrapper for now. |
| U4 | Confirmed | The explicit wrapper is at the call site. The default wrapper is at dispatch. The explicit one takes precedence. |
| U5 | Tightened | A view is recorded as an alias, without emitting a kernel of its own and without splitting the graph. An in-place write is recorded as a node that writes back to the original storage, without splitting the graph. When a scalar is read back from the device and the following Python calls are chosen by it, this read-back breaks the Session. |

### 8.15 U2 and U5

The nodes of the default wrapper must be replayable by `Session.run`, and replay must not enter Python again. Under `mode=Eager` capture the operators really execute, and the device launches of that execution are what the node has to replay. The node records the kernel, pointers, and blocks of this launch, and the Session emits according to that description. This is the same launch that DirectGraph's `_children` sees; the difference is that the node goes into the current Session instead of becoming a separate `_Scope`.

`mode=DAGGraph` does not run kernels, so the default wrapper cannot see device launches in this mode. Native operators that take the default wrapper are therefore captured with `mode=Eager`. The explicit wrappers that already have a `KernelBundle` and `mk_*` keep using `DAGGraph`, recording only without executing. Both kinds of nodes still go into the same Session.

Three kinds of calls are handled separately:

- **view** has no device launch. The default wrapper records it as an alias on the input storage (shape, stride, offset), generates no kernel node, and does not end the Session. The following operators keep using this alias.
- **in-place write** has a device launch and writes back to existing storage. The node's output and the input being written are the same storage, following the existing convention in `record` of calling `retain_output` for in-place write calls (`tracer.py:133`, the method is defined at line 144). The graph is not split just because it "is not a pure function".
- **read back a scalar and then branch** has no static following nodes. For `.item()` and the Python that uses this value to choose the next call, the default wrapper cannot collect the following calls into the current Session. This read-back ends the current Session. The nodes before the read-back are still one graph.

U3 does not block this set of rules. The explicit wrapper is used for operators whose kernel or tiling is not good enough with a default node. For the current validation set and how to add to it later, see §8.16.

### 8.16 U3: which explicit wrappers are validated now

The list of explicit wrappers will keep growing. The current stage takes only the intersection of two sides: there is already a native implementation in `megakernel/python/megakernel/ops`, and the operator appears outside GLM5.2's `Glm52MegaModel.forward`. What is validated is "operators outside the model are recorded as `OpNode`s and fuse into one graph with the Session inside the model". Operators outside this intersection take the default wrapper for now.

〔R1〕The "operators outside the model go into the same Session" below is still a target for future explicit wrappers, not the current serving capture. The handoff buffer filling of the current target / draft is done outside `MegaCapture`, and replay refills it with `unit.update`, so these `copy_` calls are not compiled into the Session. target's `forward_megakernel` has no second kernel segment outside the model, and `lm_head` is already inside the model. The `.item()` in dump does not go into this graph. The calls originally listed as outside the model and planned to go into the graph are draft padding's `copy_`, plus the index selection in `logits_processor`, `logit_scale`'s `mul_`, and the logits buffer's `copy_` (`glm4_moe.py:2390`, `logits_processor.py:676`, `859`).

| Current explicit wrapper | Existing implementation | Where it appears outside the model |
| --- | --- | --- |
| `aten.copy_` (including the same-family copies `tensor_copy` already accepts) | `ops/tensor_copy.py`, `ops/sdk_view_copy.py` | MTP padding; the logits buffer's `copy_` |
| `aten.add` / `aten.mul` (including the corresponding in-place forms that `tensor_arithmetic` already accepts) | `ops/tensor_arithmetic.py` | `logits_processor`'s `logit_scale` `mul_` |
| `aten.index_select`, `aten.embedding`, `aten.index` | `ops/tensor_index.py` | `logits_processor` fetching hidden by sample index |

〔R1〕These three items do not go into the serving Session now. The existing `copy_kernel` for `copy_` is wrapped by `@native` into a `_NativeKernel`, which is not the `JITFunction` the BlockRT compiler wants, and its signature is not `(io_tensors, tile_id, tile_count)` either. Once there is a compilable mega-kernel, split the paths by whether a schema exists: `copy_` takes the designated path, and `add`, `mul`, `index` take the default path until a schema is added.

What is not made into an explicit wrapper for now:

- The `lm_head` matmul, TP all-gather, and `log_softmax` inside `logits_processor`. megakernel has implementations such as `batch_matmul`, but the current validation does not wrap them in yet.
- ArgMax, attention, norm, and quantized matmul in `ops/tensor_reduce.py`. Either they are already covered by `mk_*` inside the model, or they are not on this path outside the model.
- dump's `.item()` and `index_select`. That is the debugging path, and reading a scalar back breaks the Session.

New explicit wrappers added later still use the same criterion: an existing native implementation, and a need for a more explicit kernel or tiling than the default wrapper provides. Adding them does not change how the graph is built.

---

### 9.1 How capture collects everything into one graph

```mermaid
flowchart TD
    A["capture_one: parent class leaves the NPU graph"] --> B{"target_route / forward_ready"}
    B -->|"HOST"| C["only the NPU graph"]
    B -->|"GENERIC / SHORT"| D["_capture_session: open_native_capture() records the model build"]
    D --> E{"capture.rejected or segments() > 1"}
    E -->|"yes"| F["_close_unit, write no table; this shape replays the NPU graph"]
    E -->|"no"| G["all_admit(unit is not None)"]
    G -->|"any rank declines"| F
    G -->|"all pass"| H["write _sessions / _short_verify_sessions / _step_sessions"]
```

`DAG` / `EAGER` of `CaptureMode` record identically, and switching does not split the graph.

### 9.2 Sequence of capture and replay

```mermaid
sequenceDiagram
    participant R as decode / EAGLE draft runner
    participant B as MegaGraphBackend
    participant C as MegaCapture
    participant S as Session

    R->>B: capture_one(shape_key, forward_fn, capture_inputs)
    B->>B: parent capture_one: two warmups + whole NPU graph
    B->>B: target_route / forward_ready, agree_target_route
    alt route yields Session
        B->>C: _capture_session records the model build (target / suffix / step)
        C-->>B: GraphUnit (single segment and not rejected)
        B->>B: all_admit(unit is not None)
        B->>B: write _sessions / _short_verify_sessions / _step_sessions
    end
    R->>B: replay(shape_key, static_forward_batch)
    alt target and route yields Session
        B->>S: unit.update(info, ids, positions)
        B->>S: unit.replay()
        S-->>B: logits / hidden
        B-->>R: LogitsProcessorOutput (_copy_output double buffering)
    else other
        B->>B: parent replay: NPUGraph.replay
    end
```

### 9.3 Pseudocode

```python
def capture_one(shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None):
    # The parent class first does two warmups and leaves the whole NPU graph; _graphs[shape_key] is not overwritten by the Session.
    super().capture_one(shape_key, forward_fn, capture_inputs, post_warmup_hook)
    batch = capture_inputs or captured_batch_from_hooks()
    route = target_route(batch, generic_ready=..., short_ready=..., capture=True)
    route = agree_target_route(route)      # MIN vote; replicated mode uses the local decision directly
    if route:
        _capture_session(shape_key, batch)  # record + all_admit + write tables
    if route == TargetRoute.SHORT or nextn_short_verify:
        _capture_session(shape_key, batch, short=True)


def replay(shape_key, static_forward_batch, **kwargs):
    if role == "target" and static_forward_batch is not None:
        generic = _sessions.get(shape_key)
        short = _short_verify_sessions.get(shape_key)
        route = target_route(batch, generic_ready=generic is not None,
                             short_ready=short is not None)
        if route:
            unit = short if route == TargetRoute.SHORT else generic
            step = _build_target_step(batch, batch.input_ids, batch.positions, short=...)
            unit.update(step.info, step.ids, step.positions)  # address mismatch throws AddressChangedError
            unit.replay()                                     # one Session.run
            logits, hidden = unit.outputs
            return LogitsProcessorOutput(
                next_token_logits=_copy_output((shape_key, "logits"), logits),
                hidden_states=_copy_output((shape_key, "hidden"), hidden) if verify else None,
            )
    return super().replay(shape_key, static_forward_batch, **kwargs)
```

The staging inside `_capture_session` (`block_tables.zero_()`, draft's `suffix` inputs) is done outside `MegaCapture`, and replay refills it through `unit.update`. For the two draft paths, see §4.

## 10. Implementation gaps

Checked against §8.5 and the current code. Gaps that are already closed or obsolete are marked in the "Current status" column.

| ID | Gap at the time | Current status |
| --- | --- | --- |
| T1 | `MegaCapture` can switch between `DAGGraph` / `Eager`, and nesting does not open a new node list | Landed; the two modes record identically today (the observation layer was removed), and the enum is kept |
| T2 | `ObserveLaunches` records one OpNode per host argument-pack launch | Obsolete: the observation layer was removed along with the native execution layer, and `record_captured_launch` has no caller |
| T3 | Serving capture does not record `copy_`; `add` / `mul` / `index` have no schema | Currently decided by the `TORCH_CAPTURE` registry: 31 operators such as `add` / `muls` / `cast` / `select_v2` are registered, while `copy_` and `index` are not registered and do not go into the graph |
| T4 | Relocating slots when building the graph: `bindCapturedIo` changes slots after `bindOpHandles`, and `static` calls `prepareCaptured` | Unreachable: there is no producer, and `Session::build()` rejects `provider == "captured"` |
| T5 | Both target and draft record the model's own build | Landed: `_capture_session` goes through `capture_target_graph`, `_suffix_build`, and `_step_build` respectively |
| T6 | Plugin backend mounting | Landed; `ModelCache` / `execute_only` have been deleted from the plugin |
| T8 | `CaptureAux` records view aliases inside the `MegaCapture` opened by the model build | Partial: `CaptureAux` only handles registered overloads and scalar read-backs (`note_scalar_read`); views and in-place writes are handled by each operator wrapper inside `record` |
| T9 | Do not build a steps list | Landed: host steps stay before and after `Session.run`; with multiple segments the whole Session is dropped and the NPU graph is used instead |
| T10 | `.item()` ends the node group | Landed: `aux_mode.py` calls `capture.note_scalar_read()` → `_close_nodes()` for `aten._local_scalar_dense` |

Before wrapping up, §4, §9, and §12 are authoritative. `bindCapturedIo` / `prepareCaptured` are still in C++, but there is currently no producer and `Session::build()` rejects this path.

### 11.5 The adaptation branch relative to the fork point

The comparison is the `sglang` branch `codex/ascend-glm52-megakernel` against the merged `upstream/main` (`d96ae9588b`). The net difference is 17 files, +368/−7. The local `origin/main` (`e75e3b8a98`) is older, and diffing against it would drag in unrelated upstream commits. The parent commit of the first megakernel commit `2dee1b6708` is `c09ff83ef4`. At both of these points, NPU's `resolve_decode_backend` directly returns `NPUCudaGraphBackend`.

| Difference | Which side is right | Handling |
| --- | --- | --- |
| The doc says `init_cuda_graphs` turns capture off | The code and the trunk. The fork point has no such lines | Fix the doc, see T7. Do not add those lines to the trunk |
| `resolve_decode_backend` asks the plugin directly | The doc's AROUND. The branch once added 5 lines, since deleted | Keep as is. The choice is only in the plugin's `register()` |
| `capture_inputs=forward_batch` | The code. The parent class parameter already exists, and the fork in §4 needs this batch | Keep this one place. The loop structure is unchanged |
| target calls `try_target_graph` in `execute` and returns early | The doc. The success path should be `load_batch` and then `backend.replay(shape_key)` | The early return has been deleted. `replay` uses `target_supported` to decide whether to run the Session or the NPU graph under the same key |
| Capture passes but replay may fail | A fallback is needed. `shape_key` contains neither greedy, embedding, nor proxy, and draft's `can_decode` also looks at the scheduler batch | Keep the parent class's NPU graph while building the Session. A single forward replays only one of them |
| draft's `execute(batch=)` / `execute_draft_graph` | One `Session.run` produces multiple steps of tokens. `replay` does not have the scheduler's `batch`. With several draft graphs, the one from the last capture cannot be used | Keep `propose_chain`. The runner passes in the same `ShapeKey` as the NPU graph and fetches by `_sessions[shape_key]`. Without that key it returns empty and then replays the step-wise NPU graph of that key |
| The thin hooks in `kernel_plugins/npu/eagle.py` and `init_eagle_draft_runtime` | The code. The hooks must stay on the worker to hand the scheduler batch in; graph replay is still the plugin backend's `execute_draft_graph` | Keep. Do not stuff this admission into `replay` |
| PD's `npu_draft_kv_generation` | Not in the design of this graph | Leave it alone |

---

## 12. Differences to check before wrapping up

This chapter is the 2026-11-23 checklist comparing the design and the code of the time. **Most conclusions have been overturned by the code** (`ModelCache`, `ObserveLaunches`, and the `mode` semantics have all changed); for the item-by-item current status see §13. This section keeps only the parts that still hold.

### 12.1 Already aligned

`resolve_decode_backend` does not embed the choice; the backend is returned by `Binding.graph_backend()` (installed by the host's `install_npu_megakernel`). The target success path is `load_batch` and then `backend.replay`. The same route decides whether to run the Session or the NPU graph under this key, and one forward runs only one of them. Dynamic inputs use `GraphUnit.update` and do not go through `replay_with_input_update`. draft's fused suffix still goes through `execute_draft_graph`.

`MegaCapture` nesting only changes the current capture and does not open a new node list. When a capture is already open outside, `capture_units` records into that one and does not open another. The host forward is not put into this capture. The handoff `copy_` executes outside `MegaCapture` and is not recorded as an `OpNode`; replay refills the buffers through `unit.update`. `cleanup` closes every unit in the three Session tables (for multi-segment graphs, closes the remaining Sessions in `segment_runtimes`).

### 12.2 The code is more appropriate; leave it unchanged

| Difference | Why the code is kept |
| --- | --- |
| draft does not go into `replay(shape_key)` | One `Session.run` produces multiple steps of tokens, and `replay` cannot see the scheduler's `batch`. The fused path fetches from `_sessions` / `_short_verify_sessions` by the `ShapeKey` the runner passes in; the step-wise path goes through the host's two declarative slots |
| The thin hooks in `eagle.py` and the draft runtime | The hooks must stay on the worker to hand this batch in. The replay of the fused path is `execute_draft_graph`; the step-wise path is `owns_draft_round` / `run_draft_step` → `draft_step.run_step` |
| Host steps have no separate steps list | Currently no steps list is built. With multiple segments the whole Session is dropped and the NPU graph is used instead, without replaying segment by segment |
| Three-state routing and TP voting | `TargetRoute` (HOST / GENERIC / SHORT) plus the MIN vote of `agree_target_route` / `all_admit`, skipping the collective vote with `replicated_target_decline` / `replicated_draft_decline` when the inputs are replicated. §4's two-state "check passed / not passed" cannot express short verify and cross-rank consistency |
| Double-buffered output isolation | `_copy_output` isolates the tensors returned to the host from the Session: the same key alternates between two buffers, so the returned tensor can outlive the next replay |
| Capture publication is also a collective decision | `_capture_session` uses `all_admit(unit is not None)` to decide whether to publish this Session; if any rank declines it is dropped on all ranks (including the old cache entry), so replay needs no second vote |

---

## Revision log

| ID | Date | Change |
| --- | --- | --- |
| R1 | 2026-11-25 | Serving capture no longer uses `LowerCopies` to record `aten.copy_` into the Session. target's handoff `build` and `block_tables.zero_()` are moved outside `MegaCapture`, the same as draft's buffer filling; the capture records only the model's own `build`. Reason: `copy_kernel` is a `_NativeKernel` wrapped by `@native`, while the BlockRT compiler requires a `JITFunction`, and the signature is not `(io_tensors, tile_id, tile_count)` either. These copies are refilled by `unit.update` at replay. "The `copy_` / `mul` / `index` outside the model go into the same Session" in §8.16 is deferred until there is a compilable mega-kernel. The main text marks 〔R1〕 at §4, §8.5, §8.16, §9, §9.1, T3, §12.1. |
| R2 | 2026-11-25 | Fixed the asynchronous NPU kernel exception (`507011`) exposed at `batch.seq_lens.cpu()` during inference replay. Cause: in `megakernel_oss`, `GraphBuilder::addOpWithShapeInfer` (`graph.cpp`) and `Session::buildOpGraph` (`session.cpp`) overwrote the `ShmemRecyclable` / `ShmemPersistent` declared for the output tensors of the dual-operator collective communication (`all_reduce_publish` / `all_reduce_rsag_stage` / `all_gather_publish`) with plain HBM `Recyclable`, so the AIV kernel calling `shmem_ptr` resolved an asymmetric heap address and triggered a memory exception; at the same time `memory_planner.cpp` aliased all `ShmemRecyclable` to offset 0 and interleaved the `ShmemPersistent` of the three protocols `publish/consume`, `RSAG`, and `onehot` in the same offset range. Fix: keep the schema's `Shmem*` output pool attributes, carve out independent sync ranges for the three protocols within the fixed 128 MiB `ShmemPersistent` prefix, and allocate private `ShmemRecyclable` slots after the shared stage for `all_reduce_publish` / `all_reduce_onehot`. |
| R3 | 2026-11-25 | Fixed the `507011` that still reproduced after R2: the native NPU Graph (target decode/verify) reported AIV `errcode:(341)` UB out-of-bounds on `KvQuantSparseFlashAttention`. Basis for locating it: `[SYNC-DBG]` finally stopped at `enter=before_native_replay role=target` on all ranks, and with `libmk_capture.so` not loaded `MegaCapture` was already rejected and no Session had ever replayed, which shows the fault occurs on the **pure native path** and can only come from side effects of the installation phase. Root cause: weights are handed over zero-copy (`build.py:_rank_local_weights` takes `model.state_dict(keep_vars=True)` directly and asserts sharing by the equality of `embed_tokens.weight.data_ptr()`), while `Glm52MegaKernel._prepare_runtime_weights` calls `Glm52Attention.preprocess_weights` for 78 layers, where `source.resize_(0)` directly frees the `kv_b_proj.weight` storage **that the host is still using**, and each layer is followed by a `torch.npu.empty_cache()` that returns the blocks to the driver; the `kept` allowlist contains only the `w_kc` / `w_vc` that MegaKernel `.contiguous()`-ed itself, so it can never block host tensors. SGLang's `ascend_backend` and the prefill/extend of `deepseek_v2_attention_mla_npu` still go through `layer.kv_b_proj(kv_a)`, and so read recycled-and-reused device memory → the KV cache and the indexer input become random bytes → `npu_quant_lightning_indexer` produces out-of-bounds `sparse_indices` → `npu_kv_quant_sparse_flash_attention` (`sparse_mode=3`, `sparse_block_size=1`, `tile_size=128`) computes UB transfer offsets from those indices, triggering AIV UB out-of-bounds and a nearby AIC wait-timeout trap. Fix: `_rank_local_weights` also returns the set of host-owned storage pointers (the KV-B rebuilt with `torch.cat` inside this function is not counted), `build_runtime` passes it down through `Glm52MegaKernel.mark_host_owned_storages`, and `preprocess_weights(host_owned_storages)` merges it into the `kept` allowlist and records it on the module for reuse by the lazy call in `prepare_attn`; the per-layer `torch.npu.empty_cache()` was removed. At the same time, snapshot `(data_ptr, nbytes)` of all host weights before and after `Binding.build`, and error out at installation time as soon as the runtime moves or frees host storage, to avoid the same kind of silent corruption in the future. Two incidental items: `MegaGraphBackend._capture_{target,draft}_session` dropped the extra `forward_fn()` before `MegaCapture` (`capture_one` has already done two warmups plus one recording, and a fourth pass would only churn the allocator and KV slots between the two graph captures); `_dbg_sync` is now explicitly enabled by `SGLANG_NPU_MK_SYNC_DEBUG=1`, and by default no longer pays a full-device sync on every replay. |
| R7 | 2026-12-09 | The main text keeps only the current design: §0.1 / §3.2 / §4 / §4.6 / §9 / §11.1–§11.4 / §13.3 are renumbered to §1–§7, with the layering kept in §2 (unchanged); §0, §1, §2, §3.1/§3.3/§3.4, §4.7, §5, §6, §7, §8, §10, §11.5, §12, §13.1/§13.2 move into Appendix B keeping their original numbers; the historical / outdated / refreshed markers at the beginning of the document are removed. |
| R6 | 2026-12-09 | The only item of §13.2 "code and design conflict" (relocation of the 8-byte slots of captured launches) becomes an optional extension, with a note that the current scenario does not support it: `record_captured_launch` has no caller, the `Session::build()` guard rejects it, and the builder's captured branch has no test coverage. §13.2 and §12.2 are therefore deleted and the following subsections shift up; §13 becomes three categories (inconsistent with the code / doc consistent with the code / optional extension). |
| R5 | 2026-12-09 | The parts highly confirmed as "implementation better than design" are written into the main text: D1–D4 of §0.1 get a current-status column; §4 becomes the three-state route, the TORCH_CAPTURE registry, two draft paths, and three Session tables; the Q&A of §4.6 and §8.7 become design points; §6 and §10 mark each item as landed / obsolete / still valid; the tables, flowcharts, sequence diagrams, and pseudocode of §9 are rewritten around `capture_one` / `_capture_session` / `replay`; the mounting in §11.1 becomes `install_npu_megakernel` → `npu_binding` → `resolve_decode_backend` (no more AROUND hook), with §11.2–§11.4 updated accordingly; the header status block becomes three segments "refreshed / still historical record / still valid". |
| R4 | 2026-12-09 | The whole text is rechecked against the current code: the header status block is rewritten (listing the sections that are no longer valid and the designs that still hold); the replay line of §11.3 is rewritten per the code (an address mismatch throws `AddressChangedError` directly, with no warning, no fallback, and no strict switch); the three subsections of §12 are rewritten per the current status (`ModelCache` / `ObserveLaunches` / the `mode` semantics have changed, and the three-state route, double-buffered output, and collective capture decision are added); a new §13 "current status check" is added, giving the code location for each item in five categories "inconsistent with the code / code and design conflict and the design is more appropriate / doc consistent with the code / the code is more appropriate / optional extension"; automatic capture of native launches is filed under optional extensions, and the current stage follows the `TORCH_CAPTURE` registry; the appendix is changed to current tree paths. |
