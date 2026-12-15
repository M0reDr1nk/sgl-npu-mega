# blockrt graph capture/replay as a backend + single-operator mixed graph mixed run design

This document covers graph capture, replay, and the mixed-graph design between MegaKernel (`blade`) and the SGLang NPU host. §1–§6 are the current design; §7 lists optional extensions.

For the package structure and installation points that interface with the host, see [megakernel-plugin-design.md](megakernel-plugin-design.md) §2 / §3; for wheel packaging, environment variables, and loading conventions, see [packaging_and_wheel_build.md](packaging_and_wheel_build.md).

## 1. Design decisions

SGLang owns the runners and native NPU graphs. `install_npu_megakernel()` installs the model binding. When SGLang resolves the graph backend, `Binding.graph_backend()` supplies `MegaGraphBackend`. This backend inherits `can_run` from `NPUCudaGraphBackend` and overrides `capture_one`, `replay` and `cleanup` (§6).

| ID | Decision | Implementation |
| --- | --- | --- |
| D1 | SGLang controls graph buckets and capture. The backend stores the native graphs and MK Sessions in separate tables keyed by `ShapeKey`. | `MegaGraphBackend` (§6) |
| D2 | SGLang selects the backend through the installed binding on an enabled NPU runner. | `Binding.graph_backend()` returns `None` for memory saver or an unsupported runner. SGLang then uses its native backend. |
| D3 | Each Session records one model region, such as target decode or verify, a fused draft suffix, or one draft step. | The model bridge supplies the recorder. Registered native operators and `mk_*` in that region share a Session (§5). |
| D4 | SGLang captures the native NPU graph for fallback. | The current runners call `capture_one()` without explicit capture inputs. The plugin observes the native capture batch and then decides whether to record an MK Session (§6.3). |

## 2. Layering: blade as a passive library / the engine backend holds the graphs

A single graph belongs to blade, multiple graphs belong to the backend, and control stays with the inference engine. The current code follows this layering.

| Layer | Responsibility | What it must not have | Current landing point |
| --- | --- | --- | --- |
| blade (passive library) | Graph IR, graph building, fusion, execution, replay / update of a single `GraphUnit` | Multi-graph containers, FIFO, pin, buckets, capture timing, `ShapeKey` | `blade/graph/compile/graph_unit.py`: `GraphUnit` holds only `replay` / `outputs` / `update` / `runtime` (plus `segment_runtimes` for multiple segments), and the docstring states "keeps no cache, picks no batch, evicts nothing"; `capture_units(record, build, outputs=, update=, replay=, capture_cls=)` computes no key and inserts into no table |
| Engine backend | Session ownership, lifecycle, graph selection and fallback | Model-specific tensor layout and graph recording | `MegaGraphBackend` keeps `_sessions`, `_short_sessions` and `_step_sessions` by `ShapeKey`. |
| Model bridge | Model-specific layout checks, capture inputs and replay outputs | Scheduling and Session ownership | The backend calls `supports_batch_layout`, `can_use_short_context`, `stage_capture_batch`, `make_capture_recorder` and `replay` on the bridge. |

`update` is injected by the caller: target uses `bind_captured_update` (`FieldBinder` copies this step's tensors into the buffers captured at capture time), MTP uses the staging `sync_inputs`. blade does not take batch semantics and does not decide the lifecycle itself. The docstring of `Glm52MegaKernel.build_graph_for` states "the caller owns the units; there is no shape→graph table here".

`MegaGraphBackend` owns the serving Session tables. `Glm52MegaKernel` builds individual graph units and returns them to the caller.

## 3. Mixed graph policy

See §5 for graph construction and §6.4 for the call sequence.

One decode step, one `shape_key`, and a single forward replays only one kind of graph.

- The route yields a Session: replay that Session. What goes into the graph is the in-model `mk_*` and the native operators registered into `TORCH_CAPTURE`. This replay does not call `torch.npu.graph`, nor does it wrap the Session in an NPU graph.
- The route yields HOST: replay the whole NPU graph kept under the same `shape_key`. A shape for which no Session is built has only this one graph.

**Admission is a three-state route, not a boolean check.** target goes through `Binding.target_route(batch, *, generic_ready, short_ready, capture=False)`, which returns a `TargetRoute`:

| Route | Condition |
|---|---|
| `HOST` | Not decode / target_verify; `supports_batch_layout` or `window_fits` not satisfied; carries `input_embeds`; non-greedy when not capturing; `out_cache_loc` width does not match `input_ids` |
| `GENERIC` | All of the above pass, and that `shape_key` already has a Session in `_sessions` |
| `SHORT` | `GENERIC` passes, plus `is_target_verify()`, `rows == batch_size * (steps + 1)`, `bridge.short_verify`, capturing or `max(seq_lens_cpu) + steps + 1 <= bridge.index_topk`, and that key already has a Session in `_short_sessions` |

`routing.py` implements TP agreement. `agree_target_route` reduces local routes with MIN (`HOST < GENERIC < SHORT`), and `all_admit` accepts only when every rank accepts. At runtime, `replicated` is the default for pure TP and uses the local decision. `auto` can skip a target or fused-draft vote for a decline derived from replicated inputs. Stepwise draft votes in `auto` and `always`. PD Decode forces `always`. During capture, the backend agrees on the route before recording. Scratch KV allocation and Session readiness use separate votes (§6.3).

`shape_key` contains neither greedy, embedding, proxy, nor the draft's scheduler batch, so after capture passes the replay may still fall to `HOST`. Therefore, whenever this capture builds a Session, the NPU graph left by the parent class's `capture_one` is kept as well and not overwritten. The Session and the NPU graph are stored separately, and a single forward replays only one of them.

**What goes into the graph is explicitly registered operators.** `open_native_capture()` builds `MegaCapture(native_ops=TORCH_CAPTURE)`, and `CaptureAux` (`TorchDispatchMode`) records nodes at the dispatch layer for registered Torch overloads; `mk_*` goes through its own `KernelBundle`, and its nodes enter the `GraphBuilder` via `addOpWithShapeInfer`. An unregistered device launch does not go into the graph and stays outside it, executed by the original function; there is no launch observation layer, `record_captured_launch` has no caller, and `Session::build()` throws directly when it meets `provider == "captured"`. "Automatic capture of arbitrary native launches" is an optional extension, see §7.

The `DAG` / `EAGER` members of `CaptureMode` behave identically when recording, and the enum is used to distinguish dumps. Nested capture only changes the current capture and does not open a new node list. Replay is a single `Session.run`.

**Three Session tables.** `_sessions` (generic), `_short_sessions` (short target verify and fused draft), `_step_sessions` (step-wise draft); there is also `_output_copies` for output double buffering. `cleanup` closes every unit in the three tables and clears `_output_copies`.

**Draft execution**

- **Fused draft (`draft_mode == "fused"`).** The `can_run_graph()` wrapper saves the live `ForwardBatch` and returns the host's graph eligibility result. Before graph execution, `begin_draft_round()` checks the draft inputs and, on PD Decode, the handoff generation. It selects a Session by the exact live batch size and graph variants and applies the TP admission policy. `MegaGraphBackend.replay()` consumes the selection and checks the backend, `ShapeKey` and raw batch size. A matched selection replays the fused suffix. An absent or mismatched selection falls back to the native graph. The host keeps its native eager loop when it declines graph execution.
- **Stepwise draft (`draft_mode == "stepwise"`).** The `can_run_graph()` wrapper checks `draft._can_run_stepwise_draft()` and looks up an exact match in `_step_sessions`. On acceptance it returns `False` so SGLang enters its Python `draft_forward()` loop. `_install_forward_dispatch()` routes the loop's model forwards through `execute_draft_step()`. The plugin passes the returned hidden states to the model's logits processor, and SGLang samples the next proposal. On decline the wrapper returns the original graph eligibility result, leaving the choice of native graph or eager execution to SGLang.

On PD decode both draft modes require a matching KV handoff generation for every request. Stepwise selection happens before `begin_draft_round()`, so the worker exposes the requests only inside the current `draft()` call. Missing or stale handoffs vote against MK before any step writes KV.

target and draft are separate; every `shape_key` that passes the route gets its own Session, and one is not skipped just because the same role has already been captured. `build_batch_info` before the model and the output assembly after the model are host steps that stay before and after `Session.run` and produce no OpNode. Reading a scalar back from the device ends the current node group; when `capture_units` splits one capture into multiple segments, `MegaGraphBackend._session_or_none` requires `len(capture.segments()) <= 1` and `not capture.rejected`, otherwise it closes all runtimes, writes no table, and that `shape_key` replays the whole NPU graph already left behind. blade's `capture_units` itself supports multiple segments plus host steps replayed in order (`segment_runtimes`, `replay_all`); the serving path does not use that today.

---

## 4. Conclusions on the two design points

### Design point: the whole graph is recorded by `MegaGraphBackend`

**The whole-step graph is recorded by `MegaGraphBackend.capture_one`.** The whole graph goes through `open_native_capture()` → `capture_units` → `GraphUnit` (§3, §5).

### Design point: there is only one graph cache layer, the backend

**Conclusion: the only graph cache is the three Session tables of `MegaGraphBackend`; blade holds no cross-step graph table.** `Glm52MegaKernel` only provides `capture_target_graph` / `build_graph_for` / `replay_unit` (offline callers hold the unit themselves), with no shape→graph table. The docstring of `blade/graph/compile/graph_unit.py` states that it "keeps no cache, picks no batch, evicts nothing".

The dependency direction is one-way: the backend holds the graphs and manages the lifecycle, and calls blade to build and execute graphs; blade is the library being called. What is reused across engines is the capture, execution, and `update` of a single graph, not the multi-graph container; each engine's backend holds its own table with its own key (§7).

## 5. Current graph building

The current runners pass `capture_inputs=None`. `capture_one()` records the native NPU graph through the parent backend and observes its batch. It then agrees on the MK capture route. An admitted variant goes through `_capture_session()`, including TP admission and calibration before publication (§6.3).

Locating operator objects does not go through environment variables: the payload root is given by `blade.graph.constants.set_operator_home()`, and the name → absolute `.o` binding from `artifacts.declare()` is passed to the C++ planner through `SessionDesc.declaredObjects` and read on every graph build.

| Call | During capture | How it enters the graph |
| --- | --- | --- |
| `mk_*` operators (with a `KernelBundle`) | Record only, do not run the kernel | `addOpWithShapeInfer` into `GraphBuilder` |
| Native operators registered into `TORCH_CAPTURE` | `CaptureAux` records nodes at the dispatch layer | Into the same Session as `mk_*` |
| Unregistered device launch | Executed as usual | Not in the graph; stays outside it and runs the original function |
| view / in-place write | Handled by each operator wrapper inside `record` | Recorded as an alias or written back to the original storage; no graph split |
| Assembling the batch, `mark_complete`, assembling `LogitsProcessorOutput` | Executed as usual | Produces no OpNode; at replay it is still called in the original order before and after `Session.run` |
| `.item()` and using that value to select the following Python | Actually executed | `note_scalar_read` ends the current node group; with multiple segments this Session is not published and the NPU graph is replayed |

## 6. Backend integration with SGLang

The host call sites below match [SGLang PR #51708 at `5c288ead`](https://github.com/sgl-project/sglang/tree/5c288ead9a61713505afbe60ec316214dde0a062).

### 6.1 Installation

1. Once the weights and KV pools are ready, `ModelRunner.init_attention_backends()` calls `install_npu_megakernel()`. Only NPU runners with MegaKernel enabled enter `install_megakernels()`.
2. `install_megakernels()` finds the architecture's spec, checks its role against the runner and calls `spec.prepare(resources, cfg)`. It gathers the preparation result and signature across TP ranks. A decline keeps the host path. Preflight errors and signature mismatches are raised. An agreed binding builds its model runtime and verifies that the host weight storages are intact.
3. `resolve_decode_backend()` calls `Binding.graph_backend(runner, enable_memory_saver)` when the NPU runner has a binding. If the binding returns `None`, SGLang constructs `NPUCudaGraphBackend`.
4. For NextN, `Binding.graph_backend()` installs `NpuEagleDraftRuntime` on the worker when it adopts the binding. On PD Decode, creating the runtime also installs the transfer-commit AFTER hook. The EAGLE draft runner calls `bind_draft_graphs()` before capture.

### 6.2 Graph selection and replay

| Method | Responsibility |
| --- | --- |
| `capture_one()` | Preserves the native NPU graph. Uses `Binding.target_route(..., capture=True)` for target or bridge capability checks for draft. The backend agrees on the route across TP ranks, then records the applicable MK variants. |
| `can_run()` | Inherited. Checks whether `_graphs` contains the native graph for the given `ShapeKey`. |
| `replay()` | For target, selects a Session using the live batch and the available tables. For fused draft, consumes the selection from `begin_draft_round()`. With no match, delegates to the parent backend. |
| `get_draft_step_graph()` and `execute_draft_step()` | Look up one step Session for the draft round and replay it for each selected model forward. The draft bridge returns the recurrent hidden states. |
| `cleanup()` | Closes units from the three Session tables, clears the output buffers and calls the parent cleanup. |

For target and fused draft, the graph runner calls `MegaGraphBackend.replay()`. For stepwise draft, the Python loop reaches `execute_draft_step()` through the wrapped model forward. In each MK path the model bridge stages the inputs, calls `unit.update()` and `unit.replay()`, and prepares the result for SGLang. Once MK replay starts, its errors propagate.

### 6.3 Capture and warmup

| Stage | Current behavior |
| --- | --- |
| Native capture | The parent backend runs two warmup forwards, calling `post_warmup_hook` after each when supplied, then records the native NPU graph. Both runners pass `capture_inputs=None`. The plugin temporarily observes the capture batch through a target head hook or a draft tail hook. |
| MK recording | For an admitted variant, the bridge's `stage_capture_batch()` stages a separate batch using borrowed KV pages. `make_capture_recorder()` supplies the model-specific recorder, which `_capture_unit()` runs under `open_native_capture()`. A rejected or multi-segment capture is discarded. |
| MK warmup and publication | After all ranks admit the unit, static sessions run `warmup_static()`. Optional replay warmup uses scratch KV before publication. The backend synchronizes before returning the pages. Failures close the unit and propagate. |

### 6.4 Call sequence

```mermaid
sequenceDiagram
    participant R as SGLang graph runner
    participant W as EAGLE draft worker
    participant B as MegaGraphBackend
    participant M as Model bridge

    R->>B: Binding.graph_backend supplies the backend
    R->>B: capture_one
    B->>B: Parent warmups and native graph capture
    opt MK capture route accepted
        B->>M: stage_capture_batch and make_capture_recorder
        B->>B: Record, check TP readiness, then warm up if enabled
        B->>B: Publish the Session
    end

    alt Target graph replay
        R->>B: replay
        B->>B: Select target Session or native graph
    else Fused draft graph replay
        W->>R: can_run_graph saves the live batch
        W->>W: begin_draft_round selects an optional Session
        W->>R: execute
        R->>B: replay consumes the selection
    else Stepwise MK draft
        W->>R: can_run_graph selects a step Session
        loop Host draft_forward model steps
            W->>B: execute_draft_step
        end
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
