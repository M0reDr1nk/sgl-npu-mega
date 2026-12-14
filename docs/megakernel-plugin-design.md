# Ascend MegaKernel Plugin Integration with SGLang: Unified Design

> This document is the **consolidated edition** of the megakernel / sglang / sgl-npu-mega three-repo integration design; §0.1 lists what was consolidated.
>
> **For whether a design point has been adopted by the code, see the adoption status master table in §0.2** (✅ adopted / ⚠️ partially adopted / ❌ not adopted / 🗑 rejected). Whenever you read a proposal in an older document, check that table first.
>
> Fact baseline: the three local checkouts as of 2026-12-07 (§1.1). Every conclusion in this document carries an evidence level:
> **【code】** verified in code down to file and line; **【doc】** a documentation claim only, not verified in code; **【derived】** inferred from 【code】/【doc】, not validated on device.
>
> **2026-12-07 revision**: `ba459b0` (README rewrite + removal of the Catlass submodule) has been merged into sgl-npu-mega `develop`. The affected conclusions are marked in §1.1, §8.2, §9.2 and §12.
>
> **2026-12-08 revision (this review)**: the baseline moves to `sgl-npu-mega` `develop@dcac073`, which contains `a1a9f62` (target graph capture moved to the capture-head hook, NextN moved to the EAGLE tail hook, stepwise draft gains batch support and TP voting), `d420a6a` (dump naming unified, `glm5_2_debug.py` → `glm5_2_dump.py`), `50c8bc8` (comments translated to English) and benchmark-side changes (`benchmark/agentx` removed); this branch additionally stacks ModelCache retirement, the payload rename and 0.3.2 version alignment. The host side is synced to `sglang` `sgl_mega_npu_dev@0d4e51bd46` (the declarative draft entry point changed to `can_run_graph`, the install entry point consolidated into `install_npu_megakernel`, `npu/README.md` documents the two capture hooks). The affected conclusions are updated in §1.1, §1.2, §3.3, §3.4, §3.5, §4, §5.1, §5.4, §5.5, §5.6, §6.3, §8.1, §9.2, §0.2.1 (I10 row), §10.5, §10.6 and the appendices. **For the item-by-item list of "design vs. implementation differences" found in this review, and for the analysis and the historical differences in handling recommendations, see git.**
>
> For wheel packaging and deployment, see §12.
>
> This document does not replace upstream SGLang's `kernels/plugin_kernels/README.md` and `plugin_kernels/npu/README.md` — those two are the authoritative description of the L1 contract; this document only compares and supplements.

---

## 0. Positioning and Document Map

### 0.1 Which documents were consolidated

The original design material on "plugin integration" was scattered across 9 documents that cross-referenced and overrode each other. This document gives the single current reporting scope and assigns each older document an explicit status; cleaned-up history is authoritative in git history.

**`README.md` (rewritten in `ba459b0`) is currently the most accurate single-file entry point**: repository boundary, directory structure, environment requirements, the three-repo install order, the six steps of `scripts/build.sh`, deployment self-check, payload resolution order, the launch mode table, admission constraints, CI, profile, runtime environment variables and known leftovers are all in it. The division of labor between this document and the README: the README covers "how to install, how to run, which switches exist"; this document covers "why it is designed this way, which layer owns what, and where documentation and code disagree".

| Older document | Status | Still citable parts | Handling recommendation |
| --- | --- | --- | --- |
| `architecture.md` | **Current (layer-boundary document merged in)** | The whole text, especially §2.2 runtime objects, §2.4 the three execution seams, §5 compilation and caching, §6 performance validation boundary, §7 what explicitly does not cross | `layer_boundaries.md` has been merged in and the graph count, stepwise draft and ModelCache measurement definitions refreshed; the old status markers have been deleted |
| Early integration adaptation record | **Deleted (cleaned up in this round)** | None | The original text marked itself superseded (2026-11-26); history is in git; the content does not match the current `blade` state |
| Two migration / sync records | **Deleted (cleaned up in this round)** | Migration process and validation records are in git history | `blockrt` → `blade` is complete and the operating steps no longer apply |
| `backend_plugin.md` (960 lines) | **Current design** | §1 decisions and current state; §3 mixed graph strategy; §6 backend integration; §7.1 multi-engine extension | The main text is the current reporting scope; historical design changes are in Appendix B |
| `packaging_and_wheel_build.md` | **Current (rewritten 2026-12-07, updated 2026-12-08)** | The whole text | Payload names, directory tree and variable table have all been updated against the actual code; SHMEM and Catlass have been removed entirely; the authoritative list of runtime variables is in `envs_list.md` and is not repeated here |
| `ci.md` | **Current (rewritten 2026-12-07)** | The whole text | Rewritten against the actual contents of `scripts/ci/` and `tests/`; parameter classification, device checks and timeout variables are all aligned |
| `known_issues.md` | **Current (rewritten 2026-12-08)** | The full text of unresolved entries | Only OPEN items are kept; see §11.2 |

The megakernel repo's `docs/megakernel_oss_sync_adaptation.md` is the authoritative document for L4 base sync; §1.2 of this document references it and does not repeat its content.

### 0.2 Master Table of Design Point Adoption Status (key)

**How to read it**: this table aligns every substantive design point from the older design documents with the current state of the code, item by item. **✅ adopted** means the code implements that design and it can be used directly as the current reporting scope; **⚠️ partially adopted** means only part of it landed, with the missing part spelled out in parentheses; **❌ not adopted** means the code took a different route, with the ruling in §10; **🗑 rejected** means the document itself rejected it or it has been explicitly ruled out.

> The "Source" column holds section numbers from the **older documents** (historical design drafts, deleted, records in git), not section numbers of this document; this document's own cross-references are always written as "see §x.y".

#### 0.2.1 Overall architecture (historical layered design)

| Design point | Source | Status | Actual landing point / notes |
| --- | --- | --- | --- |
| Split into four layers by "who owns what" (L1 host / L2 integration / L3 model / L4 runtime) | §0.0.2, §0.2 | ✅ adopted | See §2. `integration/` = L2, `models/glm52/` = L3, `blade` wheel = L4 |
| L2 + L3 merged into one pip package, L4 a separate single package | §0.2, §3.1 | ✅ adopted | `sgl-npu-mega` single package + `blade==0.3.2` wheel |
| L4 does not know SGLang and can be moved away wholesale | §0.0.2 | ✅ adopted | 【code】`blade/` has no sglang import |
| Three design principles: contract first / push capability down / adopt capability item by item | §0.0.3 | ✅ adopted | Contract in §3; bucket and warmup stay in the host runner; target → draft opened in stages |
| **Option 3: `MegaGraphBackend` keeps multiple graphs per shape** | §0.4, §5.0 | ✅ adopted | 【code】`integration/graph_backend.py`. **There are actually three** (`_graphs` + `_sessions` + `_short_verify_sessions`); the document's "two copies" is one short (§0.2.1 (multiple-graphs row)) |
| Option 1: disable SGLang graphs + MK owns its own `ModelCache` + `_Dispatch` replaces `model.forward` | §0.4.1 | 🗑 rejected | Not implemented in code. `ModelCache` has been deleted on both the target and MTP sides (§10.5.1 and §0.2.1 (ModelCache row)) |
| `sgl_npu_mega/plugins/` eleven-file package | §0.1, §3.1.0 | ❌ not adopted | It is actually `integration/` (15 files), with a different division of responsibilities (§1.3) |
| `capture_backend.py` | §0.4.1, §5.0 | ❌ not adopted | It is actually `integration/graph_backend.py` |
| `region_primitives` / `_graphs` changed to `list[GraphUnit]` | §0.4.1 | ❌ not adopted | `_graphs` is still the host's NPU graph; Sessions live in the plugin's private tables |
| L4 `GraphCache` / `PrewarmDriver` / `GraphKey` / W-TinyLFU | §5.0.3, §5.6 | 🗑 rejected | None implemented; `prewarm.py` has been deleted from the model package |
| `ModelCache` stays in the model source, serving replay does not consult it | §5.0.4 | ✅ adopted | Deleted on the target side on 2026-12-07, and on the MTP side on 2026-12-08 along with §10.5.1; serving replay indeed no longer consults the cache (§10.5.1 and §0.2.1 (ModelCache row)) |
| The same set of KV invariants is validated in exactly one place | §0.4.4 | ✅ adopted | 【code】`sglang_bridge.accept` + `_validate_pool` |
| `KvLayoutRegistry` / thin pool subclass / resolver+adapter / RSA from `§3.8` | §3.8 whole section | ❌ not adopted | It is actually a zero-copy view + one-time validation, with no pool swap and no subclassing (§0.2.1 (KV row)) |
| Admission: capture checks structure, replay re-checks `greedy` | §0.4.5 | ✅ adopted | 【code】`Binding.target_route(capture=)` branch |
| Three TP vote modes `replicated` / `auto` / `always`, PD forces `always` | §0.4.5 | ✅ adopted | 【code】`binding.py:128-141`, `routing.py` |
| Sequence length uses `window_fits`, upper bound `page_slots() * page_size` | §0.4.5 | ✅ adopted | 【code】`policy.page_slots` / `window_fits` |
| When the same shape is captured again, close the old Session before writing | §0.4.5 | ✅ adopted | 【code】the `previous` handling in `graph_backend._capture_session` + `_close_unit` |
| After recording, discard the Session if `rejected` or multi-segment | §0.4.5 | ✅ adopted | 【code】`_session_or_none` (requires `len(capture.segments()) <= 1`) |
| Failure handling for `unit.update()` and `unit.replay()` | §0.4.5 | Implemented | Update and replay exceptions from the model bridge propagate to the caller. |
| Unmatched 8-byte slots keep the value from capture time (`note_opaque_launch`) | §0.4.7 | 🔒 reserved extension point (2026-12-09) | Verified 2026-12-08: the captured-launch producers (`record_captured_launch` / `ObserveLaunches` / `libmk_capture.so`) were deleted along with the native execution layer, leaving zero call sites across the three repos + site-packages; `note_opaque_launch` likewise has zero calls → neither `bindCapturedIo` nor "skipped launches do not enter the graph" currently has an effective path. Decided 2026-12-09: keep the code, reuse it when the producer returns, do not delete |
| PD paged draft KV (`draft_kv_ring`) kept only as an extension point | §0.4.7, §7.6 | ✅ adopted (handled as reserved) | 【code】`pd_decode.py` readiness condition requires `draft_kv_ring is None` |
| The three-valued `--npu-mtp-mode` (`native`/`decode_loop`/`fused_extend`) from `§0.0.4` | §0.0.4 | ❌ not adopted (§0.0.4 has been rewritten to two envs) | Two orthogonal envs: `SGLANG_NPU_MK_DRAFT_DECODE` × `SGLANG_NPU_FUSE_DRAFT_DECODE` (§0.2.1 (mode switch row)); `fused_extend` is a future extension and is not open today (§9.2 M7) |
| Backward compatibility with old deployments: map the old `MK_FUSED_DRAFT` to the fused mode | §0.0.4 | ❌ not adopted (changed to an error) | 【code】`policy.draft_mode()` raises `ValueError` as soon as it sees `MK_FUSED_DRAFT` / `SGLANG_ASCEND_DRAFT_MODE` |
| "Six steps to add a model" from Appendix B | Appendix B | ⚠️ partially adopted | It is actually `spec.py` + `sglang_bridge.py` + `build.py` + `adapter.py` + `register_spec`. The `kv_pool.py` / `metadata.py` / `test_contract.py` steps from Appendix B were not adopted |

#### 0.2.2 Host instrumentation points (historical layered design §1.3, historical integration document §3.3)

| Insertion point | Design | Status | Actual landing point |
| --- | --- | --- | --- |
| **I1 / I2** | Set defaults during argument parsing + list all `config_disable_reasons` at once, then fail fast | ✅ rewritten to the NPU contract (2026-12-09) | The validation half is implemented as "**warn during argument parsing + `prepare` returns `Decline` to fall back to native NPU**": `arg_gate.py` uses `register_resolution_hook("handle_other_validations")` to run `linear_config_failures`, only warning and never blocking startup; expected unsupported cases are handled by `prepare` returning `Decline`, after which the host logs info/warning and keeps `NPUCudaGraphBackend`. Fail-fast is kept only for unexpected states (`prepare` raising, signatures inconsistent across ranks). The defaults half of I1 (`decode.backend=disabled`, `decode.bs` snapshot) belongs to the rejected Option 1 and is not adopted |
| **I3** | `init_backend` gating | 🗑 judged unreachable | Untouched |
| **I4** | REPLACE `post_load_model` to construct MK + weight handoff | ❌ not adopted | Changed to the host's `install_npu_megakernel` → `install_megakernels` (`model_runner.py:1261`); the plugin does not patch platform methods |
| **I5** | Execution entry point | Implemented | Target and fused Draft use the graph backend. Stepwise Draft reaches single-step replay through wrappers on the worker instance (§10.5.1). |
| **I6** | REPLACE `KVCacheConfigurator._build_ascend_mla_kv_pool` to return a packed FP8 subclass | ❌ not adopted | Zero-copy view, no pool swap (§0.2.1 (KV row)) |
| **I7 / I8 / I9 / I13 / I14 / I15 / I18** | Paged allocator / KV dtype registration / graph runner class / MoE executor / compile backend / attention backend / profile defaults | 🗑 judged unreachable or unused | Untouched, consistent with the document's own judgment |
| **I10** | The graph backend factory asks the plugin first | ✅ adopted | 【code】`runner_backend/utils.py:111`, the host directly calls `npu_binding.graph_backend()`. **The implementation differs from the document**: the document says AROUND-wrap `resolve_decode_backend`, the code has the host call it explicitly (§0.2.1 (I10 row)) |
| **I11 / I12** | Speculative worker / speculative graph runner | ⚠️ partially adopted | `Binding.graph_backend()` installs `NpuEagleDraftRuntime` when it initializes the NextN graph backend. The backend manages Draft Sessions. |
| **I16** | Self-built NPU spec registry (`register` / `spec_registered` / `find_spec`, three-level key) | ⚠️ partially adopted | The registry **lives on the host side** (`plugin_kernels/npu/spec.py`), with only the `architecture` key level, no `model_type` key and no `spec_registered` fast path |
| **I17** | Common `HookRegistry` | ✅ adopted | Two uses are profile-follow (two AFTER hooks) and PD handoff (AFTER). Stepwise Draft uses wrappers on the worker instance (§10.5.1). |
| **I19** | worker warmup notification | 🗑 not needed by Option 3 | `capture_one` already completes the warmup; not implemented |

#### 0.2.3 Speculative inference (historical integration document §3.2)

| Design point | Status | Notes |
| --- | --- | --- |
| Fused and stepwise decode modes | ✅ adopted | Fused Draft uses `MegaGraphBackend.replay()`. In stepwise Draft, `draft_step.run_step()` calls the backend's single-step replay. |
| In fused mode the sampler lives inside the loop, top-1 only | ✅ adopted | 【code】`SuffixProposer.identity_recurrent_sampling = True`; `can_decode` requires `greedy(batch)` |
| Non-fused mode goes through SGLang's full-featured sampler | ✅ adopted | 【code】`draft_step.eligible()` does not check greedy; the single-step path keeps the host's full-featured sampler |
| extend only swaps the single-step model (route C) | ❌ not adopted | draft extend still goes through the host; `forward_mtp_sequence` / `sglang_fused_extend_abi` are future extensions and are not open today (§9.2 M7) |
| Option 4 (fuse the extend loop as well) | 🗑 kept as the target shape | Not implemented |
| Multi-rank consistency guaranteed by the plugin | ✅ adopted | `all_admit` / `replicated_draft_decline` |

#### 0.2.4 Graphs and caching (`backend_plugin.md`, `接入实施计划.md`)

| Design point | Status | Notes |
| --- | --- | --- |
| Whole-graph backend-ization of blockrt (aligned with `BaseGraphBackend`) | ✅ adopted | `MegaGraphBackend(NPUCudaGraphBackend)` |
| A single `GraphUnit` + `capture_units`; plugin capture carries no cache of its own | ✅ adopted | Landed in stage A of the integration implementation plan |
| Mixed graph: MK operators and native operators in the same Session | ✅ adopted | The native `TiledOperator` contract + one on-demand hand-written AscendC operator in the same graph (§7) |
| Keep only one graph per shape in `_graphs` (stage C acceptance) | ❌ not adopted | It is actually the host `_graphs` + three kinds of MK Session; `capture_backend.py` was never created; `ModelCache` has been deleted on both sides (§10.5.1 and §0.2.1 (ModelCache row)) |
| Option 1 as a transitional stage (stage B) | 🗑 not implemented | Went straight to Option 3 |
| Multi-engine extension (vLLM reuse) | ❌ not implemented | `backend_plugin.md` §7.1 is still design only |

#### 0.2.5 Execution and data (`architecture.md`)

| Design point | Status | Notes |
| --- | --- | --- |
| Weights handed to the runtime zero-copy, host addresses unchanged | ✅ adopted | 【code】`host_owned` + `mark_host_owned_storages` in `build.py` + pointer assertions before and after `Binding.build` |
| KV / request tables belong to the host, the plugin only adds views | ✅ adopted | 【code】`sglang_bridge._get_shared_cache` |
| Swapping the pool must raise rather than silently replay | ✅ adopted | 【code】`_shared_pool_id` check + `tensor_bind` persistent address validation |
| Session output handed to the host via pre-allocated double buffers | ✅ adopted | 【code】`graph_backend._copy_output` |
| Admission rejects `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` | ✅ adopted | 【code】`binding.open_role`; `launch.sh` explicitly sets `=0` |
| Short context uses a per-token `position + 1` sequential prefix, with the range bounded by `index_topk` and the MTP step count | ✅ adopted | 【code】`short_verify` / `short_context_indices` in `sglang_bridge` |
| Long-context Draft keeps the first-step KV visible length when reusing the first-step QLI | ✅ adopted | 【code】`fixed_prefix` in `NextNBridge.suffix` |
| Beyond the threshold, switch back to the generic graph rather than using the short graph for long requests | ✅ adopted | 【code】the SHORT condition in `target_route` includes `max(seq_lens) + steps + 1 <= index_topk` |
| `MK_CACHE_DIR` specifies a process-wide cache root | ✅ adopted | 【code】`blade/graph/compile/cache_paths.py:8` |
| Each bucket's capture log records elapsed time and the device memory increment allocated | ✅ adopted | 【code】the end of `graph_backend.capture_one` |
| Three-repo division of labor: SGLang holds bucket/warmup/`_graphs`, the plugin holds Sessions | ✅ adopted | `architecture.md` §1 |
| The plugin leaves SGLang source unchanged and calls the backend factory through the binding | ✅ followed for these entry points | Decode and Verify use the graph backend. Stepwise Draft binds single-step execution on the current worker instance (§10.5.1). |
| Serving replay does not consult `Glm52MegaKernel.model_cache` | ✅ adopted | See §0.2.1 |
| A second model adds `models/<arch>/{spec,handoff,build}.py` + `register_spec` | ⚠️ partially adopted | Directory and file names differ (`sglang_bridge.py` instead of `handoff.py`); `ModelConstraints` parameterization is in place |

#### 0.2.6 Summary of design points not yet landed (by priority)

| Priority | Design point | Gap |
| --- | --- | --- |
| P2 | Single-step integration for draft extend (route C) | Not implemented |
| P3 | MK graph capture under `SCHEDULING_MODE=dynamic` | A mode to be supported later, not yet implemented; startup is not blocked today, MK does not capture, warns and falls back to the host NPU graph (§12.7 D1) |
| — | `fused_extend` (future extension) | Code retained, not open today; no call site on the serving path (§9.2 M7) |

### 0.3 Three criteria that run through the whole document

To decide which layer a piece of logic belongs to, use these three (the four-layer boundary):

1. **Does it depend on SGLang types or timing points?** Yes → L1/L2; no → L3/L4.
2. **Does it contain model-specific semantics (layer count, head count, packed layout, fusion order)?** Yes → L3; no → L2 or `layers/`/`operators/`.
3. **Does it contain device execution primitives (graph capture, Session, collective, compile cache)?** Yes → L4; no → it does not belong in L4.

---

## 1. Current-State Fact Baseline

### 1.1 The three repos and the dependency shape

| Repo | Local branch | Key facts | Evidence |
| --- | --- | --- | --- |
| `sglang` | NPU binding and graph backend interfaces | NextN integrates with Draft through the existing EAGLE lifecycle | See §3.4 and §3.5 |
| `megakernel` | `oss-sgl-npu-mega` | The top-level Python package is `blade/` (not `python/blockrt`), `setup.py` version `0.3.2` | 【code】`megakernel/setup.py:249`, `megakernel/blade/graph/native.py` |
| `sgl-npu-mega` | `develop` | `version = "0.3.2"`, `dependencies = ["blade==0.3.2"]`, entry point `npu_megakernel = "sgl_npu_mega:register"` | 【code】`pyproject.toml:7-13` |

**The way L4 is consumed has changed twice**: `for-sgl-npu-mega` submodule → `megakernel_oss` → the current **`blade` wheel**. `CMakeLists.txt:8-13` states that operators are compiled into the blade wheel. Every description in older documents of "submodule `3rdparty/megakernel`", "`blockrt==0.1.x`" or "`python/blockrt/...`" is no longer valid.

**This repo has no submodules at all** (2026-12-07 `ba459b0`): `3rdparty/catlass` and `3rdparty/catlass_a5` have been deleted, the `3rdparty/` directory does not exist at all, and `.gitmodules` is only a 0-byte file. **As of 2026-12-08 the Catlass and SHMEM inputs are removed entirely**: the only hand-written operator, `moe_init_routing`, includes neither `shmem.h` nor any Catlass header, neither the plugin nor blade resolves `MK_CATLASS_ROOT` / `SHMEM_HOME_PATH` any more, and no vendored tree is kept under `3rdparty/`. If future hand-written CUBE/MIX operators depend on Catlass, the header source has to be reintroduced (a submodule or the version bundled with CANN) and include resolution restored.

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

**No longer present but still referenced by older documents**: `plugin.py`, `plugins/`, `handoff.py`, `dispatch.py`, `metadata.py`, `kv_pool.py`, `registry.py`, `capture_backend.py`, `prewarm.py`, `execute_only.py`, `profile_metadata.py`, `models/glm52/parallel.py`, `layers/activation.py`, `layers/elementwise.py`, `operators/python/`.

`glm5_2_debug.py` was renamed to `glm5_2_dump.py` in `d420a6a` (unified dump naming + dead code removal), so `glm5_2_debug` references in older documents and older scripts are all invalid. `__pycache__` and the empty `tools/` shell were cleaned up on 2026-12-07, `__pycache__/` is in `.gitignore`, and locally compiled bytecode is not part of repository state.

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

Adopt "explicit host call + `MegaGraphBackend` holding both the NPU graph and the Session". The host calls `npu_binding.graph_backend()` directly on the NPU branch, and the plugin does not patch `resolve_decode_backend`. Option 1 was not adopted (disable SGLang graphs, `_Dispatch` replaces `model.forward`, MK owns its own `ModelCache`, REPLACE platform methods): it would change host behavior, affect other NPU models, and `ModelCache` / `PrewarmDriver` have already been deleted from the code.

**Graph ownership.**

The same `shape_key` keeps three artifacts: the parent class's NPU graph in `_graphs` (for fallback), the target Session in `_sessions`, and the short-context verify Session in `_short_verify_sessions`; stepwise draft additionally uses `_step_sessions`. Only one of them is replayed per forward, and when the route is HOST the parent class is used.

**KV and weights.**

The KV pool is allocated by SGLang; the plugin only builds zero-copy per-layer views, with no subclassing and no pool swap; dimensions, dtype, page size and layer count are validated once in `accept`, and swapping the pool raises. Weights go through a zero-copy handoff, with a storage snapshot assertion both before and after the build; only MLA absorption splitting needs an explicit copy (`w_kc` / `w_vc` rebuilt).

**draft.**

Two switches control Draft execution. `SGLANG_NPU_MK_DRAFT_DECODE` enables MK Draft, and `SGLANG_NPU_FUSE_DRAFT_DECODE` fuses the recursive steps. The backend replays the whole round in fused mode. In stepwise mode, the native loop replays one step at a time and handles sampling.

**Failure semantics.**

Expected unsupported cases: warn during argument parsing, `prepare` returns `Decline`, the host keeps the native NPU path. Only abnormal arguments (retired variables, illegal switch combinations) and unexpected states (`prepare` raising, signatures inconsistent across ranks, `unit.update` / `replay` exceptions) fail fast; there is no silent per-rank downgrade.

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
3. `install_profile_follow()` and `install_arg_gate()`. `Binding.graph_backend()` installs the NextN runtime when it creates the Draft graph backend (§10.5.1).

【code】`find_spec(architecture)` (`plugin_kernels/npu/spec.py:46-64`): empty registry → `RuntimeError` (telling you to install a provider and check `SGLANG_PLUGINS`); multiple paths for the same architecture → `RuntimeError` (the conflict is reported by the TP pre-check); the object the path points to is not a `MegakernelSpec` → `TypeError`.

> **Deviation between older documents and the README**: `sgl-npu-mega/README.md` says "entry points in `sglang.srt.npu_megakernels`" — that dedicated group no longer exists and cannot be grepped anywhere in the sglang repo. The hardware table in sglang's `plugin_kernels/README.md` has had the NPU row added (historical difference B4).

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

> The early layered design draft wrote `NpuBinding` as `role / mode / pd_decode / hit / build / graph_backend / supports_decode` (that draft has been deleted; history is in git). The actual Protocol has **no** `pd_decode`, `hit` or `supports_decode` (`supports_decode` does not exist anywhere in the repo), and **adds** `draft_runtime`.

### 3.3 Install and TP pre-check

【code】The entry point is `srt/kernel_plugins/npu/__init__.py:install_npu_megakernel` (gate: `runner.device == "npu"` and `get_exec().kernel.enable_npu_megakernel`), which in turn calls `binding.install_megakernels` (`srt/kernel_plugins/npu/binding.py:14-76`); the call site is `model_runner.py:1261` (inside `init_attention_backends`, **after the attention backend is built and before graph capture**):

```
architecture = type(runner.model).__name__
group = get_parallel().tp_group.cpu_group          # outside the try (N9)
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
| **T3 graph capture** | The bucket loop of the decode / draft graph runner → `MegaGraphBackend.capture_one` | First obtain the capture batch: use `capture_inputs` directly if non-empty; otherwise temporarily attach a hook to the host's `ModelRunner.capture_head_hooks` (target) or `capture_tail_hooks` (nextn) to remember the real batch (2026-12-08). All ranks do one MIN vote on the route; the host NPU graph is **always** captured; when the route is not HOST an MK Session is captured as well; short-context verify captures a third one | `UnsupportedNativeCapture` / `rejected` / multi-segment → drop that Session, the NPU graph is still usable |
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

Only "abnormal arguments" fail immediately: retired variables (`MK_FUSED_DRAFT` / `SGLANG_ASCEND_DRAFT_MODE`) raise `ValueError` directly in `policy.draft_mode()`; `FUSE=1` with `DRAFT=0` likewise raises.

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

### 4.5 Replay and the draft entry points

- target: `MegaGraphBackend.replay(shape_key, batch)` calls `target_route` to pick a Session or fall back to the parent class; exceptions from `unit.update(...)` / `unit.replay()` propagate directly (no silent per-rank fallback), and the output is copied to the host via the double buffer.
- Fused Draft (`decode_loop`). `begin_draft_round()` selects a Session by actual batch size, and `MegaGraphBackend.replay()` checks the shape before replay.
- Stepwise Draft (`native`). `_prepare_stepwise()` selects one single-step Session per round. `run_step()` replays each step from the native loop and returns logits. A round without a matching Session uses the native path.

### 4.6 List of host insertion points

| Number | Timing point | Current mechanism | Status |
| --- | --- | --- | --- |
| I1 / I2 | Argument parsing | `arg_gate` warning; admission is the `Decline` from `prepare` | Adopted (semantics changed, no fail-fast) |
| I3 | `init_backend` gating | None | Unreachable |
| I4 | `post_load_model` | Changed to explicit install in `init_attention_backends` | Not adopted |
| I5 | `_Dispatch` replaces forward | Graph backend and instance-level single-step dispatch | Not adopted |
| I6 / I7 / I8 | KV pool construction, pool class, dtype hook | Zero-copy view + one-time validation, no pool swap | Not adopted |
| I9 | Graph capture hook | None | Not adopted |
| I10 | Graph backend factory | The host explicitly calls `npu_binding.graph_backend()` | Adopted |
| I11 / I12 | Speculative worker / runner classes | `draft_runtime` and the EAGLE lifecycle | Partially adopted |
| I13–I15 / I18 | — | None | Unreachable / unused |
| I16 | spec registry | Host-side single-level `architecture` key | Adopted |
| I17 | `HookRegistry` | profile AFTER ×2, PD handoff AFTER | Adopted |
| I19 | worker warmup notification | `capture_one` already warms up | Not needed |

### 4.7 No patching of platform methods on the host side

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

`uses_capture_batch = True` is kept as a host contract extension point (decided 2026-12-09): the host does not currently read this flag, and both runners pass `capture_inputs=None`; when `capture_inputs is None`, `capture_one` temporarily attaches a "remember the batch" hook to `runner.model_runner.capture_head_hooks` (target) or `capture_tail_hooks` (nextn), removes it after the host capture finishes, and uses that real batch for the admission decision.

Host call signatures (the plugin hooks must match): head is `hook(runner, forward_batch)` (`decode_cuda_graph_runner.py:1523`), tail is `hook(runner, out, forward_batch, num_tokens)` (`decode_cuda_graph_runner.py:1582`, `eagle_draft_cuda_graph_runner.py:422-427`). `plugin_kernels/npu/README.md` has written these two hook lists into the contract (historical difference).

**Only one is replayed per forward.** Older documents uniformly said "two graphs", missing the short and stepwise single-step Sessions; the host graph + three kinds of MK Session in `architecture.md` §2.3 is the current reporting scope.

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

### 5.5 Stepwise Draft (`native`)

【code】Stepwise Draft uses `SGLANG_NPU_MK_DRAFT_DECODE=1` and `SGLANG_NPU_FUSE_DRAFT_DECODE=0`. `Binding.graph_backend()` creates a `MegaGraphBackend` for NextN.

| Entry point | Purpose |
| --- | --- |
| `NpuEagleDraftRuntime._prepare_stepwise()` | Checks admission once per round inside `can_run_graph()`. A selected step Session sends execution through the native Draft loop. Without a matching Session, the original `can_run_graph()` decides. |
| `draft_step.install_forward_dispatch()` | Wraps `draft_forward` and `draft_runner.forward` on the current worker. The replacement runs only for the batch that selected a Session for the round. |

`draft_step.eligible()` checks Decode mode, capture state, and the window. The model bridge checks the seed tokens `(bs, 1)`, positions `(bs,)`, write slots `(bs * steps,)`, and compatible bf16 hidden-state shape. The actual batch size must match the capture shape. TP admission uses the local result in `replicated` mode and `all_admit()` in the other modes.

`draft_step.run_step()` uses `execute_draft_step()` to replay the single-step Session and passes the hidden states to the logits processor. The native loop handles sampling, including non-greedy batches.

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
| `unit.update` / `unit.replay` raises (address drift, etc.) | **No fallback, the exception propagates to the host** | No silent per-rank fallback (§0.2.1 (runtime-failure row)) |
| Stepwise Draft round fails `eligible()` or has no matching Session | Native graph or native eager execution | The original `can_run_graph()` decides |

---

## 6. Data Ownership: Zero-Copy Weights and KV

### 6.1 Weights

【code】`build.py:4-49` `_rank_local_weights(model)` returns `(weights, host_owned)`: `weights` is the `detach()` view of `state_dict(keep_vars=True)`; `host_owned` is the set of `data_ptr`s of those storages. On the runtime side, `mark_host_owned_storages(host_owned)` marks "these addresses still belong to the host; preprocessing must not release or resize them".

【code】`Binding.build` (`binding.py:184-192`) takes a `_weight_storages` snapshot both before and after `build_runtime`, and raises `RuntimeError` if an address or byte count changes. Reason: the host model keeps using these addresses for eager prefill and its own NPU graph; if the storage is released it becomes reclaimed device memory and the native path silently reads dirty data.

【code】`build.py:92-99` additionally asserts that BlockRT did not copy the shared embedding (the `data_ptr` of `runtime` and of the host's `embed_tokens.weight` must be identical).

【code】KV-B absorbed weights: if the loader has already released `kv_b_proj.weight`, `build.py:22-48` rebuilds a storage owned by BlockRT from the host's `w_kc`/`w_vc` (which `preprocess_weights` may release).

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

【code】`MegaGraphBackend._copy_output` (`graph_backend.py:344-362`) uses a **double buffer** to copy the Session output out before handing it to the host: two buffers per key are used alternately, so the returned tensor survives the next replay and is overwritten by the replay after that; a change in shape/dtype/device raises and requires rebuilding the graph. `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` is already rejected at install time, so the combination "replay output competing with the overlap plan for the same buffer" does not exist. The original text's "can only be held until the next replay has consumed it" is more conservative than the code; see the historical differences.

---

## 7. The Operator Layer (current shape and reversal of direction)

### 7.1 Three implementation styles coexist

| Directory | Shape | Serving path | Evidence |
| --- | --- | --- | --- |
| `operators/native/` | The `TiledOperator` contract with 32 modules and 46 `register()` sites, keyed by `aten::` / `npu::` overloads; hooked into `MegaCapture(native_ops=...)` by `TORCH_CAPTURE` | **Main path** | 【code】`operators/native/__init__.py:35+`, `policy.open_native_capture` |
| `operators/ascendc/` | One operator, `moe_init_routing`, using `AscendCOp` + `@register` from `blade.graph.ops`; C++ sources in `ascendc/src/`; `_payload.py` loads `ascendc_ops.so` at import time | **Back on the serving path** | 【code】`models/glm52/glm5_2_layer.py:489-491` `from ...ascendc.moe_init_routing import try_direct_route` |
| `operators/triton/` | The directory and operators do not exist yet; add them in the same shape as `ascendc/` when needed (this is a supported direction, not the current state) | None | 【code】`sgl_npu_mega/operators/` currently has only `native/` and `ascendc/` |

`open_native_capture()` (`policy.py:24-33`) is the only construction point for native graph capture: it requires `SCHEDULING_MODE == "static"` and a device name starting with `Ascend950`, otherwise it raises `UnsupportedNativeCapture`, `MegaGraphBackend._capture_unit` drops that Session, and the already captured NPU graph stays usable. `SCHEDULING_MODE=dynamic` is a mode to be supported later and is not blocked today: MK does not capture, logs a warning and falls back to the host NPU graph (§0.2.6, §12.7 D1). `open_glm_capture` is an alias kept for one release cycle.

### 7.2 Conflicts with the documentation

`architecture.md` and the layer-boundary document merged into it used to say "the hand-written `operators/ascendc/` and `operators/triton/` have not been added in this branch yet; the serving path does not depend on `blockrt_ops.so` and does not need CMake, Catlass or SHMEM". **This does not match the code**, and the relevant documents were corrected on 2026-12-07 (the "Operators and graph capture" section of `architecture.md` and `ba459b0` of `README.md`):

- `glm5_2_layer.py:489-491` calls the hand-written AscendC operator on the serving path;
- `operators/ascendc/_payload.py` runs `ensure_operator_home()` and loads `ascendc_ops.so` at import time (the old name `blockrt_ops.so` is still accepted);
- `paths.py`, `setup.py` and `CMakeLists.txt` still revolve around payload build and packaging;
- a load failure in `_payload.py` only logs a warning and returns `None`; when `try_direct_route` hits its window but there is no payload, it logs **one** warning and falls back (`_warn_missing_payload` in `moe_init_routing.py`), and serving continues.

The semantics of `try_direct_route` is "narrow down to the small-batch window where direct ranking beats the generic SDK routing, otherwise fall back" (`moe_init_routing.py` docstring, `DIRECT_ROUTE_MAX_ROUTES = 128`); a hit with a missing payload only logs one warning and does not block serving. So this is a **per-operator, per-window targeted optimization**, not a wholesale fallback of the operator layer to the hand-written route.

Current reporting scope (`operators/native` by default + on-demand hand-written AscendC / Triton): `operators/native/` is the operator contract of the serving path; `operators/ascendc/` is hand-written AscendC source (currently only `moe_init_routing`) plus the packaged runtime payload; `operators/triton/` has no directory yet and on-demand hand-written Triton operators can be added in the same shape when needed.

§0.2.1 (operator-layer row) gives the ruling and the documentation change recommendations.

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

`MEGA_KERNEL_DIR` is deprecated and the plugin no longer reads it; when troubleshooting "where did the DAG dump get written", you only need to look at `MK_PROFILE_DIR` and `profile_dir()`.

**Retired variables**: `MK_FUSED_DRAFT`, `SGLANG_ASCEND_DRAFT_MODE` — their presence raises `ValueError` (`policy.py:41-47`).

**Removed from the code of both repos, do not set** (the README has the full list; `packaging_and_wheel_build.md` §4.4 has now been rewritten to the same measurement definition, listing only the variables that are still valid): `MK_GLM52_FUSED_ROPE_QUANT`, `MK_GLM52_FUSED_GATEUP_SWIGLU`, `MK_GLM52_FUSED_DOWN_FINALIZE`, `MK_GLM52_FUSED_GATEUP_UB`, `MK_GLM52_DOWN_N_SPLIT`, `MK_MATMUL_ROPE_CAST_IN_PREV`, `MK_ALLREDUCE_RSAG`, `MK_ALLREDUCE_ONEHOT`, `MK_ALL_GATHER_ONEHOT`, `MK_PREWARM_BATCH_SIZES`, `MK_PREWARM_MIN_FREE_MB`, `MK_PREWARM_KV_UPPER`, `MK_PREWARM_MTP`, `MK_TRITON_SUPPORT_ENABLE`, `MK_FUSED_DRAFT_STEP_OPT`, `SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE`.

**Switch consistency**: `SGLANG_NPU_FUSE_DRAFT_DECODE=1` with `SGLANG_NPU_MK_DRAFT_DECODE=0` → `ValueError` (MK cannot fuse the draft steps of a model it does not execute).

---

## 9. List of Intermediate States

An "intermediate state" means code or documentation stopped mid-migration, the two sides disagree, or a capability has been written but has no serving call site.

### 9.2 Real intermediate states

| # | Item | Evidence | Impact | Recommendation |
| --- | --- | --- | --- | --- |
| M7 | **`fused_extend` is a future extension and is not open today** | 【code】`glm5_2_mtp_runtime.py:358` has `sglang_fused_extend_abi = 2`, `:360` has `forward_mtp_sequence`; there is no serving call site in sglang, megakernel or the plugin | Code retained, not deleted; `clear_graph_cache` still clears `_fused_extend_graph_runner`, and serving does not go through that branch | Decided 2026-12-09: keep it as a future extension and only write "not open today" into the documentation (§0.2.1 / §0.2.2 / §0.2.6 of this document) |
> The former M11 (older document baseline) is covered by the "baseline is out of date" statement at the top of each document and is no longer listed as an intermediate state; the former M16 (MK does not capture under `SCHEDULING_MODE=dynamic`) is not an intermediate state: `dynamic` is a mode to be supported later, and neither design nor code blocks it for now; since 2026-12-09 it is recorded in §0.2.6 instead.

---

## 10. Documentation vs. Code: Item-by-Item Rulings

Resolved ruling entries have been deleted and their history is in git; the design notes for the current implementation are kept below.

### 10.5 Execution paths

Target and fused Draft replay through `MegaGraphBackend.replay()`. Stepwise Draft enters `execute_draft_step()` from the native loop. All three paths share `_replay_session()`.

#### 10.5.1 Stepwise Draft: backend-managed single-step Sessions

`NpuEagleDraftRuntime` selects a single-step Session for the round inside `can_run_graph()`. When it finds one, the instance wrappers bind the Session to that round. `draft_runner.forward` provides logits at each step, and the native loop samples and assembles the candidates.

`MegaGraphBackend.capture_one()` keeps the native Draft graph and records a separate single-step Session in `_step_sessions[shape_key]`. If the actual batch shape differs or the Session is missing, execution follows the native path. `cleanup()` also closes single-step Sessions.

### 10.6 Draft contract

Fused Draft selects a Session through `begin_draft_round()`, and the graph backend consumes that selection. The shape key reflects the actual batch size and graph variants (§3.5).

## 11. Open Questions

### 11.1 Technical debt

> 2026-12-09 review: the N5 description has been corrected, N7 has been verified to have zero read sites, and B19 has been measured (single-layer equivalent path); this table no longer has entries that need a device to settle. N7, C4 and `note_opaque_launch` / `uses_capture_batch` are decided to be kept as extension points and not deleted. Items not verified on the device side are tracked only in [known_issues.md](known_issues.md).

| Number | Content | Current state |
| --- | --- | --- |
| B19 | Whether KV-B preprocessing really releases the original storage (`w_kc`/`w_vc` copy + conditional `resize_(0)`) | **Measured (2026-12-09, single-layer equivalent path)**: on the production path `resize_(0)` does not execute (`host_owned` covers all live weights, and the host storage's `nbytes`/`data_ptr` are unchanged before and after). With TP=8 each layer duplicates `3,670,016 B` per rank (the host's `kv_b_proj.weight` `(3584,512)` bf16; = `w_kc` 1,572,864 + `w_vc` 2,097,152), totaling **286.26 MB** over 78 layers; allocator delta 285.86 MB (0.14% deviation). The MTP layer adds another 3.67 MB, so target+draft is about **289.93 MB/rank**. No full-weight end-to-end measurement has been done |
| N5 | One extra host forward before capture (the parent class has already run one) | **Description corrected (2026-12-08)**: `capture_native()` runs exactly once and cannot be skipped (it is the only call that produces `_graphs[shape_key]`, and fallback / the draft main path / `can_run()` all depend on it); what is extra is 1–2 `record()` forwards on the MK side. "Downgrade it to one warmup" is only an optional optimization and has not been scheduled separately |
| N7 | `_capture_inputs` is write-only, and `graph_backend` clears it to `None` before every shape | **Verified to have zero read sites (2026-12-08)**: no reader (including reflective ones) across the three repos + site-packages. Decided 2026-12-09: keep it as an extension point, do not delete (it may be re-enabled during performance tuning), only note it in the documentation |
| B15 | `draft_kv_ring` paged draft KV is kept only as an extension point and is not implemented today | The readiness condition still requires `draft_kv_ring is None` |
| F10 | `Req.npu_draft_kv_generation` is a dynamic attribute | `Req` is a plain class (`schedule_batch.py:443`, not a dataclass/slots), so dynamic attributes travel with the object normally; the host is not changed for it, and the `getattr` read is kept |
| N9 | `get_parallel()` is outside the install `try` | Left as is (if the parallel state is broken, let that rank raise) |
| B21 / B23 / B24 / B27 / B29 | Capture contract and existing behavior | Explicitly not changed |

### 11.2 Known issues

Items not verified on the device side (MK-KI-009 A) are tracked only in [known_issues.md](known_issues.md) and are not registered again here; for the measured data on KV-B duplicate occupancy see B19 in §11.1.

### 11.3 Reserved extension points and hidden risks

The following capabilities currently have no production user, but per the 2026-12-09 decision the **code is kept, not deleted**, and they are only noted in the documentation:

- **The captured-launch path** (`note_opaque_launch` / `bindCapturedIo`): the entry point is explicitly
  rejected by `Session::build()` (`cbe6145dc`). Before reviving it, the overlap check between the two slot tables
  and the 8-byte alignment check of `writeCapturedU64` must be added; `note_opaque_launch` has zero calls and waits for the producer to come back and reuse it.
- **`uses_capture_batch` and the `capture_inputs is not None` branch**: host contract extension points. The host currently
  does not read that flag, and both runners pass `capture_inputs=None`; `capture_one` uses the capture hook to get the real batch.
- **`_capture_inputs`** (write-only): an extension point, cleared before every shape, and possibly re-enabled during performance tuning.
- **The lazy `preprocess_weights()` in `glm5_2_attention.py`**: currently unreachable (`build.py:87-103` guarantees
  `mark_host_owned_storages` runs first), but if the order is broken it would `resize_(0)` the host's live weights, which is
  a use-after-free-shaped hazard; this constraint must be preserved when changing the initialization order.

## 12. Wheel Packaging and Deployment

### 12.1 Three-repo packaging order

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

### 12.2 Package boundary (dual wheel)

| | `blade` (PyPI name, repo `megakernel`) | `sgl-npu-mega` (import name `sgl_npu_mega`) |
| --- | --- | --- |
| Version | `0.3.2` | `0.3.2` |
| Owns | Graph building, `libpkruntime.so`, `libbuildGraph.so`, `libmk_system_builder.so`, `blade_rt` / `blade_schema`, callback, AICPU tar, public headers, `megakernelConfig.cmake` | Plugin entry point, models, Native operator contracts; the package with payload additionally contains hand-written AscendC sources, `ascendc_ops.so`, `kernels/*.o`, `artifacts.json` (with `operator_so`) |
| Does not own | Operator `.o`, `ascendc_ops.so`, SGLang models | Blade runtime libraries, CANN |
| Build dependencies | CANN (`ASCEND_TOOLKIT_HOME`), torch, torch_npu, pybind11 | A pure Python package needs only Python / setuptools; the package with payload additionally needs `blade` and CANN |
| Runtime dependencies | CANN's `libascendcl.so` and friends must be findable before process start | `blade==0.3.2`; `blade/lib` must be findable before process start |

**Catlass is no longer in either whl** (§1.1): `setup.py` no longer packages `3rdparty/catlass_a5/include`, and neither this repo nor megakernel vendors it any more; operators that need catlass headers use the include bundled with CANN (neither repo resolves `MK_CATLASS_ROOT` any more, and restoring the override capability would require reintroducing the resolution).

**There are only three crossing points**:

- The plugin's CMake imports the installed `blade` to get the cmake config;
- the hand-written operator path hands the operator directory to blade through `blade.graph.constants.set_operator_home()`, and hands the absolute path of each `.o` to `blade.graph.artifacts.declare()`;
- the `DT_NEEDED` of `ascendc_ops.so` includes `libmk_system_builder.so`, which lives in `blade/lib` and not in the operator directory, so `blade/lib` must be put into `LD_LIBRARY_PATH` before process start (`python -m blade.env` takes care of this).

The authoritative list of L4's external interfaces is the megakernel repo's `docs/blade算子开发指南.md` and `blade/graph`; this document does not copy it. The plugin depends on only four kinds of entry points: `blade.graph.constants.set_operator_home()` (injecting the operator payload root), `blade.graph.artifacts.declare()` (registering `.o`), `blade.graph.native.load_native()` (loading the native execution layer) and `blade.graph.capture.MegaCapture` (native operator graph capture).

### 12.3 Two build paths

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

【code】What it does, in order (after `ba459b0`):

1. `source scripts/set_env.sh`, requiring `ASCEND_TOOLKIT_HOME` (`SHMEM_HOME_PATH` / Catlass are not needed).
2. Fixes `ENABLE_PLATFORM_A5=ON`, `ENABLE_PLATFORM_A3=OFF`, `ENABLE_PRE_DISPATCH=ON`. **The Catlass submodule is no longer initialized** (deleted).
3. `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAICORE_ARCH=c310 -DBUILD_OPERATOR_EXAMPLES=OFF` → `cmake --build` → `cmake --install` into `output/ascendc/`.
4. **Asserts that the artifacts exist**: `output/ascendc/ascendc_ops.so` and `output/ascendc/kernels/moe_init_routing.o`; it exits if either is missing.
5. `pip wheel --no-build-isolation --no-deps` (with `MEGA_KERNEL_HOME` cleared) → `pip install --force-reinstall --no-deps`.
6. **Runs a clean-environment check from the wheel directory** (without the development tree `PYTHONPATH` and without payload override environment variables): `load_native()` → `packaged_ascendc_root()` is non-empty → the value `ensure_operator_home()` injects through `set_operator_home()` matches the resolution → `ascendc_payload_so()` is `ascendc_ops.so` and belongs to that directory → `operator_so` in `artifacts.json` is `ascendc_ops` and `kernels` contains `moe_init_routing` → import `sgl_npu_mega.operators` / `MegaGraphBackend` (if sglang is installed) / `Target` and `NextN` of `glm52.adapter`.
7. Copies the whl to `dist/`.

`libpkruntime.so`, `libbuildGraph.so` and the AICPU tar come from the blade wheel and **are not produced by this build**.

The AscendC payload in the wheel lives at `sgl_npu_mega/operators/runtime`; `packaged_ascendc_root()` probes `operators/runtime`, `operators/ascendc` and `ascendc` in that order.

**SHMEM / Catlass have been removed entirely (2026-12-08)**: `scripts/build.sh`, `CMakeLists.txt` and `set_env.sh` no longer resolve `SHMEM_HOME_PATH` / `MK_CATLASS_ROOT`, and `blade.graph.compile.shmem` and `build.py:_init_shmem` have been deleted. The build needs only CANN and the installed `blade`; the `shmem` Python module is no longer needed at runtime either.

### 12.4 Deployment machine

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

### 12.5 Launch modes (`scripts/launch.sh`)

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

### 12.6 CI and validation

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

`docs/ci.md` has been rewritten to the same measurement definition, and its parameter classification, device checks and timeout variables are all consistent with `scripts/ci/`; for details, the documentation and `ci.sh -h` are authoritative.

### 12.7 Packaging / deployment pitfalls and documentation conflicts

| # | Item | Evidence | Impact | Recommendation |
| --- | --- | --- | --- | --- |
| D1 | **`SCHEDULING_MODE` currently supports only `static`** | 【code】`policy.open_native_capture` requires `SCHEDULING_MODE == "static"` and a device name starting with `Ascend950`, otherwise it raises `UnsupportedNativeCapture`; `graph_backend._capture_unit` only logs a warning and returns `None` after capture | Under `SCHEDULING_MODE=dynamic` no MK Session is captured and serving falls back to the host NPU graph. `dynamic` is a mode to be supported later; the design neither blocks nor errors, and handles it as "warn + fall back" | The `:-static` fallback in the launch script is enough; re-evaluate whether a new gate is needed once the `dynamic` mode lands |
| D2 | **A missing payload only logs one warning** | 【code】`_payload.py` only warns when loading fails; when the window is hit and `ASCENDC_OPS is None`, `_warn_missing_payload` logs one warning and falls back | When packaging via path A the direct-route benefit disappears, but there is a one-time hint in the log and serving is not interrupted | Finalized as "do not block serving"; search for this warning when troubleshooting |
| D7 | **Retired variables make startup fail** | 【code】`policy.draft_mode()` raises `ValueError` as soon as it sees `MK_FUSED_DRAFT` or `SGLANG_ASCEND_DRAFT_MODE`; consequently `MK_FUSED_DRAFT_STEP_OPT` can never be reached | Old deployment scripts carrying the old variables will error out directly | Confirm before deployment that these two variables are not in the environment |
| D8 | **Do not preset `MEGA_KERNEL_HOME`** | `packaging_and_wheel_build.md` §4.5 | It is only the build output root; the plugin no longer treats it as a payload candidate; `MEGA_KERNEL_DIR` is deprecated and the plugin no longer reads it | Keep it unset |

---

## 13. Review of Design vs. Implementation Differences

The differences found and closed out in the 2026-12-08 review have been deleted and their history is in git; for unresolved device-side items see [known_issues.md](known_issues.md), and for the reserved extension points see §11.3.

## Appendix A: Key File Index

| Topic | File |
| --- | --- |
| L1 contract (provider side) | `sglang/python/sglang/kernels/plugin_kernels/npu/spec.py`, `.../npu/README.md` |
| L1 integration | `sglang/python/sglang/srt/kernel_plugins/npu/{__init__,binding}.py` |
| L1 consumption points | `install_npu_megakernel` (installation), `Binding.graph_backend()` (graph backend and NextN runtime) |
| L1 capture hooks | `ModelRunner.capture_head_hooks` (target, `hook(runner, forward_batch)`), `capture_tail_hooks` (nextn, `hook(runner, out, forward_batch, num_tokens)`) — since 2026-12-08 the plugin uses them to get the real capture batch |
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
# whether the L1 contract is already upstream

# plugin package structure and deleted modules
ls sgl-npu-mega/sgl_npu_mega/{integration,layers,operators,models/glm52}
grep -rn "blockrt\|MEGA_KERNEL" --include="*.py" sgl-npu-mega/sgl_npu_mega

# whether the target-side ModelCache is fully deleted (expected: empty)
grep -rn "model_cache\|compute_graph_cache_key" --include="*.py" sgl-npu-mega/sgl_npu_mega sgl-npu-mega/tests
# the MTP-side cache is deleted as well (expected: only the fused extend branch of clear_graph_cache remains)
grep -rn "graph_cache\|ModelCache" --include="*.py" sgl-npu-mega/sgl_npu_mega sgl-npu-mega/tests | head

# whether hand-written AscendC is on the serving path
grep -rn "operators.ascendc" --include="*.py" sgl-npu-mega/sgl_npu_mega

# identifiers that have disappeared from the documentation
for k in target_supported supports_decode SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE \
         note_opaque_launch capture_backend PrewarmDriver fused_extend npu-mtp-mode \
         glm5_2_debug test_capture_backend _no_draft_graph; do
  printf "%-40s %s\n" "$k" "$(grep -rl --include='*.py' -- "$k" sgl-npu-mega/sgl_npu_mega | wc -l)"
done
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
