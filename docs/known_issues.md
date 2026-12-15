# Known issues

> **📌 Current (updated 2026-12-15).** This document keeps only entries that still need attention: live defects and recorded-but-not-fixed ones. Closed entries are deleted; the history is in git history (`git log --follow docs/known_issues.md`).
>
> For the correspondence with the unified design, see [megakernel-plugin-design.md](megakernel-plugin-design.md) §9.2 (reserved extension points). Entries unverified on the device side are tracked only in this file; the unified design does not register them again.

Aimed at the megakernel (MK) plugin for `sgl-npu-mega`. Each record contains the symptom, evidence, impact scope,
excluded causes and follow-up handling.

Status: no entry is `OPEN`. MK-KI-011 is recorded as *no observable impact in the current paths, not fixing for now*.

---

## MK-KI-011 (recorded, not fixing) The host does not release the EAGLE draft runner's graph backend

The host only calls `MegaGraphBackend.cleanup()` on the decode runner's release path
(`release_decode_cuda_graph()`), while nextn's backend is created separately by
`Binding.graph_backend()`, so the EAGLE draft runner's Sessions fall to the cyclic GC.

**Why it is not a live defect**: upstream captures the draft runners once at startup
(`eagle_worker_v2.py:556-559`, upstream `cde5a6e30f` 2025-10-17) and the worker lives for the
process lifetime. The paths this entry used to name — model reload / elastic reshard / runner
replacement — have no implementation in this fork, and the only re-entry (adaptive state build,
`:2121`) keeps the old runner alive on purpose (`_override_worker_state` restores it), so
cleaning there would kill the runner that is serving.

**Measured 2026-12-15** (BS8/MTP5, 1K+16K; baseline vs a `release()` + registry + `atexit`
build): exit code 0 in both, zero teardown markers (`Traceback`, `cannot schedule new futures
after shutdown`, `Fatal Python error`, `PK_ASSERT`, segfault), HBM reclaimed in 594 s / 595 s,
capture count 32, accept and TPOT identical. Process exit reclaims the device memory, so the
missing release has **no observable effect** today.

**Handling**: not merged. Branch `fix/backend-release-atexit` (`sgl-npu-mega`, `a02ca20`) keeps
an idempotent `release()`, a `WeakSet` registry and one `atexit` callback, ready if a
runner-replacement path is ever added. The runner back-reference stays strong on purpose: the
cycle is also what keeps the runner alive while the backend is in use.

---

## Appendix: benchmarks must use greedy

`target_route` in `integration/binding.py` gates with `is_plain_greedy(batch)` (`binding.py:230`; `replicated_target_decline` is at `:64`).
When temperature > 0, target goes straight to HOST, so **what is measured is not MK**.

The current entry point is `benchmark/bench` (`benchlib.cli`), and greedy is fixed by
`workload.extra_inputs` in `benchmark/configs/defaults.yml` as `temperature: 0` + `seed: 42` (`top_k: 1` is in `generation_kwargs` of the quality configuration);
the old `bench_perf.sh`, `PERF_EXTRA_INPUTS` and `PERF_SCENARIOS_ALL_BS_MTP3.md` have all been deleted.

---

## Appendix: on-device verification record (2026-12-08 / 2026-12-09)

| Item | Result |
| --- | --- |
| CI forward (2026-12-08, 4.9 container, TP=2, real weights `GLM-5.3-W4A8C8-from-MXFP8`) | `ci.sh forward` exit 0; `test_glm52_forward.py` PASS (15 layers / 100 iters, `min=3.92 ms`, `steady_avg=3.95 ms`); `test_glm52_mtp.py` PASS (100 replays on each of the two ranks). Fixed the offline MTP test passing an extra `num_spec_steps` to `unit.update` (`363aebe`) |
| CI re-verification (2026-12-09, rebuilt blade 0.3.2 + plugin 0.3.2, synthetic weights) | `ci.sh ops forward weights=synthetic` exit 0: `tests/unit` 236 passed (1 skipped), `tests/operators` 8 tests OK (857 s), forward PASS (TP=2 / 15 layers, 279.6 s) |
| Step-by-step MK draft service path (this machine, 8 cards, `mega_spec_no_fuse_draft`, MTP=5, ctx 16384) | `role=nextn mode=native` 8/8; `capture_draft_decode_step` 8/8; `replay_draft_decode_step` 8/8; `MK capture shape=… host=True generic=True short=True` 16 lines; 0 hits for the four kinds of fallback markers |
| Accuracy and perf (2026-12-09, bs2 / MTP=5 / GSM8K 100 questions, ctx 16384, 4-shot, greedy) | `sglang_spec` 99/100, `mega_spec_fused_draft` 98/100, `mega_spec_no_fuse_draft` 99/100; the only difference for fused is an arithmetic divergence on question 87 (10080 vs 9360, McNemar p=1.0), and no_fuse matches the baseline question by question. TPOT p50 in order 9.02 / 7.59 / 8.84 ms, accept length 4.39 / 4.38 / 4.39; `unparsed=0`, and the mega service log has the `Ascend MK dispatch` marker |
| Known limitations | ① The `SUPPORTED_MODELS` entry of GLM-5.3 requires `tp_size=8` (about 391 GB of weights, which does not fit on a single card with TP<8); this is a model constraint, not a hard gate the plugin applies to all models, and a new model can declare a different `tp_size` in the table ② The step-by-step Session path is only taken when the batch size itself equals some graph bucket (`_pad_to_bucket(size) == size`); a batch that needs padding falls back to host eager (`_prepare_stepwise` returns `False`) ③ The host only calls `backend.cleanup()` on the decode runner's release path, the EAGLE draft runner's backend is not released, and the step Session lifecycle equals the process (see `known_issues.md` MK-KI-011) |
| Not completed | Of the full 1319 questions there is only the historical record of `mega_spec_fused_draft` (removed from the repository, see git); the 1319-question numbers for step-by-step mode and bs≥4 have not been run. KV-B duplicate occupation (formerly KI-010) has been measured and written into §6.1 of the unified design; the former MK-KI-009 is closed (capture-time warm-up, history in git) |
