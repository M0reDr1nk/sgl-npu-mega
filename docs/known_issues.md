# Known issues

> **📌 Current (updated 2026-12-10).** This document keeps only **unresolved** entries; resolved and closed entries have been deleted, and the history is in git history (`git log --follow docs/known_issues.md`).
>
> For the correspondence with the unified design, see [megakernel-plugin-design.md](megakernel-plugin-design.md) §11.1 (technical debt) and §11.3 (reserved extension points). Entries unverified on the device side are tracked only in this file; the unified design does not register them again.

Aimed at the megakernel (MK) plugin for `sgl-npu-mega`. Each record contains the symptom, evidence, impact scope,
excluded causes and follow-up handling.

Status: the remaining entries in this document are all `OPEN` (unfixed).

---

## MK-KI-009 (OPEN) Class A: the first point is polluted by blade static tuning (needs re-measurement after warm-up)

In the 2026-12-03 Plan D matrix (159 points), the first measurement point of BS=4 / BS=8 falls inside the `static_tune` time window,
so the data cannot be used directly for performance conclusions:

| Group | Point | Baseline avg/p50 ms | MK avg/p50 ms | TTFT p50 baseline/MK | Evidence |
| --- | --- | --- | --- | --- | --- |
| BS=4 mtp5 | ISL 512 | 18.3 / 18.0 | 42.3 / 36.6 | 995 / 5511 | 7 `static_tune` groups fall inside this point's time window |
| BS=4 mtp7 | ISL 512 | 12.2 / 12.6 | 45.8 / 39.1 | 1047 / 3005 | 4 `static_tune` groups (graph 10/2/6/8) fall inside this point's window |
| BS=4 mtp5 | ISL 4096 | 12.4 / 11.8 | 53.6 / 66.5 | 2662 / 2054 | 6 `static_tune` groups (graph 9/1/11/3/5/7) fall inside the window |
| BS=4 mtp7 | ISL 4096 | 13.0 / 12.6 | 57.0 / 56.5 | 1897 / 2057 | 6 `static_tune` groups (graph 9/1/11/3/5/7) fall inside the window |
| BS=8 mtp5 | ISL 512 | 24.8 / 27.0 | 92.1 / 101.6 | 2141 / 4598 | 7 `static_tune` groups fall inside the window |
| BS=8 mtp7 | ISL 512 | 22.1 / 23.6 | 71.5 / 67.2 | 1915 / 4927 | 6 `static_tune` groups (graph 6/8/12/16 etc.) fall inside the window |

Reading: all 12 tuning groups of BS=4 happen within the first two measurement points after startup; the 13 tuning groups of BS=8 are likewise concentrated in
the first point. ISL=1024 right after that recovers to +1.6%~+2.4%, which is consistent with "clean after tuning completes".

**2026-12-09 warm-up A/B (bs4 / MTP=5 / ctx 16384)**

The same matrix with only `warmup_requests` changed: `requests: 8`, `concurrency: 4` (two full waves), point order
512-64 → 4096-64 → 512-80 → 4096-80. The artifacts are in
`benchmark/results/20261209_215906_mk_ki009_warmup_ab/` (exists only on the experiment machine); both raw sets are kept, but within the same run
the point ids are the same, so the later warmup=2 group overwrote `summary.csv` and `metrics.json` (the warmup=8
numbers in the table are taken from its raw `synthetic.csv`).

| warmup | Point | TTFT avg / p99 (ms) | TPOT avg (ms) | static_tune inside the measurement wave |
| ---: | --- | ---: | ---: | ---: |
| 2 | 512/64 | 10714 / 27579 | 253.5 | **2 groups (graph 2,10; 4,12)** |
| 2 | 4096/64 | 10069 / 27280 | 245.3 | **2 groups (graph 1,9; 3,11)** |
| 2 | 512/80 | 627 / 647 | 8.6 | 0 |
| 2 | 4096/80 | 902 / 1483 | 18.0 | 0 |
| 8 | 512/64 | 525 / 606 | 12.3 | 0 (3 groups fall inside warm-up) |
| 8 | 4096/64 | 1004 / 1492 | 18.5 | 0 (3 groups fall inside warm-up) |
| 8 | 512/80 | 658 / 691 | 8.7 | 0 |
| 8 | 4096/80 | 905 / 1486 | 18.2 | 0 (1 group falls inside warm-up) |

**Root cause**: `static_tune` is not a process startup cost; it is executed **once per graph session, on its first
`run_with_static_tuning()`** (`megakernel/blade/graph/compile/runtime.py:475-485`;
`static_tuning.py:11` states once-per-graph). This service has 16 graph sessions in total (4 capture
shapes × target/draft/verify/decode roles), one line per graph per card, so each `server.log`
has exactly 128 `[static_tune]` lines.

**Conclusion**: `warmup_requests: 2` is not enough — the measurement waves of the first two new shapes each hit 2 tuning groups, and TTFT p99
reaches 27.3–27.6 s; `warmup_requests: 8` is enough in this matrix, hitting 0 groups inside the measurement wave. But 8 is not a universal constant:
**every new shape must be fully warmed up for one round on its own before entering the measurement wave**, otherwise tuning still happens when that shape first appears in the measurement wave.

**Protocol (to be implemented in benchmark)**: warm up per bucket (run one round of discarded requests for each new shape) before timing;
this entry can be closed once it is implemented in `benchlib`.

**Current status (after the 2026-12-09 re-measurement)**

- `static_tune` is still on the blade side and the pollution mechanism has not disappeared; `warmup_requests` only covers the current bucket,
  see the 2026-12-09 A/B in the table above.
- The original matrix artifacts and report were removed together with `benchmark/agentx/`, so the historical table in the section above can only serve as a reference.

**Handling**: on re-measurement, warm up per shape first (or let the `static_tune` results persist to disk for reuse), then start the formal measurement;
this entry can be closed once that condition is met.

---

## MK-KI-011 (OPEN) The host does not release the EAGLE draft runner's graph backend

`MegaGraphBackend.cleanup()` closes the three Session tables (`graph_backend.py:451-463`, including the `_step_sessions`
of the step-by-step draft), but the host only calls it on the decode runner's release path:

- `release_decode_cuda_graph()` in `sglang/.../model_runner_components/cuda_graph_setup.py:390-398`
  only calls `cleanup()` on `decode_runner.backend`;
- nextn's backend is created separately by `Binding.graph_backend()`
  (`sgl_npu_mega/integration/binding.py:205-216`, each call returning an independent
  `MegaGraphBackend`), so decode's `cleanup()` cannot reach it;
- The EAGLE draft runner and its backend reference each other; when the host does not clean them up explicitly, cyclic GC is the fallback,
  and GC does not guarantee that the device memory inside is released.

**Impact**: during normal service the number of Sessions is limited by `capture_bs` × variant and does not grow continuously;
but on **model reload / elastic reshard / runner replacement**, the old draft runner's `_step_sessions`
are not closed, and HBM is only returned when the process exits.

**Handling**: the host should also call `cleanup()` on the draft runner's backend in the release path (the same place as decode,
a 2-line change in the sglang fork); or make the runner and the backend no longer hold each other. Until it is fixed, the deployment side should avoid repeatedly
replacing the draft runner within the same process.

---

## MK-KI-012 (OPEN) The determinism of accept length for sglang bs2 long context is yet to be verified

**Symptom**: in the 2026-12-07 accept stability comparison, id0 of sglang bs2 64K/4K showed a −1.90 accept
deviation relative to bs1, and the two runs generated the same number of tokens but different verify counts and correct drafts (the real token sequences differ).
The mega side has no such per-id stratification; any ISL and any request may deviate by 0.3–1.3, which indicates that the fused draft is more sensitive to batch shape.

**To be verified** (needs 8 free cards):

1. Run sglang bs2 64K/4K twice and confirm whether id0's −1.90 reproduces bit for bit: if it reproduces → a deterministic difference caused by batch shape;
   if it does not → there is non-determinism on the sglang side.
2. With the same bs2 configuration, send only 2 requests (a single batch) to verify the hypothesis that "the first request pair is affected and the second request pair is the same as bs1".

**Impact**: it only affects the per-request comparison of accept under long context and small samples; point-mean conclusions are still judged by 2× standard error.

---

## Appendix: benchmarks must use greedy

`target_route` in `integration/binding.py` gates with `greedy(batch)` (`binding.py:230`; `replicated_target_decline` is at `:64`).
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
| Known limitations | ① The `SUPPORTED_MODELS` entry of GLM-5.3 requires `tp_size=8` (about 391 GB of weights, which does not fit on a single card with TP<8); this is a model constraint, not a hard gate the plugin applies to all models, and a new model can declare a different `tp_size` in the table ② The step-by-step Session path is only taken when the batch size itself equals some graph bucket (`_pad_to_bucket(size) == size`); a batch that needs padding falls back to host eager (`draft_step.recorded_step` returns `None`) ③ The host only calls `backend.cleanup()` on the decode runner's release path, the EAGLE draft runner's backend is not released, and the step Session lifecycle equals the process (see `known_issues.md` MK-KI-011) |
| Not completed | Of the full 1319 questions there is only the historical record of `mega_spec_fused_draft` (removed from the repository, see git); the 1319-question numbers for step-by-step mode and bs≥4 have not been run. KI-009 A and KV-B duplicate occupation (formerly KI-010) have been measured and written into the documentation |
