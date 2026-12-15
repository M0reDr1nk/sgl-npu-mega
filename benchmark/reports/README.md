# Benchmark report summary (trends + index)

This page is the entry point of `benchmark/reports/` and does two things only: **the key data trends across reports** and **the index of test records**.

- Every number is taken from the tables of the individual reports; this page introduces no new measurements and does not rewrite single-point data;
- The definitions are described in each section; after each round of testing, add one column per §3;
- Single-point details and anomaly analysis stay in the individual reports; this page only gives the key data and the index.
- The reports are written in English only; this page keeps a Chinese counterpart in `README.zh.md`, and the two are kept in sync.
- Reports are grouped per model: `benchmark/reports/<model>/<YYYY-MM-DD>-<name>.md`. The index below covers `GLM-5.3`; add a new model section when its first report lands.

## 1. Key data trends

### 1.1 Performance: fixed load points

Raw single-point values, no cross-point aggregation. The tables are split by `ISL/OSL`; in each table, `vs. previous` is the value of this round at the same point minus the value of the previous round (absolute, with unit). The first round has no history at the same point, so `vs. previous` is `—` everywhere. The two tables use different OSL (`2K` / `1K`); TPOT varies with the output length and is not comparable across points, so the fixed-point tables do not list TPOT (see §1.2).

#### `4K/2K` (BS 1/2/4/8)

| Metric | BS | sglang baseline | 2026-12-11 | vs. previous |
|---|---:|---:|---:|---:|
| TTFT (ms) | 1 | 404 | 408 | — |
| TTFT (ms) | 2 | 611 | 599 | — |
| TTFT (ms) | 4 | 1387 | 1612 | — |
| TTFT (ms) | 8 | 2423 | 2440 | — |
| ITL p50 (ms) | 1 | 30.0 | 22.6 | — |
| ITL p50 (ms) | 2 | 32.9 | 25.5 | — |
| ITL p50 (ms) | 4 | 37.5 | 31.4 | — |
| ITL p50 (ms) | 8 | 46.7 | 41.5 | — |
| out tok/s | 1 | 131.0 | 165.1 | — |
| out tok/s | 2 | 233.4 | 282.4 | — |
| out tok/s | 4 | 348.2 | 374.7 | — |
| out tok/s | 8 | 561.0 | 608.9 | — |
| accept | 1 | 4.04 | 3.87 | — |
| accept | 2 | 4.04 | 3.87 | — |
| accept | 4 | 3.59 | 3.82 | — |
| accept | 8 | 4.07 | 3.84 | — |

#### `16K/1K` (BS 1/2/4/8)

| Metric | BS | sglang baseline | 2026-12-11 | vs. previous |
|---|---:|---:|---:|---:|
| TTFT (ms) | 1 | 1672 | 1684 | — |
| TTFT (ms) | 2 | 2320 | 2340 | — |
| TTFT (ms) | 4 | 4552 | 4531 | — |
| TTFT (ms) | 8 | 7430 | 7471 | — |
| ITL p50 (ms) | 1 | 30.3 | 22.7 | — |
| ITL p50 (ms) | 2 | 33.0 | 25.2 | — |
| ITL p50 (ms) | 4 | 37.3 | 31.0 | — |
| ITL p50 (ms) | 8 | 46.5 | 41.3 | — |
| out tok/s | 1 | 95.1 | 121.0 | — |
| out tok/s | 2 | 146.1 | 181.5 | — |
| out tok/s | 4 | 207.4 | 253.3 | — |
| out tok/s | 8 | 292.5 | 324.4 | — |
| accept | 1 | 3.42 | 3.44 | — |
| accept | 2 | 3.31 | 3.41 | — |
| accept | 4 | 3.10 | 3.29 | — |
| accept | 8 | 3.41 | 3.36 | — |

### 1.2 Quality: GSM8K 4-shot (all 1319 questions)

One aggregate row per BS (the definition of the whole GSM8K run; `vs. previous` follows §1.1); TTFT is the concurrency-scenario value of that quality run (client concurrency = the BS of that group) and must not be read together with the performance TTFT / accept of §1.1.

| Metric | BS | sglang baseline | 2026-12-11 | vs. previous |
|---|---:|---:|---:|---:|
| acc (%) | 1 | 96.74 | 96.97 | — |
| acc (%) | 2 | 96.74 | 96.97 | — |
| acc (%) | 4 | 96.74 | 96.66 | — |
| acc (%) | 8 | 96.66 | 96.66 | — |
| accept | 1 | 4.44 | 4.43 | — |
| accept | 2 | 4.44 | 4.43 | — |
| accept | 4 | 4.44 | 4.43 | — |
| accept | 8 | 4.43 | 4.44 | — |
| TTFT (ms) | 1 | 364 | 358 | — |
| TTFT (ms) | 2 | 419 | 427 | — |
| TTFT (ms) | 4 | 462 | 552 | — |
| TTFT (ms) | 8 | 575 | 629 | — |
| TPOT (ms) | 1 | 6.76 | 5.02 | — |
| TPOT (ms) | 2 | 8.96 | 7.38 | — |
| TPOT (ms) | 4 | 13.02 | 12.30 | — |
| TPOT (ms) | 8 | 21.33 | 22.80 | — |

### 1.3 Reading notes (not comparable / anomalies / noise)

- **Performance BS8 comes from another run and a different ctx**: after raising the native operator contract to `token <= 64/96`, Target Verify runs fully through MegaKernel (`results/GLM-5.3/20261211_142633_mega_perf_mtp5`), while BS1/2/4 still come from `results/GLM-5.3/20261211_055813_mega_perf_mtp5`; mega runs BS8 with ctx=65536, and BS1/2/4 and sglang with 262144. BS8 is therefore neither the same run nor the same ctx as the other BS.
- **The quality run and the performance run use different settings**: ctx=16384, mem=0.75; in that quality run BS8 falls back to the original ACLGraph because of the `token <= 32` contract, so its latency does not represent the target shape (the quality report was not re-run together with the 12-11 BS8 performance re-run).
- **Points weaker than sglang in this round** (taken from the whole comparison report, not only the two fixed points of §1.1):
  - TTFT: BS2 `128K/1K` **+22.3%** (`15158 → 18538 ms`), BS4 `4K/2K` **+16.2%** (`1387 → 1612 ms`), BS1 `128K/4K` +2.4%; the median of the per-point TTFT differences stays within ±1% for every BS.
  - accept: BS1 `128K/4K` **-1.10** (`4.69 → 3.59`), BS2 `128K/4K` -0.61, BS1 `8K/1K` -0.37, BS8 `8K/1K` -0.33.
  - Quality TTFT / TPOT: BS4 TTFT +19.5%, BS8 TTFT +9.4%, BS8 TPOT +6.9% (`21.33 → 22.80 ms`) (concurrency scenario, and BS8 is ACLGraph fallback data).
- **Noise floor**: 4 requests per point for BS1/2/4 and 8 for BS8, with a standard error of the point mean of about 0.1–0.3; a per-point relative difference <2% counts as on par, and an accept absolute difference <0.3 warrants no conclusion.

## 2. Test record index

| Date | Model | Report | Type | baseline run | candidate run | Code version | Tool | Scale | One-line conclusion |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-11 | GLM-5.3 | [`2026-12-11-perf-compare-sglang-vs-mega.md`](GLM-5.3/2026-12-11-perf-compare-sglang-vs-mega.md) | Performance comparison | `results/GLM-5.3/20261207_165904_sglang_perf_mtp5` | `results/GLM-5.3/20261211_055813_mega_perf_mtp5` (BS1/2/4/16) + `results/GLM-5.3/20261211_142633_mega_perf_mtp5` (BS8) | `sgl-npu-mega@7cc522e` + `megakernel@09a91b27` | AISBench 3.1.20261125 (npu_external) | 32/32 ok | ITL p50 beats sglang at every point; after BS8 moved to MegaKernel the gap rises from `-0.5% ~ -2.4%` to `-10.6% ~ -13.5%` |
| 2026-12-11 | GLM-5.3 | [`2026-12-11-mega-perf-mtp5.md`](GLM-5.3/2026-12-11-mega-perf-mtp5.md) | Single-stack performance | — | same as above | same as above | same as above | 32/32 ok | mega single-stack record (kept, not part of the summary; the values match the mega columns of the comparison report); ctx decreases with BS, and BS8 is the re-run after raising the contract |
| 2026-12-11 | GLM-5.3 | [`2026-12-11-quality-gsm8k-mtp5.md`](GLM-5.3/2026-12-11-quality-gsm8k-mtp5.md) | Quality comparison | `results/GLM-5.3/20261208_005038_sglang_quality_gsm8k_mtp5` | `results/GLM-5.3/20261211_083815_20261211_034215_mega_quality_gsm8k_mtp5` (BS1/2/4/8) + `results/GLM-5.3/20261211_123731_mega_quality_gsm8k_mtp5` (BS16) | same as above | AISBench 3.1.20261125 (GSM8K 4-shot) | 5 groups × 1319 questions | no accuracy regression (at most 0.23 pp), accept on par |

Model and shape (comparable across rounds only if they stay the same): GLM-5.3, MTP=5, greedy (temperature=0, top_k=1), prompt seed=42.

## 3. Update conventions (after each round of testing)

1. In `benchmark/`, generate the report according to whether this round ran a comparison: with a comparison use `./bench table results/<model>/<candidate> --baseline results/<model>/<baseline>` for the **comparison report**; a single stack uses `./bench table results/<model>/<run>` for the **single-stack report**. Paste the output into `benchmark/reports/<model>/<YYYY-MM-DD>-<name>.md` (reports are English only); the header follows `benchmark/docs/perf-report-template.md` §1 (run directory, code version, tool version, ctx/mem/steps, requests per point).
2. Append one row to the index in §2 (date, report link, type, the two runs, code version, tool, scale, one-line conclusion); single-stack reports are registered as usual and marked as not part of the summary.
3. Recompute with the fixed definitions: §1.1 takes the raw values of both sides at the two fixed points (`4K/2K`, `16K/1K`) of the current report and lists BS 1/2/4/8 only; the `sglang baseline` column takes the sglang side of the current (latest) comparison report; `vs. previous` is the value of this round at the same point minus the value of the previous round. When a new round is added, append one column of values and update the baseline column to the sglang side of the new report. §1.2 takes the acc / accept / TPOT / TTFT values of both sides from the quality report.
4. For a round with single-stack data only and no comparison report: fill `—` in the `sglang baseline` column, put the single-stack value in the date column, and note "no baseline in this round, single-stack data only" under the table.
5. Sync §1.3: new ctx/mem differences, run splits, fallbacks, anomalous points.
6. Keep the reports and this page in the same commit so that the index and the reports do not drift apart.

This page introduces no new measurements; the definitions are fixed so that the page can be scripted later.
