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

| Metric | BS | sglang baseline | 2026-12-11 | 2026-12-15 (Static) | vs. previous |
|---|---:|---:|---:|---:|---:|
| TTFT (ms) | 1 | 404 | 408 | 404 | -4 ms |
| TTFT (ms) | 2 | 611 | 599 | 600 | +1 ms |
| TTFT (ms) | 4 | 1387 | 1612 | 1395 | -217 ms |
| TTFT (ms) | 8 | 2423 | 2440 | 2424 | -16 ms |
| ITL p50 (ms) | 1 | 30.0 | 22.6 | 22.0 | -0.6 ms |
| ITL p50 (ms) | 2 | 32.9 | 25.5 | 24.8 | -0.7 ms |
| ITL p50 (ms) | 4 | 37.5 | 31.4 | 30.3 | -1.1 ms |
| ITL p50 (ms) | 8 | 46.7 | 41.5 | 40.9 | -0.6 ms |
| out tok/s | 1 | 131.0 | 165.1 | 169.7 | +4.6 tok/s |
| out tok/s | 2 | 233.4 | 282.4 | 289.7 | +7.3 tok/s |
| out tok/s | 4 | 348.2 | 374.7 | 380.5 | +5.8 tok/s |
| out tok/s | 8 | 561.0 | 608.9 | 563.1 | -45.8 tok/s |
| accept | 1 | 4.04 | 3.87 | 3.87 | 0.00 |
| accept | 2 | 4.04 | 3.87 | 3.87 | 0.00 |
| accept | 4 | 3.59 | 3.82 | 3.45 | -0.37 |
| accept | 8 | 4.07 | 3.84 | 3.73 | -0.11 |

#### `16K/1K` (BS 1/2/4/8)

| Metric | BS | sglang baseline | 2026-12-11 | 2026-12-15 (Static) | vs. previous |
|---|---:|---:|---:|---:|---:|
| TTFT (ms) | 1 | 1672 | 1684 | 1714 | +30 ms |
| TTFT (ms) | 2 | 2320 | 2340 | 2339 | -1 ms |
| TTFT (ms) | 4 | 4552 | 4531 | 4545 | +14 ms |
| TTFT (ms) | 8 | 7430 | 7471 | 7428 | -43 ms |
| ITL p50 (ms) | 1 | 30.3 | 22.7 | 22.2 | -0.5 ms |
| ITL p50 (ms) | 2 | 33.0 | 25.2 | 24.7 | -0.5 ms |
| ITL p50 (ms) | 4 | 37.3 | 31.0 | 30.0 | -1.0 ms |
| ITL p50 (ms) | 8 | 46.5 | 41.3 | 41.1 | -0.2 ms |
| out tok/s | 1 | 95.1 | 121.0 | 122.9 | +1.9 tok/s |
| out tok/s | 2 | 146.1 | 181.5 | 184.6 | +3.1 tok/s |
| out tok/s | 4 | 207.4 | 253.3 | 256.2 | +2.9 tok/s |
| out tok/s | 8 | 292.5 | 324.4 | 319.1 | -5.3 tok/s |
| accept | 1 | 3.42 | 3.44 | 3.44 | 0.00 |
| accept | 2 | 3.31 | 3.41 | 3.41 | 0.00 |
| accept | 4 | 3.10 | 3.29 | 3.22 | -0.07 |
| accept | 8 | 3.41 | 3.36 | 3.33 | -0.03 |

### 1.2 Quality: GSM8K 4-shot (all 1319 questions)

One aggregate row per BS (the definition of the whole GSM8K run; `vs. previous` follows §1.1); TTFT is the concurrency-scenario value of that quality run (client concurrency = the BS of that group) and must not be read together with the performance TTFT / accept of §1.1.

| Metric | BS | sglang baseline | 2026-12-11 | 2026-12-15 (Static) | vs. previous |
|---|---:|---:|---:|---:|---:|
| acc (%) | 1 | 96.74 | 96.97 | 96.97 | 0.00 pp |
| acc (%) | 2 | 96.74 | 96.97 | 96.97 | 0.00 pp |
| acc (%) | 4 | 96.74 | 96.66 | 96.97 | +0.31 pp |
| acc (%) | 8 | 96.66 | 96.66 | 97.12 | +0.46 pp |
| accept | 1 | 4.44 | 4.43 | 4.43 | 0.00 |
| accept | 2 | 4.44 | 4.43 | 4.43 | 0.00 |
| accept | 4 | 4.44 | 4.43 | 4.43 | 0.00 |
| accept | 8 | 4.43 | 4.44 | 4.43 | -0.01 |
| TTFT (ms) | 1 | 364 | 358 | 357 | -1 ms |
| TTFT (ms) | 2 | 419 | 427 | 416 | -11 ms |
| TTFT (ms) | 4 | 462 | 552 | 453 | -99 ms |
| TTFT (ms) | 8 | 575 | 629 | 568 | -61 ms |
| TPOT (ms) | 1 | 6.76 | 5.02 | 4.82 | -0.20 ms |
| TPOT (ms) | 2 | 8.96 | 7.38 | 7.07 | -0.31 ms |
| TPOT (ms) | 4 | 13.02 | 12.30 | 11.56 | -0.74 ms |
| TPOT (ms) | 8 | 21.33 | 22.80 | 20.35 | -2.45 ms |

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
| 2026-12-15 | GLM-5.3 | [`2026-12-15-perf-compare-sglang-vs-mega.md`](GLM-5.3/2026-12-15-perf-compare-sglang-vs-mega.md) | Performance comparison (Static) | `results/GLM-5.3/20261207_165904_sglang_perf_mtp5` | Node 10 `20261215_002302_static_mega_perf_mtp5` (BS1/2/4/8) + Node 3 `20261215_180647_static_perf_mtp5_bs16` (BS16) | `sgl-npu-mega@480b9d7` + `megakernel@bea154c4` | AISBench 3.1.20261125 (npu_external) | 32/32 ok | ITL p50 beats sglang across BS1–8 (`-11.2% ~ -28.5%`); BS8 `1K/1K` `634.2 tok/s` (`+27.8%`), BS16 `1K/1K` `776.7 tok/s` (`+11.5%`) |
| 2026-12-15 | GLM-5.3 | [`2026-12-15-mega-perf-mtp5.md`](GLM-5.3/2026-12-15-mega-perf-mtp5.md) | Single-stack performance (Static) | — | same as above | same as above | same as above | 32/32 ok | mega Static single-stack record (not part of summary; matches mega columns of comparison report) |
| 2026-12-15 | GLM-5.3 | [`2026-12-15-quality-gsm8k-mtp5.md`](GLM-5.3/2026-12-15-quality-gsm8k-mtp5.md) | Quality comparison (Static, MTP=5) | `results/GLM-5.3/20261208_005038_sglang_quality_gsm8k_mtp5` | Node 10 `20261215_060533_static_mega_quality_gsm8k_mtp5` (BS1/2/4/8) + Node 3 `20261215_203345_static_gsm8k_mtp5_bs16` (BS16) | same as above | AISBench 3.1.20261125 (GSM8K 4-shot) | 5 groups × 1319 questions | `96.74%–97.12%` (`0` unparsed), beats sglang on accuracy at all BS; TPOT `-28.7%` (BS1) / `-21.1%` (BS2) / `-11.2%` (BS4) / `-4.6%` (BS8) |
| 2026-12-15 | GLM-5.3 | [`2026-12-15-quality-gsm8k-mtp7.md`](GLM-5.3/2026-12-15-quality-gsm8k-mtp7.md) | Single-stack quality (Static, MTP=7) | — | Node 10 `20261215_090233_static_mega_quality_gsm8k_mtp7` (BS1/2) + Node 3 `20261215_223321_static_gsm8k_mtp7_bs4` (BS4) | same as above | AISBench 3.1.20261125 (GSM8K 4-shot) | 3 groups × 1319 questions | `96.97%` (`1279/1319`, `0` unparsed) across BS1/2/4; TPOT `4.74 / 6.94 / 11.50 ms` |

Model and shape (comparable across rounds only if they stay the same): GLM-5.3, MTP=5, greedy (temperature=0, top_k=1), prompt seed=42.

## 3. Update conventions (after each round of testing)

1. In `benchmark/`, generate the report according to whether this round ran a comparison: with a comparison use `./bench table results/<model>/<candidate> --baseline results/<model>/<baseline>` for the **comparison report**; a single stack uses `./bench table results/<model>/<run>` for the **single-stack report**. Paste the output into `benchmark/reports/<model>/<YYYY-MM-DD>-<name>.md` (reports are English only); the header follows `benchmark/docs/perf-report-template.md` §1 (run directory, code version, tool version, ctx/mem/steps, requests per point).
2. Append one row to the index in §2 (date, report link, type, the two runs, code version, tool, scale, one-line conclusion); single-stack reports are registered as usual and marked as not part of the summary.
3. Recompute with the fixed definitions: §1.1 takes the raw values of both sides at the two fixed points (`4K/2K`, `16K/1K`) of the current report and lists BS 1/2/4/8 only; the `sglang baseline` column takes the sglang side of the current (latest) comparison report; `vs. previous` is the value of this round at the same point minus the value of the previous round. When a new round is added, append one column of values and update the baseline column to the sglang side of the new report. §1.2 takes the acc / accept / TPOT / TTFT values of both sides from the quality report.
4. For a round with single-stack data only and no comparison report: fill `—` in the `sglang baseline` column, put the single-stack value in the date column, and note "no baseline in this round, single-stack data only" under the table.
5. Sync §1.3: new ctx/mem differences, run splits, fallbacks, anomalous points.
6. Keep the reports and this page in the same commit so that the index and the reports do not drift apart.

This page introduces no new measurements; the definitions are fixed so that the page can be scripted later.
