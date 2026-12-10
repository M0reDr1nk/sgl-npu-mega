# sglang_spec vs mega_spec_fused_draft performance comparison (2026-12-07/08, MTP=5)

- baseline: `results/20261207_165904_sglang_perf_mtp5` (sglang_spec, BS 1/2/4/8/16, 32/32 ok)
- candidate: `results/20261207_191353_mega_perf_mtp5` (mega_spec_fused_draft, BS 1/2/4/8, 27/32 ok); the five BS16 points are filled in from `results/20261210_004134_bs16_mtp5_fused_w32` (warmup=32)
- Tool: AISBench `3.1.20261125`, `npu_external`
- Model / shape: GLM-5.3, MTP=5, mem=0.75
- Sampling: greedy (temperature=0, top_k=1), prompt seed=42
- Requests per point: 4 (the statistical noise of accept/tail latency is about ±0.3); the five BS16 points use 16 requests and warmup 32
- Raw artifacts are in `benchmark/results/` (gitignored); this report keeps only the summary tables
- This report is the only benchmark conclusion kept in the repository; the single-stack per-point details have been removed (see git for history), and the quality summary is in §4

> **Server-side configuration differences**: mega's BS1/2/4 use ctx=262144; BS8 uses **65536**;
> BS16 uses 32768 (a single point was produced on 2026-12-09). BS8/BS16 are not a pure implementation comparison against the other tiers.
>
> **BS16 status (updated 2026-12-10)**: all five standard points ran through (`results/20261210_004134_bs16_mtp5_fused_w32`,
> MTP=5, ctx=32768, 16 requests, warmup 32), 16/16 completed with no abort/OOM; all 248 `static_tune`
> lines fell within warmup, and the ITL p99 of the five points are all within 58.6–60.2 ms. Note that BS16's request count (16) and warmup (32)
> differ from the other points, and the sglang baseline comes from the old matrix of 2026-12-07, so these 5 rows are not a strict same-measurement comparison.
>
> **First-point cold-start anomaly**: mega's bs4/bs8 first point (1K/1K) is the first request of that group, and the data is clearly elevated
> (bs4: E2E 53–98 s, TTFT 22.9 s, TPOT 68 ms; bs8: TTFT 3.5 s, TPOT 65 ms), probably because the first request triggered
> the megakernel's per-shape JIT/autotune; the subsequent points in the same group are normal, so these two points are pending re-measurement and their conclusions are not used.

## 1. Performance and latency distribution

### Performance

| BS | ISL/OSL | TTFT sglang | TPOT sglang | ITL p50 sglang | ITL p99 sglang | out tok/s sglang | accept sglang | TTFT mega | TPOT mega | ITL p50 mega | ITL p99 mega | out tok/s mega | accept mega |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1K/1K | 334 | 9.4 | 30.2 | 32.9 | 102.9 | 3.23 | 351 | 6.6 | 22.9 | 26.8 | 143.7 | 3.51 |
| 1 | 4K/2K | 404 | 7.4 | 30.0 | 31.2 | 131.0 | 4.04 | 407 | 6.2 | 23.4 | 24.5 | 156.7 | 3.79 |
| 1 | 8K/1K | 1076 | 9.4 | 30.2 | 31.5 | 95.6 | 3.22 | 1058 | 6.8 | 23.2 | 24.6 | 128.6 | 3.45 |
| 1 | 16K/1K | 1672 | 8.9 | 30.3 | 32.0 | 95.1 | 3.42 | 1694 | 6.7 | 23.5 | 25.7 | 119.5 | 3.51 |
| 1 | 64K/1K | 5872 | 9.6 | 32.0 | 33.4 | 65.2 | 3.35 | 5880 | 7.8 | 25.0 | 26.4 | 73.6 | 3.20 |
| 1 | 64K/4K | 5862 | 8.2 | 32.9 | 34.0 | 103.8 | 4.00 | 5864 | 6.2 | 25.3 | 27.2 | 131.7 | 4.11 |
| 1 | 128K/1K | 11945 | 9.6 | 34.5 | 36.3 | 47.1 | 3.62 | 11899 | 7.1 | 27.3 | 29.3 | 53.4 | 3.85 |
| 1 | 128K/4K | 11905 | 7.5 | 35.2 | 36.3 | 96.3 | 4.69 | 11913 | 5.8 | 27.6 | 29.7 | 115.2 | 4.79 |
| 2 | 1K/1K | 474 | 10.4 | 33.0 | 36.4 | 178.1 | 3.23 | 512 | 7.4 | 25.6 | 29.2 | 240.2 | 3.55 |
| 2 | 4K/2K | 611 | 8.2 | 32.9 | 35.8 | 233.4 | 4.04 | 607 | 6.3 | 26.3 | 28.3 | 302.6 | 4.26 |
| 2 | 8K/1K | 1600 | 11.2 | 32.9 | 35.4 | 149.2 | 3.10 | 1393 | 8.4 | 26.0 | 29.1 | 203.9 | 3.32 |
| 2 | 16K/1K | 2320 | 10.9 | 33.0 | 36.5 | 146.1 | 3.31 | 2327 | 8.4 | 26.2 | 28.2 | 183.5 | 3.51 |
| 2 | 64K/1K | 7632 | 14.2 | 35.0 | 41.1 | 92.2 | 3.42 | 7684 | 12.5 | 28.0 | 33.5 | 99.1 | 3.33 |
| 2 | 64K/4K | 7624 | 11.8 | 36.1 | 38.1 | 136.7 | 3.33 | 7612 | 7.8 | 28.5 | 30.3 | 201.0 | 4.15 |
| 2 | 128K/1K | 15158 | 19.7 | 37.3 | 40.0 | 55.7 | 3.30 | 15172 | 17.2 | 30.2 | 35.4 | 61.3 | 3.45 |
| 2 | 128K/4K | 15237 | 10.4 | 38.5 | 40.3 | 134.0 | 4.63 | 15221 | 9.0 | 30.5 | 33.2 | 155.0 | 4.43 |
| 4 | 1K/1K | 711 | 10.4 | 36.4 | 40.6 | 329.9 | 3.52 | 17379 | 68.0 | 31.1 | 3622.1 | 41.5 | 3.47 |
| 4 | 4K/2K | 1387 | 10.4 | 37.5 | 40.1 | 348.2 | 3.59 | 1396 | 8.6 | 32.2 | 35.0 | 402.5 | 3.74 |
| 4 | 8K/1K | 2723 | 11.0 | 37.2 | 42.9 | 272.7 | 3.48 | 2767 | 8.9 | 31.3 | 33.6 | 326.7 | 3.62 |
| 4 | 16K/1K | 4552 | 13.2 | 37.3 | 42.2 | 207.4 | 3.10 | 4562 | 10.9 | 31.7 | 37.7 | 250.5 | 3.29 |
| 4 | 64K/1K | 15251 | 19.2 | 39.5 | 41.4 | 115.8 | 3.47 | 15339 | 17.5 | 33.6 | 37.4 | 122.5 | 3.49 |
| 4 | 64K/4K | 15499 | 14.4 | 40.8 | 42.1 | 193.5 | 3.23 | 15583 | 10.5 | 34.2 | 38.0 | 269.0 | 3.96 |
| 8 | 1K/1K | 958 | 13.0 | 44.2 | 51.9 | 496.2 | 3.38 | 3516 | 65.1 | 43.7 | 2930.5 | 73.1 | 3.37 |
| 8 | 4K/2K | 2423 | 11.4 | 46.7 | 49.7 | 561.0 | 4.07 | 3564 | 11.7 | 46.0 | 47.9 | 548.8 | 3.96 |
| 8 | 8K/1K | 4336 | 14.5 | 46.5 | 49.5 | 379.6 | 3.57 | 7297 | 15.1 | 45.6 | 48.6 | 330.2 | 3.56 |
| 8 | 16K/1K | 7430 | 17.3 | 46.5 | 50.2 | 292.5 | 3.41 | 13250 | 20.5 | 45.9 | 48.4 | 219.6 | 3.37 |
| 8 | 16K/4K | 7417 | 12.1 | 48.5 | 50.8 | 451.7 | 4.20 | 13238 | 12.6 | 47.4 | 48.9 | 421.2 | 4.17 |
| 16 | 1K/1K | 1717 | 18.9 | 54.1 | 510.4 | 696.8 | 3.34 | 1642 | 16.8 | 52.5 | 58.6 | 630.3 | 3.42 |
| 16 | 1K/4K | 1781 | 14.0 | 59.5 | 62.2 | 901.8 | 4.05 | 1565 | 13.7 | 58.3 | 60.0 | 954.0 | 4.04 |
| 16 | 4K/2K | 4134 | 16.6 | 58.6 | 61.0 | 706.6 | 3.62 | 4192 | 16.0 | 57.5 | 60.0 | 742.9 | 3.68 |
| 16 | 8K/1K | 7220 | 21.7 | 58.2 | 61.2 | 517.3 | 3.39 | 7191 | 21.1 | 56.8 | 60.2 | 524.0 | 3.33 |
| 16 | 16K/1K | 13223 | 26.3 | 57.3 | 61.4 | 378.9 | 3.37 | 13369 | 26.5 | 57.1 | 60.1 | 369.6 | 3.34 |

### ITL distribution (chunk level)

| BS | ISL/OSL | p50 sglang | p90 sglang | p99 sglang | max sglang | ITL/token sglang | p50 mega | p90 mega | p99 mega | max mega | ITL/token mega | Δp50 | Δp99 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1K/1K | 30.2 | 31.6 | 32.9 | 38 | 9.36 | 22.9 | 24.9 | 26.8 | 48 | 6.52 | -24.2% | -18.5% |
| 1 | 4K/2K | 30.0 | 30.5 | 31.2 | 37 | 7.42 | 23.4 | 23.8 | 24.5 | 47 | 6.17 | -22.0% | -21.5% |
| 1 | 8K/1K | 30.2 | 30.7 | 31.5 | 61 | 9.39 | 23.2 | 23.7 | 24.6 | 29 | 6.72 | -23.2% | -21.9% |
| 1 | 16K/1K | 30.3 | 30.9 | 32.0 | 37 | 8.85 | 23.5 | 24.1 | 25.7 | 46 | 6.70 | -22.4% | -19.7% |
| 1 | 64K/1K | 32.0 | 32.5 | 33.4 | 63 | 9.56 | 25.0 | 25.6 | 26.4 | 31 | 7.81 | -21.9% | -21.0% |
| 1 | 64K/4K | 32.9 | 33.4 | 34.0 | 64 | 8.23 | 25.3 | 25.8 | 27.2 | 33 | 6.16 | -23.1% | -20.0% |
| 1 | 128K/1K | 34.5 | 35.1 | 36.3 | 70 | 9.53 | 27.3 | 27.8 | 29.3 | 34 | 7.08 | -20.9% | -19.3% |
| 1 | 128K/4K | 35.2 | 35.8 | 36.3 | 69 | 7.51 | 27.6 | 28.1 | 29.7 | 35 | 5.76 | -21.6% | -18.2% |
| 2 | 1K/1K | 33.0 | 34.3 | 36.4 | 313 | 10.23 | 25.6 | 27.7 | 29.2 | 336 | 7.21 | -22.4% | -19.8% |
| 2 | 4K/2K | 32.9 | 33.5 | 35.8 | 414 | 8.14 | 26.3 | 26.9 | 28.3 | 403 | 6.17 | -20.1% | -20.9% |
| 2 | 8K/1K | 32.9 | 33.5 | 35.4 | 703 | 10.63 | 26.0 | 26.8 | 29.1 | 700 | 7.84 | -21.0% | -17.8% |
| 2 | 16K/1K | 33.0 | 33.7 | 36.5 | 1071 | 9.97 | 26.2 | 27.0 | 28.2 | 1037 | 7.46 | -20.6% | -22.7% |
| 2 | 64K/1K | 35.0 | 35.5 | 41.1 | 5219 | 10.24 | 28.0 | 29.0 | 33.5 | 5264 | 8.40 | -20.0% | -18.5% |
| 2 | 64K/4K | 36.1 | 36.6 | 38.1 | 5216 | 10.84 | 28.5 | 29.0 | 30.3 | 5210 | 6.87 | -21.1% | -20.5% |
| 2 | 128K/1K | 37.3 | 37.9 | 40.0 | 11203 | 11.29 | 30.2 | 30.9 | 35.4 | 11208 | 8.74 | -19.0% | -11.5% |
| 2 | 128K/4K | 38.5 | 39.1 | 40.3 | 11229 | 8.31 | 30.5 | 31.2 | 33.2 | 11233 | 6.89 | -20.8% | -17.6% |
| 4 | 1K/1K | 36.4 | 38.8 | 40.6 | 52 | 10.35 | 31.1 | 33.0 | 3622.1 | 22446 | 8.97 | -14.6% | +8821.4% |
| 4 | 4K/2K | 37.5 | 38.1 | 40.1 | 463 | 10.44 | 32.2 | 33.0 | 35.0 | 466 | 8.62 | -14.1% | -12.7% |
| 4 | 8K/1K | 37.2 | 39.0 | 42.9 | 1027 | 10.68 | 31.3 | 32.6 | 33.6 | 1064 | 8.66 | -15.9% | -21.7% |
| 4 | 16K/1K | 37.3 | 38.6 | 42.2 | 3090 | 12.04 | 31.7 | 33.2 | 37.7 | 3100 | 9.64 | -15.0% | -10.7% |
| 4 | 64K/1K | 39.5 | 40.1 | 41.4 | 16354 | 11.40 | 33.6 | 34.5 | 37.4 | 16435 | 9.62 | -14.9% | -9.7% |
| 4 | 64K/4K | 40.8 | 41.4 | 42.1 | 16592 | 12.64 | 34.2 | 34.8 | 38.0 | 16709 | 8.64 | -16.2% | -9.7% |
| 8 | 1K/1K | 44.2 | 47.8 | 51.9 | 60 | 13.07 | 43.7 | 47.3 | 2930.5 | 22006 | 12.97 | -1.1% | +5546.4% |
| 8 | 4K/2K | 46.7 | 47.9 | 49.7 | 1913 | 11.48 | 46.0 | 47.2 | 47.9 | 3067 | 11.61 | -1.5% | -3.6% |
| 8 | 8K/1K | 46.5 | 48.8 | 49.5 | 4004 | 13.02 | 45.6 | 47.6 | 48.6 | 6718 | 12.81 | -1.9% | -1.8% |
| 8 | 16K/1K | 46.5 | 48.2 | 50.2 | 8788 | 13.63 | 45.9 | 47.8 | 48.4 | 16454 | 13.61 | -1.3% | -3.6% |
| 8 | 16K/4K | 48.5 | 49.3 | 50.8 | 8774 | 11.56 | 47.4 | 48.1 | 48.9 | 16434 | 11.37 | -2.3% | -3.7% |
| 16 | 1K/1K | 54.1 | 58.0 | 510.4 | 1426 | 16.20 | 52.5 | 57.5 | 58.6 | 6531 | 15.35 | -3.0% | -88.5% |
| 16 | 1K/4K | 59.5 | 60.7 | 62.2 | 942 | 14.69 | 58.3 | 59.4 | 60.0 | 930 | 14.43 | -2.0% | -3.5% |
| 16 | 4K/2K | 58.6 | 59.6 | 61.0 | 4847 | 16.20 | 57.5 | 58.6 | 60.0 | 4887 | 15.63 | -1.9% | -1.6% |
| 16 | 8K/1K | 58.2 | 60.1 | 61.2 | 10194 | 17.19 | 56.8 | 59.2 | 60.2 | 9613 | 17.06 | -2.4% | -1.6% |
| 16 | 16K/1K | 57.3 | 59.7 | 61.4 | 20346 | 17.01 | 57.1 | 59.3 | 60.1 | 20689 | 17.10 | -0.3% | -2.1% |


## 2. Conclusions

- **TTFT**: bs1/bs2 with long ISL are basically on par (difference <1% at the 128K level), while for short ISL mega is 5–8% slower; bs4 is on par except for the cold-start first point.
- **BS8**: TTFT is clearly worse (4K/2K 3564 vs 2423 ms, 8K/1K 7297 vs 4336 ms, 16K/1K 13250 vs 7430 ms), TPOT is comparable or slightly higher (11.7–20.5 vs 11.4–17.3 ms), out tok/s is 5%–25% lower, and accept is basically on par; mega's ctx for this tier is 65536 (sglang 262144), so it must be read together with the configuration difference.
- **TPOT**: mega is 12%–34% lower at bs1/2 and 9%–27% lower at bs4; correspondingly, out tok/s is 7%–47% higher.
- **ITL (chunk level)**: mega's p50 is 19%–24% lower at bs1/2 and 14%–23% lower at bs4; the gap in `ITL/token` (p50 ÷ accept) is larger (about −20% ~ −30%), because the number of tokens carried per chunk differs.
- **accept length**: most points differ by within ±0.3 (roughly the noise of 4 requests); bs2 64K/4K (+0.8) and bs4 64K/4K (+0.73) stand out, each contributed by a single request.
- **BS16**: after the five points were filled in, they are basically on par with the baseline — TTFT −12%~+1.4%, TPOT −11%~+0.8%, out tok/s −9.5%~+5.8%; however, BS16's request count (16) and warmup (32) differ from the baseline's old matrix, so this is for reference only.
- **Anomalous points**: mega's bs4/bs8 1K/1K first points show TTFT 17.4 s/3.5 s and TPOT 68/65 ms respectively, inconsistent with the other points in the same group; they are treated as cold start and pending re-measurement.
- **ITL max at long ISL**: bs2 64K/128K show stalls of 5–11 s, nearly identical across the two stacks (5219 vs 5264 ms, 11203 vs 11208 ms); this is preemption/queueing caused by another concurrent request doing a long prefill, not an MK implementation problem.

## 3. Measurement definition notes

- `ITL` is the chunk interval (`np.diff` of the streaming chunk timestamps); under MTP one chunk carries `accept_length` tokens, so `ITL / accept ≈ TPOT`, and this table can be used for self-checking (for example 30.2/3.23=9.35 vs TPOT 9.4).
- Latency conclusions use p50/p99, not avg: the avg at bs2 with long ISL is pulled up by the preemption stalls described above (for example, the ITL avg at 128K/1K is 64.1 ms while the p50 is only 37.3 ms).
- accept length is compared only at the same BS and same OSL; points with OSL=1K and OSL≥2K differ by about 0.8 overall (the acceptance rate is lower in the early part of decode).
- Table generation command: `./bench table results/<candidate> --baseline results/<baseline>`.

## 4. Quality comparison (GSM8K, 2026-12-08/09)

### 4.1 Full 1319 questions (MTP=5, ctx=16384, 4-shot CoT, greedy)

- baseline: `results/20261208_005038_sglang_quality_gsm8k_mtp5` (sglang_spec)
- candidate: `results/20261208_030627_mega_quality_gsm8k_mtp5` (mega_spec_fused_draft; bs16 uses `mem=0.65`, the others 0.75)
- Client concurrency = that group's BS; raw per-point artifacts are in `benchmark/results/` (gitignored)

| BS | acc sglang | acc mega | Δ | accept sglang | accept mega | TTFT sglang | TTFT mega | TPOT sglang | TPOT mega | ITL sglang | ITL mega |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96.74 | 97.04 | +0.30 | 4.44 | 4.42 | 364 | 357 | 6.76 | 5.20 | 27.3 | 21.0 |
| 2 | 96.74 | 96.66 | -0.08 | 4.44 | 4.43 | 419 | 437 | 8.96 | 7.62 | 36.2 | 30.8 |
| 4 | 96.74 | 96.97 | +0.23 | 4.44 | 4.43 | 462 | 603 | 13.02 | 12.63 | 52.6 | 50.9 |
| 8 | 96.66 | 96.66 | +0.00 | 4.43 | 4.44 | 575 | 688 | 21.33 | 23.17 | 86.2 | 93.6 |
| 16 | 96.66 | 96.89 | +0.23 | 4.44 | 4.43 | 703 | 731 | 36.48 | 39.15 | 147.4 | 158.2 |

Reading: the accuracy of all five tiers is within 96.66–97.04, with a maximum difference of 0.37 points (about 5 questions); the binomial standard error for 1319 questions is about 0.5 points, so this does not constitute a systematic difference; accept length is within 4.42–4.44 on both stacks. On latency, mega has lower TPOT at bs1/bs2 and is close or slightly higher from bs4 onward, while TTFT is slightly higher from bs4 onward; bs16's `mem=0.65` differs from the other tiers, which must be kept in mind when comparing.

### 4.2 bs2 / 100-question quick recheck (2026-12-09, rebuilt wheel)

| mode | accuracy | unparsed | TTFT p50 (ms) | TPOT p50 (ms) | accept len |
| --- | ---: | ---: | ---: | ---: | ---: |
| sglang_spec | 99.0（99/100） | 0 | 353.9 | 9.02 | 4.388 |
| mega_spec_fused_draft | 98.0（98/100） | 0 | 354.0 | 7.59 | 4.380 |
| mega_spec_no_fuse_draft | 99.0（99/100） | 0 | 360.4 | 8.84 | 4.385 |

fused differs from the baseline only on question 87 (10080 vs 9360, an arithmetic disagreement; McNemar p=1.0), while no_fuse matches the baseline question by question. 100 questions and 1319 questions are not the same measurement definition, so this serves only as a quick regression and cannot replace the full-set conclusion; both mega server logs contain `Ascend MK dispatch`, with no traceback / abort.
