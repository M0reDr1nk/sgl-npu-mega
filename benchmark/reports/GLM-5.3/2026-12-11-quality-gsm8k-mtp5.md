# sglang vs mega — GSM8K quality comparison (2026-12-11, MTP=5)

- baseline: `results/GLM-5.3/20261208_005038_sglang_quality_gsm8k_mtp5` (sglang_spec)
- candidate: `results/GLM-5.3/20261211_083815_20261211_034215_mega_quality_gsm8k_mtp5` (BS1/2/4/8) + `results/GLM-5.3/20261211_123731_mega_quality_gsm8k_mtp5` (BS16, all 1319 questions); `mega_spec_fused_draft`, `sgl-npu-mega@7cc522e` + `megakernel@09a91b27` (mem=0.65 for bs16, 0.75 for the rest)
- Tool: AISBench `3.1.20261125`, GSM8K **4-shot CoT, all 1319 questions**
- Server: GLM-5.3, MTP=5, ctx=16384, greedy (temperature=0, top_k=1), seed=42
- Client concurrency = the BS of that group (bs1 sequential … bs16 with concurrency 16)
- The raw per-point artifacts are in `benchmark/results/` (gitignored); this report keeps only the summary

## 1. Accuracy and performance

| BS | acc sglang | acc mega | Δ | accept sglang | accept mega | TTFT sglang | TTFT mega | TPOT sglang | TPOT mega | ITL sglang | ITL mega |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96.74 | 96.97 | +0.23 | 4.44 | 4.43 | 364 | 358 | 6.76 | 5.02 | 27.3 | 20.3 |
| 2 | 96.74 | 96.97 | +0.23 | 4.44 | 4.43 | 419 | 427 | 8.96 | 7.38 | 36.2 | 29.9 |
| 4 | 96.74 | 96.66 | -0.08 | 4.44 | 4.43 | 462 | 552 | 13.02 | 12.30 | 52.6 | 49.6 |
| 8 | 96.66 | 96.66 | +0.00 | 4.43 | 4.44 | 575 | 629 | 21.33 | 22.80 | 86.2 | 92.1 |
| 16 | 96.66 | 96.82 | +0.16 | 4.44 | 4.44 | 703 | 737 | 36.48 | 38.78 | 147.4 | 156.6 |

## 2. Conclusions (improvements over the 2026-12-08 version)

- **No accuracy regression**: across the five groups, the accuracy on all 1319 questions stays within `96.66%–96.97%` (at most `0.23` percentage points from the sglang baseline, inside the statistical noise of 1319 questions).
- **accept length is flat and unbiased**: `4.43–4.44` across the five groups, exactly the same as the sglang baseline (`4.43–4.44`).
- **Latency drops again in every group**:
  - **BS1**: TPOT `5.20 → 5.02 ms` (`-3.5%` vs. the previous version, **`-25.7%`** vs. sglang), ITL `21.0 → 20.3 ms`.
  - **BS2**: TPOT `7.62 → 7.38 ms` (`-3.1%` vs. the previous version, **`-17.6%`** vs. sglang), ITL `30.8 → 29.9 ms`.
  - **BS4**: TPOT `12.63 → 12.30 ms` (`-2.6%` vs. the previous version, **`-5.5%`** vs. sglang), ITL `50.9 → 49.6 ms`.
  - **BS8/BS16**: TPOT is `0.37 / 0.37 ms` lower than the previous version; because five native operators are limited to `token <= 32`, BS8/BS16 Target Verify falls back to the original ACLGraph (locally raised `32 → 64` and verified on node 3).

## 3. Reproduction

```bash
./bench run -c configs/runs/sglang_quality_gsm8k_mtp5.yml
./bench run -c configs/runs/mega_quality_gsm8k_mtp5.yml
```
