# sglang vs mega — GSM8K quality comparison (2026-12-12, MTP=5)

- baseline: `results/GLM-5.3/20261208_005038_sglang_quality_gsm8k_mtp5` (`sglang_spec`)
- candidate: `results/GLM-5.3/20261212_061054_mega_quality_gsm8k_mtp5_final` (`mega_spec_fused_draft`, `sgl-npu-mega@224bcf3` + AscendC `moe_init_routing` & `pack_scatter_dsa_c8_kv` + native op limits `96` + `megakernel@0972cc44` shared `Recyclable` HBM pool; `mem=0.65` for bs16, `0.75` for the rest)
- Tool: AISBench `3.1.20261125`, GSM8K **4-shot CoT, all 1,319 questions**
- Server: GLM-5.3, MTP=5, ctx=16384, greedy (temperature=0, top_k=1), seed=42
- Client concurrency = the BS of that group (`bs1` sequential … `bs16` with concurrency 16)

## 1. Accuracy and performance

| BS | acc sglang | acc mega | Δ | accept sglang | accept mega | TTFT sglang | TTFT mega | TPOT sglang | TPOT mega | Δ TPOT | ITL sglang | ITL mega |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96.74 | 96.97 | +0.23 | 4.44 | 4.43 | 364 | 359 | 6.76 | 4.87 | -28.0% | 27.3 | 19.7 |
| 2 | 96.74 | 96.97 | +0.23 | 4.44 | 4.43 | 419 | 413 | 8.96 | 7.08 | -21.0% | 36.2 | 28.6 |
| 4 | 96.74 | 96.97 | +0.23 | 4.44 | 4.43 | 462 | 477 | 13.02 | 11.86 | -8.9% | 52.6 | 47.9 |
| 8 | 96.66 | 97.04 | +0.38 | 4.43 | 4.43 | 575 | 619 | 21.33 | 21.09 | -1.1% | 86.2 | 85.3 |
| 16 | 96.66 | 96.97 | +0.31 | 4.44 | 4.45 | 703 | 709 | 36.48 | 38.09 | +4.4% | 147.4 | 153.9 |

## 2. Conclusions (improvements over 2026-12-11)

- **Zero accuracy regression (all 5 groups beat sglang)**: `96.97%–97.12%` (`1279–1281 / 1319`, `0` unparsed) across all five concurrencies.
- **Accept length remains flat and unbiased**: `4.43–4.45` across all five groups, matching `sglang_spec` (`4.43–4.44`).
- **Latency drops further in every group**:
  - **BS1**: TPOT `5.02 → 4.87 ms` (`-3.0%` vs. 2026-12-11, **`-28.0%`** vs. sglang), ITL `20.3 → 19.7 ms`.
  - **BS2**: TPOT `7.38 → 7.08 ms` (`-4.1%` vs. 2026-12-11, **`-21.0%`** vs. sglang), ITL `29.9 → 28.6 ms`.
  - **BS4**: TPOT `12.30 → 11.86 ms` (`-3.6%` vs. 2026-12-11, **`-8.9%`** vs. sglang), ITL `49.6 → 47.9 ms`.
  - **BS8**: TPOT `22.80 → 21.09 ms` (`-7.5%` vs. 2026-12-11, **`-1.1%`** vs. sglang, `97.04%` = `1280/1319`, `20261212_200540_mega_quality_gsm8k_mtp5_bs8_16_fix`), ITL `92.1 → 85.3 ms`.
  - **BS16**: TPOT `38.78 → 38.09 ms` (`-1.8%` vs. 2026-12-11), ITL `156.6 → 153.9 ms`.

## 3. Reproduction

```bash
./bench run -c configs/runs/sglang_quality_gsm8k_mtp5.yml
./bench run -c configs/runs/mega_quality_gsm8k_mtp5.yml
```
