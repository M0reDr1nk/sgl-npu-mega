# sglang vs mega — GSM8K quality comparison (2026-12-15, Static, MTP=5)

- baseline: `results/GLM-5.3/20261208_005038_sglang_quality_gsm8k_mtp5` (`sglang_spec`)
- candidate: Node 10 `20261215_060533_static_mega_quality_gsm8k_mtp5` (BS1/2/4/8) + Node 3 `20261215_203345_static_gsm8k_mtp5_bs16` (BS16 `graph_bs=[1,2,4,8,16]`), `sgl-npu-mega@480b9d7` + `megakernel@bea154c4` (`SCHEDULING_MODE=static`; `mem=0.65` for bs16, `0.75` for the rest)
- Tool: AISBench `3.1.20261125`, GSM8K **4-shot CoT, all 1,319 questions**
- Server: GLM-5.3, MTP=5, ctx=16384, greedy (temperature=0, top_k=1), seed=42
- Client concurrency = the BS of that group (`bs1` sequential … `bs16` with concurrency 16)

## 1. Accuracy and performance

| BS | acc sglang | acc mega | Δ | accept sglang | accept mega | TTFT sglang | TTFT mega | TPOT sglang | TPOT mega | Δ TPOT | ITL sglang | ITL mega |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96.74 | 96.97 | +0.23 | 4.44 | 4.43 | 364 | 357 | 6.76 | 4.82 | -28.7% | 27.3 | 19.5 |
| 2 | 96.74 | 96.97 | +0.23 | 4.44 | 4.43 | 419 | 416 | 8.96 | 7.07 | -21.1% | 36.2 | 28.6 |
| 4 | 96.74 | 96.97 | +0.23 | 4.44 | 4.43 | 462 | 453 | 13.02 | 11.56 | -11.2% | 52.6 | 46.7 |
| 8 | 96.66 | 97.12 | +0.46 | 4.43 | 4.43 | 575 | 568 | 21.33 | 20.35 | -4.6% | 86.2 | 82.4 |
| 16 | 96.66 | 96.74 | +0.08 | 4.44 | 4.43 | 703 | 710 | 36.48 | 36.80 | +0.9% | 147.4 | 148.7 |

## 2. Conclusions (improvements over 2026-12-12)

- **Zero accuracy regression across all 5 concurrencies (`0` unparsed)**: `96.74%–97.12%` (`1276–1281 / 1319`), beating `sglang_spec` (`96.66%–96.74%`) at every batch size.
- **Accept length stays unbiased**: `4.43` across BS1–16, matching `sglang_spec` (`4.43–4.44`).
- **Decode TPOT improves across EVERY batch size vs. 2026-12-12**:
  - **BS1**: `4.87 → 4.82 ms` (`-1.0%` vs. 12-12, **`-28.7%`** vs. sglang), ITL `19.7 → 19.5 ms`.
  - **BS2**: `7.08 → 7.07 ms` (**`-21.1%`** vs. sglang), ITL `28.6 ms`.
  - **BS4**: `11.86 → 11.56 ms` (`-2.5%` vs. 12-12, **`-11.2%`** vs. sglang), ITL `47.9 → 46.7 ms`.
  - **BS8**: `21.09 → 20.35 ms` (`-3.5%` vs. 12-12, **`-4.6%`** vs. sglang), ITL `85.3 → 82.4 ms`.
  - **BS16**: `38.09 → 36.80 ms` (`-3.4%` vs. 12-12, `+0.9%` vs. sglang — essentially on par), ITL `153.9 → 148.7 ms`.

## 3. Reproduction

```bash
./bench run -c configs/runs/sglang_quality_gsm8k_mtp5.yml
./bench run -c configs/runs/mega_quality_gsm8k_mtp5.yml
```
