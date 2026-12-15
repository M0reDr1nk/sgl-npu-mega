# mega_spec_fused_draft — GSM8K quality report (2026-12-12, MTP=7)

- run dir: `results/GLM-5.3/20261212_090747_mega_quality_gsm8k_mtp7_final`
- stack: `mega_spec_fused_draft`, `sgl-npu-mega@224bcf3` (+ AscendC `moe_init_routing` & `pack_scatter_dsa_c8_kv` + native op limits `96`) + `megakernel@0972cc44` (+ shared `Recyclable` HBM pool)
- Tool: AISBench `3.1.20261125`, GSM8K **4-shot CoT, all 1,319 questions**
- Server: GLM-5.3, **MTP=7** (`speculative_num_steps=7`, `speculative_num_draft_tokens=8`), ctx=16384, mem=0.75, greedy (temperature=0, top_k=1), seed=42

## 1. Accuracy and performance (BS 1 / 2 / 4)

| BS | accuracy (%) | correct/total | unparsed | accept len | accept rate | TTFT avg (ms) | TPOT avg (ms) | ITL avg (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96.97 | 1279/1319 | 0 | 4.984 | 0.567 | 356 | 4.76 | 21.4 |
| 2 | 96.97 | 1279/1319 | 0 | 4.985 | 0.567 | 410 | 7.02 | 31.6 |
| 4 | 96.97 | 1279/1319 | 0 | 4.969 | 0.565 | 513 | 11.76 | 52.7 |

## 2. Comparison vs. MTP=5 (2026-12-12)

- **Identical accuracy**: all three concurrencies score `96.97%` (`1279/1319`, `0` unparsed), identical to MTP=5 BS 1/2/4 (`96.97%`).
- **Higher accept length & lower TPOT**: accept length increases from `4.43` (MTP=5) to **`4.97–4.99`** (`+0.55` tokens/step), reducing decode TPOT across all three concurrencies:
  - **BS1**: `4.87 → 4.76 ms` (`-2.3%`, `-0.06 ms` vs. pre-`g1+g2` MTP=7 `4.82 ms`).
  - **BS2**: `7.08 → 7.02 ms` (`-0.8%`, `-0.13 ms` vs. pre-`g1+g2` MTP=7 `7.15 ms`).
  - **BS4**: `11.86 → 11.76 ms` (`-0.8%`).

## 3. Reproduction

```bash
./bench run -c configs/runs/mega_quality_gsm8k_mtp7.yml
```
