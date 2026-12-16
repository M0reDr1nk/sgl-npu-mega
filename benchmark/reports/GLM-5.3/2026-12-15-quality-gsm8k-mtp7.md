# mega_spec_fused_draft — GSM8K quality report (2026-12-15, Static, MTP=7)

- run dir: Node 10 `20261215_090233_static_mega_quality_gsm8k_mtp7` (BS1/2) + Node 3 `20261215_223321_static_gsm8k_mtp7_bs4` (BS4)
- stack: `mega_spec_fused_draft`, `sgl-npu-mega@480b9d7` + `megakernel@bea154c4` (`SCHEDULING_MODE=static`)
- Tool: AISBench `3.1.20261125`, GSM8K **4-shot CoT, all 1,319 questions**
- Server: GLM-5.3, **MTP=7** (`speculative_num_steps=7`, `speculative_num_draft_tokens=8`), ctx=16384, mem=0.75, greedy (temperature=0, top_k=1), seed=42

## 1. Accuracy and performance (BS 1 / 2 / 4)

| BS | accuracy (%) | correct/total | unparsed | accept len | accept rate | TTFT avg (ms) | TPOT avg (ms) | ITL avg (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96.97 | 1279/1319 | 0 | 4.984 | 0.567 | 364 | 4.74 | 21.3 |
| 2 | 96.97 | 1279/1319 | 0 | 4.985 | 0.567 | 408 | 6.94 | 31.2 |
| 4 | 96.97 | 1279/1319 | 0 | 4.969 | 0.565 | 488 | 11.50 | 51.6 |

## 2. Comparison vs. 2026-12-12 MTP=7 & 2026-12-15 MTP=5

- **Identical accuracy**: all three concurrencies score `96.97%` (`1279/1319`, `0` unparsed), bit-identical to 2026-12-12 MTP=7 and 2026-12-15 MTP=5 BS 1/2/4.
- **Further TPOT reduction vs. 2026-12-12 MTP=7**:
  - **BS1**: `4.76 → 4.74 ms`, ITL `21.4 → 21.3 ms`.
  - **BS2**: `7.02 → 6.94 ms` (`-1.1%`), ITL `31.6 → 31.2 ms`.
  - **BS4**: `11.76 → 11.50 ms` (`-2.2%`), ITL `52.7 → 51.6 ms`.

## 3. Reproduction

```bash
./bench run -c configs/runs/mega_quality_gsm8k_mtp7.yml
```
