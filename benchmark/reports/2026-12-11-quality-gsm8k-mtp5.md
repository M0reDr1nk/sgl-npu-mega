# sglang vs mega — GSM8K quality 对比（2026-12-11，MTP=5）

- baseline：`results/20261208_005038_sglang_quality_gsm8k_mtp5`（sglang_spec）
- candidate：`results/20261211_083815_20261211_034215_mega_quality_gsm8k_mtp5`（BS1/2/4/8）+ `results/20261211_123731_mega_quality_gsm8k_mtp5`（BS16 全量 1319 题）；`mega_spec_fused_draft`，`sgl-npu-mega@7cc522e` + `megakernel@09a91b27`（bs16 用 mem=0.65，其余 0.75）
- 工具：AISBench `3.1.20261125`，GSM8K **4-shot CoT 全量 1319 题**
- 服务端：GLM-5.3，MTP=5，ctx=16384，greedy（temperature=0，top_k=1），seed=42
- 客户端并发 = 该 group 的 BS（bs1 顺序 … bs16 并发 16）
- 原始逐点产物在 `benchmark/results/`（gitignore），本报告只保留汇总

## 1. Accuracy 与性能

| BS | acc sglang | acc mega | Δ | accept sglang | accept mega | TTFT sglang | TTFT mega | TPOT sglang | TPOT mega | ITL sglang | ITL mega |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96.74 | 96.97 | +0.23 | 4.44 | 4.43 | 364 | 358 | 6.76 | 5.02 | 27.3 | 20.3 |
| 2 | 96.74 | 96.97 | +0.23 | 4.44 | 4.43 | 419 | 427 | 8.96 | 7.38 | 36.2 | 29.9 |
| 4 | 96.74 | 96.66 | -0.08 | 4.44 | 4.43 | 462 | 552 | 13.02 | 12.30 | 52.6 | 49.6 |
| 8 | 96.66 | 96.66 | +0.00 | 4.43 | 4.44 | 575 | 629 | 21.33 | 22.80 | 86.2 | 92.1 |
| 16 | 96.66 | 96.82 | +0.16 | 4.44 | 4.44 | 703 | 737 | 36.48 | 38.78 | 147.4 | 156.6 |

## 2. 结论（较 2026-12-08 旧版提升）

- **准确率无退化**：五档全量 1319 题准确率在 `96.66%–96.97%`（与 sglang 基线最大差 `0.23` 个百分点，处于 1319 题统计噪声范围内）。
- **accept length 无偏持平**：五档 `4.43–4.44`，与 sglang 基线（`4.43–4.44`）完全一致。
- **时延全档进一步下降**：
  - **BS1**：TPOT `5.20 → 5.02 ms`（较旧版 `-3.5%`，较 sglang **`-25.7%`**），ITL `21.0 → 20.3 ms`。
  - **BS2**：TPOT `7.62 → 7.38 ms`（较旧版 `-3.1%`，较 sglang **`-17.6%`**），ITL `30.8 → 29.9 ms`。
  - **BS4**：TPOT `12.63 → 12.30 ms`（较旧版 `-2.6%`，较 sglang **`-5.5%`**），ITL `50.9 → 49.6 ms`。
  - **BS8/BS16**：TPOT 较旧版分别降 `0.37 / 0.37 ms`；因 5 个 native 算子契约 `token <= 32` 限制，BS8/BS16 Target Verify 回退到原始 ACLGraph（本地已放开 `32 → 64` 并在 3 号节点验证通过）。

## 3. 复现

```bash
./bench run -c configs/runs/sglang_quality_gsm8k_mtp5.yml
./bench run -c configs/runs/mega_quality_gsm8k_mtp5.yml
```
