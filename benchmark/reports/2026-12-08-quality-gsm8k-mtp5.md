# sglang vs mega — GSM8K quality 对比（2026-12-08，MTP=5）

- baseline：`results/20261208_005038_sglang_quality_gsm8k_mtp5`（sglang_spec）
- candidate：`results/20261208_030627_mega_quality_gsm8k_mtp5`（mega_spec_fused_draft；bs16 用 mem=0.65，其余 0.75）
- 工具：AISBench `3.1.20261125`，GSM8K **4-shot CoT 全量 1319 题**
- 服务端：GLM-5.3，MTP=5，ctx=16384，greedy（temperature=0，top_k=1），seed=42
- 客户端并发 = 该 group 的 BS（bs1 顺序 … bs16 并发 16）
- 原始逐点产物在 `benchmark/results/`（gitignore），本报告只保留汇总

## 1. Accuracy 与性能

| BS | acc sglang | acc mega | Δ | accept sglang | accept mega | TTFT sglang | TTFT mega | TPOT sglang | TPOT mega | ITL sglang | ITL mega |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96.74 | 97.04 | +0.30 | 4.44 | 4.42 | 364 | 357 | 6.76 | 5.20 | 27.3 | 21.0 |
| 2 | 96.74 | 96.66 | -0.08 | 4.44 | 4.43 | 419 | 437 | 8.96 | 7.62 | 36.2 | 30.8 |
| 4 | 96.74 | 96.97 | +0.23 | 4.44 | 4.43 | 462 | 603 | 13.02 | 12.63 | 52.6 | 50.9 |
| 8 | 96.66 | 96.66 | +0.00 | 4.43 | 4.44 | 575 | 688 | 21.33 | 23.17 | 86.2 | 93.6 |
| 16 | 96.66 | 96.89 | +0.23 | 4.44 | 4.43 | 703 | 731 | 36.48 | 39.15 | 147.4 | 158.2 |

## 2. 结论

- **准确率**：五档都在 96.66–97.04 之间，两栈最大差 0.37 个点（bs1：97.04 vs 96.74，约 5 题）；1319 题的二项标准误约 0.5 个点，**不构成系统性差异**，与之前 4-shot 重评的 95/93 量级一致。
- **accept length**：两栈都在 4.42–4.44，几乎相同；自然语言 GSM8K 明显高于随机 token 的 perf 口径（3.2–3.5）。
- **时延**：并发升高时两栈 TTFT/TPOT/ITL 都单调上升；mega 在 bs1/bs2 的 TPOT 更低（5.20/7.62 vs 6.76/8.96），bs4 之后与 sglang 接近或略高（bs16：39.15 vs 36.48），TTFT 从 bs4 起 mega 略高。
- **配置差异**：mega 的 bs16 因 OOM 使用 `mem=0.65`（其余档 0.75），bs16 的时延对比需结合这一点解读。

## 3. 复现

```bash
./bench run -c configs/runs/sglang_quality_gsm8k_mtp5.yml
./bench run -c configs/runs/mega_quality_gsm8k_mtp5.yml
```

quality.json 的 `performance` 块提供 `ttft_ms / decode_tpot_ms / chunk_itl_ms / accept_length / accept_rate` 的逐请求分布（avg/p50/p90/p99/min/max/n）。
