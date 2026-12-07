# MK 完整 GSM8K quality（AISBench 4-shot）

- 日期：2026-12-07
- 模式：`mega_spec_fused_draft`
- MTP steps=7，ctx 262144，BS=1，max-running-requests=1
- 工具：AISBench `3.1.20261125`
- 数据集：GSM8K test 全量 **1319** 题
- Prompt：AISBench 默认 **4-shot CoT**
- 采样：greedy（temperature 0 / top_k 1）
- max_out_len：1024
- 远程运行目录：`/home/l00586294/mega_oss/sgl-npu-mega/benchmark/results/20261207_112430_quality_full_mtp7`

## 结果

| 指标 | 值 |
| --- | ---: |
| accuracy | **97.27%** |
| correct / total | **1283 / 1319** |
| unparsed | **0** |

AISBench 自带 evaluator 的 `results/sglang-quality/gsm8k.json` 与本仓逐题复算一致：
`accuracy=97.27065959059894`，`1283/1319`。

## 与之前 100 题结果的关系

| 口径 | correct/total | accuracy |
| --- | ---: | ---: |
| 100 题，0-shot CoT，BS=1 | 99/100 | 99.0% |
| 100 题，4-shot CoT，BS=1/2 | 99/100（四组） | 99.0% |
| **1319 题全量，4-shot CoT，BS=1** | **1283/1319** | **97.27%** |

前 100 题是 GSM8K test 的前缀子集，不是完整测试集；99% 只代表该子集。全量 1319 的
**97.27%** 是与外部数据对比时应使用的口径。

## 错题

36 题错误，完整列表在 `2026-12-07-quality-full-mk-gsm8k-wrong.csv`。前几题：

| id | pred | gold |
| ---: | ---: | ---: |
| 12 | 12 | 13 |
| 138 | 8 | 105 |
| 255 | 8 | 192 |
| 267 | 51 | 91 |
| 306 | 5 | 10 |
| 368 | 10 | 18 |
| 403 | 135 | 81 |
| 406 | 240 | 200 |
| 423 | 4 | 8 |
| 454 | 240 | 150 |

id 12 是 GSM8K 中典型的“12 年回本、13 年开始赚钱”歧义题。其余错题主要是多步算术/单位
换算错误，没有解析失败（`unparsed=0`）。

## 对比口径

与别人数据对比时，需要确认对方至少满足：

1. GSM8K **test 全量 1319**，不是前 100/200 子集；
2. AISBench **4-shot CoT**，或明确说明 few-shot 数；
3. greedy（temperature 0 / top_k 1），max_out_len 与答案提取规则一致；
4. 同一模型权重和量化格式（GLM-5.3 W4A8C8 / ModelSlim）；
5. 服务端上下文、BS 和 MTP 配置。quality 理论上与 BS/ctx 无关，但不同 batch/graph
   路径可能带来轻微数值差异。

本结果是单次运行；如需置信区间，应对同一配置重复 3 次或对错题做人工复核。
