# Benchmark 报告汇总（趋势 + 索引）

本页是 `benchmark/reports/` 的入口，只做两件事：**跨报告的关键数据趋势**与**测试记录索引**。

- 所有数值都取自各份报告里的表格，本页不引入新的测量值，也不改写单点数据；
- 口径见各节说明，每期测试完成后按 §3 追加一列；
- 单点明细与异常分析以各份报告为准，本页只给关键数据与索引。
- 报告只写英文一份；本页是 `README.md` 的中文对照，两份内容保持同步。
- 报告按模型分组：`benchmark/reports/<model>/<YYYY-MM-DD>-<name>.md`。下面的索引覆盖 `GLM-5.3`；新模型的首份报告落地时再加对应小节。

## 1. 关键数据趋势

### 1.1 性能：固定负载点

单点原值，不做任何跨点聚合。按 `ISL/OSL` 分两张表；每张表内 `较上一版` 填本期同点值 − 上期同点值（绝对值，带单位）。首期没有同点历史，`较上一版` 全为 `—`。两张表的 OSL 不同（`2K` / `1K`），TPOT 随输出长度变化、跨点不可比，固定点表不列 TPOT（见 §1.2）。

#### `4K/2K`（BS 1/2/4/8）

| 指标 | BS | sglang 基线 | 2026-12-11 | 2026-12-15 (Static) | 较上一版 |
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

#### `16K/1K`（BS 1/2/4/8）

| 指标 | BS | sglang 基线 | 2026-12-11 | 2026-12-15 (Static) | 较上一版 |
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

### 1.2 质量：GSM8K 4-shot（全量 1319 题）

每 BS 一行聚合值（整个 GSM8K run 的口径；`较上一版` 口径同 §1.1）；TTFT 是该质量 run 的并发场景值（客户端并发 = 该 group 的 BS），不与 §1.1 的性能 TTFT / accept 混读。

| 指标 | BS | sglang 基线 | 2026-12-11 | 2026-12-15 (Static) | 较上一版 |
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

### 1.3 读表须知（不可比 / 异常 / 噪声）

- **性能 BS8 来自另一个 run 且 ctx 不同**：放开 native 算子契约 `token <= 64/96` 后 Target Verify 完整走 MegaKernel（`results/GLM-5.3/20261211_142633_mega_perf_mtp5`），BS1/2/4 仍来自 `results/GLM-5.3/20261211_055813_mega_perf_mtp5`；mega 的 BS8 ctx=65536，BS1/2/4 与 sglang 均为 262144。因此 BS8 与其他 BS 不是同一次运行，也不是同 ctx。
- **质量 run 与性能 run 不同口径**：ctx=16384，mem=0.75；BS8 在该质量 run 中因 `token <= 32` 契约回退原始 ACLGraph，时延不代表目标形态（质量报告未随 12-11 的 BS8 性能重测更新）。
- **当期弱于 sglang 的点**（以下取自整份对比报告，不限于 §1.1 的两个固定点）：
  - TTFT：BS2 `128K/1K` **+22.3%**（`15158 → 18538 ms`）、BS4 `4K/2K` **+16.2%**（`1387 → 1612 ms`）、BS1 `128K/4K` +2.4%；各 BS 的 TTFT 逐点相对差中位数仍在 ±1% 内。
  - accept：BS1 `128K/4K` **-1.10**（`4.69 → 3.59`）、BS2 `128K/4K` -0.61、BS1 `8K/1K` -0.37、BS8 `8K/1K` -0.33。
  - 质量 TTFT / TPOT：BS4 TTFT +19.5%、BS8 TTFT +9.4%、BS8 TPOT +6.9%（`21.33 → 22.80 ms`）（并发场景，且 BS8 为 ACLGraph 回退数据）。
- **噪声底**：每点请求数 BS1/2/4=4、BS8=8，点均值标准误约 0.1–0.3；逐点相对差 <2% 视为持平，accept 绝对差 <0.3 不下结论。

## 2. 测试记录索引

| 日期 | 模型 | 报告 | 类型 | baseline run | candidate run | 代码版本 | 工具 | 规模 | 一句话结论 |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-11 | GLM-5.3 | [`2026-12-11-perf-compare-sglang-vs-mega.md`](GLM-5.3/2026-12-11-perf-compare-sglang-vs-mega.md) | 性能对比 | `results/GLM-5.3/20261207_165904_sglang_perf_mtp5` | `results/GLM-5.3/20261211_055813_mega_perf_mtp5`（BS1/2/4/16）+ `results/GLM-5.3/20261211_142633_mega_perf_mtp5`（BS8） | `sgl-npu-mega@7cc522e` + `megakernel@09a91b27` | AISBench 3.1.20261125（npu_external） | 32/32 ok | ITL p50 全档优于 sglang；BS8 走 MegaKernel 后降幅由 `-0.5% ~ -2.4%` 升至 `-10.6% ~ -13.5%` |
| 2026-12-11 | GLM-5.3 | [`2026-12-11-mega-perf-mtp5.md`](GLM-5.3/2026-12-11-mega-perf-mtp5.md) | 单栈性能 | — | 同上 | 同上 | 同上 | 32/32 ok | mega 单栈记录（保留，不参与汇总；数值与对比报告的 mega 列一致）；ctx 按 BS 递减，BS8 为放开契约后的重测 |
| 2026-12-11 | GLM-5.3 | [`2026-12-11-quality-gsm8k-mtp5.md`](GLM-5.3/2026-12-11-quality-gsm8k-mtp5.md) | 质量对比 | `results/GLM-5.3/20261208_005038_sglang_quality_gsm8k_mtp5` | `results/GLM-5.3/20261211_083815_20261211_034215_mega_quality_gsm8k_mtp5`（BS1/2/4/8）+ `results/GLM-5.3/20261211_123731_mega_quality_gsm8k_mtp5`（BS16） | 同上 | AISBench 3.1.20261125（GSM8K 4-shot） | 5 档 × 1319 题 | 准确率无退化（最大差 0.23 pp），accept 持平 |
| 2026-12-15 | GLM-5.3 | [`2026-12-15-perf-compare-sglang-vs-mega.md`](GLM-5.3/2026-12-15-perf-compare-sglang-vs-mega.md) | 性能对比（Static） | `results/GLM-5.3/20261207_165904_sglang_perf_mtp5` | 10 号 `20261215_002302_static_mega_perf_mtp5`（BS1/2/4/8）+ 3 号 `20261215_180647_static_perf_mtp5_bs16`（BS16） | `sgl-npu-mega@480b9d7` + `megakernel@bea154c4` | AISBench 3.1.20261125（npu_external） | 32/32 ok | BS1–8 ITL p50 全面优于 sglang（`-11.2% ~ -28.5%`）；BS8 `1K/1K` `634.2 tok/s`（`+27.8%`），BS16 `1K/1K` `776.7 tok/s`（`+11.5%`） |
| 2026-12-15 | GLM-5.3 | [`2026-12-15-mega-perf-mtp5.md`](GLM-5.3/2026-12-15-mega-perf-mtp5.md) | 单栈性能（Static） | — | 同上 | 同上 | 同上 | 32/32 ok | mega Static 单栈记录（不参与汇总；数值与对比报告的 mega 列一致） |
| 2026-12-15 | GLM-5.3 | [`2026-12-15-quality-gsm8k-mtp5.md`](GLM-5.3/2026-12-15-quality-gsm8k-mtp5.md) | 质量对比（Static，MTP=5） | `results/GLM-5.3/20261208_005038_sglang_quality_gsm8k_mtp5` | 10 号 `20261215_060533_static_mega_quality_gsm8k_mtp5`（BS1/2/4/8）+ 3 号 `20261215_203345_static_gsm8k_mtp5_bs16`（BS16） | 同上 | AISBench 3.1.20261125（GSM8K 4-shot） | 5 档 × 1319 题 | 准确率 `96.74%–97.12%`（`0` unparsed），全档优于 sglang；TPOT `-28.7%`（BS1）/ `-21.1%`（BS2）/ `-11.2%`（BS4）/ `-4.6%`（BS8） |
| 2026-12-15 | GLM-5.3 | [`2026-12-15-quality-gsm8k-mtp7.md`](GLM-5.3/2026-12-15-quality-gsm8k-mtp7.md) | 单栈质量（Static，MTP=7） | — | 10 号 `20261215_090233_static_mega_quality_gsm8k_mtp7`（BS1/2）+ 3 号 `20261215_223321_static_gsm8k_mtp7_bs4`（BS4） | 同上 | AISBench 3.1.20261125（GSM8K 4-shot） | 3 档 × 1319 题 | BS1/2/4 准确率全为 `96.97%`（`1279/1319`，`0` unparsed）；TPOT `4.74 / 6.94 / 11.50 ms` |

模型与形态（各期一致才可跨期比较）：GLM-5.3，MTP=5，greedy（temperature=0，top_k=1），prompt seed=42。

## 3. 更新约定（每次测试完成后）

1. 在 `benchmark/` 目录下按本次测试是否做了对比出报告：做了对比用 `./bench table results/<model>/<candidate> --baseline results/<model>/<baseline>` 出**对比报告**；只跑单栈用 `./bench table results/<model>/<run>` 出**单栈报告**。输出贴进 `benchmark/reports/<model>/<YYYY-MM-DD>-<name>.md`（报告只写英文），header 按 `benchmark/docs/perf-report-template.md` §1 写全（run 目录、代码版本、工具版本、ctx/mem/steps、每点请求数）。
2. 在 §2 索引表追加一行（日期、报告链接、类型、两个 run、代码版本、工具、规模、一句话结论）；单栈报告照常登记，并注明不参与汇总。
3. 按固定口径重算：§1.1 取当期报告两个固定点（`4K/2K`、`16K/1K`）的两侧原值，汇总只列 BS 1/2/4/8；`sglang 基线` 列取当期（最新）对比报告的 sglang 侧；`较上一版` 填本期同点值 − 上期同点值。新增期次时追加一列值，并把基线列更新为新报告的 sglang 侧。§1.2 取质量报告表的 acc / accept / TPOT / TTFT 两侧原值。
4. 只有单栈数据、没有对比报告的期次：`sglang 基线` 列填 `—`，日期列填单栈值，并在表下注明「本期无 baseline，仅单栈数据」。
5. 同步 §1.3：新增的 ctx/mem 差异、run 拆分、回退、异常点。
6. 报告与本页放在同一个 commit，避免索引与报告不同步。

本页不引入新的测量值；聚合口径固定，便于以后脚本化。
