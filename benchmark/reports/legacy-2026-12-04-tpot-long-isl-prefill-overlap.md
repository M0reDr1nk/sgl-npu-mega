# 长 ISL 的 TPOT 异常：prefill/decode 交错误导了平均值（2026-12-04）

## 1. 现象

Plan D（BS=2、MTP=7、ctx=131072、一波 2 请求、OSL=128、greedy）的 MK 数据里，
平均 TPOT 随 ISL 近似线性上升：

| ISL | 512 | 1024 | 4096 | 16384 | 32768 | 65536 | 130048 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TPOT p50 (ms) | 8.63 | 9.69 | 9.32 | 11.61 | 14.67 | 28.63 | 52.83 |

同一 ISL=65536 下，OSL=4096 的 TPOT 只有 9.06 ms，远低于 OSL=128 的 28.63 ms。
按上下文越长 decode 应越慢的直觉，这两个现象都可疑。

## 2. 先确认：prefill 没有算进 TPOT

用 aiperf 每条请求的原始时间戳重算：

```text
TPOT = (request_end - first_token) / (output_tokens - 1)
```

结果与 aiperf 报告的 `inter_token_latency` 完全一致（例如 ISL=512 两条请求分别是
8.04 / 9.23 ms，报告平均 8.63 ms）。所以 TPOT **不含 TTFT/prefill**。

## 3. 真正的原因：两条请求的 decode 窗口错开

把同一 wave 的两条请求拆开（ISL=65536、OSL=128，同一服务）：

| 请求 | TTFT | 首 token 后时长 | TPOT |
| --- | ---: | ---: | ---: |
| 早到 | 7.21 s | 6.08 s | **47.84 ms** |
| 晚到 | 12.02 s | 1.20 s | **9.42 ms** |

两条 65536 prompt 的 prefill 不是同时完成的，TTFT 相差 4.8 s。早到请求先进入 decode，
此时另一条还在做 chunked prefill，设备上实际是 bs=1 decode 与 peer prefill 交错，
所以它的 TPOT 被拉到 47.8 ms；晚到请求要等两条 prefill 都完成，TPOT 保持 9.4 ms。

各 ISL 的每请求 TPOT：

| ISL | 报告平均 | 请求 A | 请求 B |
| ---: | ---: | ---: | ---: |
| 512 | 8.63 | 8.04 | 9.23 |
| 1024 | 9.69 | 9.69 | 9.69 |
| 4096 | 9.32 | 9.04 | 9.60 |
| 16384 | 11.61 | 13.24 | 9.97 |
| 32768 | 14.67 | **20.82** | 8.53 |
| 65536 | 28.63 | 9.43 | **47.84** |
| 65536 / OSL4096 | 9.06 | 7.70 | 10.42 |
| 130048 | 52.83 | **10.38** | **95.28** |

慢请求的 TPOT 随 ISL 增大，是因为受污染窗口（peer prefill 未完成的时间）随 ISL 变长；
快请求的 TPOT 始终在 **9–10 ms**。ISL 从 512 到 130048，稳态 TPOT 只从 9.23 ms 升到
10.38 ms（约 +12%），远小于平均值的 6 倍涨幅。

## 4. 结论

1. **prefill 不在 TPOT 里**；平均 TPOT 的线性上涨是“同一 wave 内一条请求 bs=1 decode、
   另一条仍在 prefill”的混合值，不是上下文让 decode kernel 线性变慢。
2. 长 ISL、短 OSL 的 `inter_token_latency` 不能直接用于判断上下文对 decode 的影响；
   65536/OSL128 的 28.63 ms、130048/OSL128 的 52.83 ms 都属于被污染的平均值。
3. 稳态 decode TPOT 在这些 ISL 下基本持平（约 9–10 ms）。65536/OSL4096 的 9.06 ms
   更接近真实稳态，也是旧 Plan D 中 OSL4096 明显低于 OSL128 的原因。
4. 旧 Plan D 的同类现象（65536：OSL4096 9.69 vs OSL128 29.28）说明这是可复现的
   测量口径问题，不是本次 blade/配置引入的回归。

## 5. 建议的测量口径

1. **公共窗口 TPOT**：记录每条请求的逐 token 时间戳，只统计
   `t0 = max(两条首 token 时间)` 之后、两条请求都在 decode 的区间。
2. **长 OSL**：长 ISL 至少用 OSL≥1024，避免短 decode 窗口被 prefill 交错主导。
   本仓 `config.env` 的 `PERF_SWEEP_OSL`、`LONG_OSL` 已默认改为 1024。
3. **原子 prefill**（可选，受显存限制）：
   ```bash
   --chunked-prefill-size -1 --max-prefill-tokens <2*ISL>
   ```
   预期日志 `Prefill batch, #new-seq: 2`，两条 TTFT 接近；130048 不建议使用。
4. 报告长 ISL 的 OSL128 数据时，明确标注“含 prefill/decode 交错”，不与短 ISL 直接横比。

## 6. 常见 perf 工具的处理方式

本机已安装 AISBench（`/home/l00586294/benchmark/ais_bench`）和 EvalScope 1.15.0，
直接看了它们的实现：

**EvalScope**

- `api/messages/perf_metrics.py`：`calc_tpot = (latency - ttft) / (output_tokens - 1)`，
  按请求计算 TPOT；ITL 由逐 token 时间戳的相邻差得到。
- `evaluator/perf_collector.py`：把所有请求的 TPOT 收集成序列，报 mean/percentile，
  同时保留逐请求记录（`get_per_sample_records`），可以拆开看每条请求。
- 有 `warmup_num`（绝对值或比例）和 `exclude_warmup_overlap`
  （排除 warmup 还在飞时发出的测量请求）。它没有“两条请求都进入 decode 后的公共窗口”
  这种统计，也不专门处理 peer prefill 交错。

**AISBench**

- `benchmark/utils/perf_details.py`：同一个公式
  `tpot = (latency - ttft) / (output_tokens - 1)`；`itl = diff(time_points[1:])`。
- 有 `num_warmups`（默认 1）和并发配置；报告保留逐请求明细。
- `benchmark/tasks/llm_io_replay/llm_io_replay.py` 明确写了：如果回放协议只有首包和
  结束时间，**不伪造 ITL**，因为 ITL 需要服务端逐 token 时间戳。

**结论**

两者都没有“公共 decode 窗口”的 TPOT，也没有针对同一 wave 内 peer prefill 交错的
专门处理；它们依赖 warmup、并发控制和逐请求明细。因此：

- 我们的平均 TPOT 现象在 AISBench/EvalScope 里同样会出现；
- 它们可用的缓解手段是 warmup、`exclude_warmup_overlap`、以及事后按请求拆开；
- 若要真正干净的长 ISL decode 指标，仍然需要公共窗口统计、长 OSL，或原子 prefill。

## 7. 证据

```text
benchmark/agentx/results/20261204_planD_bs2_mtp7_full/points/
  real_isl{512,1024,4096,16384,32768,65536,130048}_osl128/
  real_isl65536_osl4096/
```

每个点的 `profile_export.jsonl` 含每请求 `request_start_ns` / `request_ack_ns` /
`request_end_ns`，`profile_export_aiperf.json` 含聚合 ITL。
