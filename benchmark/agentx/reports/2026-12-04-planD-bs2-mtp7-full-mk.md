# Plan D：BS=2 / MTP=7 完整 MK 性能扫描（2026-12-04）

## 1. 范围

完整 Plan D 的 MK 侧扫描，覆盖 ISL 512…130048。按当前测试决定，本轮**没有跑 sglang 基线**，
因此本文只记录 `mega_spec_fused_draft` 的绝对数据，不做 MK vs 基线对比。

## 2. 环境

| 项 | 值 |
| --- | --- |
| 硬件 | 8× Ascend950DT，TP=8，单卡 96 GiB |
| CANN | 9.2.0 |
| sglang | 0.5.24.dev0+gc418de9d766d |
| blade | 0.3.1，由 megakernel `4dd050f` 重编安装 |
| sgl-npu-mega | `3ed8209`（`fix/page-slots-fallback`） |
| 客户端 | aiperf 0.14.0 |

## 3. 配置与方法

服务参数：

```text
mode=mega_spec_fused_draft
STEPS=7 MEM=0.80 CONTEXT_LENGTH=131072
MAX_RUNNING_REQUESTS=2 CUDA_GRAPH_BS=1,2
chunked-prefill-size=8192, disable-radix-cache
```

客户端：

```text
aiperf synthetic, chat + streaming
requests=concurrency=2（一波请求）
OSL=128（另加 65536/OSL=4096）
PERF_EXTRA_INPUTS="temperature:0 top_k:1"
seed=42
```

方法：先对 512 / 1024 / 4096 / 16384 / 32768 / 65536 / 130048 各做一次 OSL=16 预热，
让 `static_tune` 稳定后，再跑正式点，避免首点被静态调优污染。

> 2026-12-04 后续口径：`config.env` 的 `PERF_SWEEP_OSL` 和 `LONG_OSL` 默认值已从
> 128 调整为 1024，用于摊薄同 wave 内 peer prefill 对 decode 的交错影响。
> 本文表格仍是 OSL=128 那轮的历史数据，不重算。

## 4. 结果（正式点）

| ISL | OSL | TTFT p50 | ITL avg / p50 / p99 | accept | tok/s/user |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 128 | 632 ms | 8.63 / 8.63 / 9.21 ms | 3.134 | 116.4 |
| 1024 | 128 | 655 ms | 9.69 / 9.69 / 9.69 ms | 3.133 | 103.2 |
| 4096 | 128 | 1322 ms | 9.32 / 9.32 / 9.59 ms | 3.241 | 107.4 |
| 16384 | 128 | 3183 ms | 11.61 / 11.61 / 13.21 ms | 3.282 | 87.9 |
| 32768 | 128 | 5296 ms | 14.67 / 14.67 / 20.69 ms | **4.561** | 82.6 |
| 65536 | 128 | 9615 ms | 28.63 / 28.63 / 47.46 ms | 3.342 | 63.5 |
| 65536 | 4096 | 9618 ms | **9.06 / 9.06 / 10.39 ms** | 3.823 | 112.9 |
| 130048 | 128 | 17745 ms | 52.83 / 52.83 / 94.43 ms | 3.266 | 53.4 |

## 5. 观察

1. **ITL 随 ISL 单调上升**：8.63 → 9.69 → 9.32 → 11.61 → 14.67 → 28.63 → 52.83 ms。
   512–4096 基本平；16384 起抬头；65536 以后显著变长。与历史报告的趋势一致。
2. **TTFT 随 ISL 上升**：632 ms → 17.7 s；长 ISL 的 prefill 成本是主要来源。
3. **32768 的 accept 4.561 是异常值**：其余点 3.13–3.34，只有该点明显偏高，
   需要复测确认，暂不作为结论。
4. **65536/OSL4096 的 ITL 只有 9.06 ms**，远低于同 ISL、OSL128 的 28.63 ms。
   OSL128 的 ITL 包含早期 decode 暂态/请求交错，长 OSL 更接近稳态 decode；
   这和旧 Plan D 中 65536/OSL4096 明显低于 OSL128 的现象一致。
5. 本轮只有 MK 数据，不能据此判断 MK 与基线的相对收益。

## 6. 产物

```text
benchmark/agentx/results/20261204_planD_bs2_mtp7_full/
  server.json
  logs/server.log
  points/warmup_isl{512,1024,4096,16384,32768,65536,130048}_osl16/
  points/real_isl{512,1024,4096,16384,32768,65536,130048}_osl128/
  points/real_isl65536_osl4096/
```

每个点包含 `profile_export_aiperf.json`、`cmd.txt`、`run.log` 等。
