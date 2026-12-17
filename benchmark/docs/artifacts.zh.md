# 产物契约

## 1. 目录

```text
results/<model>/<timestamp>_<run-id>/
├── run.yml                 # 解析后的完整配置
├── run.json                # 运行状态、分组、每点状态
├── plan.json               # 展开后的计划
├── servers/<server-key>/
│   ├── server.json
│   ├── server.log
│   ├── server.pid
│   └── dispatch.json       # MK 路由计数
├── points/<point-id>/
│   ├── point.json
│   ├── cmd.txt
│   ├── run.log
│   ├── status.txt
│   ├── metrics.json        # 标准性能指标
│   └── raw/                # 工具原始产物
├── quality/<quality-point-id>/
│   ├── quality.json
│   ├── cmd.txt
│   ├── run.log
│   └── raw/
├── compare/
│   ├── perf_compare.csv
│   └── quality_compare.csv
├── summary.csv
└── report.md
```

`results/<model>/` 默认 gitignore；`reports/<model>/` 放人写结论。

## 2. `bench.metrics.v1`

```json
{
  "schema": "bench.metrics.v1",
  "tool": {"name": "ais_bench", "version": "3.1.20261125"},
  "reporting_scope": "npu_external",
  "status": "ok",
  "metrics": {
    "ttft_ms": {"avg": 330.0, "p50": 320.0, "p99": 400.0, "n": 4},
    "decode_tpot_ms": {"avg": 8.6, "p50": 8.4, "p99": 9.1, "n": 4},
    "chunk_itl_ms": {"avg": 24.0, "p50": 23.0, "p99": 30.0, "n": 4},
    "out_tok_s": {"avg": 120.0},
    "decode_tok_s_user": {"avg": 116.0},
    "req_latency_ms": {"avg": 1400.0, "p50": 1380.0, "p99": 1500.0},
    "accept_length": {"avg": 2.9, "n": 4, "req_avg": 2.93, "min": 2.4, "max": 3.6, "std": 0.43},
    "accept_rate": {"avg": 0.27},
    "input_tokens": 4096.0,
    "output_tokens": 512.0,
    "requests_completed": 4.0,
    "requests_failed": 0.0
  },
  "raw": {}
}
```

约定：

- 缺失写 `null`；
- 时延 ms，吞吐 tok/s，accept rate 0–1；
- 时延块除 `avg` 外带逐请求分布：AISBench 路径填 `p50/p75/p90/p99/min/max/n`（来自 `performances/<model>/<dataset>.csv` 的 Median/P75/P90/P99/Min/Max/N 列）；
- `accept_length.avg` 是加权值（`Σ completion_tokens / Σ verify_ct`，与服务端口径一致）；`n/req_avg/min/max/std` 来自逐请求明细，用来判断该点均值是否稳定：`n` 小、`std` 大时不要直接比较两栈均值；
- `decode_tpot_ms` 与 `chunk_itl_ms` 不混用；
- 报告只读 `metrics.json`，不解析工具原始格式。

## 3. `bench.quality.v1`

```json
{
  "schema": "bench.quality.v1",
  "tool": {"name": "ais_bench", "version": "3.1.20261125"},
  "benchmark": "gsm8k",
  "status": "ok",
  "metrics": {"accuracy": 82.0, "correct": 82, "total": 100, "unparsed": 0},
  "samples": [
    {"id": 0, "passed": true, "pred": "18", "gold": "18"}
  ],
  "performance": {
    "requests": 8,
    "chunks": 812,
    "ttft_ms": {"avg": 420.0, "p50": 410.0, "p90": 470.0, "p99": 490.0, "min": 380.0, "max": 490.0, "n": 8},
    "decode_tpot_ms": {"avg": 9.1, "p50": 9.0, "p90": 9.6, "p99": 9.8, "min": 8.6, "max": 9.8, "n": 8},
    "chunk_itl_ms": {"avg": 28.4, "p50": 28.0, "p90": 30.2, "p99": 31.0, "min": 27.1, "max": 31.0, "n": 8},
    "chunk_itl_p99_ms": {"avg": 31.2, "p50": 31.0, "p90": 33.0, "p99": 34.0, "min": 30.0, "max": 34.0, "n": 8},
    "accept_length": {"avg": 3.48, "n": 8, "req_avg": 3.51, "min": 3.1, "max": 4.0, "std": 0.27},
    "accept_rate": {"avg": 0.50},
    "input_tokens": 8600,
    "output_tokens": 7900,
    "out_tok_s": {"avg": 147.7},
    "decode_tok_s_user": {"avg": 145.2, "p50": 145.0, "p90": 148.0, "p99": 150.0, "min": 140.0, "max": 150.0, "n": 8}
  },
  "raw": {}
}
```

`samples` 按题目 ID 配对；`bench compare quality` 使用 `passed` 做 exact McNemar。

quality 跑批的客户端并发等于该 group 的 BS（evaluator 传 `--batch-size`），所以 bs>1 会真正缩短跑批时间，准确率不受影响；此时 `performance` 里的 TTFT/TPOT/ITL 是并发场景下的数值，不同 BS 之间不要直接混比。

`performance` 是 quality 跑批期间顺带采集的指标：AISBench 只在 perf 模式记录时间戳，所以 quality 配置改为流式，由我们的
`SGLangAPIChat` 子类给每个请求打 chunk 时间戳并写 sidecar（`raw/bench_quality_metrics.jsonl`），evaluator 按
`predictions.jsonl` 里的 uuid 过滤掉 warmup 后聚合。字段与 `bench.metrics.v1` 对齐：`chunk_itl_ms` 是 chunk 级间隔，
`accept_length.avg = Σ output_tokens / Σ verify_ct`，`out_tok_s.avg = Σ output_tokens / Api infer task time elapsed`（与 perf 的 `out_tok_s` 同一批量吞吐口径，含 prefill），`decode_tok_s_user` 是逐请求 decode 吞吐 `(output_tokens - 1) / (e2e_ms - ttft_ms)`（剔除 prefill，与 SGLang/aiperf 的 decode speed 同口径；报告质量表取其 p50），`n/req_avg/min/max/std` 来自逐请求。未跑出 sidecar 时该字段为 `null`。

## 4. 诊断

- 点失败：`points/<id>/status.json` 有 `error` 和 `traceback`，`metrics.json.status` 非 `ok`。
- 服务失败：`run.json.groups[].status == "server_down"`，`servers/<key>/server.log` 末尾是启动错误。等空卡不是失败：卡被占用时会先置 `waiting_cards` 并持续等待（默认不计重试次数、无上限，可用 `server.card_wait_limit` 设上限）。
- 指标缺失：`metrics.json.status == "missing_metrics"` 时，`raw.missing_metrics` 会列出 TTFT/TPOT/out_tok_s/accept_length 中缺失的项；先看 `raw/` 下工具是否真正产出。
- MK 是否生效：`servers/<key>/dispatch.json` 为空说明 MK 没接到流量。
