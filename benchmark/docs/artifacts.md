# 产物契约

## 1. 目录

```text
results/<timestamp>_<run-id>/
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

`results/` 默认 gitignore；`reports/` 放人写结论。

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
    "accept_length": {"avg": 2.9},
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
  "raw": {}
}
```

`samples` 按题目 ID 配对；`bench compare quality` 使用 `passed` 做 exact McNemar。

## 4. 诊断

- 点失败：`points/<id>/status.json` 有 `error` 和 `traceback`，`metrics.json.status` 非 `ok`。
- 服务失败：`run.json.groups[].status == "server_down"`，`servers/<key>/server.log` 末尾是启动错误。
- 指标缺失：`metrics.json.status == "missing_metrics"` 时，`raw.missing_metrics` 会列出 TTFT/TPOT/out_tok_s/accept_length 中缺失的项；先看 `raw/` 下工具是否真正产出。
- MK 是否生效：`servers/<key>/dispatch.json` 为空说明 MK 没接到流量。
