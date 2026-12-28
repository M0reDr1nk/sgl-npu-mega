# Artifact contract

## 1. Directory

```text
results/<model>/<timestamp>_<run-id>/
├── run.yml                 # fully resolved configuration
├── run.json                # run status, groups, per-point status
├── plan.json               # expanded plan
├── servers/<server-key>/
│   ├── server.json
│   ├── server.log
│   ├── server.pid
│   └── dispatch.json       # MK routing counts
├── points/<point-id>/
│   ├── point.json
│   ├── cmd.txt
│   ├── run.log
│   ├── status.txt
│   ├── metrics.json        # standard performance metrics
│   └── raw/                # raw tool artifacts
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

`results/<model>/` is gitignored by default; `reports/<model>/` holds human-written conclusions.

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

Conventions:

- Missing values are written as `null`;
- Latency in ms, throughput in tok/s, accept rate in 0–1;
- Besides `avg`, latency blocks carry the per-request distribution: the AISBench path fills `p50/p75/p90/p99/min/max/n` (from the Median/P75/P90/P99/Min/Max/N columns of `performances/<model>/<dataset>.csv`);
- `accept_length.avg` is a weighted value (`Σ completion_tokens / Σ verify_ct`, consistent with the server-side measurement definition); `n/req_avg/min/max/std` come from per-request details and are used to judge whether the point's mean is stable: when `n` is small and `std` is large, do not directly compare the means of two stacks;
- `decode_tpot_ms` and `chunk_itl_ms` are not mixed;
- Reports read only `metrics.json` and do not parse the tools' raw formats.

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

`samples` are paired by question ID; `bench compare quality` uses `passed` for an exact McNemar test.

The client concurrency of a quality batch run equals that group's BS (the evaluator passes `--batch-size`), so bs>1 genuinely shortens the batch time while accuracy is unaffected; in that case the TTFT/TPOT/ITL in `performance` are values measured under concurrency, so do not directly compare across different BS values.

`performance` holds metrics collected incidentally during the quality batch run: AISBench records timestamps only in perf mode, so the quality configuration is switched to streaming, and our
`SGLangAPIChat` subclass stamps chunk timestamps for each request and writes a sidecar (`raw/bench_quality_metrics.jsonl`); the evaluator
filters out warmup by the uuid in `predictions.jsonl` and then aggregates. The fields align with `bench.metrics.v1`: `chunk_itl_ms` is the chunk-level interval,
`accept_length.avg = Σ output_tokens / Σ verify_ct`, `out_tok_s.avg = Σ output_tokens / Api infer task time elapsed` (the same batch-throughput definition as perf `out_tok_s`, prefill included), `decode_tok_s_user` is the per-request decode throughput `(output_tokens - 1) / (e2e_ms - ttft_ms)` (prefill excluded, the same definition as SGLang decode speed; the report quality table shows its p50), and `n/req_avg/min/max/std` come from per-request data. When no sidecar was produced, this field is `null`.

## 4. Diagnostics

- Point failure: `points/<id>/status.json` has `error` and `traceback`, and `metrics.json.status` is not `ok`.
- Server failure: `run.json.groups[].status == "server_down"`, and the end of `servers/<key>/server.log` shows the startup error. Waiting for free cards is not a failure: when cards are occupied, the group is first set to `waiting_cards` and keeps waiting (by default this does not count toward retries and has no upper bound; `server.card_wait_limit` can set one).
- Missing metrics: when `metrics.json.status == "missing_metrics"`, `raw.missing_metrics` lists the missing items among TTFT/TPOT/out_tok_s/accept_length; first check whether the tool actually produced output under `raw/`.
- Whether MK took effect: `servers/<key>/dispatch.json` counts `Ascend MK dispatch=` routes. `host_*` fallback lines are recorded but do not prove MegaKernel served the request. A mega mode is treated as served only when the log contains a `replay_target_*` route and, for fused/stepwise draft, `replay_draft_decode` or `replay_draft_decode_step`. If that check fails, the point `metrics.json` / `quality.json` status becomes `mk_not_served`, so reports, tables, and `--resume` do not treat the result as a successful MegaKernel run.
