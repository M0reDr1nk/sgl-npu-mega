# Performance report template

From now on, performance data is to be output according to this template. The tables can be generated directly by command; do not copy them by hand:

```bash
# single run
./bench table results/<model>/<run-dir>

# two stacks / two versions compared (baseline on the left, candidate on the right)
./bench table results/<model>/<candidate-run> --baseline results/<model>/<baseline-run>

# only one of the tables
./bench table results/<model>/<candidate-run> --baseline results/<model>/<baseline-run> --perf-only
./bench table results/<model>/<candidate-run> --baseline results/<model>/<baseline-run> --itl-only
```

## 1. Report header (required)

State the measurement definition clearly; if any item is missing, the conclusions cannot be reproduced:

```markdown
- Date:
- run: `<baseline-run-dir>` / `<candidate-run-dir>`
- Tool: AISBench `<version>` (`npu_external`)
- Model / shape: GLM-5.3, MTP=<n>, ctx=<n>, mem=<n>
- Sampling: greedy (temperature=0, top_k=1), prompt seed=42
- Cache / warmup: Radix Cache on (`ENABLE_RADIX_CACHE=1`), shared-prefix prefill warmup for perf
- Requests per point: 4 (if a more stable accept/tail latency is needed, state what it was raised to)
- Quality measurement definition (if applicable): GSM8K 4-shot, limit=<n>, client concurrency=BS (when bs>1, TTFT/TPOT/TPS are concurrency-scenario values); the quality table reports TTFT, TPOT and Decode TPS (median per-user decode tokens/s, prefill excluded) by default
```

## 2. Performance table

Generated from the `### Performance` section of `./bench table`; the columns are fixed as:

```markdown
| BS | ISL/OSL | TTFT <base> | TPOT <base> | ITL p50 <base> | ITL p99 <base> | out tok/s <base> | accept <base> | TTFT <cand> | TPOT <cand> | ITL p50 <cand> | ITL p99 <cand> | out tok/s <cand> | accept <cand> |
```

Units: TTFT/TPOT/ITL in ms, throughput in tok/s. `ITL` is the **chunk-level** interval (once per verify step), not per token. TPOT is `decode_tpot_ms.avg`; the report tables print TTFT, TPOT and Decode TPS (`decode_tok_s_user.avg = 1000 / decode_tpot_ms.avg`, prefill excluded) by default (quality tables print TPOT p50/p99 alongside TTFT and Decode TPS).

The table is expanded according to `plan.json` in the run directory: for points that are in the plan but were not run this time, write **`pending`** in all metric columns; for points that have results but whose `status` is not `ok` (such as `server_down`, `missing_metrics`), write **`failed`**. That way a partially completed run can be pasted directly into the report without manually adding rows.

## 3. ITL distribution table

Generated from the `### ITL distribution (chunk level)` section:

```markdown
| BS | ISL/OSL | p50 <base> | p90 <base> | p99 <base> | max <base> | p50 <cand> | p90 <cand> | p99 <cand> | max <cand> | Δp50 | Δp99 |
```

## 4. How to write conclusions (fixed set)

1. Compare only points with the **same BS and same OSL**; accept length is not comparable across OSL (1K and 4K differ by about 0.8).
2. Draw latency conclusions from **p50/p99**, not avg: the ITL avg for bs2 with long ISL is pulled up by 5–11 s preemption stalls.
3. 4 requests per point by default, with a standard error of the point mean of about 0.1–0.3; a TTFT/TPOT/throughput difference of <2% counts as on par, and an accept difference of <0.3 warrants no cross-stack conclusion.
4. Read accept length together with ITL: `ITL / accept ≈ TPOT`; if the three do not line up, the measurement definitions are being mixed.
5. Put quality data in its own section, stating the number of shots, limit, and evaluator version, and do not mix it with the historical 0-shot results.

## 5. Data persistence conventions

Per-point raw data (`points/`, `servers/`, `raw/`) stays only in the local `benchmark/results/<model>/` and must not be committed to the repo; `benchmark/reports/<model>/` holds only Markdown reports and the necessary summary tables.

## 6. Optional: capacity/stability appendix tables

- capacity points: list only `ctx`, `bs`, whether it succeeded, and the key lines of `server.log` on failure;
- Stability reproduction: use `./bench table` to compare two runs of the same configuration; the per-request accept and `input_tokens` should be exactly identical.
