# Runbook

All commands are run under `benchmark/`.

## 1. Inspecting configuration and plan

```bash
./bench config show -c configs/runs/sglang_perf_mtp5.yml
./bench plan       -c configs/runs/sglang_perf_mtp5.yml
./bench plan       -c configs/runs/mega_perf_mtp5.yml
./bench run        -c configs/runs/sglang_perf_mtp5.yml --dry-run
```

`config show` lists the source of each field at the end; `plan` expands points by server group; `--dry-run` only prints the external commands and does not start the server.

## 2. Server lifecycle

```bash
./bench serve modes -c configs/runs/smoke.yml
./bench serve start sglang_spec -c configs/runs/smoke.yml
./bench serve status -c configs/runs/smoke.yml
./bench serve stop --run-dir results/serve/sglang_spec -c configs/runs/smoke.yml
./bench wait --check -c configs/runs/smoke.yml
```

`serve start` reuses `scripts/launch.sh`; it first cleans up leftover servers in this workspace and waits for free cards. `serve stop` returns only after HBM has actually been released. When cards are occupied by another job, `bench run` sets that group to `waiting_cards` and keeps waiting for cards: waiting for cards **does not consume** `server.start_retries` and is not treated as a failure; each card-wait window is `server.start_retry_wait` seconds, with no overall limit by default (`server.card_wait_limit: 0`; set a positive number and exceeding it records `server_down`). `bench run --resume` keeps the completed groups and discards interrupted, unfinished groups, avoiding duplicate or stuck `starting` entries in `run.json`. `bench wait` blocks when cards are occupied by other containers.

## 3. Running a run

```bash
# main performance runs (one per stack)
./bench run -c configs/runs/sglang_perf_mtp5.yml
./bench run -c configs/runs/mega_perf_mtp5.yml

# full quality runs (run separately; client concurrency = matrix BS, collecting accuracy together with TTFT/TPOT/ITL/accept, see docs/artifacts.md)
./bench run -c configs/runs/sglang_quality_gsm8k_mtp5.yml
./bench run -c configs/runs/mega_quality_gsm8k_mtp5.yml

# override the tool
./bench run -c configs/runs/sglang_perf_mtp5.yml --loadgen aiperf

# resume, run only matching points, keep the last server
./bench run -c configs/runs/sglang_perf_mtp5.yml --resume
./bench run -c configs/runs/sglang_perf_mtp5.yml --only isl1024
./bench run -c configs/runs/sglang_perf_mtp5.yml --no-stop
```

The run directory is printed at the end of the command, in the form `results/20261207_101500_sglang_perf_mtp5/`.

Performance measurement definition: `configs/runs/*_perf_*.yml` fixes `temperature: 0` and `top_k: 1` (greedy), and additionally passes `seed: 42` through `workload.extra_inputs` as a fallback; the prompt is fixed by `BENCH_SYNTHETIC_SEED`/`random_seed`. The stability of `accept_length` also depends on the number of requests per point: `requests` in the matrix defaults to 4, giving a standard error of the point mean of about 0.3; when more stable accept data is needed, raise `requests` for the corresponding entry (for example to 32). The reproducibility check uses `configs/runs/accept_stability.yml`: run the same point twice and compare the per-request accept and `input_tokens`.

## 4. Reporting

```bash
./bench report results/<run-dir>

# generate the performance comparison table (Markdown, per docs/perf-report-template.md)
./bench table results/<candidate-run> --baseline results/<baseline-run>
```

Generates:

- `summary.csv`: all perf points;
- `report.md`: perf table, baseline comparison, quality table, per-question pairing;
- `compare/perf_compare.csv`, `compare/quality_compare.csv`.

`bench table` outputs two sections: the performance table (TTFT/TPOT/ITL p50/ITL p99/out tok/s/accept) and the ITL distribution table (p50/p90/p99/max + `ITL/token` + Δ); when the `metrics.json` of a historical run lacks quantiles, it falls back to reading AISBench's `synthetic.csv`.

## 5. Comparing two quality results separately

```bash
./bench compare quality \
  --baseline results/<run>/quality/quality__sglang_spec__mtp5__ctx262144__bs1/quality.json \
  --candidate results/<run>/quality/quality__mega_spec_fused_draft__mtp5__ctx262144__bs1/quality.json
```

Outputs the per-question pairing, wins/losses/ties, and the exact McNemar p value.

## 6. Environment variables

The commonly used legacy variables are kept as the highest-priority overrides: `MODEL`, `SERVED_MODEL_NAME`, `STEPS`, `MEM`, `CONTEXT_LENGTH`, `HOST`, `PORT`, `RESULTS_ROOT`, `ASCEND_RT_VISIBLE_DEVICES`, `EXTRA_LAUNCH_ARGS`.

General override: `BENCH__server__port=18334` (the double underscore indicates nesting).

`aiperf` / `ais_bench` are invoked by the harness directly by name via `subprocess` (`loadgen.aiperf.binary` / `loadgen.ais_bench.binary`, defaulting to `aiperf` / `ais_bench`), **without going through a shell**, so when they are installed in `/usr/local/python3.12.15/bin` you must put it on `PATH`, otherwise you get `[Errno 2] No such file or directory: 'aiperf'`; you can also write an absolute path for `binary` in the configuration.

## 7. Quality data

AISBench GSM8K requires both `test.jsonl` and `train.jsonl` in the directory. `configs/aisbench/quality_gsm8k_4shot.py`
(as well as `quality_gsm8k.py`, which uses the legacy measurement definition) always reads `data/gsm8k`, and during evaluation `AIS_BENCH_DATASETS_CACHE` is pointed at the benchmark root directory:

```bash
mkdir -p data/gsm8k
cp /path/to/GSM8K.jsonl data/gsm8k/test.jsonl
: > data/gsm8k/train.jsonl
```

`data/` is already in `benchmark/.gitignore`.

On the performance side, AISBench's token-id synthetic data fixes `loadgen.ais_bench.seed=42` by default; `SeededSyntheticDataset`
seeds uniformly before generation. To change the seed, edit the run's
`loadgen.ais_bench.seed`, or set `BENCH_SYNTHETIC_SEED`.

The GSM8K that ships with AISBench only has 0-shot and 4-shot, not 5-shot. By default
`configs/aisbench/quality_gsm8k_4shot.py` is **AISBench's native default 4-shot**;
only when you need to align with the historical aiperf `QUALITY_N_SHOTS=0` do you change `quality.model_config` to
`configs/aisbench/quality_gsm8k.py`, and re-run both baseline and candidate.
