# Runbook

All commands are run under `benchmark/`.

## 1. Inspecting configuration and plan

```bash
./bench config show -c configs/runs/glm53_report_perf.yml
./bench plan       -c configs/runs/glm53_report_perf.yml
./bench run        -c configs/runs/glm53_report_perf.yml --dry-run
```

`config show` lists the source of each field at the end; `plan` expands points by server group; `--dry-run` only prints the external commands and does not start the server.

## 2. Server lifecycle

```bash
./bench serve modes -c configs/runs/glm53_report_perf.yml
./bench serve start sglang_spec -c configs/runs/glm53_report_perf.yml
./bench serve status -c configs/runs/glm53_report_perf.yml
./bench serve stop --run-dir results/<model>/serve/sglang_spec -c configs/runs/glm53_report_perf.yml
./bench wait --check -c configs/runs/glm53_report_perf.yml
```

`serve start` reuses `scripts/launch.sh`; it first cleans up leftover servers in this workspace and waits for free cards. `serve stop` returns only after HBM has actually been released. When cards are occupied by another job, `bench run` sets that group to `waiting_cards` and keeps waiting for cards: waiting for cards **does not consume** `server.start_retries` and is not treated as a failure; each card-wait window is `server.start_retry_wait` seconds, with no overall limit by default (`server.card_wait_limit: 0`; set a positive number and exceeding it records `server_down`). `bench run --resume` keeps the completed groups and discards interrupted, unfinished groups, avoiding duplicate or stuck `starting` entries in `run.json`. `bench wait` blocks when cards are occupied by other containers.

## 3. Running a run

```bash
# report performance run (both stacks in one run)
# The report configs enable Radix Cache and, for perf, shared-prefix warmup.
./bench run -c configs/runs/glm53_report_perf.yml

# full quality runs (client concurrency = matrix BS, collecting accuracy together with TTFT/TPOT/ITL/accept, see docs/artifacts.md)
./bench run -c configs/runs/glm53_sglang_quality_baseline.yml
./bench run -c configs/runs/glm53_report_quality.yml

# resume, run only matching points, keep the last server
./bench run -c configs/runs/glm53_report_perf.yml --resume
./bench run -c configs/runs/glm53_report_perf.yml --only isl1024
./bench run -c configs/runs/glm53_report_perf.yml --no-stop
```

The run directory is printed at the end of the command, in the form `results/GLM-5.3/20261207_101500_glm53_report_perf/`.

Performance measurement definition: `configs/runs/glm53_report_perf.yml` fixes `temperature: 0` and `top_k: 1` (greedy), and additionally passes `seed: 42` through `workload.extra_inputs` as a fallback; the prompt is fixed by `BENCH_SYNTHETIC_SEED`/`random_seed`. The report configs set `server.enable_radix_cache: true` so `launch.sh` keeps Radix Cache on, and the perf config sets `loadgen.ais_bench.shared_prefix: true` for the shared-prefix warmup used by the PR #4 tables. The stability of `accept_length` also depends on the number of requests per point: `requests` in the matrix defaults to 4, giving a standard error of the point mean of about 0.3; when more stable accept data is needed, raise `requests` for the corresponding entry (for example to 32).

## 4. Reporting

```bash
./bench report results/<model>/<run-dir>

# generate the performance comparison table (Markdown, per docs/perf-report-template.md)
./bench table results/<model>/<candidate-run> --baseline results/<model>/<baseline-run>
```

Generates:

- `summary.csv`: all perf points;
- `report.md`: perf table, baseline comparison, quality table, per-question pairing;
- `compare/perf_compare.csv`, `compare/quality_compare.csv`.

`bench table` outputs two sections: the performance table (TTFT/TPOT/ITL p50/ITL p99/out tok/s/accept) and the ITL distribution table (p50/p90/p99/max + Δ); when the `metrics.json` of a historical run lacks quantiles, it falls back to reading AISBench's `synthetic.csv`.

## 5. Comparing two quality results separately

```bash
./bench compare quality \
  --baseline results/<model>/<run>/quality/quality__sglang_spec__mtp5__ctx16384__bs1/quality.json \
  --candidate results/<model>/<run>/quality/quality__mega_spec_fused_draft__mtp5__ctx16384__bs1/quality.json
```

Outputs the per-question pairing, wins/losses/ties, and the exact McNemar p value.

## 6. Environment variables

The commonly used legacy variables are kept as the highest-priority overrides: `MODEL`, `SERVED_MODEL_NAME`, `STEPS`, `MEM`, `CONTEXT_LENGTH`, `HOST`, `PORT`, `RESULTS_ROOT` (the model segment is always appended: `<RESULTS_ROOT>/<model>`), `ASCEND_RT_VISIBLE_DEVICES`, `EXTRA_LAUNCH_ARGS`, `PYTHON`, `CANN_ENV`.

The report configs enable the PR #4 measurement protocol: `ENABLE_RADIX_CACHE=1` via `server.enable_radix_cache`, and for perf also `BENCH_SHARED_PREFIX=1` via `loadgen.ais_bench.shared_prefix`.

`MODEL` is required. `configs/defaults.yml` and `configs/models/glm-5.3.yml` set `model.path: ${MODEL}`, and `served_name` / `tokenizer` follow `model.path`. The repository ships no checkpoint path, so an unset `MODEL` fails the config load with `model.path is unresolved` instead of pointing at a directory that exists on only one machine:

```bash
export MODEL=/path/to/GLM-5.3-W4A8
./bench run -c configs/runs/glm53_report_perf.yml
```

General override: `BENCH__server__port=18334` (the double underscore indicates nesting).

`ais_bench` is invoked by the harness directly by name via `subprocess` (`loadgen.ais_bench.binary`, defaulting to `ais_bench`), **without going through a shell**, so when it is installed in `/usr/local/python3.12.15/bin` you must put it on `PATH`, otherwise you get `[Errno 2] No such file or directory: 'ais_bench'`; you can also write an absolute path for `binary` in the configuration.

## 7. Quality data

AISBench GSM8K requires both `test.jsonl` and `train.jsonl` in the directory. `configs/aisbench/quality_gsm8k_4shot.py` always reads `data/gsm8k`, and during evaluation `AIS_BENCH_DATASETS_CACHE` is pointed at the benchmark root directory:

```bash
mkdir -p data/gsm8k
cp /path/to/GSM8K.jsonl data/gsm8k/test.jsonl
: > data/gsm8k/train.jsonl
```

`data/` is already in `benchmark/.gitignore`.

On the performance side, AISBench's token-id synthetic data fixes `loadgen.ais_bench.seed=42` by default; `SeededSyntheticDataset`
seeds uniformly before generation. To change the seed, edit the run's
`loadgen.ais_bench.seed`, or set `BENCH_SYNTHETIC_SEED`.

The GSM8K that ships with AISBench only has 0-shot and 4-shot, not 5-shot.
`configs/aisbench/quality_gsm8k_4shot.py` is **AISBench's native default 4-shot** and is what
`quality.model_config` points at by default.
