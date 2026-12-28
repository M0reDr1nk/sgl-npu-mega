# Benchmark

Performance, speculative accept length, and dataset quality testing. The entry point is `bench`:

The checkpoint directory comes from the `MODEL` environment variable; the configs read it as `${MODEL}` and the load fails if it is unset. The report configs enable Radix Cache (`server.enable_radix_cache: true`); the perf report config also enables shared-prefix warmup.

```bash
cd benchmark
export MODEL=/path/to/GLM-5.3-W4A8
./bench plan -c configs/runs/glm53_report_perf.yml
./bench run  -c configs/runs/glm53_report_perf.yml --dry-run
./bench run  -c configs/runs/glm53_report_perf.yml
./bench report results/<model>/<run-dir>
```

## Dataset preparation

Performance points use AISBench's synthetic token-id dataset and need no dataset files. The GSM8K quality suite reads `data/gsm8k` under this directory (`configs/aisbench/quality_gsm8k_4shot.py`, with `AIS_BENCH_DATASETS_CACHE` pointed at the benchmark root). Neither this harness nor AISBench downloads the dataset automatically, and `data/` is gitignored, so prepare it on every fresh checkout:

```bash
mkdir -p data/gsm8k
cp /path/to/gsm8k/test.jsonl data/gsm8k/test.jsonl
: > data/gsm8k/train.jsonl
```

Both `test.jsonl` and `train.jsonl` must exist (see `docs/runbook.md` §7 for details).

## Design overview

The goal is "one configuration describes model × stack × workload × scenario, and one orchestration produces comparable `metrics.json` files and reports". Differences between models, engines, load generators, and evaluators live in configuration or in separate modules; orchestration, lifecycle, metrics, and reporting have only one implementation.

**Layers**

| Directory | Responsibility | What does not belong here |
| --- | --- | --- |
| `configs/` | Model, stack, workload, and run combinations; AISBench Python configuration | Business logic |
| `benchlib/` | Config merging, planning, execution, metrics, reporting, CLI | Model paths, GSM8K defaults |
| `docs/` | Design, manuals, artifact contracts | Auto-generated results |
| `reports/` | Human-written conclusions, grouped per model (`<model>/<date>-<name>.md`) | Raw logs |
| `results/` | Machine artifacts, grouped per model (`<model>/<timestamp>_<run-id>/`, gitignored) | Source code |

**Four extension points**

- `benchlib/loadgen/`: load generator (`ais_bench`);
- `benchlib/evaluators/`: dataset evaluation (`ais_bench`);
- `benchlib/stacks/`: inference stacks (`sglang.py` wraps `scripts/launch.sh`);
- `benchlib/suites/`: test scenarios (`perf.py`, `quality.py`; capacity is expanded by the plan).

**Tool assignment**

| Scenario | Default tool | scope |
| --- | --- | --- |
| NPU external performance | `ais_bench` | `npu_external` |
| Dataset quality | `ais_bench` | Same as perf |
| Spec accept length | AISBench details + external `SGLangAPIChat` | Same as perf |

`run.perf_scope` selects the reporting scope (`npu_external` by default); `--loadgen` can override the load generator. AISBench's native `--spec-decode` only recognizes vLLM Counters, and this project does not modify upstream: `SGLangAPIChat` keeps `sglext.spec_tokens_details` in a sidecar, and after the run aggregates them weighted by verify/proposed into `accept_length` / `accept_rate`.

**Configuration layers** (later loads override earlier ones; `bench config show` prints the source of each field)

```text
defaults.yml < models/<model>.yml < stacks/<stack>.yml
             < workloads/<workload>.yml < runs/<run>.yml < env vars
```

Model-specific settings (paths, MTP/ctx/mem defaults, quality defaults, capacity table) appear only in configuration; stack-specific settings only in `stacks/sglang.py`; tool-specific settings only in the corresponding loadgen/evaluator file.

**Plan and artifacts**

- Group identity = `mode + steps + context_length + mem + concurrency + graph_bs`; the server is started only once per group;
- perf points are expanded by `isl × osl`, quality runs once per group; points where `isl + osl + context_reserve > context_length` are skipped;
- A single point failure writes `status.json`; if the server cannot start, the whole group is recorded as `server_down`; when NPU cards are occupied, the group is set to `waiting_cards` and waits, without consuming retries;
- Artifacts live in `results/<model>/<run-dir>/`; the metrics contract is in `docs/artifacts.md`.

**Scope**

Covers AISBench performance and GSM8K quality, SGLang spec accept length, and capacity expansion. It does not cover AgentX real-trajectory migration or the L2 greedy per-token/logprob numerical gate; quality cannot replace the latter.

## Documentation

- Command manual: `docs/runbook.md`
- Artifact contract: `docs/artifacts.md`
- Performance report template: `docs/perf-report-template.md` (`./bench table` generates the tables directly)
