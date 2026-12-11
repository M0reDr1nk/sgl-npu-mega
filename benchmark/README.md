# Benchmark

Performance, speculative accept length, and dataset quality testing. The entry point is `bench`:

```bash
cd benchmark
./bench plan -c configs/runs/sglang_perf_mtp5.yml
./bench plan -c configs/runs/mega_perf_mtp5.yml
./bench run  -c configs/runs/sglang_perf_mtp5.yml --dry-run
./bench run  -c configs/runs/sglang_perf_mtp5.yml
./bench report results/<run-dir>
```

## Design overview

The goal is "one configuration describes model × stack × workload × scenario, and one orchestration produces comparable `metrics.json` files and reports". Differences between models, engines, load generators, and evaluators live in configuration or in separate modules; orchestration, lifecycle, metrics, and reporting have only one implementation.

**Layers**

| Directory | Responsibility | What does not belong here |
| --- | --- | --- |
| `configs/` | Model, stack, workload, and run combinations; AISBench Python configuration | Business logic |
| `benchlib/` | Config merging, planning, execution, metrics, reporting, CLI | Model paths, GSM8K defaults |
| `experiments/` | One-off validation scripts | Code the main flow depends on |
| `docs/` | Design, manuals, artifact contracts | Auto-generated results |
| `reports/` | Human-written conclusions | Raw logs |
| `results/` | Machine artifacts (gitignored) | Source code |

**Four extension points**

- `benchlib/loadgen/`: load generators (`aiperf` / `ais_bench` / `openai`, `evalscope` reserved);
- `benchlib/evaluators/`: dataset evaluation (`ais_bench`, `evalscope` reserved);
- `benchlib/stacks/`: inference stacks (`sglang.py` wraps `scripts/launch.sh`);
- `benchlib/suites/`: test scenarios (`perf.py`, `quality.py`; capacity is expanded by the plan).

**Tool assignment**

| Scenario | Default tool | scope |
| --- | --- | --- |
| Internal performance regression | `aiperf` | `internal` |
| NPU external performance | `ais_bench` | `npu_external` |
| Dataset quality | `ais_bench` | Same as perf |
| Spec accept length | AISBench details + external `SGLangAPIChat` | Same as perf |

`run.perf_scope` determines the default loadgen (`internal` → `aiperf`, `npu_external` → `ais_bench`); `--loadgen` can override it. AISBench's native `--spec-decode` only recognizes vLLM Counters, and this project does not modify upstream: `SGLangAPIChat` keeps `sglext.spec_tokens_details` in a sidecar, and after the run aggregates them weighted by verify/proposed into `accept_length` / `accept_rate`.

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
- Artifacts live in `results/<run-dir>/`; the metrics contract is in `docs/artifacts.md`.

**Scope**

Covers aiperf internal performance, AISBench external performance and GSM8K quality, SGLang spec accept length, and capacity expansion. It does not cover AgentX real-trajectory migration or the L2 greedy per-token/logprob numerical gate; quality cannot replace the latter.

## Documentation

- Command manual: `docs/runbook.md`
- Artifact contract: `docs/artifacts.md`
- Performance report template: `docs/perf-report-template.md` (`./bench table` generates the tables directly)
- One-off validation scripts: `experiments/`
