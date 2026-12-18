# GLM-5.3 / GLM-5.2 NPU megakernel — test plan

The report is [glm53-megakernel-test-report.md](glm53-megakernel-test-report.md). This plan says
what runs, in which order, under which conditions, and what happens when a stage fails.

## 1. Stages

| # | Stage | Command (repository root) | Cards | Rough time | State written |
| --- | --- | --- | --- | --- | --- |
| 1 | Gate | `bash scripts/report/run_glm53_report.sh gate` | no | 10 min | `glm53_state/gate.json` |
| 2 | Operators | `bash scripts/report/run_glm53_report.sh operators` | yes | 10 min | `glm53_state/operators.json` |
| 3 | Server smoke | `bash scripts/report/run_glm53_report.sh e2e` | yes | 15 min | `glm53_state/e2e.json` |
| 4 | GSM8K accuracy, 24 points | `bash scripts/report/run_glm53_report.sh quality` | yes | about 6-8 h | `glm53_state/quality.json` |
| 5 | Performance, 72 points (MTP 3, 5 and 7) | `bash scripts/report/run_glm53_report.sh perf` | yes | about 4-7 h | `glm53_state/perf.json` |
| 6 | Fill | `bash scripts/report/run_glm53_report.sh fill` | no | seconds | rewrites the report |
| 7 | Commit | `bash scripts/report/run_glm53_report.sh commit` | no | seconds | commits the report, plan, runner and configurations |

`all` runs stages 1 to 6 in that order. Every stage records its exit code and a one-line summary
and never stops the following stages, so one failure still produces a report with the rest filled
and the failed cells marked. `commit` is separate so the report can be reviewed before it lands.

The host-contract test is not a stage of this runner. It needs no cards, runs next to the other
work, and writes `glm53_state/host_contract.json`; the fill step reads it into the device table.

The lint stage runs pylint from a venv that holds pylint only (`/tmp/glm53-lint-venv`, created on
first use; `LINT_VENV` and `LINT_PIP_INDEX` override the path and the package index, because
`pypi.org` is not reachable from the container). The CI lint job installs pylint and nothing else,
so it sees `import-error`, which it disables, and nothing else. Run next to the installed device
stack, astroid resolves `bladert` and reports 11 `no-name-in-module` errors for names it re-exports
at runtime (`bladert.graph.capture.UnsupportedNativeCapture` imports fine), which the job never
reports; in the venv the same tree rates 10.00/10 with no errors.

## 2. Order and why

1. The gate needs no card and no lock, so it runs first and catches a broken build before any card
   time is spent.
2. The operator cases are the cheapest device stage (minutes) and validate MK replay against SDK
   eager outputs.
3. The server smoke proves the plugin actually serves (`Ascend MK dispatch=` in the log) before the
   long runs.
4. GSM8K accuracy runs both stacks at MTP 3, 5 and 7 and BS 1, 2, 4 and 8: 24 points. It reports
   accuracy, accept length, the per-request TPOT p50 and p99, TTFT avg and decode throughput per
   user (TPS, prefill excluded), all measured in the same run.
5. Performance runs MTP 3, 5 and 7 at the same batch sizes and three fixed input/output lengths:
   72 points. It is the only source of TPOT and throughput; TTFT is not part of the
   fixed-length tables.
6. Fill reads the state and the run directories and rewrites the report tables.

## 3. Cards and the node lock

Stages 2 to 5 need all eight cards. On this node they must run under `npu-lock`:

```bash
# on the host; --start-at schedules the chain for the overnight window
sudo /usr/local/bin/npu-lock run --id l00586294 --name glm53-report \
  --start-at 23:00 --timeout 43200 \
  -- docker exec l30075062_mega_oss bash -lc \
  'cd /home/l00586294/mega_oss/sgl-npu-mega && SKIP_GREEN=1 bash scripts/report/run_glm53_report.sh operators e2e quality perf fill commit'
```

Several stage names may be given in order. With `SKIP_GREEN=1` the operators and e2e stages are
skipped when their last run exited 0, so a chain that repeats them after a daytime run pays for
them once. The long stages always run.

- In the daytime window (09:00-23:00 by the lock's clock) a run is capped at 2700 s. A megakernel
  server at BS 8 spends about 6 minutes capturing graphs with a warm static-tune cache, and about
  28 minutes (MTP 5) or 64 minutes (MTP 7) with a cold one, before it serves, so the accuracy and
  performance stages are scheduled after 23:00, where the cap does not apply.
- The harness waits for free cards itself; holding the lock is what makes them free.
- The lock's guard kills processes that outlive the lease. A stage that is cut off leaves a run
  directory with unfinished groups; rerun the stage, and `bench run --resume` keeps the groups that
  finished.

### Card time

The numbers below come from the two runs of 2026-12-16
(`benchmark/results/GLM-5.3/20261216_121159_glm53_report_quality` and
`20261216_202026_glm53_report_perf`).

- One server start serves one server group. `bench` groups the three input/output lengths of a
  (mode, steps, batch size) combination under one server, so a stage starts 24 servers for
  quality (2 modes x 3 step counts x 4 batch sizes) and 16 for performance (2 modes x 2 step
  counts x 4 batch sizes).
- A server takes about 2.5 min to load the model, and a group adds about 3 min of teardown and
  scheduling gap. SGLang captures its eight batch sizes in about 12 s, which does not matter.
- The megakernel capture is the cost that grows. Each batch size is captured twice, the ranks in
  parallel. At BS 8 the capture takes about 6 min with a warm static-tune cache, about 28 min
  with a cold cache at MTP 5 and about 64 min with a cold cache at MTP 7. The per-size cold
  numbers for MTP 5, BS 1 to 8, are 54, 76, 90, 94, 99, 122, 130 and 186 s per capture.
- GSM8K sends the 200 questions with concurrency equal to the batch size: the point itself takes
  about 15 min at BS 1, 8.3 min at BS 2, 5 min at BS 4 and 2.8 min at BS 8.
- Quality takes about 5.9 h with a warm cache and 8.2 h with a cold cache (2.9 h of capture).
  Performance (MTP 3, 5 and 7) takes about 4.5 h warm and 6.8 h cold (2.9 h of capture). The two
  stages come to about 10.4 h warm and 15.0 h cold. The gate, operator, smoke and host-contract
  stages add about 40 min, mostly card-free.

The megakernel at BS 8 with MTP 7 needs about 64 min of capture when the cache is cold, longer
than the 3600 s health wait the configurations used before, so both configurations now set
`server.load_timeout: 5400`. A 10 h overnight window (23:00-09:00) holds one stage even in the
cold case, so run quality in one window and performance in the next, or split them across
windows. Both matrices list BS 1, 2 and 4 before BS 8, so a window that runs out leaves the
small batches done and only the BS 8 groups to finish. A stage cut off by the guard is rerun with
`RESUME=1 bash scripts/report/run_glm53_report.sh quality perf`, which passes `--resume` to
`bench run` and keeps the groups that finished; `--only` selects a subset of the point ids when a
single configuration needs to be re-measured.

## 4. Configurations

Run artifacts are grouped per model: a run lands in
`benchmark/results/GLM-5.3/<timestamp>_<run-id>/`. The runner finds the newest directory whose name
ends in the run id under either the per-model root or the flat `benchmark/results/`, so runs from
before the per-model layout stay usable. The per-run reports the harness writes under
`benchmark/reports/<model>/` are a separate, detailed set; the report this plan produces is
`report/glm53-megakernel-test-report.md`, the overall one for the model.

The two run configurations hold exactly the report's rows, both stacks in one run:

- `benchmark/configs/runs/glm53_report_quality.yml`: quality suite, `npu_external`, modes
  `sglang_spec` and `mega_spec_fused_draft`, MTP 3, 5 and 7 at BS 1, 2, 4 and 8 (BS 1, 2, 4
  first, BS 8 last), ctx 16384, GSM8K 4-shot with `limit: 200`, the first 200 questions of the
  test split. 12 matrix entries, 24 points.
- `benchmark/configs/runs/glm53_report_perf.yml`: perf suite, `npu_external`, the same two modes
  at MTP 3, 5 and 7 and BS 1, 2, 4 and 8 at 1024/1024, 4096/2048 and
  16384/1024. 36 matrix entries, 72 points, 24 server groups. ctx is 262144 for BS 1, 2 and 4 and
  65536 for BS 8, which ran out of memory at 262144; the request and warmup counts are the ones
  the previous configuration used (4 requests at BS 1, 2 and 4; 8 requests and 8 warmup requests
  at BS 8). `isl` and `osl` are expanded as a cartesian product inside one matrix entry, so every
  input/output pair has its own entry. `sglang_spec` points run with
  `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1` and `mega_spec_fused_draft` points with
  `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0`, both the `scripts/launch.sh` defaults.

They are separate configurations because every matrix entry produces both a perf point and a
quality point, and because `--only` matches a substring of the point id and cannot separate `bs1`
from `bs16`.

Per-configuration memory is no longer part of the report's metric set: the memory table is gone and
the fill step does not read the server logs any more.

The state of the previous matrix was moved to `report/glm53_state/archive-2026-12-16/`. Its point
ids belong to the old tables, so it must not be reused. The state of the 2026-12-16 runs was moved
to `report/glm53_state/archive-2026-12-16b/` and the report tables were cleared when the package
was rebuilt; the tables stay empty until the new runs land.

`configs/runs/quick.yml` is not reused: it is perf-only, uses the internal load generator, runs a
single 1024/128 point at MTP 7 and has no quality suite. It stays useful as a preflight that both
stacks start and serve; it cannot produce the report's rows.

## 5. Failure handling

| Symptom | Where to look | Next step |
| --- | --- | --- |
| A point has no `metrics.json` or `quality.json` | `points/<id>/status.json`, `quality/<id>/run.log` | Fix the cause, rerun the stage; the run directory is reused with `--resume` |
| `run.json` group status is `server_down` | end of `servers/<key>/server.log` | Read the startup error; a declined configuration names its reason |
| `metrics.json.status` is `missing_metrics` | `raw.missing_metrics` | Check the tool output under `raw/` |
| Accuracy ran but MK served nothing | `servers/<key>/dispatch.json` is empty | The run measured the native path, not the megakernel; do not fill the table |
| A stage was killed by the lock | `glm53_state/logs/<stage>.log` | Rerun the stage in a longer window |
| `server_down` at BS 8 MTP 7 while `MK capture shape=` is still advancing | `servers/<key>/server.log` | The cold capture ran past `server.load_timeout`; check the timeout is 5400 s, or rerun with a warm cache |

## 6. What the fill step reads

| Table | Source |
| --- | --- |
| Header | `glm53_state/{gate,operators,e2e,quality,perf}.json` (`finished_at`), the package versions, `configs/models/glm-5.3.yml` for the checkpoint path. The code sha is the one the servers recorded in `servers/<key>/server.json`; with no quality or perf run recorded nothing is printed in its place |
| Gate | `glm53_state/gate.json` (exit code and parsed summary per check) |
| Device | `glm53_state/operators.json`, `glm53_state/e2e.json`, `glm53_state/host_contract.json` |
| GSM8K accuracy, one table per MTP | `<run>/quality/<point-id>/quality.json`: `metrics.accuracy` with `metrics.correct` and `metrics.total`, `performance.accept_length.avg`, `performance.decode_tpot_ms.p50` and `.p99`, `performance.ttft_ms.avg`, `performance.decode_tok_s_user.p50`, and `samples` for the paired McNemar p |
| Performance, one table per MTP | `<run>/points/<point-id>/metrics.json`: `accept_length.avg`, `ttft_ms.avg`, `decode_tpot_ms.avg` and `decode_tok_s_user.avg` (Decode TPS = 1000 / TPOT avg, prefill excluded). `out_tok_s.avg` remains the prefill-inclusive batch throughput |

Memory is not reported any more, so no table reads `servers/<key>/server.log`.
