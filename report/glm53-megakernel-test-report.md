# GLM-5.3 NPU megakernel — test report

The tables are filled by `scripts/report/fill_glm53_report.py` from the state that
`scripts/report/run_glm53_report.sh` writes under `report/glm53_state/`. An empty cell means the
point has not run; `pending` means the run exists but the point has no result; `failed` means the
point ran and did not produce metrics. The plan is in
[glm53-megakernel-test-plan.md](glm53-megakernel-test-plan.md).

<!-- BEGIN:header -->

- Date: 2026-12-18 (UTC)
- Hardware / stack: Ascend950DT x 8; `sglang 0.0.0.dev23728+g5c288ead9.d20261214`, `bladert 0.3.2.dev20261218`, `sgl-npu-mega 0.3.2` (the gate, device, accuracy and `sglang_spec` performance runs of this revision)
- Model: GLM-5.3 W4A8 (modelslim), KV cache fp8_e4m3, page size 128
- Sampling / cache: greedy (temperature=0, top_k=1), prompt seed=42, Radix Cache enabled (`ENABLE_RADIX_CACHE=1`), shared-prefix prefill cache warm-up (`BENCH_SHARED_PREFIX=1`) for pure-decode perf
- `sglang_spec` columns: runs with `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1`

<!-- END:header -->

## 1. Gate without cards (what CI runs)

<!-- BEGIN:gate -->

| Check | Command | Result |
| --- | --- | --- |
| Wheel build, install and clean-environment validation | `bash scripts/ci/ci.sh build` | pass (wheel sgl_npu_mega-0.3.2-cp312-cp312-linux_aarch64.whl) |
| CPU unit gate (`tests/unit` + `benchmark/benchlib/tests`) | `python3 scripts/ci/unit_tests.py` | tests/unit: 321 passed, 197 subtests passed; benchlib/tests: 36 passed |
| Lint, errors only | `pylint --rcfile=.pylintrc --disable=all --enable=E --disable=import-error sgl_npu_mega scripts/ci/unit_tests.py scripts/ci/scope.py tests/e2e` | 0 errors (pylint 4.2.0) |

<!-- END:gate -->

## 2. Device cases

<!-- BEGIN:device -->

| Case | Command | Result |
| --- | --- | --- |
| Native operators, all five `test_native_*.py`: MK replay against SDK eager outputs, committed again after the inputs change | `bash scripts/ci/ci.sh operators` | Ran 8 tests in 422.869s: OK |
| Server smoke: one completion and `Ascend MK dispatch=` in the log | `MODEL=<ckpt> python3 -m pytest tests/e2e/test_glm53_server.py -v` | 1 passed |
| Host contract, strict: the plugin surface and the host modules that carry the NPU hooks | `SGLANG_NPU_MEGA_HOST_CONTRACT=1 python3 -m pytest tests/unit/test_sglang_contract.py -v` | 14 passed, 4 subtests passed |

<!-- END:device -->

## 3. GSM8K accuracy

GSM8K 4-shot, the first 200 questions of the test split, greedy, Radix Cache enabled (`ENABLE_RADIX_CACHE=1`), client concurrency equal to the BS
column. `./bench run -c configs/runs/glm53_report_quality.yml`; the paired McNemar p comes from the
samples of the two runs. One table per MTP step count, one row per batch size. Accuracy is a
percentage, accept length is the mean number of tokens accepted per verify step, Steady TPOT (`itl_p50 / accept_length`, ms)
and Steady TPS (`1000 / Steady TPOT`) measure prefill-free pure decode speed immune to new-question prefill interleaving,
TPOT p50 and p99 are the per-request decode time per token in ms, TTFT is the mean time to first token in ms, and
Decode TPS is the median per-request decode throughput (`Decode TPS ≈ 1000 / TPOT`), all from the same run.
The `sglang_spec` columns come from runs with `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1`.

### MTP 3

<!-- BEGIN:quality-mtp3 -->

| BS | Accuracy `sglang_spec` | Accuracy `mega_spec_fused_draft` | McNemar p | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` | TPOT p50 ms `sglang_spec` | TPOT p50 ms `mega_spec_fused_draft` | TPOT p99 ms `sglang_spec` | TPOT p99 ms `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 99.00 (198/200) | 99.50 (199/200) | 1 | 3.46 | 3.48 | 8.04 | 5.73 | 124.4 | 174.5 | 8.08 | 5.77 | 9.18 | 6.59 | 389.84 | 394.03 | 123.8 | 173.4 |
| 2 | 99.00 (198/200) | 99.50 (199/200) | 1 | 3.46 | 3.48 | 9.03 | 6.71 | 110.7 | 149.1 | 10.74 | 8.51 | 14.85 | 11.54 | 427.28 | 414.98 | 93.1 | 117.6 |
| 4 | 99.00 (198/200) | 99.50 (199/200) | 1 | 3.46 | 3.48 | 10.08 | 7.77 | 99.3 | 128.7 | 14.86 | 12.65 | 19.81 | 16.86 | 480.88 | 487.67 | 67.3 | 79.0 |
| 8 | 99.00 (198/200) | 98.50 (197/200) | 1 | 3.46 | 3.46 | 11.46 | 9.83 | 87.2 | 101.8 | 23.10 | 20.73 | 31.74 | 28.95 | 571.18 | 507.91 | 43.3 | 48.2 |

<!-- END:quality-mtp3 -->

### MTP 5

<!-- BEGIN:quality-mtp5 -->

| BS | Accuracy `sglang_spec` | Accuracy `mega_spec_fused_draft` | McNemar p | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` | TPOT p50 ms `sglang_spec` | TPOT p50 ms `mega_spec_fused_draft` | TPOT p99 ms `sglang_spec` | TPOT p99 ms `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 99.00 (198/200) | 99.50 (199/200) | 1 | 4.40 | 4.43 | 6.79 | 4.81 | 147.4 | 207.9 | 6.81 | 4.86 | 8.23 | 5.98 | 392.67 | 402.11 | 146.9 | 205.9 |
| 2 | 99.00 (198/200) | 99.50 (199/200) | 1 | 4.40 | 4.43 | 7.77 | 5.48 | 128.8 | 182.6 | 9.25 | 7.28 | 12.79 | 10.56 | 443.20 | 438.29 | 108.1 | 137.4 |
| 4 | 99.00 (198/200) | 98.50 (197/200) | 1 | 4.40 | 4.38 | 8.79 | 7.46 | 113.8 | 134.1 | 13.52 | 12.49 | 19.93 | 18.48 | 474.88 | 500.05 | 74.0 | 80.0 |
| 8 | 99.00 (198/200) | 98.50 (197/200) | 1 | 4.41 | 4.39 | 10.72 | 9.46 | 93.3 | 105.7 | 21.72 | 20.21 | 32.31 | 29.04 | 572.84 | 546.64 | 46.0 | 49.5 |

<!-- END:quality-mtp5 -->

### MTP 7

<!-- BEGIN:quality-mtp7 -->

| BS | Accuracy `sglang_spec` | Accuracy `mega_spec_fused_draft` | McNemar p | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` | TPOT p50 ms `sglang_spec` | TPOT p50 ms `mega_spec_fused_draft` | TPOT p99 ms `sglang_spec` | TPOT p99 ms `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 99.00 (198/200) | 99.50 (199/200) | 1 | 4.92 | 4.94 | 6.55 | 4.74 | 152.7 | 210.9 | 6.49 | 4.76 | 8.64 | 6.20 | 389.94 | 396.68 | 154.0 | 209.9 |
| 2 | 99.00 (198/200) | 99.50 (199/200) | 1 | 4.92 | 4.94 | 7.68 | 5.83 | 130.2 | 171.6 | 9.26 | 7.57 | 12.82 | 11.24 | 477.27 | 429.64 | 108.0 | 132.1 |
| 4 | 99.00 (198/200) | 98.50 (197/200) | 1 | 4.92 | 4.91 | 8.62 | 7.25 | 116.0 | 137.9 | 13.32 | 11.88 | 20.08 | 18.36 | 517.73 | 477.98 | 75.1 | 84.2 |
| 8 | 99.00 (198/200) | 98.50 (197/200) | 1 | 4.93 | 4.92 | 10.56 | 9.40 | 94.7 | 106.4 | 21.07 | 20.27 | 33.69 | 31.63 | 595.69 | 567.84 | 47.5 | 49.3 |

<!-- END:quality-mtp7 -->

## 4. Performance

`ENABLE_RADIX_CACHE=1 BENCH_SHARED_PREFIX=1 ./bench run -c configs/runs/glm53_report_perf.yml`
(shared-prefix Radix Cache warmed before each point so prefill KV hits >99% and decode runs 100% live).
The `sglang_spec` baseline runs with `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1` (the `scripts/launch.sh`
default for the SGLang paths); `mega_spec_fused_draft` runs with `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0`
(the default for the MK paths, whose persistent capture path cannot overlap a plan stream).
One table per MTP step count; the rows are batch size by input/output length. `TPOT ms` and `Decode TPS`
are raw per-request decode latency/throughput; `Steady TPOT ms` (`itl_p50 / baseline_accept_length`) and
`Steady TPS` (`1000 / Steady TPOT`) normalize both stacks to the baseline (`sglang_spec`) accept length
to remove random-token branching variance on synthetic prompts and isolate pure per-step decode speedup.

### MTP 3

<!-- BEGIN:perf-mtp3 -->

| BS | ISL/OSL | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TPOT ms `sglang_spec` | TPOT ms `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024/1024 | 2.87 | 2.80 | 9.80 | 7.50 | 9.78 | 7.17 | 102.0 | 133.3 | 102.2 | 139.4 |
| 1 | 4096/2048 | 3.30 | 3.23 | 8.60 | 6.60 | 8.60 | 6.48 | 116.3 | 151.5 | 116.3 | 154.3 |
| 1 | 16384/1024 | 2.79 | 2.84 | 10.30 | 7.60 | 10.23 | 7.72 | 97.1 | 131.6 | 97.8 | 129.6 |
| 2 | 1024/1024 | 2.87 | 2.80 | 10.70 | 8.70 | 10.55 | 8.29 | 93.5 | 114.9 | 94.8 | 120.7 |
| 2 | 4096/2048 | 3.30 | 3.23 | 9.30 | 7.70 | 9.21 | 7.36 | 107.5 | 129.9 | 108.6 | 135.9 |
| 2 | 16384/1024 | 2.79 | 2.84 | 10.90 | 8.50 | 10.87 | 8.58 | 91.7 | 117.6 | 92.0 | 116.6 |
| 4 | 1024/1024 | 2.87 | 2.80 | 11.60 | 9.60 | 11.56 | 9.30 | 86.2 | 104.2 | 86.5 | 107.6 |
| 4 | 4096/2048 | 3.30 | 3.23 | 10.10 | 8.40 | 10.15 | 8.27 | 99.0 | 119.0 | 98.6 | 120.9 |
| 4 | 16384/1024 | 2.79 | 2.84 | 11.90 | 9.50 | 11.95 | 9.73 | 84.0 | 105.3 | 83.7 | 102.8 |
| 8 | 1024/1024 | 2.87 | 2.85 | 13.10 | 11.60 | 13.19 | 11.62 | 76.3 | 86.2 | 75.8 | 86.0 |
| 8 | 4096/2048 | 3.10 | 3.10 | 12.10 | 10.90 | 12.33 | 11.04 | 82.6 | 91.7 | 81.1 | 90.6 |
| 8 | 16384/1024 | 2.94 | 2.89 | 12.70 | 11.30 | 12.80 | 11.37 | 78.7 | 88.5 | 78.1 | 87.9 |

<!-- END:perf-mtp3 -->

### MTP 5

<!-- BEGIN:perf-mtp5 -->

| BS | ISL/OSL | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TPOT ms `sglang_spec` | TPOT ms `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024/1024 | 3.33 | 3.19 | 9.10 | 6.90 | 9.04 | 6.49 | 109.9 | 144.9 | 110.6 | 154.2 |
| 1 | 4096/2048 | 4.24 | 4.09 | 7.20 | 5.60 | 7.17 | 5.43 | 138.9 | 178.6 | 139.4 | 184.3 |
| 1 | 16384/1024 | 3.24 | 3.28 | 9.40 | 7.00 | 9.43 | 7.05 | 106.4 | 142.9 | 106.1 | 141.9 |
| 2 | 1024/1024 | 3.33 | 3.19 | 10.00 | 8.00 | 9.82 | 7.36 | 100.0 | 125.0 | 101.8 | 135.9 |
| 2 | 4096/2048 | 4.24 | 4.09 | 7.90 | 6.40 | 7.79 | 6.04 | 126.6 | 156.2 | 128.4 | 165.5 |
| 2 | 16384/1024 | 3.24 | 3.28 | 10.30 | 7.90 | 10.17 | 7.88 | 97.1 | 126.6 | 98.3 | 126.9 |
| 4 | 1024/1024 | 3.33 | 3.13 | 11.00 | 10.30 | 11.02 | 9.61 | 90.9 | 97.1 | 90.7 | 104.1 |
| 4 | 4096/2048 | 4.24 | 3.95 | 8.70 | 7.90 | 8.80 | 7.53 | 114.9 | 126.6 | 113.6 | 132.9 |
| 4 | 16384/1024 | 3.24 | 3.44 | 11.30 | 9.20 | 11.44 | 9.80 | 88.5 | 108.7 | 87.4 | 102.1 |
| 8 | 1024/1024 | 3.30 | 3.32 | 13.40 | 11.60 | 13.53 | 11.56 | 74.6 | 86.2 | 73.9 | 86.5 |
| 8 | 4096/2048 | 3.78 | 3.81 | 11.90 | 10.50 | 12.19 | 10.79 | 84.0 | 95.2 | 82.0 | 92.7 |
| 8 | 16384/1024 | 3.47 | 3.62 | 12.90 | 10.90 | 12.94 | 11.53 | 77.5 | 91.7 | 77.3 | 86.7 |

<!-- END:perf-mtp5 -->

### MTP 7

<!-- BEGIN:perf-mtp7 -->

| BS | ISL/OSL | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TPOT ms `sglang_spec` | TPOT ms `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024/1024 | 3.54 | 3.33 | 9.20 | 7.20 | 9.12 | 6.67 | 108.7 | 138.9 | 109.6 | 150.0 |
| 1 | 4096/2048 | 4.90 | 4.63 | 6.60 | 5.40 | 6.63 | 5.06 | 151.5 | 185.2 | 150.8 | 197.6 |
| 1 | 16384/1024 | 3.39 | 3.52 | 9.60 | 7.10 | 9.62 | 7.35 | 104.2 | 140.8 | 103.9 | 136.1 |
| 2 | 1024/1024 | 3.54 | 3.33 | 10.20 | 8.90 | 10.00 | 8.14 | 98.0 | 112.4 | 100.0 | 122.9 |
| 2 | 4096/2048 | 4.90 | 4.63 | 7.30 | 6.40 | 7.27 | 5.92 | 137.0 | 156.2 | 137.6 | 168.9 |
| 2 | 16384/1024 | 3.39 | 3.52 | 10.50 | 8.30 | 10.48 | 8.56 | 95.2 | 120.5 | 95.4 | 116.8 |
| 4 | 1024/1024 | 3.54 | 3.28 | 11.10 | 10.60 | 11.13 | 9.86 | 90.1 | 94.3 | 89.9 | 101.4 |
| 4 | 4096/2048 | 4.90 | 4.46 | 8.10 | 7.70 | 8.16 | 7.20 | 123.5 | 129.9 | 122.5 | 138.8 |
| 4 | 16384/1024 | 3.39 | 3.71 | 11.70 | 9.40 | 11.72 | 10.24 | 85.5 | 106.4 | 85.3 | 97.6 |
| 8 | 1024/1024 | 3.53 | 3.54 | 13.70 | 12.30 | 13.83 | 12.38 | 73.0 | 81.3 | 72.3 | 80.8 |
| 8 | 4096/2048 | 4.18 | 4.25 | 11.70 | 10.70 | 11.95 | 11.16 | 85.5 | 93.5 | 83.7 | 89.6 |
| 8 | 16384/1024 | 3.69 | 3.67 | 13.20 | 12.10 | 13.22 | 12.22 | 75.8 | 82.6 | 75.7 | 81.9 |

<!-- END:perf-mtp7 -->

Not covered here: the whole-network forward and MTP tests (`tests/models`, superseded by the server
smoke and the benchmark runs), input/output lengths other than the three above and ITL p99, TP
other than 8, multi-node and non-greedy sampling.
