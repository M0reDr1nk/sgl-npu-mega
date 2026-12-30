# GLM-5.3 NPU MegaKernel — Test Report

- Date: 2026-12-29 (UTC); all sections measured on `sgl-npu-mega` commit `fdf9354`
- Hardware / stack: Ascend950DT x 8 (TP 8); SGLang with [NPU MegaKernel interface](https://github.com/sgl-project/sglang/pull/51708), `bladert 0.3.2.dev20261228`, `sgl-npu-mega 0.3.2`, BladeRT static scheduling
- Model: GLM-5.3 W4A8 (ModelSlim), KV cache `fp8_e4m3`, page size 128
- Sampling / cache: greedy (`temperature=0`, `top_k=1`), prompt seed 42, Radix Cache enabled (`ENABLE_RADIX_CACHE=1`), shared-prefix prefill cache warm-up for pure-decode perf
- Serving layout: one server per MTP and stack with `max_running_requests=8`, decode graphs captured for BS 1–8, `context_length=262144`, `mem_fraction_static=0.75`; client concurrency selects BS 1, 2, 4 and 8, and the Radix Cache is flushed before every point
- `sglang_spec` baseline runs with `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1`; `mega_spec_fused_draft` runs with `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0`

## 1. CPU gate and lint

| Check | Command | Result |
| --- | --- | --- |
| Wheel build, install and clean-environment validation | `bash scripts/build.sh` | pass (`sgl_npu_mega-0.3.2-cp312-cp312-linux_aarch64.whl`) |
| CPU unit gate | `python3 scripts/ci/unit_tests.py` | 220 passed, 265 subtests passed in 30.44s (device-stack environment; 61 passed, 41 skipped in CPU-only runner without `sglang`/`bladert`/`torch_npu`) |
| Lint (errors only) | `pylint --rcfile=.pylintrc --disable=all --enable=E --disable=import-error sgl_npu_mega scripts/ci/unit_tests.py tests/e2e tests/operators` and `--disable=import-error,no-member tests/unit` | 0 errors (`10.00/10`) |

## 2. Device cases

| Case | Command | Result |
| --- | --- | --- |
| Native operators (`test_native_*.py`): MK replay against SDK eager outputs with changed inputs | `DEVICE_ID=0 python3 -m pytest tests/operators -v` | 11 passed, 65 subtests passed in 22.51s |
| Server smoke (fused draft): one completion, `replay_target_*` + `replay_draft_decode`, zero tracebacks | `MODEL=<ckpt> E2E_MODE=mega_spec_fused_draft python3 -m pytest tests/e2e/test_glm53_server.py -v` | 1 passed in 296.32s (0:04:56) |
| Server smoke (stepwise draft): one completion, `replay_target_*` + `replay_draft_decode_step`, zero tracebacks | `MODEL=<ckpt> E2E_MODE=mega_spec_no_fuse_draft python3 -m pytest tests/e2e/test_glm53_server.py -v` | 1 passed in 202.18s (0:03:22) |
| Host contract (strict): plugin surface, host NPU hook modules, and private host/BladeRT attributes (`#51708` surface) | `SGLANG_NPU_MEGA_HOST_CONTRACT=1 python3 -m pytest tests/unit/test_sglang_contract.py -v` | 7 passed in 11.20s |

## 3. GSM8K accuracy

GSM8K 4-shot, first 200 questions of the test split, greedy, Radix Cache enabled, client concurrency equal to `BS`. Paired McNemar `p` is computed from the per-question samples of both runs; at `n = 200` this table only verifies no observable regression on the 200 greedy samples. `Steady TPOT` (`itl_p50 / accept_length`, ms) and `Steady TPS` (`1000 / Steady TPOT`) isolate prefill-free pure decode latency/throughput; `TPOT p50/p99`, `TTFT` (p50), and `Decode TPS` (p50) are measured from the same run.

### MTP 3

| BS | Accuracy `sglang_spec` | Accuracy `mega_spec_fused_draft` | McNemar p | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` | TPOT p50 ms `sglang_spec` | TPOT p50 ms `mega_spec_fused_draft` | TPOT p99 ms `sglang_spec` | TPOT p99 ms `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 99.00 (198/200) | 99.00 (198/200) | 1 | 3.46 | 3.48 | 8.04 | 5.75 | 124.4 | 174.0 | 8.11 | 5.79 | 9.45 | 6.73 | 524.90 | 522.47 | 123.3 | 172.8 |
| 2 | 99.00 (198/200) | 99.00 (198/200) | 1 | 3.46 | 3.48 | 8.71 | 6.34 | 114.8 | 157.8 | 11.31 | 8.92 | 15.24 | 12.08 | 554.62 | 540.06 | 88.4 | 112.1 |
| 4 | 99.00 (198/200) | 99.00 (198/200) | 1 | 3.46 | 3.48 | 10.05 | 7.78 | 99.5 | 128.5 | 17.00 | 14.84 | 21.99 | 19.83 | 564.73 | 559.13 | 58.8 | 67.4 |
| 8 | 99.00 (198/200) | 99.00 (198/200) | 1 | 3.46 | 3.46 | 11.40 | 9.80 | 87.7 | 102.0 | 26.50 | 24.50 | 35.43 | 32.89 | 579.56 | 574.24 | 37.7 | 40.8 |

### MTP 5

| BS | Accuracy `sglang_spec` | Accuracy `mega_spec_fused_draft` | McNemar p | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` | TPOT p50 ms `sglang_spec` | TPOT p50 ms `mega_spec_fused_draft` | TPOT p99 ms `sglang_spec` | TPOT p99 ms `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 99.00 (198/200) | 99.00 (198/200) | 1 | 4.40 | 4.43 | 6.80 | 4.83 | 147.0 | 207.1 | 6.84 | 4.87 | 8.24 | 6.04 | 525.82 | 530.17 | 146.2 | 205.2 |
| 2 | 99.00 (198/200) | 99.00 (198/200) | 1 | 4.40 | 4.43 | 7.49 | 5.48 | 133.5 | 182.4 | 9.86 | 8.00 | 13.47 | 11.38 | 555.22 | 542.76 | 101.4 | 125.0 |
| 4 | 99.00 (198/200) | 99.00 (198/200) | 1 | 4.40 | 4.38 | 8.53 | 6.84 | 117.2 | 146.3 | 15.32 | 13.46 | 21.52 | 20.42 | 567.62 | 557.00 | 65.3 | 74.3 |
| 8 | 99.00 (198/200) | 99.00 (198/200) | 1 | 4.41 | 4.40 | 10.74 | 9.05 | 93.1 | 110.4 | 25.90 | 23.68 | 36.56 | 36.63 | 593.02 | 580.13 | 38.6 | 42.2 |

### MTP 7

| BS | Accuracy `sglang_spec` | Accuracy `mega_spec_fused_draft` | McNemar p | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` | TPOT p50 ms `sglang_spec` | TPOT p50 ms `mega_spec_fused_draft` | TPOT p99 ms `sglang_spec` | TPOT p99 ms `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 99.00 (198/200) | 99.00 (198/200) | 1 | 4.92 | 4.95 | 6.55 | 4.73 | 152.6 | 211.5 | 6.50 | 4.77 | 8.67 | 6.21 | 544.42 | 540.16 | 153.9 | 209.6 |
| 2 | 99.00 (198/200) | 99.00 (198/200) | 1 | 4.92 | 4.95 | 7.28 | 5.45 | 137.4 | 183.5 | 9.60 | 8.01 | 13.18 | 11.50 | 575.17 | 564.46 | 104.2 | 124.8 |
| 4 | 99.00 (198/200) | 99.00 (198/200) | 1 | 4.92 | 4.90 | 8.23 | 6.81 | 121.5 | 146.9 | 14.80 | 13.33 | 21.46 | 22.08 | 593.32 | 577.18 | 67.5 | 75.0 |
| 8 | 99.00 (198/200) | 99.00 (198/200) | 1 | 4.93 | 4.92 | 10.58 | 8.78 | 94.5 | 113.9 | 24.91 | 23.36 | 39.04 | 40.12 | 626.23 | 606.11 | 40.1 | 42.8 |

## 4. Performance

All fixed-length points use the same `context_length=262144` for every MTP and BS, including BS 8, which the previous revision of this report ran at `context_length=65536`. Shared-prefix Radix Cache warmed before each point (`ENABLE_RADIX_CACHE=1`, decode 100% live); 4 requests per point for BS 1–4 and 8 for BS 8. `TPOT ms` and `Decode TPS` are raw per-request metrics; `Steady TPOT ms` (`itl_p50 / baseline_accept_length`) and `Steady TPS` (`1000 / Steady TPOT`) normalize both stacks to the `sglang_spec` accept length of the same point, which removes the random-token branching variance of synthetic prompts and isolates the pure per-step decode speedup.

### MTP 3

| BS | ISL/OSL | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TPOT ms `sglang_spec` | TPOT ms `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024/1024 | 2.87 | 2.80 | 9.90 | 7.30 | 9.85 | 7.07 | 101.0 | 137.0 | 101.5 | 141.5 |
| 1 | 4096/2048 | 2.92 | 3.25 | 9.80 | 6.50 | 9.68 | 7.15 | 102.0 | 153.8 | 103.3 | 139.8 |
| 1 | 16384/1024 | 2.78 | 2.92 | 10.30 | 7.20 | 10.23 | 7.56 | 97.1 | 138.9 | 97.8 | 132.2 |
| 2 | 1024/1024 | 2.87 | 2.80 | 10.80 | 8.20 | 10.51 | 7.76 | 92.6 | 122.0 | 95.1 | 128.8 |
| 2 | 4096/2048 | 2.92 | 3.25 | 10.50 | 7.20 | 10.37 | 7.84 | 95.2 | 138.9 | 96.5 | 127.6 |
| 2 | 16384/1024 | 2.78 | 2.92 | 11.10 | 8.00 | 10.91 | 8.17 | 90.1 | 125.0 | 91.6 | 122.3 |
| 4 | 1024/1024 | 2.87 | 2.80 | 12.10 | 9.50 | 11.91 | 9.30 | 82.6 | 105.3 | 84.0 | 107.6 |
| 4 | 4096/2048 | 2.92 | 3.25 | 11.80 | 8.40 | 11.84 | 9.34 | 84.7 | 119.0 | 84.5 | 107.1 |
| 4 | 16384/1024 | 2.78 | 2.92 | 12.40 | 9.30 | 12.35 | 9.83 | 80.6 | 107.5 | 81.0 | 101.7 |
| 8 | 1024/1024 | 2.87 | 2.85 | 13.50 | 11.60 | 13.58 | 11.55 | 74.1 | 86.2 | 73.7 | 86.6 |
| 8 | 4096/2048 | 3.11 | 3.08 | 12.60 | 11.10 | 12.76 | 11.06 | 79.4 | 90.1 | 78.4 | 90.4 |
| 8 | 16384/1024 | 2.81 | 2.92 | 13.80 | 11.40 | 14.02 | 11.92 | 72.5 | 87.7 | 71.3 | 83.9 |

### MTP 5

| BS | ISL/OSL | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TPOT ms `sglang_spec` | TPOT ms `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024/1024 | 3.33 | 3.19 | 9.10 | 6.80 | 9.04 | 6.46 | 109.9 | 147.1 | 110.6 | 154.9 |
| 1 | 4096/2048 | 3.44 | 4.12 | 8.90 | 5.40 | 8.81 | 6.42 | 112.4 | 185.2 | 113.6 | 155.7 |
| 1 | 16384/1024 | 3.15 | 3.35 | 9.70 | 6.60 | 9.65 | 6.98 | 103.1 | 151.5 | 103.6 | 143.2 |
| 2 | 1024/1024 | 3.33 | 3.19 | 10.10 | 7.90 | 9.85 | 7.39 | 99.0 | 126.6 | 101.5 | 135.4 |
| 2 | 4096/2048 | 3.44 | 4.12 | 9.60 | 6.10 | 9.53 | 7.15 | 104.2 | 163.9 | 104.9 | 139.9 |
| 2 | 16384/1024 | 3.15 | 3.35 | 10.70 | 7.40 | 10.44 | 7.71 | 93.5 | 135.1 | 95.8 | 129.7 |
| 4 | 1024/1024 | 3.33 | 3.14 | 11.00 | 9.50 | 11.08 | 8.92 | 90.9 | 105.3 | 90.2 | 112.1 |
| 4 | 4096/2048 | 3.44 | 3.64 | 11.00 | 8.20 | 11.07 | 8.66 | 90.9 | 122.0 | 90.3 | 115.5 |
| 4 | 16384/1024 | 3.15 | 3.35 | 12.00 | 9.10 | 12.00 | 9.81 | 83.3 | 109.9 | 83.4 | 102.0 |
| 8 | 1024/1024 | 3.30 | 3.23 | 13.70 | 11.90 | 13.90 | 11.78 | 73.0 | 84.0 | 72.0 | 84.9 |
| 8 | 4096/2048 | 3.81 | 3.74 | 12.10 | 10.70 | 12.48 | 10.67 | 82.6 | 93.5 | 80.1 | 93.7 |
| 8 | 16384/1024 | 3.27 | 3.28 | 14.30 | 12.30 | 14.46 | 12.29 | 69.9 | 81.3 | 69.2 | 81.4 |

### MTP 7

| BS | ISL/OSL | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TPOT ms `sglang_spec` | TPOT ms `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024/1024 | 3.54 | 3.33 | 9.20 | 7.10 | 9.15 | 6.61 | 108.7 | 140.8 | 109.3 | 151.3 |
| 1 | 4096/2048 | 3.73 | 4.65 | 8.70 | 5.20 | 8.67 | 6.41 | 114.9 | 192.3 | 115.4 | 155.9 |
| 1 | 16384/1024 | 3.30 | 3.54 | 9.90 | 6.70 | 9.82 | 7.18 | 101.0 | 149.3 | 101.9 | 139.3 |
| 2 | 1024/1024 | 3.54 | 3.33 | 10.30 | 8.30 | 10.03 | 7.68 | 97.1 | 120.5 | 99.7 | 130.2 |
| 2 | 4096/2048 | 3.73 | 4.65 | 9.70 | 6.00 | 9.55 | 7.30 | 103.1 | 166.7 | 104.7 | 137.0 |
| 2 | 16384/1024 | 3.30 | 3.54 | 10.90 | 7.80 | 10.73 | 8.12 | 91.7 | 128.2 | 93.2 | 123.2 |
| 4 | 1024/1024 | 3.54 | 3.29 | 11.10 | 9.90 | 11.16 | 9.15 | 90.1 | 101.0 | 89.6 | 109.3 |
| 4 | 4096/2048 | 3.73 | 3.87 | 10.90 | 8.30 | 11.05 | 8.69 | 91.7 | 120.5 | 90.5 | 115.0 |
| 4 | 16384/1024 | 3.30 | 3.63 | 12.50 | 9.30 | 12.54 | 10.36 | 80.0 | 107.5 | 79.7 | 96.5 |
| 8 | 1024/1024 | 3.53 | 3.42 | 14.30 | 12.00 | 14.36 | 11.59 | 69.9 | 83.3 | 69.6 | 86.3 |
| 8 | 4096/2048 | 4.21 | 4.11 | 11.90 | 10.50 | 12.34 | 10.39 | 84.0 | 95.2 | 81.0 | 96.2 |
| 8 | 16384/1024 | 3.45 | 3.43 | 14.70 | 12.30 | 14.91 | 12.39 | 68.0 | 81.3 | 67.1 | 80.7 |

Scope notes: covers TP 8 greedy serving on Ascend 950DT; other ISL/OSL combinations, ITL p99, non-TP8, multi-node, and non-greedy sampling are outside this report.
