# GLM-5.3 NPU MegaKernel — Test Report

- Date: 2026-12-28 (UTC); sections 1-2 re-run on this date, sections 3-4 keep the 2026-12-18 measurements (with §4 `Steady TPOT` / `Steady TPS` recomputed against each stack's own measured accept length)
- Hardware / stack: Ascend950DT x 8 (TP 8); SGLang with [NPU MegaKernel interface](https://github.com/sgl-project/sglang/pull/51708), `bladert 0.3.2.dev20261218`, `sgl-npu-mega 0.3.2`
- Model: GLM-5.3 W4A8 (ModelSlim), KV cache `fp8_e4m3`, page size 128
- Sampling / cache: greedy (`temperature=0`, `top_k=1`), prompt seed 42, Radix Cache enabled (`ENABLE_RADIX_CACHE=1`), shared-prefix prefill cache warm-up for pure-decode perf
- `sglang_spec` baseline runs with `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1`; `mega_spec_fused_draft` runs with `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0`

## 1. CPU gate and lint

| Check | Command | Result |
| --- | --- | --- |
| Wheel build, install and clean-environment validation | `bash scripts/build.sh` | pass (`sgl_npu_mega-0.3.2-cp312-cp312-linux_aarch64.whl`, `ASCENDC_OPS` verified) |
| CPU unit gate | `python3 scripts/ci/unit_tests.py` | 160 passed in 23.8 s (device-stack environment against `#51708` contract; 46 passed, 26 skipped in CPU-only runner without `sglang`/`bladert`/`torch_npu`) |
| Lint (errors only) | `pylint --rcfile=.pylintrc --disable=all --enable=E --disable=import-error sgl_npu_mega scripts/ci/unit_tests.py tests/e2e tests/operators` and `--disable=import-error,no-member tests/unit` | 0 errors (`10.00/10`) |

## 2. Device cases

| Case | Command | Result |
| --- | --- | --- |
| Native operators (`test_native_*.py`): MK replay against SDK eager outputs with changed inputs | `DEVICE_ID=0 python3 -m unittest discover -s tests/operators -p 'test_native_*.py' -v` | 8 tests passed in 29.7 s (warm compile cache) |
| Server smoke (fused draft): one completion, `replay_target_*` + `replay_draft_decode`, zero tracebacks | `MODEL=<ckpt> E2E_MODE=mega_spec_fused_draft python3 -m pytest tests/e2e/test_glm53_server.py -v` | 1 passed in 363.0 s (plus 9/9 extended basic-functionality suite: BS 1/4 concurrency, multi-turn Radix Cache, >2048 long-context route switch, non-greedy fallback, 8-rank `/start_profile` trace & graph-registry export + recovery, zero tracebacks) |
| Server smoke (stepwise draft): one completion, `replay_target_*` + `replay_draft_decode_step`, zero tracebacks | `MODEL=<ckpt> E2E_MODE=mega_spec_no_fuse_draft python3 -m pytest tests/e2e/test_glm53_server.py -v` | 1 passed in 302.7 s |
| Host contract (strict): plugin surface, 19 host NPU hook modules, and private host/BladeRT attributes (`#51708` surface) | `SGLANG_NPU_MEGA_HOST_CONTRACT=1 python3 -m pytest tests/unit/test_sglang_contract.py -v` | 7 passed in 10.5 s |

## 3. GSM8K accuracy

GSM8K 4-shot, first 200 questions of the test split, greedy, Radix Cache enabled (`ENABLE_RADIX_CACHE=1`; note `README.md` / `scripts/launch.sh` default to `--disable-radix-cache` for cold-start runs), client concurrency equal to `BS`. Paired McNemar `p` is computed from the per-question samples of both runs (at `n = 200` with 197–199/200 correct and ≤ 5 discordant pairs, exact McNemar `p = 1` has limited statistical power and no non-speculative reference is included; this table only verifies no observable regression on the 200 greedy samples). Because greedy runs evaluate the identical 200 prompts at every `BS`, the `sglang_spec` baseline accept length stays nearly constant across `BS` 1–8 (`3.46`, `4.40–4.41`, `4.92–4.93`). `Steady TPOT` (`itl_p50 / accept_length`, ms) and `Steady TPS` (`1000 / Steady TPOT`) isolate prefill-free pure decode latency/throughput; `TPOT p50/p99`, `TTFT`, and `Decode TPS` are measured from the same run.

### MTP 3

| BS | Accuracy `sglang_spec` | Accuracy `mega_spec_fused_draft` | McNemar p | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` | TPOT p50 ms `sglang_spec` | TPOT p50 ms `mega_spec_fused_draft` | TPOT p99 ms `sglang_spec` | TPOT p99 ms `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 99.00 (198/200) | 99.50 (199/200) | 1 | 3.46 | 3.48 | 8.04 | 5.73 | 124.4 | 174.5 | 8.08 | 5.77 | 9.18 | 6.59 | 389.84 | 394.03 | 123.8 | 173.4 |
| 2 | 99.00 (198/200) | 99.50 (199/200) | 1 | 3.46 | 3.48 | 9.03 | 6.71 | 110.7 | 149.1 | 10.74 | 8.51 | 14.85 | 11.54 | 427.28 | 414.98 | 93.1 | 117.6 |
| 4 | 99.00 (198/200) | 99.50 (199/200) | 1 | 3.46 | 3.48 | 10.08 | 7.77 | 99.3 | 128.7 | 14.86 | 12.65 | 19.81 | 16.86 | 480.88 | 487.67 | 67.3 | 79.0 |
| 8 | 99.00 (198/200) | 98.50 (197/200) | 1 | 3.46 | 3.46 | 11.46 | 9.83 | 87.2 | 101.8 | 23.10 | 20.73 | 31.74 | 28.95 | 571.18 | 507.91 | 43.3 | 48.2 |

### MTP 5

| BS | Accuracy `sglang_spec` | Accuracy `mega_spec_fused_draft` | McNemar p | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` | TPOT p50 ms `sglang_spec` | TPOT p50 ms `mega_spec_fused_draft` | TPOT p99 ms `sglang_spec` | TPOT p99 ms `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 99.00 (198/200) | 99.50 (199/200) | 1 | 4.40 | 4.43 | 6.79 | 4.81 | 147.4 | 207.9 | 6.81 | 4.86 | 8.23 | 5.98 | 392.67 | 402.11 | 146.9 | 205.9 |
| 2 | 99.00 (198/200) | 99.50 (199/200) | 1 | 4.40 | 4.43 | 7.77 | 5.48 | 128.8 | 182.6 | 9.25 | 7.28 | 12.79 | 10.56 | 443.20 | 438.29 | 108.1 | 137.4 |
| 4 | 99.00 (198/200) | 98.50 (197/200) | 1 | 4.40 | 4.38 | 8.79 | 7.46 | 113.8 | 134.1 | 13.52 | 12.49 | 19.93 | 18.48 | 474.88 | 500.05 | 74.0 | 80.0 |
| 8 | 99.00 (198/200) | 98.50 (197/200) | 1 | 4.41 | 4.39 | 10.72 | 9.46 | 93.3 | 105.7 | 21.72 | 20.21 | 32.31 | 29.04 | 572.84 | 546.64 | 46.0 | 49.5 |

### MTP 7

| BS | Accuracy `sglang_spec` | Accuracy `mega_spec_fused_draft` | McNemar p | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` | TPOT p50 ms `sglang_spec` | TPOT p50 ms `mega_spec_fused_draft` | TPOT p99 ms `sglang_spec` | TPOT p99 ms `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 99.00 (198/200) | 99.50 (199/200) | 1 | 4.92 | 4.94 | 6.55 | 4.74 | 152.7 | 210.9 | 6.49 | 4.76 | 8.64 | 6.20 | 389.94 | 396.68 | 154.0 | 209.9 |
| 2 | 99.00 (198/200) | 99.50 (199/200) | 1 | 4.92 | 4.94 | 7.68 | 5.83 | 130.2 | 171.6 | 9.26 | 7.57 | 12.82 | 11.24 | 477.27 | 429.64 | 108.0 | 132.1 |
| 4 | 99.00 (198/200) | 98.50 (197/200) | 1 | 4.92 | 4.91 | 8.62 | 7.25 | 116.0 | 137.9 | 13.32 | 11.88 | 20.08 | 18.36 | 517.73 | 477.98 | 75.1 | 84.2 |
| 8 | 99.00 (198/200) | 98.50 (197/200) | 1 | 4.93 | 4.92 | 10.56 | 9.40 | 94.7 | 106.4 | 21.07 | 20.27 | 33.69 | 31.63 | 595.69 | 567.84 | 47.5 | 49.3 |

## 4. Performance

Shared-prefix Radix Cache warmed before each point (`ENABLE_RADIX_CACHE=1`, prefill KV hits > 99%, decode 100% live). `TPOT ms` and `Decode TPS` are raw per-request metrics; `Steady TPOT ms` (`itl_p50 / accept_length`) and `Steady TPS` (`1000 / Steady TPOT`) use each stack's own measured accept length (consistent with §3) to isolate prefill-free pure decode throughput without crediting unemitted tokens.

### MTP 3

| BS | ISL/OSL | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TPOT ms `sglang_spec` | TPOT ms `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024/1024 | 2.87 | 2.80 | 9.80 | 7.50 | 9.78 | 7.35 | 102.0 | 133.3 | 102.2 | 136.1 |
| 1 | 4096/2048 | 3.30 | 3.23 | 8.60 | 6.60 | 8.60 | 6.62 | 116.3 | 151.5 | 116.3 | 151.1 |
| 1 | 16384/1024 | 2.79 | 2.84 | 10.30 | 7.60 | 10.23 | 7.58 | 97.1 | 131.6 | 97.8 | 131.9 |
| 2 | 1024/1024 | 2.87 | 2.80 | 10.70 | 8.70 | 10.55 | 8.50 | 93.5 | 114.9 | 94.8 | 117.6 |
| 2 | 4096/2048 | 3.30 | 3.23 | 9.30 | 7.70 | 9.21 | 7.52 | 107.5 | 129.9 | 108.6 | 133.0 |
| 2 | 16384/1024 | 2.79 | 2.84 | 10.90 | 8.50 | 10.87 | 8.43 | 91.7 | 117.6 | 92.0 | 118.6 |
| 4 | 1024/1024 | 2.87 | 2.80 | 11.60 | 9.60 | 11.56 | 9.53 | 86.2 | 104.2 | 86.5 | 104.9 |
| 4 | 4096/2048 | 3.30 | 3.23 | 10.10 | 8.40 | 10.15 | 8.45 | 99.0 | 119.0 | 98.6 | 118.3 |
| 4 | 16384/1024 | 2.79 | 2.84 | 11.90 | 9.50 | 11.95 | 9.56 | 84.0 | 105.3 | 83.7 | 104.6 |
| 8 | 1024/1024 | 2.87 | 2.85 | 13.10 | 11.60 | 13.19 | 11.70 | 76.3 | 86.2 | 75.8 | 85.5 |
| 8 | 4096/2048 | 3.10 | 3.10 | 12.10 | 10.90 | 12.33 | 11.04 | 82.6 | 91.7 | 81.1 | 90.6 |
| 8 | 16384/1024 | 2.94 | 2.89 | 12.70 | 11.30 | 12.80 | 11.57 | 78.7 | 88.5 | 78.1 | 86.4 |

### MTP 5

| BS | ISL/OSL | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TPOT ms `sglang_spec` | TPOT ms `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024/1024 | 3.33 | 3.19 | 9.10 | 6.90 | 9.04 | 6.77 | 109.9 | 144.9 | 110.6 | 147.7 |
| 1 | 4096/2048 | 4.24 | 4.09 | 7.20 | 5.60 | 7.17 | 5.63 | 138.9 | 178.6 | 139.4 | 177.6 |
| 1 | 16384/1024 | 3.24 | 3.28 | 9.40 | 7.00 | 9.43 | 6.96 | 106.4 | 142.9 | 106.1 | 143.7 |
| 2 | 1024/1024 | 3.33 | 3.19 | 10.00 | 8.00 | 9.82 | 7.68 | 100.0 | 125.0 | 101.8 | 130.2 |
| 2 | 4096/2048 | 4.24 | 4.09 | 7.90 | 6.40 | 7.79 | 6.26 | 126.6 | 156.2 | 128.4 | 159.7 |
| 2 | 16384/1024 | 3.24 | 3.28 | 10.30 | 7.90 | 10.17 | 7.78 | 97.1 | 126.6 | 98.3 | 128.5 |
| 4 | 1024/1024 | 3.33 | 3.13 | 11.00 | 10.30 | 11.02 | 10.22 | 90.9 | 97.1 | 90.7 | 97.8 |
| 4 | 4096/2048 | 4.24 | 3.95 | 8.70 | 7.90 | 8.80 | 8.08 | 114.9 | 126.6 | 113.6 | 123.8 |
| 4 | 16384/1024 | 3.24 | 3.44 | 11.30 | 9.20 | 11.44 | 9.23 | 88.5 | 108.7 | 87.4 | 108.3 |
| 8 | 1024/1024 | 3.30 | 3.32 | 13.40 | 11.60 | 13.53 | 11.49 | 74.6 | 86.2 | 73.9 | 87.0 |
| 8 | 4096/2048 | 3.78 | 3.81 | 11.90 | 10.50 | 12.19 | 10.71 | 84.0 | 95.2 | 82.0 | 93.4 |
| 8 | 16384/1024 | 3.47 | 3.62 | 12.90 | 10.90 | 12.94 | 11.05 | 77.5 | 91.7 | 77.3 | 90.5 |

### MTP 7

| BS | ISL/OSL | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TPOT ms `sglang_spec` | TPOT ms `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024/1024 | 3.54 | 3.33 | 9.20 | 7.20 | 9.12 | 7.09 | 108.7 | 138.9 | 109.6 | 141.0 |
| 1 | 4096/2048 | 4.90 | 4.63 | 6.60 | 5.40 | 6.63 | 5.36 | 151.5 | 185.2 | 150.8 | 186.6 |
| 1 | 16384/1024 | 3.39 | 3.52 | 9.60 | 7.10 | 9.62 | 7.08 | 104.2 | 140.8 | 103.9 | 141.2 |
| 2 | 1024/1024 | 3.54 | 3.33 | 10.20 | 8.90 | 10.00 | 8.65 | 98.0 | 112.4 | 100.0 | 115.6 |
| 2 | 4096/2048 | 4.90 | 4.63 | 7.30 | 6.40 | 7.27 | 6.27 | 137.0 | 156.2 | 137.6 | 159.5 |
| 2 | 16384/1024 | 3.39 | 3.52 | 10.50 | 8.30 | 10.48 | 8.24 | 95.2 | 120.5 | 95.4 | 121.4 |
| 4 | 1024/1024 | 3.54 | 3.28 | 11.10 | 10.60 | 11.13 | 10.64 | 90.1 | 94.3 | 89.9 | 94.0 |
| 4 | 4096/2048 | 4.90 | 4.46 | 8.10 | 7.70 | 8.16 | 7.91 | 123.5 | 129.9 | 122.5 | 126.4 |
| 4 | 16384/1024 | 3.39 | 3.71 | 11.70 | 9.40 | 11.72 | 9.36 | 85.5 | 106.4 | 85.3 | 106.8 |
| 8 | 1024/1024 | 3.53 | 3.54 | 13.70 | 12.30 | 13.83 | 12.35 | 73.0 | 81.3 | 72.3 | 81.0 |
| 8 | 4096/2048 | 4.18 | 4.25 | 11.70 | 10.70 | 11.95 | 10.98 | 85.5 | 93.5 | 83.7 | 91.1 |
| 8 | 16384/1024 | 3.69 | 3.67 | 13.20 | 12.10 | 13.22 | 12.29 | 75.8 | 82.6 | 75.7 | 81.4 |

Scope notes: covers TP 8 greedy serving on Ascend 950DT; other ISL/OSL combinations, ITL p99, non-TP8, multi-node, and non-greedy sampling are outside this report.
