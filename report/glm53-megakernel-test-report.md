# GLM-5.3 / GLM-5.2 NPU megakernel — test report

Scope: the tests named in the initial commit message of `sgl-npu-mega`
(`[Feat] [A5] glm5_2: NPU megakernel plugin for GLM-5.3 / GLM-5.2 MTP target verify and NextN draft on Atlas A5 TP8`).

The tables are filled by `scripts/report/fill_glm53_report.py` from the state that
`scripts/report/run_glm53_report.sh` writes under `report/glm53_state/`. An empty cell means the
point has not run; `pending` means the run exists but the point has no result; `failed` means the
point ran and did not produce metrics. The plan is in
[glm53-megakernel-test-plan.md](glm53-megakernel-test-plan.md).

<!-- BEGIN:header -->

- Date: 2026-12-17 (UTC)
- Hardware / stack: Ascend950DT x 8; `sgl-npu-mega@e1f7416`, `sglang 0.0.0.dev23728+g5c288ead9.d20261214`, `bladert 0.3.2`, `sgl-npu-mega 0.3.2`
- Model: GLM-5.3 W4A8 (modelslim), KV cache fp8_e4m3, page size 128 (`/data/x00983868/weights/GLM-5.3-W4A8C8-from-MXFP8`)
- Sampling: greedy (temperature=0, top_k=1), prompt seed=42

<!-- END:header -->

## 1. Gate without cards (what CI runs)

<!-- BEGIN:gate -->

| Check | Command | Result |
| --- | --- | --- |
| Wheel build, install and clean-environment validation | `bash scripts/ci/ci.sh build` | pass (wheel sgl_npu_mega-0.3.2-cp312-cp312-linux_aarch64.whl) |
| CPU unit gate (`tests/unit` + `benchmark/benchlib/tests`) | `python3 scripts/ci/unit_tests.py` | tests/unit: 291 passed, 183 subtests passed; benchlib/tests: 32 passed |
| Lint, errors only | `pylint --rcfile=.pylintrc --disable=all --enable=E --disable=import-error sgl_npu_mega scripts/ci/unit_tests.py scripts/ci/scope.py tests/e2e` | 0 errors (pylint 4.2.0) |

<!-- END:gate -->

## 2. Device cases

<!-- BEGIN:device -->

| Case | Command | Result |
| --- | --- | --- |
| Native operators, all five `test_native_*.py`: MK replay against SDK eager outputs, committed again after the inputs change | `bash scripts/ci/ci.sh operators` | Ran 8 tests in 428.538s: OK |
| Server smoke: one completion and `Ascend MK dispatch=` in the log | `MODEL=<ckpt> python3 -m pytest tests/e2e/test_glm53_server.py -v` | 1 passed |
| Host contract, strict: the plugin surface and the host modules that carry the NPU hooks | `SGLANG_NPU_MEGA_HOST_CONTRACT=1 python3 -m pytest tests/unit/test_sglang_contract.py -v` | 11 passed |

<!-- END:device -->

## 3. GSM8K accuracy

GSM8K 4-shot, the first 200 questions of the test split, greedy, client concurrency equal to the BS
column. `./bench run -c configs/runs/glm53_report_quality.yml`; the paired McNemar p comes from the
samples of the two runs. One table per MTP step count, one row per batch size. Accuracy is a
percentage, accept length is the mean number of tokens accepted per verify step, TPOT p50 and p99
are the per-request decode time per token in ms, TTFT is the mean time to first token in ms, and
Decode TPS is the median per-request decode throughput (output tokens per second from the first
chunk, prefill excluded; `Decode TPS ≈ 1000 / TPOT`), all from the same run.

### MTP 3

<!-- BEGIN:quality-mtp3 -->

| BS | Accuracy `sglang_spec` | Accuracy `mega_spec_fused_draft` | McNemar p | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TPOT p50 ms `sglang_spec` | TPOT p50 ms `mega_spec_fused_draft` | TPOT p99 ms `sglang_spec` | TPOT p99 ms `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 99.00 (198/200) | 99.00 (198/200) | n/a | 3.48 | 3.47 | 8.00 | 5.83 | 9.35 | 6.59 | 379.77 | 363.09 | 125.0 | 171.6 |
| 2 | 99.00 (198/200) | 99.00 (198/200) | n/a | 3.48 | 3.47 | 10.28 | 8.01 | 13.75 | 11.44 | 409.46 | 410.48 | 97.2 | 124.8 |
| 4 | 99.00 (198/200) | 99.00 (198/200) | n/a | 3.48 | 3.47 | 14.71 | 12.57 | 21.19 | 19.46 | 470.93 | 452.10 | 68.0 | 79.6 |
| 8 | 99.00 (198/200) | 99.00 (198/200) | n/a | 3.47 | 3.46 | 23.33 | 20.81 | 30.87 | 29.56 | 553.24 | 565.17 | 42.9 | 48.1 |

<!-- END:quality-mtp3 -->

### MTP 5

<!-- BEGIN:quality-mtp5 -->

| BS | Accuracy `sglang_spec` | Accuracy `mega_spec_fused_draft` | McNemar p | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TPOT p50 ms `sglang_spec` | TPOT p50 ms `mega_spec_fused_draft` | TPOT p99 ms `sglang_spec` | TPOT p99 ms `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 99.00 (198/200) | 99.00 (198/200) | n/a | 4.43 | 4.41 | 6.76 | 4.85 | 8.31 | 6.11 | 362.38 | 359.06 | 148.0 | 206.3 |
| 2 | 99.00 (198/200) | 99.00 (198/200) | n/a | 4.42 | 4.41 | 9.06 | 7.09 | 12.35 | 10.61 | 424.95 | 411.73 | 110.4 | 141.1 |
| 4 | 99.00 (198/200) | 99.50 (199/200) | 1 | 4.42 | 4.40 | 13.29 | 11.50 | 19.87 | 17.93 | 498.83 | 465.94 | 75.2 | 86.9 |
| 8 | 99.00 (198/200) | 99.50 (199/200) | 1 | 4.43 | 4.40 | 21.54 | 20.30 | 30.16 | 30.51 | 620.00 | 579.93 | 46.4 | 49.3 |

<!-- END:quality-mtp5 -->

### MTP 7

<!-- BEGIN:quality-mtp7 -->

| BS | Accuracy `sglang_spec` | Accuracy `mega_spec_fused_draft` | McNemar p | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TPOT p50 ms `sglang_spec` | TPOT p50 ms `mega_spec_fused_draft` | TPOT p99 ms `sglang_spec` | TPOT p99 ms `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 99.00 (198/200) | 99.00 (198/200) | n/a | 4.97 | 4.94 | 6.55 | 4.77 | 8.52 | 6.46 | 370.86 | 356.48 | 152.7 | 209.6 |
| 2 | 99.00 (198/200) | 99.00 (198/200) | n/a | 4.97 | 4.94 | 8.67 | 7.02 | 12.71 | 10.78 | 419.24 | 413.61 | 115.3 | 142.4 |
| 4 | 99.00 (198/200) | 99.00 (198/200) | n/a | 4.99 | 4.91 | 12.62 | 11.20 | 18.35 | 17.37 | 467.67 | 478.36 | 79.2 | 89.3 |
| 8 | 99.00 (198/200) | 99.50 (199/200) | 1 | 4.97 | 4.91 | 20.69 | 20.28 | 32.80 | 31.10 | 602.90 | 602.76 | 48.3 | 49.3 |

<!-- END:quality-mtp7 -->

## 4. Performance

`./bench run -c configs/runs/glm53_report_perf.yml`. One table per MTP step count; the rows are
batch size by input/output length. The four statistics are `accept_length.avg`, `ttft_ms.avg`
(ms), `decode_tpot_ms.avg` (ms) and `decode_tok_s_user.avg` (Decode TPS: per-request decode
output tokens per second, prefill excluded; `Decode TPS ≈ 1000 / TPOT`).

### MTP 3

<!-- BEGIN:perf-mtp3 -->

| BS | ISL/OSL | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | TPOT ms `sglang_spec` | TPOT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024/1024 | 2.79 | 2.88 | 322.20 | 342.30 | 10.10 | 7.10 | 99.0 | 140.8 |
| 1 | 4096/2048 | 3.23 | 3.12 | 409.80 | 405.00 | 8.70 | 6.60 | 114.9 | 151.5 |
| 1 | 16384/1024 | 2.90 | 2.95 | 1691.10 | 1693.10 | 9.80 | 7.10 | 102.0 | 140.8 |
| 2 | 1024/1024 | 2.79 | 2.88 | 523.10 | 482.60 | 11.10 | 8.00 | 90.1 | 125.0 |
| 2 | 4096/2048 | 3.23 | 3.12 | 606.30 | 602.70 | 9.50 | 7.30 | 105.3 | 137.0 |
| 2 | 16384/1024 | 2.82 | 2.92 | 2326.30 | 2347.20 | 11.70 | 8.70 | 85.5 | 114.9 |
| 4 | 1024/1024 | 2.98 | 2.85 | 702.10 | 684.70 | 11.20 | 9.00 | 89.3 | 111.1 |
| 4 | 4096/2048 | 3.02 | 2.82 | 1393.30 | 1410.50 | 11.40 | 9.30 | 87.7 | 107.5 |
| 4 | 16384/1024 | 2.71 | 2.94 | 4550.50 | 4542.30 | 13.70 | 10.10 | 73.0 | 99.0 |
| 8 | 1024/1024 | 2.91 | pending | 909.10 | pending | 12.90 | pending | 77.5 | pending |
| 8 | 4096/2048 | 3.16 | pending | 2425.20 | pending | 12.40 | pending | 80.6 | pending |
| 8 | 16384/1024 | 2.89 | pending | 7439.40 | pending | 17.10 | pending | 58.5 | pending |

<!-- END:perf-mtp3 -->

### MTP 5

<!-- BEGIN:perf-mtp5 -->

| BS | ISL/OSL | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | TPOT ms `sglang_spec` | TPOT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024/1024 | 3.23 | 3.38 | 347.60 | 338.40 | 9.40 | 6.40 | 106.4 | 156.2 |
| 1 | 4096/2048 | 4.04 | 3.87 | 402.20 | 410.60 | 7.50 | 5.70 | 133.3 | 175.4 |
| 1 | 16384/1024 | 3.42 | 3.44 | 1700.00 | 1703.30 | 8.90 | 6.40 | 112.4 | 156.2 |
| 2 | 1024/1024 | 3.23 | 3.38 | 588.10 | 487.40 | 10.40 | 7.40 | 96.2 | 135.1 |
| 2 | 4096/2048 | 4.04 | 3.87 | 605.00 | 598.80 | 8.30 | 6.40 | 120.5 | 156.2 |
| 2 | 16384/1024 | 3.31 | 3.41 | 2354.30 | 2339.30 | 10.90 | 8.10 | 91.7 | 123.5 |
| 4 | 1024/1024 | 3.29 | 3.54 | 1082.00 | 707.20 | 11.60 | 8.50 | 86.2 | 117.6 |
| 4 | 4096/2048 | 3.59 | 3.45 | 1391.60 | 1410.50 | 10.50 | 8.90 | 95.2 | 112.4 |
| 4 | 16384/1024 | 3.07 | 3.22 | 4701.20 | 4555.70 | 13.80 | 10.70 | 72.5 | 93.5 |
| 8 | 1024/1024 | 3.38 | 3.48 | 889.50 | 897.00 | 13.60 | 11.10 | 73.5 | 90.1 |
| 8 | 4096/2048 | 3.89 | 3.73 | 2420.40 | 2424.70 | 12.00 | 10.80 | 83.3 | 92.6 |
| 8 | 16384/1024 | 3.41 | 3.33 | 7432.30 | 7450.60 | 17.30 | 16.10 | 57.8 | 62.1 |

<!-- END:perf-mtp5 -->

### MTP 7

<!-- BEGIN:perf-mtp7 -->

| BS | ISL/OSL | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | TTFT ms `sglang_spec` | TTFT ms `mega_spec_fused_draft` | TPOT ms `sglang_spec` | TPOT ms `mega_spec_fused_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_fused_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024/1024 | 3.41 | 3.60 | 338.80 | 311.10 | 9.50 | 6.60 | 105.3 | 151.5 |
| 1 | 4096/2048 | 4.57 | 4.27 | 405.60 | 408.80 | 7.10 | 5.50 | 140.8 | 181.8 |
| 1 | 16384/1024 | 3.70 | 3.71 | 1709.50 | 1701.20 | 8.80 | 6.40 | 113.6 | 156.2 |
| 2 | 1024/1024 | 3.41 | 3.60 | 487.10 | 517.10 | 10.70 | 7.80 | 93.5 | 128.2 |
| 2 | 4096/2048 | 4.57 | 4.27 | 636.70 | 602.30 | 7.90 | 6.40 | 126.6 | 156.2 |
| 2 | 16384/1024 | 3.49 | 3.65 | 2335.40 | 2354.90 | 11.10 | 8.30 | 90.1 | 120.5 |
| 4 | 1024/1024 | 3.53 | 3.84 | 1096.20 | 719.70 | 11.40 | 8.60 | 87.7 | 116.3 |
| 4 | 4096/2048 | 3.95 | 3.70 | 1394.10 | 1411.30 | 10.20 | 9.00 | 98.0 | 111.1 |
| 4 | 16384/1024 | 3.26 | 3.36 | 4554.70 | 4547.90 | 13.40 | 11.00 | 74.6 | 90.9 |
| 8 | 1024/1024 | 3.60 | 3.79 | 894.70 | 886.10 | 13.30 | 11.20 | 75.2 | 89.3 |
| 8 | 4096/2048 | 4.35 | 4.10 | 2421.60 | 2405.30 | 11.60 | 10.80 | 86.2 | 92.6 |
| 8 | 16384/1024 | 3.65 | 3.56 | 7427.10 | 7434.10 | 17.40 | 16.40 | 57.5 | 61.0 |

<!-- END:perf-mtp7 -->

Not covered here: the whole-network forward and MTP tests (`tests/models`, superseded by the server
smoke and the benchmark runs), input/output lengths other than the three above and ITL p99, TP
other than 8, multi-node and non-greedy sampling.
