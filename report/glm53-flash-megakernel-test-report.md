# GLM-5.3-Flash NPU MegaKernel — Test Report (PR #105 Matrix)

> **Scope**: Mirrors the upstream `sgl-npu-mega` PR #105 (`report/glm53-megakernel-test-report.md`) 6-part verification matrix in isolated environments (zero edits to system `site-packages`, zero edits to `SGLang`, zero diff on protected paths relative to `fc185043`).

## 0. Environment & Baseline

- **Date**: 2026-12-17
- **Hardware & Stack**: `8x Ascend 950DT` (TP=8), `CANN 9.2.0`, `BladeRT@f14900fbb` (`0.3.2`), `sgl-npu-mega` (`refactor/glm53-flash-shadow-model`, full matrix on `8d30eae2` + slim-refactor TP8 regression on `50a0d46f`/`afe419b2`, rebased on `fc185043`)
- **Model**: `GLM-5.3-Flash-w8a8-mxfp8` (45 layers: 34 KDA + 11 DSA, `--mem-fraction-static 0.65`)
- **Sampling**: Greedy (`temperature=0, top_k=1`), `seed=42`
- **Single-host Consistency**: All 48 Performance points, all 24 GSM8K points, and the slim-refactor TP8 regression were executed on a single host (`4.10`); Operators and E2E smoke ran on `19.11`.

---

## 1. Hostless Gate

| Check | Command | Result |
|---|---|---|
| Wheel build, isolated install & clean-env check | `bash scripts/ci/ci.sh build` | **PASS** (`sgl_npu_mega-0.3.2-cp312-cp312-linux_aarch64.whl`, 421K) |
| CPU unit tests (`tests/unit` + `benchlib/tests`) | `python3 -m pytest -q tests/unit` & `benchmark/benchlib/tests` | **PASS** (`tests/unit`: 342 passed, 245 subtests passed on `afe419b2`; `benchlib/tests`: 32 passed) |
| Static lint (errors only) | `pylint --rcfile=.pylintrc --disable=all --enable=E --disable=import-error ...` | **PASS** (**10.00/10**, 0 errors) |

---

## 2. Device Checks

| Case | Host | Result |
|---|---|---|
| Native operator device suite (all 5 `test_native_*.py`) | `19.11` | **PASS** (`Ran 8 tests in 635.455s — OK — CI passed`) |
| Server E2E smoke (`--skip-server-warmup`) | `19.11` | **PASS** (`E2E_SMOKE_OK`, `dispatch=['replay_draft_decode', 'replay_target_verify', 'target_verify']`, `0 Traceback`) |
| Host Contract (`SGLANG_NPU_MEGA_HOST_CONTRACT=1`) | `4.10` | **PASS** (`16 passed, 2 subtests passed` on `afe419b2`) |
| BS16 Arena & stability check (`1K/1K` MTP5) | `4.10` | **PASS** (`16/0 ok`, `accept=3.020`, `ITL avg/p50/p99 = 29.2 / 28.9 / 36.1 ms`, `1266.25 tok/s`, Arena peak **`754.3 MiB <= 832 MiB`**) |
| Slim-refactor TP8 regression (`50a0d46f`/`afe419b2`, MTP5 `1K/1K`) | `4.10` | **PASS** (`BS4`: `ITL 20.2/20.6/24.9 ms`, `509.58 tok/s`, `4/0 ok`; `BS8`: `ITL 24.3/23.8/30.9 ms`, `799.82 tok/s`, `8/0 ok`; both `dispatch.json` hit `replay_draft_decode: 8, replay_target_verify: 8`, zero regression vs `8d30eae2`) |

---

## 3. GSM8K Accuracy (200 Questions x 24 Points, `4.10`, `ctx=16384`)

> All 12 MK servers verified `dispatch.json` hitting `replay_draft_decode: 8, replay_target_verify: 8`; all 24 runs verified `total == 200`; **12/12 paired McNemar tests pass (`p >= 0.50`)**, and MK improves `TPOT p50` and `TPOT p99` across all 12 pairs.

### MTP 3

| BS | Acc Native | Acc MK | Wins/Losses/Ties | McNemar p | Accept (Native / MK) | TPOT p50 ms (Native / MK) | **TPOT p50 Delta** | TPOT p99 ms (Native / MK) | TTFT ms (Native / MK) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 99.00 (198/200) | 99.00 (198/200) | 1 / 1 / 198 | **1.0000** | 3.51 / 3.52 | 4.83 / **3.79** | **-21.6%** | 5.57 / **4.41** | 261.1 / 253.7 |
| 2 | 99.00 (198/200) | 99.00 (198/200) | 1 / 1 / 198 | **1.0000** | 3.51 / 3.52 | 6.32 / **5.60** | **-11.4%** | 7.98 / **7.56** | 268.5 / 300.3 |
| 4 | 99.00 (198/200) | 98.50 (197/200) | 0 / 1 / 199 | **1.0000** | 3.51 / 3.50 | 8.85 / **8.17** | **-7.7%** | 11.59 / **10.96** | 290.9 / 299.2 |
| 8 | 99.00 (198/200) | 99.00 (198/200) | 0 / 0 / 200 | **1.0000** | 3.51 / 3.51 | 14.14 / **13.79** | **-2.4%** | 19.97 / **19.88** | 366.1 / 372.1 |

### MTP 5

| BS | Acc Native | Acc MK | Wins/Losses/Ties | McNemar p | Accept (Native / MK) | TPOT p50 ms (Native / MK) | **TPOT p50 Delta** | TPOT p99 ms (Native / MK) | TTFT ms (Native / MK) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 99.00 (198/200) | 99.00 (198/200) | 1 / 1 / 198 | **1.0000** | 4.50 / 4.50 | 4.08 / **3.30** | **-19.1%** | 4.91 / **4.14** | 249.0 / 254.3 |
| 2 | 99.00 (198/200) | 99.00 (198/200) | 1 / 1 / 198 | **1.0000** | 4.50 / 4.50 | 5.60 / **4.93** | **-11.9%** | 7.88 / **6.78** | 282.9 / 279.2 |
| 4 | 99.00 (198/200) | 98.50 (197/200) | 0 / 1 / 199 | **1.0000** | 4.50 / 4.48 | 8.86 / **7.87** | **-11.1%** | 12.61 / **11.79** | 342.1 / 331.8 |
| 8 | 98.50 (197/200) | 97.50 (195/200) | 0 / 2 / 198 | **0.5000** | 4.48 / 4.48 | 13.52 / **12.85** | **-5.0%** | 21.00 / **18.67** | 420.6 / 380.2 |

### MTP 7

| BS | Acc Native | Acc MK | Wins/Losses/Ties | McNemar p | Accept (Native / MK) | TPOT p50 ms (Native / MK) | **TPOT p50 Delta** | TPOT p99 ms (Native / MK) | TTFT ms (Native / MK) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 99.00 (198/200) | 99.00 (198/200) | 1 / 1 / 198 | **1.0000** | 5.04 / 5.04 | 4.14 / **3.27** | **-21.0%** | 5.30 / **4.17** | 254.1 / 255.1 |
| 2 | 99.00 (198/200) | 99.00 (198/200) | 1 / 1 / 198 | **1.0000** | 5.03 / 5.04 | 5.59 / **4.90** | **-12.3%** | 8.12 / **7.30** | 292.0 / 289.4 |
| 4 | 99.00 (198/200) | 98.50 (197/200) | 1 / 2 / 197 | **1.0000** | 5.05 / 5.03 | 8.41 / **7.64** | **-9.2%** | 12.90 / **11.00** | 328.2 / 316.6 |
| 8 | 98.50 (197/200) | **99.50 (199/200)** | 2 / 0 / 198 | **0.5000** | 5.00 / 5.05 | 13.50 / **12.42** | **-8.0%** | 20.74 / **18.45** | 393.9 / 394.7 |

> **Per-sample Loss Root-Cause Closure (all 12 pairs / 2,400 samples)**:
> - **10 of 12 MK losses (83.3%) are AISBench regex comma-stripping false negatives** where MK computed the exact right answer:
>   - `qid=88` (`gold=8000`, 8 losses): MK outputs `The answer is 8,000`, extracted as `'000'`;
>   - `qid=62` (`gold=25000`, 2 losses in `MTP5 BS8` and `MTP7 BS4`): MK outputs `The answer is 25,000`, extracted as `'000'`.
> - The remaining 2 losses (`MTP5 BS4 qid=85`, `MTP7 BS4 qid=20`) and 9 MK wins (`qid=119` x8, `qid=20` x1) are symmetric `<think>` max-token truncation cases on ambiguous GSM8K questions.
> - Counting the 10 exact-answer comma formatting cases as correct yields **MK `2,381/2,400 (99.21%)` vs Native `2,374/2,400 (98.92%)`** (7 MK wins, 4 ties, 1 loss by 1 truncated sample in `MTP5 BS4`), confirming zero accuracy regression.

---

## 4. Performance Matrix (48 Points, `4.10`, 0 Failures)

> All 17/17 MK servers verified `dispatch.json` hitting `replay_*`.

### MTP 5 (24 Points)

| BS | Context | ISL/OSL | Accept (Native / MK) | TTFT ms (Native / MK) | TPS (Native / MK) | ITL avg/p50/p99 Native (ms) | ITL avg/p50/p99 MK (ms) | **ITL avg Delta** |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 256K | 1K/1K | 3.336 / 3.082 | 268.4 / 274.7 | 169.45 / **192.42** | 18.6 / 18.8 / 20.6 | **15.0 / 15.2 / 16.7** | **-19.4%** |
| 1 | 256K | 4K/2K | 3.153 / 3.360 | 353.9 / 358.0 | 164.36 / **211.91** | 18.6 / 18.6 / 21.1 | **15.2 / 15.2 / 17.6** | **-18.3%** |
| 1 | 256K | 16K/1K | 3.036 / 3.251 | 1410.2 / 1421.0 | 120.43 / **151.50** | 20.8 / 20.8 / 23.3 | **16.7 / 16.9 / 18.5** | **-19.7%** |
| 2 | 128K | 1K/1K | 3.336 / 3.082 | 390.5 / 415.9 | 293.19 / **305.28** | 20.2 / 20.1 / 22.3 | **17.0 / 16.7 / 19.5** | **-15.8%** |
| 2 | 128K | 4K/2K | 3.153 / 3.360 | 585.7 / 567.4 | 282.90 / **365.31** | 21.1 / 20.7 / 23.5 | **17.0 / 16.7 / 19.5** | **-19.4%** |
| 2 | 128K | 16K/1K | 3.238 / 3.096 | 1986.3 / 2023.9 | 204.13 / **218.87** | 24.7 / 22.2 / 25.1 | **21.3 / 19.0 / 22.4** | **-13.8%** |
| 4 | 64K | 1K/1K | 3.391 / 2.964 | 608.6 / 623.8 | 466.30 / **493.71** | 22.3 / 22.8 / 26.1 | **20.4 / 20.4 / 25.3** | **-8.5%** |
| 4 | 64K | 4K/2K | 3.213 / 3.077 | 1062.2 / 1158.5 | 489.29 / 484.35 | 24.0 / 23.5 / 26.4 | **20.9 / 20.5 / 24.5** | **-12.9%** |
| 4 | 64K | 16K/1K | 3.098 / 3.025 | 4252.7 / 3596.4 | 279.83 / **305.82** | 28.9 / 24.7 / 26.1 | **25.5 / 22.2 / 26.9** | **-11.8%** |
| 8 | 32K | 1K/1K | 3.145 / 2.953 | 804.8 / 848.9 | 710.17 / **737.71** | 27.4 / 27.8 / 31.2 | **24.8 / 24.5 / 32.0** | **-9.5%** |
| 8 | 32K | 4K/2K | 3.281 / 3.170 | 1773.3 / 1730.6 | 700.76 / **775.99** | 28.6 / 28.4 / 30.3 | **25.8 / 24.9 / 31.8** | **-9.8%** |
| 8 | 32K | 16K/1K | 2.968 / 2.956 | 5711.4 / 5811.8 | 391.22 / **428.39** | 37.9 / 29.5 / 31.6 | **35.9 / 27.0 / 31.5** | **-5.3%** |

### MTP 7 (24 Points)

| BS | Context | ISL/OSL | Accept (Native / MK) | TTFT ms (Native / MK) | TPS (Native / MK) | ITL avg/p50/p99 Native (ms) | ITL avg/p50/p99 MK (ms) | **ITL avg Delta** |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 256K | 1K/1K | 3.580 / 3.225 | 270.7 / 254.9 | 161.68 / **187.39** | 20.9 / 21.1 / 23.2 | **16.2 / 16.3 / 17.9** | **-22.5%** |
| 1 | 256K | 4K/2K | 3.318 / 3.571 | 370.9 / 369.8 | 151.50 / **199.97** | 21.2 / 21.2 / 23.0 | **17.1 / 17.1 / 20.1** | **-19.3%** |
| 1 | 256K | 16K/1K | 3.220 / 3.419 | 1424.7 / 1421.3 | 116.51 / **143.14** | 22.9 / 23.3 / 24.6 | **18.9 / 18.9 / 22.4** | **-17.5%** |
| 2 | 128K | 1K/1K | 3.580 / 3.225 | 407.0 / 430.1 | 271.50 / **280.05** | 23.0 / 22.7 / 25.4 | **19.2 / 19.1 / 21.5** | **-16.5%** |
| 2 | 128K | 4K/2K | 3.318 / 3.571 | 563.7 / 577.5 | 270.36 / **338.77** | 23.4 / 23.1 / 26.3 | **19.7 / 19.1 / 23.3** | **-15.8%** |
| 2 | 128K | 16K/1K | 3.430 / 3.243 | 2022.3 / 1947.0 | 188.10 / **208.08** | 28.8 / 26.2 / 30.7 | **23.9 / 21.6 / 24.1** | **-17.0%** |
| 4 | 64K | 1K/1K | 3.677 / 3.050 | 874.9 / 601.2 | 417.14 / **462.69** | 25.6 / 25.7 / 29.4 | **22.4 / 22.0 / 27.9** | **-12.5%** |
| 4 | 64K | 4K/2K | 3.387 / 3.255 | 1229.4 / 1163.7 | 462.90 / 453.31 | 26.4 / 26.4 / 27.9 | **23.2 / 22.8 / 27.4** | **-12.1%** |
| 4 | 64K | 16K/1K | 3.251 / 3.178 | 3575.7 / 3645.2 | 283.08 / **292.29** | 31.5 / 28.5 / 31.1 | **27.6 / 24.2 / 30.1** | **-12.4%** |
| 8 | 32K | 1K/1K | 2.996 / 3.035 | 841.1 / 795.1 | 629.70 / **790.79** | 31.1 / 31.7 / 35.2 | **26.9 / 26.8 / 33.9** | **-13.5%** |
| 8 | 32K | 4K/2K | 3.124 / 3.345 | 1660.8 / 1744.4 | 626.42 / **746.63** | 32.8 / 32.6 / 35.2 | **29.2 / 27.4 / 36.2** | **-11.0%** |
| 8 | 32K | 16K/1K | 3.237 / 3.232 | 5730.2 / 5915.7 | 379.81 / **387.29** | 43.6 / 34.4 / 37.8 | **40.5 / 30.1 / 36.1** | **-7.1%** |
