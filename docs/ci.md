# CI

> The unified entry point is `scripts/ci/ci.sh`; see below for the orchestration details; `scripts/build.sh`, `scripts/launch.sh` and `scripts/set_env.sh` remain the build and launch entry points.

Orchestration lives in `scripts/ci/`, test cases in `tests/`. This split matches SGLang: `scripts/` handles building and installing, `scripts/ci/` handles how to run, and `tests/` holds the cases. SGLang's workflow matrix and nightly evaluation are not introduced here; `.github/workflows/` only holds this repository's own CPU gate and lint.

## Directory

```text
scripts/
  build.sh                 # CMake build + wheel packaging + install + clean-environment validation
  launch.sh                # start the SGLang server (mode name = target/draft implementation × whether draft is fused)
  set_env.sh               # CANN / PYTHONPATH
  ci/
    ci.sh                  # unified entry point: build / unit / operators / forward / all
    env.sh                 # CANN, device idle check, timeouts and process killing
    unit_tests.py          # CPU unit gate (pytest over tests/unit and benchmark/benchlib/tests)
    scope.py               # which stages a change needs, from its file list
    run_glm52.sh           # whole-network forward (one process per rank), then runs MTP
    run_glm52_mtp.sh       # standalone MTP entry point
tests/
  unit/                    # unit tests that do not occupy an NPU (AST boundaries, paths, gates, tensor binding, etc.)
  operators/               # test_native_*.py: device cases for native operators
  models/
    test_glm52_forward.py  # whole-network forward and --benchmark
    test_glm52_mtp.py      # MTP recursion
  e2e/
    test_glm53_server.py   # server smoke: launch, one completion, MegaKernel dispatch in the log
.github/workflows/
  unit-test.yml            # CPU unit gate on every PR and push
  lint.yml                 # pylint, errors only
```

The `tools/` directory has been deleted (the old `check_operator_parity.py` and `migrate_operators.py` no longer exist).

## Unified entry point

Run from the repository root. When no stage name is given, all four stages run: compile and package, CPU unit tests, native operators, whole-network. If a stage fails, the following stages are stopped.

```bash
bash scripts/ci/ci.sh                                   # build + unit + operators + forward
bash scripts/ci/ci.sh -c                                # clean build/output/dist and then rebuild
bash scripts/ci/ci.sh build                             # only run scripts/build.sh
bash scripts/ci/ci.sh unit                              # CPU unit gate only, no NPU needed
bash scripts/ci/ci.sh operators                         # native operator tests only, needs cards
bash scripts/ci/ci.sh ops                               # unit + operators
bash scripts/ci/ci.sh forward weights=synthetic         # whole-network, weights constructed in-process
bash scripts/ci/ci.sh forward model=/path/to/GLM 0 1    # real weights, cards 0 and 1
bash scripts/ci/ci.sh --devices 3,4 operators forward   # pin cards, skip the free-card wait
bash scripts/ci/ci.sh all -c                            # explicitly write all four stages
bash scripts/ci/ci.sh build ops forward model=/path tp=2 deviceid=0,1  # explicit stages + forward arguments
```

Argument classification (in `ci.sh`'s parsing order):

| Form | Where it goes |
| --- | --- |
| `-c` / `--clean` | passed to `scripts/build.sh` |
| `--devices <a,b>` or `<a-b>` | pins the device ids and skips the idle wait; the forward stage automatically adds `--no-preflight` and `deviceid=` |
| `model=` / `--model-path` / `tp=` / `deviceid=` / `weights=` / `--weights` / bare number | passed to `scripts/ci/run_glm52.sh` |
| Other positional arguments | passed to `python3 -m unittest <args> -v` as test module names (replacing the default `tests/operators` discovery) |

`weights=real` requires `model=`, or `export MODEL=` beforehand; `MODEL_PATH` only acts as an alias when `MODEL` is unset. When there is no `MODEL` and no `weights=` was written, forward and MTP use `weights=synthetic` (no checkpoint is read, parameters are constructed in-process); when `MODEL` is given and no `weights=` was written, it is still `weights=real`.

## What each stage does

**build**: `ci_resolve_python` finds an interpreter with `bladert` installed, then runs `PYTHON=<that interpreter> bash scripts/build.sh`. `scripts/build.sh` does the CMake install, builds the wheel in a temporary directory, runs `pip install --force-reinstall`, and validates in a clean environment from the wheel directory (see [Installation](../README.md#installation)). Wheel packaging pins `BUILD_OPERATOR_EXAMPLES=OFF`.

**unit**: runs [scripts/ci/unit_tests.py](../scripts/ci/unit_tests.py), which is pytest over two suites, each from its own working directory: `tests/unit` from the repository root and `benchlib/tests` from `benchmark/` (the harness imports `benchlib` as a top-level package and resolves `configs/...` relative to that directory). No CANN/NPU environment is imported and no card is waited for. With `--base <ref>` the same suites run in a worktree of `<ref>` and only failures that are new against it fail.

**operators**: first `ci_bootstrap_operator_test_env` (imports the CANN/NPU environment), then `ci_wait_devices_idle` checks for free cards (with `--devices` this becomes `ci_pin_devices`). Then:

```bash
python3 -m unittest discover -s tests/operators -p "test_native_*.py" -v   # changed to unittest <args> when ops arguments are given
```

**forward**: after `ci_bootstrap_wheel_test_env`, calls [scripts/ci/run_glm52.sh](../scripts/ci/run_glm52.sh). It runs `tests/models/test_glm52_forward.py` with one process per rank, and then runs `tests/models/test_glm52_mtp.py` with [run_glm52_mtp.sh](../scripts/ci/run_glm52_mtp.sh).

## The CPU gate, the contract test and the e2e smoke

- Modules under `tests/unit` that need `bladert`, `torch_npu` or the host SGLang skip themselves with a module-level `unittest.SkipTest` guard, so the same suite is collectable on a CPU runner. The gate also collects `tests/unit/test_forward_warmup.py` (pytest style) and `benchmark/benchlib/tests`, which `unittest discover` never collected.
- `tests/unit/test_sglang_contract.py` asserts the plugin surface with AST: the `register` entry point, both architecture bindings, `TARGET` / `NEXTN`, and the `MegaGraphBackend` / `Binding` methods. The host side is probed instead of gated: it runs whenever the three host modules that carry the NPU hooks (`sglang.kernels.plugin_kernels.npu.spec`, `sglang.srt.kernel_plugins.npu`, `sglang.srt.model_executor.runner_backend.utils`) import, and it skips itself, naming the modules it could not import, when they do not — a stock SGLang on a CPU runner does not have them. `SGLANG_NPU_MEGA_HOST_CONTRACT=1` keeps the strict mode, in which a host module that does not import, or a host symbol that is missing, fails the test instead of skipping it.
- `tests/e2e/test_glm53_server.py` launches the server through `scripts/launch.sh` (after `eval "$(python -m bladert.env)"`), sends one chat completion and asserts that `Ascend MK dispatch=` appears in the server log. It needs a checkpoint (`MODEL`) and cards, so `ci.sh` does not run it.
- `.github/workflows/unit-test.yml` runs the CPU gate on every PR and push; `lint.yml` runs pylint with errors only.
- `scripts/ci/scope.py` maps a change's file list to the stages it needs: documentation-only changes need none, an unrecognised path asks for every stage.

## Device checks and timeouts

`ci_wait_devices_idle` checks once every `CI_DEVICE_POLL_SEC` (default 8, clamped to 5–10 seconds):

- No card has any process in `npu-smi info`;
- No sglang among the process names in `top` and `npu-smi`.

If the conditions are not met it keeps waiting and does not kill the processes occupying the cards. When cards are pinned with `--devices`, this wait is skipped.

Process-level protection:

| Variable | Default | Purpose |
| --- | --- | --- |
| `FORWARD_STALL_SEC` | `180` | If a rank's log does not grow for this many seconds, kill that process group |
| `FORWARD_TIMEOUT` | `300` | Wall-clock limit for each rank / MTP start |
| `OP_TEST_STALL_SEC` | `120` | No-output limit for native operator cases |
| `OP_TEST_WALL_SEC` | `600` | Total wall-clock limit for native operator cases |
| `CI_DEVICE_POLL_SEC` | `8` | Free-card polling interval (5–10) |

## Running individually

```bash
bash scripts/ci/run_glm52.sh                         # at most 2 visible cards, starting from 0
bash scripts/ci/run_glm52.sh 0 1                     # TP2, cards 0 and 1
bash scripts/ci/run_glm52.sh tp=2 deviceid=0,1       # same shape as megakernel CI
bash scripts/ci/run_glm52.sh model=/path/to/GLM 0 1  # real checkpoint
bash scripts/ci/run_glm52.sh weights=synthetic       # do not read the checkpoint
bash scripts/ci/run_glm52.sh --no-preflight 3 4      # skip the free-card wait (the caller already pinned cards)

bash scripts/ci/run_glm52_mtp.sh 0 1
python tests/models/test_glm52_forward.py --tp_size 1 --rank 0 --device_id 0 --weights synthetic
python3 scripts/ci/unit_tests.py                        # CPU unit gate
python3 scripts/ci/unit_tests.py --base origin/develop  # only failures new against the base
python3 -m pytest tests/unit/test_sglang_contract.py -v   # host side runs whenever the host modules import
SGLANG_NPU_MEGA_HOST_CONTRACT=1 python3 -m pytest tests/unit/test_sglang_contract.py -v   # strict: a missing host module or symbol fails
MODEL=/path/to/GLM python3 -m pytest tests/e2e/test_glm53_server.py -v
```

Environment variables read by `run_glm52.sh`: `MODEL` / `MODEL_PATH`, `GLM_WEIGHTS` (`real` | `synthetic`, follows `MODEL` when unset), `NUM_LAYERS` (15), `ITERATIONS` (100), `BATCH_SIZE` (8), `MTP_TEST_ARGS` (`--iterations 100`), `OUTPUT_DIR` (default `<repo>/report`), plus the timeout variables in the table above.

Whole-network logs and `forward_results.json` are written to `report/`.

## Native A5 regression

Native cases call Torch/TorchNPU directly, and BladeRT records them as SDK sub-functions; they neither compile nor load
`ascendc_ops.so` (old name `blockrt_ops.so`), and do not require Catlass or SHMEM. First install BladeRT and the
pure-Python plugin wheel, then run them on an A5 environment with CANN and TorchNPU after pinning the card ids:

```bash
python -m unittest discover -s tests/unit -p 'test_*.py'
DEVICE_ID=0 python -m unittest discover -s tests/operators -p 'test_native_*.py'
```

| Case | Why it is kept and what it checks |
| --- | --- |
| `test_native_rms_norm_dynamic_mx_quant.py` | Checks three model widths, the E8M0 scale view and the downstream projection dependency, to prevent falling back to the old hand-written normalization |
| `test_native_swiglu_mx_quant.py` | Checks the tail block of the quantized fusion and the downstream projection; the BF16/MXFP8 Dense FFN is captured as three/five nodes respectively, validating construction, cross-operator dependencies and consecutive replay at M=1 and 8 |
| `test_native_grouped_matmul_swiglu_quant.py` | Checks W4/W8 expert routing changes, counting and prefix-sum semantics, covering W8 full-core synchronous MIX into the native Cube Down projection |
| `test_native_gather.py` | Checks the different core counts of SIMD/SIMT and non-rectangular tiling at the real vocabulary width; after changing the indices, validates the Embedding→RmsNorm dependency and the consecutive replay of the three outputs |
| `test_native_attention.py` | Checks BSND/TND, variable request boundaries / page tables / KV lengths, and validates Indexer→SparseAttention consecutive MIX resource reuse |
| `test_glm52_bridge.py` / `test_decode_loop.py` | Checks the request / recursion-step layout for BS1–4, physical KV slots, dynamic page tables and per-request admission; prevents multiple requests from wrongly reusing the first request's metadata |
| `tests/unit/test_weights.py` | Checks host weight borrowing and KV-B reconstruction, keeps an independent mathematical golden reference for the BF16 FFN, and prevents gate/up channel split errors |
| The remaining `tests/unit/` | Covers the plugin install gate, consistent TP capture commit and unified fallback, input updates, KV/output ownership, path resolution and payload probing, and the AST boundary that `integration/` must not import `models/` |

Operator cases validate MK replay against SDK eager outputs, and after changing the inputs they do consecutive commits without synchronization.
These tests do not replace TP8 Verify/Draft generation with real weights and the GSM8K comparison; performance tests run separately
and not concurrently with compilation, operator regression or profiling.
