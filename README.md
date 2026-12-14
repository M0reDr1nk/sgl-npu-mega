# sgl-npu-mega (Ascend NPU MegaKernel for SGLang)

SGLang's NPU MegaKernel plugin: it provides whole-network native graphs for the GLM-5.3/5.2 target / NextN draft, per-operator native tile contracts, on-demand hand-written AscendC/Triton operator payloads, and the graph backend and draft hooks on the SGLang side. The runtime and builder come from the `bladert` package.

## Supported models

| Model | Scenario | Hardware | TP | PP | BS | Context | MTP steps | Quantization | KV cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM-5.3/5.2 | Target decode / verify | Atlas A5 (Ascend950), CANN >= 9.2.0 | 8 | 1 | 1-16 | 16K / 64K / 256K | — | modelslim (W4A8) | fp8_e4m3 |
| GLM-5.3/5.2 | NextN MTP draft (fused / stepwise) | Same as above | 8 | 1 | 1-16 | 16K / 64K / 256K | 3/5/7 | modelslim (W4A8) | fp8_e4m3 |


## Installation

### Requirements

- **Platform**: Atlas A5 (`ENABLE_PLATFORM_A5=ON`, `AICORE_ARCH=c310`); `open_native_capture()` additionally requires `SCHEDULING_MODE=static` and a device name starting with `Ascend950`.
- **CANN**: 9.2.0 or newer; with the matching Ascend HDK 25.6.rc3.1 or newer.
- **Python**: `>=3.10`, with `blade==0.3.2` (a `pyproject.toml` dependency), `torch`, `torch_npu`, `pybind11`, `setuptools`, `wheel` already installed. All three repos must use the same interpreter and the same CANN.

### Order of the three repos

The order is fixed as **sglang → bladert → sgl-npu-mega**: install sglang first, because this repo's post-build validation imports the SGLang plugin path; install `bladert` first, because this repo's CMake uses `find_package(megakernel)` and `pyproject.toml` depends on `blade==0.3.2`. See [bladert/README.md] for the complete steps (including sglang wheel packaging, blade wheel packaging and AICPU registration).

Common environment:

```bash
export ROOT=/path/to/mega_oss
export PY=/path/to/python3
export CANN_DIR=/usr/local/Ascend/cann-9.2.0
source "$CANN_DIR/set_env.sh"
export PATH="$(dirname "$PY"):$PATH"
unset PYTHONPATH MEGA_KERNEL_HOME MK_SOURCE_DIR
```

### Building this repo

```bash
cd "$ROOT/sgl-npu-mega"
PYTHON="$PY" JOBS=32 bash scripts/build.sh -c      # -c cleans build/ output/ dist/ and then rebuilds
```

The AscendC payload inside the wheel lives at `sgl_npu_mega/operators/runtime` (`packaged_ascendc_root()` probes `operators/runtime`, `operators/ascendc`, `ascendc` in that order).

### Deployment and verification

```bash
source "$CANN_DIR/set_env.sh"
"$PY" -m pip install --force-reinstall --no-deps \
  sglang-*.whl blade-*.whl sgl_npu_mega-*.whl
eval "$("$PY" -m blade.env)"

cd /tmp
"$PY" - <<'PY'
import importlib.metadata as m
import sglang, blade, sgl_npu_mega
from sgl_npu_mega import operators
from sgl_npu_mega.integration.graph_backend import MegaGraphBackend
print(m.version("sglang"), m.version("blade"), m.version("sgl-npu-mega"))
print([e.name for e in m.entry_points(group="sglang.srt.plugins")])
PY
```

If `SGLANG_PLUGINS` (a comma-separated allowlist) is set, it must include `npu_megakernel`, otherwise the plugin will not be loaded.

During development / debugging you can use an editable install instead (this does not replace the wheel deployment path above):

```bash
cd "$ROOT/sgl-npu-mega"
"$PY" -m pip install -e . --no-build-isolation --no-deps
```

- An editable install carries no wheel payload, so `resolve_operator_home()` falls back to `<repo>/output/ascendc`; run `bash scripts/build.sh` once first (or make sure that directory contains `ascendc_ops.so` and `kernels/`).
- Verification: `sgl_npu_mega.__file__` should point at the repo; `load_native()` + `ensure_operator_home()` should resolve to `output/ascendc/ascendc_ops.so`; `python -m pytest tests/unit -q` should pass entirely.
- If a wheel was installed before and the old install's `RECORD` is missing, `pip uninstall sgl-npu-mega` reports `No files were found to uninstall`, and `site-packages/sgl_npu_mega/` shadows the editable finder. First manually delete `site-packages/sgl_npu_mega/`, `sgl_npu_mega-0.3.2.dist-info/`, `__editable__.sgl_npu_mega-0.3.2.pth`, `__editable___sgl_npu_mega_0_3_2_finder.py`, then reinstall.


### Operator payload resolution order

`sgl_npu_mega.paths.resolve_operator_home()`:

1. `operators/runtime` inside the wheel;
2. otherwise fall back to `<repo>/output/ascendc`.

No environment variable override is provided. At runtime initialization, `ensure_operator_home()` hands the result to blade via `blade.graph.constants.set_operator_home()`, then binds the operator names in `artifacts.json` / `kernels/*.o` to absolute `.o` paths via `blade.graph.artifacts.declare()`. To override the payload, install a different wheel rather than changing environment variables.

## Quick start

```bash
export MODEL=/path/to/GLM-5.3/5.2-ModelSlim        # required
bash scripts/launch.sh --print-config           # only print the resolved config, do not start the server
bash scripts/launch.sh sglang_spec              # baseline for comparison
bash scripts/launch.sh mega_spec_sglang_draft
bash scripts/launch.sh mega_spec_fused_draft    # default mode when no argument is given
```

`launch.sh` pins `--tp-size 8 --pp-size 1 --attention-backend ascend --quantization modelslim --kv-cache-dtype fp8_e4m3 --page-size 128`, and defaults to `--context-length 16384 --max-running-requests 1 --chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static 0.67 --port 18333`; the capture batch is given by `--cuda-graph-config`. Overridable environment variables: `STEPS` (default 7), `MEM`, `CONTEXT_LENGTH`, `HOST`, `PORT`, `PYTHON`, `MAX_RUNNING_REQUESTS`, `CUDA_GRAPH_BS` (default 1). Concurrency and the capture batch must be tuned together: a batch that is served but not captured falls back to eager, which is orders of magnitude slower and not comparable.

## Usage

### Launch modes and switches

`scripts/launch.sh` is the reference launch script provided by this repo; the mode name is its positional argument (for example `bash scripts/launch.sh mega_spec_fused_draft`; with no argument it defaults to `mega_spec_fused_draft`). When not using this script, just set the environment variables and launch arguments individually according to the same table.

The modes distinguish **two independent dimensions**: who executes the target / draft model computation (`sglang` / `mega`), and whether the draft's multiple steps are fused into a single MK graph (`fused` / `unfused`). The last four columns of the table are the corresponding settings you have to configure individually when not using `launch.sh`:

| Mode (`launch.sh` argument) | `SGLANG_NPU_MK_DRAFT_DECODE` | `SGLANG_NPU_FUSE_DRAFT_DECODE` | `--enable-npu-megakernel` | `--speculative-*` | Behavior |
| --- | ---: | ---: | --- | --- | --- |
| `sglang_nospec` | `0` | `0` | not added | not added | target / draft both run on SGLang, no speculative |
| `sglang_spec` | `0` | `0` | not added | added | target runs on SGLang, draft uses the host EAGLE |
| `mega_nospec` | `0` | `0` | added | not added | target runs on MK, no speculative |
| `mega_spec_sglang_draft` | `0` | `0` | added | added | target runs on MK, draft uses the host EAGLE |
| `mega_spec_fused_draft` | `1` | `1` | added | added | target and draft both run on MK, the N−1 steps fused into one graph |
| `mega_spec_no_fuse_draft` | `1` | `0` | added | added | target and draft both run on MK, one graph per step |

- `SGLANG_NPU_MK_DRAFT_DECODE=1`: MK executes the draft model (switches the model implementation).
- `SGLANG_NPU_FUSE_DRAFT_DECODE=1`: fuses the recursive N−1 steps into a single MK graph (switches loop ownership).
- Fusing requires MK to take over the draft model first: `FUSE=1` with `MK_DRAFT=0` raises an error outright; when `MK_DRAFT` is unset it follows `FUSE`.
- Stepwise mode (`mega_spec_no_fuse_draft`) selects one single-step MK Session per round. The backend replays each step, and the native `draft_forward()` loop handles sampling. Fused mode uses `MegaGraphBackend.replay()` and supports top-1 only. Draft Extend continues to run natively.

#### Enabling on an existing sglang launch command

`launch.sh` merely assembles the "required arguments + mode switches + capture configuration" below; when maintaining a launch script by hand, add the same three blocks:

1. **Environment variables (mode switches)**
   - `SGLANG_NPU_MK_DRAFT_DECODE` (0/1): whether MK executes the draft model; when unset it follows `SGLANG_NPU_FUSE_DRAFT_DECODE`.
   - `SGLANG_NPU_FUSE_DRAFT_DECODE` (0/1): whether the recursive steps are fused into a single MK graph; `FUSE=1` requires `DRAFT=1` as well, otherwise startup fails with an error.
   - `SCHEDULING_MODE=static` (read by blade at import time; `static` is the default, an externally preset value overrides it).
   - `SGLANG_ENABLE_EMBED_REPLICATION=1`, `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0`: admission conditions for the MK binding.
   - `SGLANG_PLUGINS`: only needed when using an allowlist, and it must include `npu_megakernel`.
   - Troubleshooting only: `SGLANG_NPU_MK_TP_VOTE` (`replicated` default / `auto` / `always`), see [docs/debug.md](docs/debug.md).
2. **Required launch arguments**: `--device npu --tp-size 8 --pp-size 1 --attention-backend ascend --quantization modelslim --kv-cache-dtype fp8_e4m3 --page-size 128 --enable-npu-megakernel` (the TP constraint is determined by the model's `ModelConstraints`).
3. **Graph capture and draft**: `--cuda-graph-config '{"decode":{"backend":"full","bs":[1,2,4,8]}}'`. Keep `--max-running-requests` at or below the largest captured batch size. A batch without a matching MK Session uses the available native graph or native eager execution. When enabling draft, add `--speculative-algorithm NEXTN --speculative-eagle-topk 1 --speculative-num-steps N --speculative-num-draft-tokens N+1 --speculative-draft-model-quantization modelslim --speculative-draft-kv-cache-dtype fp8_e4m3`.

Minimal example for fused draft (`mega_spec_fused_draft`):

```bash
SCHEDULING_MODE=static \
SGLANG_ENABLE_EMBED_REPLICATION=1 \
SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0 \
SGLANG_NPU_MK_DRAFT_DECODE=1 \
SGLANG_NPU_FUSE_DRAFT_DECODE=1 \
"$PY" -m sglang.launch_server --model-path "$MODEL" --trust-remote-code \
  --device npu --tp-size 8 --pp-size 1 --attention-backend ascend \
  --quantization modelslim --kv-cache-dtype fp8_e4m3 --page-size 128 \
  --enable-npu-megakernel \
  --speculative-algorithm NEXTN --speculative-eagle-topk 1 \
  --speculative-num-steps 5 --speculative-num-draft-tokens 6 \
  --speculative-draft-model-quantization modelslim \
  --speculative-draft-kv-cache-dtype fp8_e4m3 \
  --cuda-graph-config '{"decode":{"backend":"full","bs":[1,2,4,8]}}' \
  --max-running-requests 8
```

For stepwise draft, set `SGLANG_NPU_FUSE_DRAFT_DECODE` to `0`; whenever the target runs on MK (`mega_nospec`), keep `--enable-npu-megakernel` and drop `--speculative-*`; for a pure sglang baseline, set neither switch and do not add `--enable-npu-megakernel`.

After startup, check the logs to confirm: you should see `NPU megakernel architecture=... role=... mode=...`, and at runtime `Ascend MK dispatch`. If there are only decline info/warning messages without the former, MK was not installed for this configuration and the server is still on the native NPU path.
- The launch mode only accepts the canonical names in the table above; any other value raises `Unknown launch mode` outright.
- The launch mode names and `draft_mode()` inside `integration/policy.py` are two separate things; the values of `draft_mode()` are not launch aliases, do not mix them.
- `MK_FUSED_DRAFT` and `SGLANG_ASCEND_DRAFT_MODE` are retired switches: as soon as either appears in the environment, `draft_mode()` raises an error outright.

See [docs/ci.md](docs/ci.md) for CI and test commands, stages and environment variables.

## Repository boundaries

| Repository | Owns | Docs |
| --- | --- | --- |
| **bladert** | Common graph capture, dependency graph, native sub-function compilation and caching, device static/dynamic scheduling, AICPU payload | [bladert/README.md](../megakernel/README.md) |
| **sgl-npu-mega** (this repo) | SGLang plugin entry point, GLM-5.3/5.2 weight and KV zero-copy binding, model group graphs, per-operator native tile contracts, on-demand hand-written AscendC/Triton payloads | This README, [docs/architecture.md](docs/architecture.md) |
| **sglang** | Framework, scheduler, KV pool, graph runner lifecycle; discovers plugins only through the `sglang.srt.plugins` entry point | [sglang/README.md](../sglang/README.md) |

`pyproject.toml` registers `npu_megakernel = "sgl_npu_mega:register"` under `sglang.srt.plugins`. `register()` publishes the architecture mappings to `models/glm52/spec.py` and installs profile-follow and the argument-parsing warning gate (`arg_gate`), without importing models or initializing the NPU. `Binding.graph_backend()` installs the NextN draft runtime when it creates the Draft graph backend. SGLang selects the Target or NextN provider lazily by architecture.

## Directory structure

```text
sgl-npu-mega/
├── sgl_npu_mega/
│   ├── integration/          # graph_backend, draft/draft_step, policy, binding, routing, arg_gate, env, supported_models, audit, graph_registry, profile_follow, pd_decode, tensor_bind, preflight_log
│   ├── models/glm52/         # GLM-5.3/5.2 target / NextN: adapter, build, spec, weight loading, MTP graph and runtime
│   ├── layers/               # communicator, layernorm, linear, moe, quant_linear
│   ├── operators/
│   │   ├── native/           # operator contracts on the serving path (one TiledOperator per CANN operator)
│   │   └── ascendc/          # hand-written AscendC operator sources (currently only moe_init_routing) + the packaged runtime payload (ascendc_ops.so)
│   ├── paths.py              # operator payload resolution (wheel payload / output/ascendc)
│   └── _runtime_env.py       # compatibility import path for paths
├── scripts/
│   ├── build.sh              # CMake build + wheel packaging + install + clean-environment validation
│   ├── set_env.sh            # CANN / PYTHONPATH
│   ├── launch.sh             # start the SGLang server (mode name = target/draft implementation × whether draft is fused)
│   └── ci/                   # ci.sh, env.sh, run_glm52.sh, run_glm52_mtp.sh
├── tests/                    # unit (no NPU cards used), operators (test_native_*), models (GLM forward / MTP)
├── benchmark/                # bench CLI: perf + quality suites, configs, reports
├── docs/                     # architecture, integration, profile/DFX, CI, known issues, etc.
└── report/                   # CI output directory (forward/MTP logs and JSON)
```

## Benchmark testing

The entry point is the `bench` CLI in [benchmark/](benchmark/).

```bash
cd benchmark
./bench config show -c configs/runs/sglang_perf_mtp5.yml
./bench plan        -c configs/runs/sglang_perf_mtp5.yml
./bench run         -c configs/runs/sglang_perf_mtp5.yml --dry-run
./bench run         -c configs/runs/sglang_perf_mtp5.yml --suite perf
./bench run         -c configs/runs/sglang_perf_mtp5.yml --suite perf --loadgen aiperf
./bench run         -c configs/runs/mega_quality_gsm8k_mtp5.yml --suite quality
./bench run         -c configs/runs/sglang_perf_mtp5.yml --resume --only isl1024 --no-stop
./bench report      results/<run-dir>

# server lifecycle
./bench serve modes|start|status|stop -c <cfg>
./bench wait --check -c <cfg>
```

Ready-to-use `configs/runs/*.yml`:

- perf: `sglang_perf_mtp5.yml`, `mega_perf_mtp5.yml`
- quality: `sglang_quality_gsm8k_mtp5.yml`, `mega_quality_gsm8k_mtp5.yml`
- quick: `quick.yml`
- accept stability: `accept_stability.yml`

Run results go to `results/`; see [benchmark/docs/runbook.md](benchmark/docs/runbook.md) and [benchmark/docs/artifacts.md](benchmark/docs/artifacts.md) for commands and artifact descriptions.

## Runtime environment variables

### Read by this repo

| Variable | Default | Purpose |
| --- | --- | --- |
| `SGLANG_NPU_MK_DRAFT_DECODE` | follows `FUSE` | `1` means MK executes the draft model; only `0`/`1` are allowed, any other value raises an error; `FUSE=1` with this variable `0` raises an error |
| `SGLANG_NPU_FUSE_DRAFT_DECODE` | `0` | `1` fuses the recursive N−1 steps into a single MK graph; only `0`/`1` are allowed, any other value raises an error |
| `MK_CACHE_DIR` | `${XDG_CACHE_HOME:-~/.cache}/megakernel` | blade's compilation/operator cache root; pointing it at an existing cache directory reuses build artifacts; use an absolute path and set it before process startup (read at import time) |
| `SGLANG_ASCEND_MK_WORKSPACE_MAIN_MIB` | `0` | Shared workspace arena capacity for main-model MK static graphs, in MiB |
| `SGLANG_ASCEND_MK_WORKSPACE_DRAFT_MIB` | `0` | Shared workspace arena capacity for MTP draft MK static graphs, in MiB |
| `SGLANG_ASCEND_MK_SHARE_WORKSPACE_ROLES` | `0` | When `1`, main model and MTP share a single arena sized to `max(main, draft)` |
| `MK_SHARE_HOST_W_VC` | `0` | When `1`, borrow native BF16 V-projection weights after layout and value verification; falls back to plugin copy if verification fails |
| `MK_CCU_ALLGATHER_BUFFER_MIB` | `200` | HCCL group buffer size (1–256 MiB) for A5 SDK AllGather; must match across TP ranks. When non-default and a collective payload exceeds it, capture declines and falls back to native |

Note: `scripts/launch.sh` enables the MK memory optimizations by default in all MK modes (`SGLANG_ASCEND_MK_WORKSPACE_MAIN_MIB=896`, `SGLANG_ASCEND_MK_WORKSPACE_DRAFT_MIB=208`, `MK_SHARE_RECYCLABLE_INTERMEDIATES=1`, `MK_CCU_ALLGATHER_BUFFER_MIB=32`, `MK_SHARE_HOST_W_VC=1`); callers can override any variable externally.

The voting policy `SGLANG_NPU_MK_TP_VOTE` is a troubleshooting switch (default `replicated`; PD decode automatically forces `always`) and does not change the recommended configuration for normal deployments; see [docs/debug.md](docs/debug.md) for its semantics and use cases.

## Documentation index

| Topic | Document |
| --- | --- |
| A5 native fused architecture, layer boundaries, replay and output ownership | [docs/architecture.md](docs/architecture.md) |
| Backend plugin and mixed graph | [docs/backend_plugin.md](docs/backend_plugin.md) |
| Profile collection | [docs/profile.md](docs/profile.md) |
| profile / DFX / logging design | [docs/dfx_profile_log_design.md](docs/dfx_profile_log_design.md) |
| dump / debug environment variables | [docs/debug.md](docs/debug.md) |
| Environment variable list | [docs/envs_list.md](docs/envs_list.md) |
| Dual wheel boundary, wheel packaging and runtime environment variables | [docs/packaging_and_wheel_build.md](docs/packaging_and_wheel_build.md) |
| CI orchestration | [docs/ci.md](docs/ci.md) |
| Known issues | [docs/known_issues.md](docs/known_issues.md) |
| Performance and quality benchmarks | [benchmark/README.md](benchmark/README.md), [benchmark/docs/runbook.md](benchmark/docs/runbook.md) |

## License

Apache License 2.0, see [LICENSE](LICENSE).
