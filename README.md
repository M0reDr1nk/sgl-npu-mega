# SGLang-NPU-Mega

[简体中文](README.zh.md)

Ascend NPU MegaKernels for [SGLang](https://github.com/sgl-project/sglang).
The plugin uses BladeRT to capture and replay graphs for small-batch target
decode, speculative verification and NextN draft decode.

Start SGLang with `--enable-npu-megakernel` to enable the plugin. SGLang
handles prefill, draft extend, sampling and token acceptance. If a batch has
no matching MegaKernel graph, SGLang uses its native execution path.

## Supported models

| Model | NPU | Parallelism | Batch size | Covered steps |
| --- | --- | --- | --- | --- |
| GLM-5.3, GLM-5.2 (ModelSlim W4A8) | Ascend 950 | TP8 | 1–16 | Target decode and verify, fused or stepwise NextN draft decode |

Both models use an `fp8_e4m3` KV cache with a page size of 128. NextN supports
3, 5 or 7 MTP steps. Fused draft decode requires top-k 1.

## Installation

### Requirements

- **Hardware** — 8 Ascend 950 NPUs for TP8. The build targets A5 (`AICORE_ARCH=c310`).
- **Runtime** — CANN 9.2.0 or later and a matching Ascend HDK 25.6.rc3.1 or later.
  Use Python 3.12 for the CANN 9.2.0 stack. The plugin itself requires Python 3.10 or later.
- **Build tools** — CMake 3.15 or later, a C++17 compiler, Python development headers,
  `setuptools`, `wheel` and `pybind11`.

These steps assume an existing SGLang environment with the
[NPU MegaKernel interface](https://github.com/sgl-project/sglang/pull/51708),
`torch`, `torch_npu`, Triton Ascend and `sgl-kernel-npu`. Use the same Python
interpreter and CANN installation for SGLang, BladeRT and the plugin.

```bash
export CANN_DIR=/usr/local/Ascend/cann-9.2.0
unset MEGA_KERNEL_HOME MK_SOURCE_DIR
source "$CANN_DIR/set_env.sh"
python3 -m pip install 'setuptools>=64,<80' wheel pybind11
```

### Installation order

**SGLang → BladeRT → sgl-npu-mega**. SGLang must be available for the
post-build check that imports the plugin's graph backend.

**1. Install BladeRT**

```bash
python3 -m pip install bladert==0.3.2.dev20261218 \
  --index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/
eval "$(python3 -m bladert.env)"
python3 -c 'from importlib.metadata import version; print(version("bladert"))'
```

The quick start uses static scheduling and requires no AICPU registration.
For dynamic scheduling, BladeRT attempts registration on import. If it fails,
run `mk-install-cann` with write access to the active CANN installation.

**2. Build and install sgl-npu-mega**

```bash
git clone https://github.com/sgl-project/sgl-npu-mega.git
cd sgl-npu-mega
PYTHON="$(command -v python3)" bash scripts/build.sh
cd ..
```

The script compiles the AscendC operators, installs and verifies the plugin,
and saves the wheel under `dist/sgl_npu_mega-*.whl`. For a clean rebuild, run `bash scripts/build.sh -c` from the repository root.
If you set `SGLANG_PLUGINS`, include `npu_megakernel` in the list.

## Quick start

Set `MODEL` to your local GLM-5.3 ModelSlim checkpoint. This example runs
target verification and fused NextN draft decode with 7 MTP steps on
eight Ascend 950 NPUs. It uses SGLang’s default overlap scheduling.

```bash
eval "$(python3 -m bladert.env)"
export MODEL=/path/to/GLM-5.3-W4A8
export PORT=8000

export SCHEDULING_MODE=static
export SGLANG_ENABLE_EMBED_REPLICATION=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
export SGLANG_NPU_MK_DRAFT_DECODE=1    # Run NextN draft decode on MegaKernel
export SGLANG_NPU_FUSE_DRAFT_DECODE=1  # Fuse the remaining draft steps into one graph

python3 -m sglang.launch_server \
  --model-path "$MODEL" --trust-remote-code \
  --device npu --tp-size 8 --attention-backend ascend \
  --quantization modelslim --kv-cache-dtype fp8_e4m3 --page-size 128 \
  --context-length 16384 --max-running-requests 1 \
  --chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static 0.67 \
  --cuda-graph-config '{"decode":{"backend":"full","bs":[1]}}' \
  --speculative-algorithm NEXTN --speculative-eagle-topk 1 \
  --speculative-num-steps 7 --speculative-num-draft-tokens 8 \
  --speculative-draft-model-quantization modelslim \
  --speculative-draft-kv-cache-dtype fp8_e4m3 \
  --host 127.0.0.1 --port "$PORT" \
  --enable-npu-megakernel
```

## Directory structure

```text
sgl-npu-mega/
├── sgl_npu_mega/
│   ├── integration/          # graph_backend, draft, policy, binding, routing, arg_gate, env, supported_models, audit, graph_registry, profile_follow, pd_decode, tensor_bind
│   ├── models/glm52/         # GLM-5.3/5.2 target / NextN: adapter, build, spec, weight loading, MTP graph and runtime
│   ├── layers/               # communicator, layernorm, linear, moe, quant_linear
│   ├── operators/
│   │   ├── native/           # operator contracts on the serving path (one TiledOperator per CANN operator)
│   │   └── ascendc/          # hand-written AscendC operator sources (moe_init_routing, pack_scatter_dsa_c8_kv) + the packaged runtime payload (ascendc_ops.so)
│   ├── paths.py              # operator payload resolution (wheel payload / output/ascendc)
│   └── _runtime_env.py       # compatibility import path for paths
├── scripts/
│   ├── build.sh              # CMake build + wheel packaging + install + clean-environment validation
│   ├── set_env.sh            # CANN / PYTHONPATH
│   ├── launch.sh             # start the SGLang server (mode name = target/draft implementation × whether draft is fused)
│   └── ci/                   # ci.sh, env.sh, run_glm52.sh, run_glm52_mtp.sh
├── tests/                    # unit (no NPU cards used), operators (test_native_*), models (GLM forward / MTP)
├── benchmark/                # bench CLI: perf + quality suites, configs, reports
├── docs/                     # architecture, integration, profile/logging, CI, etc.
└── report/                   # CI output directory (forward/MTP logs and JSON)
```

## Benchmarks

Install PyYAML and AISBench in the same Python environment and make sure
`ais_bench` is on `PATH`. Stop the quick-start server first. The harness
starts and stops its own servers. These GLM-5.3 presets compare native SGLang
and fused MegaKernel at **5 MTP steps** and concurrency 1, 2, 4, 8 and 16.

### Performance

Run from the parent directory of the checkout. The first two `bench` commands
preview the plan and load generator commands without starting a server.

```bash
cd sgl-npu-mega/benchmark
export MODEL=/path/to/GLM-5.3-W4A8
export PYTHON="$(command -v python3)"
export CANN_ENV="$CANN_DIR/set_env.sh"

./bench plan -c configs/runs/mega_perf_mtp5.yml
./bench run -c configs/runs/mega_perf_mtp5.yml --dry-run

./bench run -c configs/runs/sglang_perf_mtp5.yml --suite perf
./bench run -c configs/runs/mega_perf_mtp5.yml --suite perf
```

### GSM8K accuracy

In the same directory, prepare `data/gsm8k/test.jsonl` and `data/gsm8k/train.jsonl`
as described in the [benchmark runbook](benchmark/docs/runbook.md), then run
the 4-shot evaluation.

```bash
./bench run -c configs/runs/sglang_quality_gsm8k_mtp5.yml --suite quality
./bench run -c configs/runs/mega_quality_gsm8k_mtp5.yml --suite quality
```

Each run prints its directory under `results/<model>/`. Use `./bench report <run-dir>`
to regenerate a report or `./bench table <mega-run-dir> --baseline <sglang-run-dir>`
to compare performance. See the [artifact guide](benchmark/docs/artifacts.md) for output files.

## Documentation index

| Topic | Document |
| --- | --- |
| A5 native fused architecture, layer boundaries, replay and output ownership | [docs/architecture.md](docs/architecture.md) |
| Graph backend and mixed graph | [docs/graph_backend_mixed_graph.md](docs/graph_backend_mixed_graph.md) |
| Plugin integration: contracts, ownership, packaging and deployment | [docs/megakernel-plugin-integration.md](docs/megakernel-plugin-integration.md) |
| Profile usage: follow window, outputs and offline rerun | [docs/profile_usage.md](docs/profile_usage.md) |
| Profile and logging design | [docs/profile_and_logging_design.md](docs/profile_and_logging_design.md) |
| dump / debug environment variables | [docs/debug.md](docs/debug.md) |
| Environment variable list | [docs/envs_list.md](docs/envs_list.md) |
| CI orchestration | [docs/ci.md](docs/ci.md) |
| Performance and quality benchmarks | [benchmark/README.md](benchmark/README.md), [benchmark/docs/runbook.md](benchmark/docs/runbook.md) |

## License

Apache License 2.0, see [LICENSE](LICENSE).
