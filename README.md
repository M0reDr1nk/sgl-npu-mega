# SGLang-NPU-Mega

Ascend NPU MegaKernels for [SGLang](https://github.com/sgl-project/sglang).
The plugin uses BladeRT to capture and replay graphs for small-batch target
decode, speculative verification and NextN draft decode.

Start SGLang with `--enable-npu-megakernel` to enable the plugin. SGLang
handles prefill, draft extend, sampling and token acceptance. If a batch has
no matching MegaKernel graph, SGLang uses its native execution path.

## Supported models

| Model | NPU | Parallelism | Batch size | Covered steps |
| --- | --- | --- | --- | --- |
| GLM-5.3, GLM-5.2 (ModelSlim W4A8) | Ascend 950 | TP8 | 1–16 | Target decode and verify, fused or stepwise NextN draft decode (2–7 MTP steps) |

Both models use an `fp8_e4m3` KV cache with a page size of 128. NextN supports
2–7 MTP steps. Fused draft decode requires top-k 1. The megakernel admits batch
sizes 1–16 and at most 128 target verify tokens (`bs * (num_spec_steps + 1)`).
Larger configured shapes produce an argument-time warning and fall back to the
host graph while other batches keep using the megakernel.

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

**SGLang → BladeRT → sgl-npu-mega**. When SGLang is installed, the post-build
check also verifies importing the plugin's graph backend (otherwise that import
is skipped). Pass `--no-install` to `scripts/build.sh` to build the wheel into
`dist/` without modifying the active Python environment.

**1. Install BladeRT**

```bash
python3 -m pip install bladert==0.3.2.dev20261228 \
  --index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/
eval "$(python3 -m bladert.env)"
python3 -c 'from importlib.metadata import version; print(version("bladert"))'
```

The packed MLAPO path requires `bladert` `0.3.2.dev20261228` or later, which
recognizes the cross-core synchronization in `MlaPrologV3`.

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
and saves the wheel under `dist/sgl_npu_mega-*.whl`. For a clean rebuild, run
`bash scripts/build.sh -c` from the repository root. If you set
`SGLANG_PLUGINS`, include `npu_megakernel` in the list.

## Quick start

Set `MODEL` to your local GLM-5.3 ModelSlim checkpoint. This example runs
target verification and fused NextN draft decode with 7 MTP steps on
eight Ascend 950 NPUs:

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

Or use the launch helper (`mega_spec_fused_draft` is the default mode; pass
`ENABLE_RADIX_CACHE=1` to enable Radix Cache as in the test report, otherwise
`launch.sh` passes `--disable-radix-cache` for isolated cold-start runs):

```bash
MODEL=/path/to/GLM-5.3-W4A8 bash scripts/launch.sh mega_spec_fused_draft
```

## Testing

```bash
# CPU unit gate (no NPU required)
python3 scripts/ci/unit_tests.py

# Device operator tests (requires Ascend 950 + CANN + bladert)
DEVICE_ID=0 python3 -m unittest discover -s tests/operators -p 'test_native_*.py' -v

# Server smoke test (requires checkpoint + 8x Ascend 950)
MODEL=/path/to/GLM-5.3-W4A8 python3 -m pytest tests/e2e/test_glm53_server.py -v
```

## Directory structure

```text
sgl-npu-mega/
├── sgl_npu_mega/
│   ├── integration/          # binding, graph_backend, draft, policy, routing, arg_gate, pd_decode, tensor_bind, supported_models, env
│   ├── models/glm52/         # GLM-5.3/5.2 target & NextN: spec, build, adapter, sglang_bridge, model/layers, MTP graph & runtime
│   ├── layers/               # communicator, layernorm, linear, moe, quant_linear
│   ├── operators/
│   │   ├── native/           # CANN TiledOperator contracts for serving capture
│   │   ├── collectives/      # SDK / P2P AllReduce and CCU AllGather capture bindings
│   │   └── ascendc/          # hand-written AscendC kernels (moe_init_routing, pack_scatter_dsa_c8_kv, pack_scatter_dsa_index_k(_fold), split_last_dim)
│   └── paths.py              # operator payload resolution (wheel payload / output/ascendc)
├── scripts/                  # build.sh, launch.sh, model_constraints.py, set_env.sh, ci/unit_tests.py
├── tests/                    # unit/ (CPU gate), operators/ (device), e2e/ (server smoke)
├── docs/                     # architecture and environment variable reference
└── report/                   # GLM-5.3 verification report
```

## Documentation

- [Architecture, plugin boundary and mixed-graph backend](docs/architecture.md)
- [Environment variables](docs/envs_list.md)
- [GLM-5.3 accuracy and performance report](report/glm53-megakernel-test-report.md)

## License

Apache License 2.0, see [LICENSE](LICENSE).
