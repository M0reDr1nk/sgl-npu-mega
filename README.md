# Ascend NPU MegaKernel for SGLang

A map of this tree onto the execution contract below is in [docs/architecture.md](docs/architecture.md).

This provider registers GLM-5.2 target and NextN draft specs through the `sglang.srt.plugins` group. The entry point publishes architecture-to-spec paths. SGLang resolves those paths only when the provider is enabled, after model weight processing and KV allocation. A TP-wide preflight precedes building the execution objects.

## Build on Ascend A5

Use the matching community SGLang checkout and a Linux A5 environment with CANN,
SHMEM, PyTorch, torch_npu, Triton, CMake, setuptools, wheel and pybind11.
Use an isolated environment; do not install the old blockrt-runtime wheel
alongside blockrt. Use the runtime submodule, not a monolithic MegaKernel checkout.

```bash
export SG=/path/to/sglang PLUGIN=/path/to/sgl-npu-mega
source "$PLUGIN/scripts/set_env.sh"
bash "$PLUGIN/scripts/build.sh"
export MODEL=/path/to/GLM-5.2-ModelSlim
bash "$PLUGIN/scripts/launch.sh" off
# Stop the preceding service before each comparison:
bash "$PLUGIN/scripts/launch.sh" native
bash "$PLUGIN/scripts/launch.sh" decode_loop
```

Deploy the generated AI CPU manager using the site's CANN procedure before serving.
Keep the build directory on the machine that compiles kernels. Deploy with
`blockrt` plus the **platform** `sgl_npu_mega` wheel (native code under
``sgl_npu_mega/operators/runtime/``). Runtime sets ``MK_OPERATOR_HOME`` to that directory
automatically; serving hosts do not need a separate checkout or ``output/`` tree. Install the plugin on all TP ranks. If using an entry
point allowlist include `npu_megakernel`.

For environment variables and deployment, see [docs/wheel_only_environment.md](docs/wheel_only_environment.md). Package layout: [docs/wheel_layout.md](docs/wheel_layout.md). Build and wheel packaging for both repos: [docs/packaging_and_wheel_build.md](docs/packaging_and_wheel_build.md).

## Dispatch

Enable the target with `--enable-npu-megakernel`. Draft decode fusion is independently
opt-in via `SGLANG_NPU_FUSE_DRAFT_DECODE=1`. Do not set `MK_FUSED_DRAFT` or
`SGLANG_ASCEND_DRAFT_MODE`. `off_target` / `target` compare decode without NextN;
`off` / `native` / `decode_loop` compare stock, MK target only, and MK target plus
fused draft decode. All keep overlap; prefill and draft extend always use SGLang.

The plugin subclasses NPUCudaGraphBackend only for GLM target decode/verify
and NextN draft-decode runners. The host capture loop builds native fallback graphs
and separate BlockRT sessions for the supported BS=1 bucket. Only the native
forward is captured inside NPUGraph. BlockRT records on initialized template
buffers with the actual KV pools; it does not replay speculative tokens at capture.
Live eligibility is voted before MK replay. A miss uses the existing native graph
or eager path; replay failures propagate. The backend owns sessions until cleanup.
With N=7 the independent native extend provides d1 and hidden; one session computes
six suffix steps and EAGLE verifies eight rows. No fused extend or cross-round
candidate lease. Look for `capture_target_verify` / `replay_target_verify` and
`capture_draft_decode` / `replay_draft_decode` on all eight ranks. Unsupported sampling
should produce host_verify or host_decode and no draft replay on that request
(the dispatch log records first occurrences, not a per-request trace).
