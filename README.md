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
export PYTHONPATH="$SG/python:${PYTHONPATH:-}"
git -C "$PLUGIN" submodule update --init --recursive
bash "$PLUGIN/build.sh"
export MEGA_KERNEL_HOME="$PLUGIN/output"
export LD_LIBRARY_PATH="$MEGA_KERNEL_HOME/lib:$MEGA_KERNEL_HOME:${LD_LIBRARY_PATH:-}"
export MODEL=/path/to/GLM-5.2-ModelSlim
bash "$PLUGIN/launch.sh" off
# Stop the preceding service before each comparison:
bash "$PLUGIN/launch.sh" native
bash "$PLUGIN/launch.sh" decode_loop
```

Deploy the generated AI CPU manager using the site's CANN procedure before serving.
Keep the build and source directories: static fusion uses the operator sources
and intermediate objects. The runtime wheel in this build contains the Python\nAPI; native libraries and AscendC objects are installed under MEGA_KERNEL_HOME.\nDo not deploy just the two wheels. Install the plugin on all TP ranks. If using an entry
point allowlist include `npu_megakernel`.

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
