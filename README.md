# Ascend NPU MegaKernel for SGLang

A map of this tree onto the execution contract below is in [docs/architecture.md](docs/architecture.md).

This provider registers GLM-5.2 target and NextN draft specs through the `sglang.srt.plugins` group. The entry point publishes architecture-to-spec paths. SGLang resolves those paths only when the provider is enabled, after model weight processing and KV allocation. A TP-wide preflight precedes building the execution objects.

## Install

Use the SGLang checkout with the NPU plugin interface and an Ascend A5 / ModelSlim inference environment. In a fresh environment, set the following variables to absolute checkout paths. Remove any old monolithic BlockRT source tree from PYTHONPATH.

```bash
export SG=/path/to/sglang
export PLUGIN=/path/to/sgl-npu-mega
git -C "$PLUGIN" submodule update --init --recursive
export BLOCKRT_PROVIDER_ROOT="$PLUGIN"
cmake -S "$PLUGIN" -B "$PLUGIN/build" -DASCEND_TOOLKIT_HOME="$ASCEND_TOOLKIT_HOME"
cmake --build "$PLUGIN/build"
export MEGA_KERNEL_HOME="$PLUGIN/output"
export LD_LIBRARY_PATH="$MEGA_KERNEL_HOME/lib:$MEGA_KERNEL_HOME:${LD_LIBRARY_PATH:-}"
python -m pip install --no-deps "$PLUGIN/3rdparty/megakernel" "$PLUGIN"
export PYTHONPATH="$SG/python:${PYTHONPATH:-}"
python -c 'from importlib.metadata import entry_points; print(list(entry_points(group="sglang.srt.plugins", name="npu_megakernel")))'
python -c 'from blockrt import load_native; load_native(); from sgl_npu_mega import operators'
```

The runtime README lists the CANN, SHMEM, native build and AI CPU deployment prerequisites. If the environment sets a SGLang plugin allowlist, include `npu_megakernel` in it.

## Run

```bash
export MODEL=/path/to/GLM-5.2-ModelSlim
"$PLUGIN/launch.sh" off           # upstream model and upstream NextN
"$PLUGIN/launch.sh" native        # MK target, host NextN
"$PLUGIN/launch.sh" decode_loop   # MK target, independent extend and one MK draft decode
"$PLUGIN/launch.sh" fused_extend  # optional colocated extend and suffix fusion
```

Start one configuration at a time. Use `off_target` and `target` for decode with speculative decoding disabled. The launcher keeps scheduling overlap enabled, replicates the input embedding on all ranks for both sides of the comparison, and disables the SGLang prefill and decode graph backends. Logs report the installed role, and the first hit for each route on each TP rank. Check `dispatch=decode_loop` and `dispatch=target_verify` on all eight ranks. An unsupported batch can use the host implementation. `SGLANG_ASCEND_AUDIT_DIR` enables synchronous per-rank storage and metadata snapshots for an accuracy run.

## Execution contract

- `sgl_npu_mega/integration` checks model, layout, slots and sampling, then binds the host's already loaded weights and KV. SGLang retains the allocator, request lifetime, dispatch streams, sampling, verify and bonus token.
- `models/glm52` and `layers` implement GLM and NextN in terms of `operators`. `sgl_npu_mega/operators/python` wraps and registers the ops, `operators/triton` holds Triton kernels, and `operators/ascendc` holds the native registration, tiling, kernel sources, and `CMakeLists.txt`. Model-specific graph recipes call BlockRT for capture, cache and replay. The provider links operator registration into `blockrt_ops.so` against the same runtime registry.
- In `decode_loop`, the independent extend returns a global top-1 seed and hidden state. One graph invocation writes that seed into column zero, computes the remaining N−1 global top-1 tokens, and returns all N columns. The host copies the result before another replay. With N=7, verify consumes eight rows including the root. Each recurrent step writes a host-provided physical slot. Its first step computes its index locally and subsequent steps reuse the index under the model's IndexShare policy.
- In the optional colocated fused mode, A=3 selects row 2 from an eight-row extend. The next six queries have one row each. Admission checks the entire future write range against the request's current allocation. The next draft consumes the published chain once.
- Both the indexer and MLA pool must expose 128 token slots per page. The graph's block table has 128 page columns. Per-layer MLA/index-K/scale buffers share storage with SGLang. Grammar, logprobs, non-greedy input, incompatible layouts and translated slots decline admission. PD decode additionally checks a real completed host transfer and uses decode-local slots. Validate the transfer on hardware before enabling this route in production.

Model, layer and Ascend operator sources are derived from MegaKernel commit `c9cf3646627723045887c15323cfe72403a7c6d9`. The separately installed BlockRT runtime supplies graph execution.

## MTP execution owner

The NextN binding implements local eligibility and the default decode/extend executor. SGLang's EAGLE runtime owns the TP vote, PD readiness, verify handoff, selected hidden and the single-consumer chain. The executor receives the current physical slots and selected row, prepares one packed handoff, then invokes the GLM runner once. A replacement graph runner can install phase-specific executors at startup. The provider's `blockrt_owns_graphs` gate currently admits only disabled SGLang graph backends. Keep this gate until the alternative backend can elect buckets before writes and drive its own capture and replay.
