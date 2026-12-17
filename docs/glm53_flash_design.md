# GLM-5.3-Flash MegaKernel integration

This guide covers the GLM-5.3-Flash provider on Ascend 950DT with standard CANN 9.2.0 or 9.2.1+. See the [plugin architecture](architecture.md) and [SGLang integration guide](megakernel-plugin-integration.md) for the shared lifecycle.

## Registration and admission

The target has 45 layers, including 34 KDA layers and 11 DSA/KPool layers, four residual streams, MXFP8 projections and a 288-expert MoE. NextN supplies one speculative layer.

[Model descriptors](../sgl_npu_mega/integration/supported_models.py) register `Glm5NextForConditionalGeneration` and `Glm5NextForConditionalGenerationNextN` by import path. Registration does not load Torch or initialize an NPU. Both argument validation and `open_role` check the same constraints. The provider requires 512-token logical pages, BF16 KV, and TP 1, 2, 4 or 8. Speculative execution supports one to seven steps with top-k 1. A single step has no recurrent suffix, so NextN stays native. DSA may expose a compressed 128-token physical KV view. The page table and the captured KV view must agree.

The adapter borrows detached host weights and declares their storage as graph inputs. `Binding.build` checks the addresses and sizes of every original weight and registered buffer, including nonpersistent buffers. A missing or moved storage aborts installation. These checks cannot detect an in-place change to the values.

## Execution and ownership

SGLang owns prefill, Draft Extend, scheduling and native graphs. `MegaGraphBackend` keeps the native graph for every bucket. Both bridges implement the common layout, capture and replay methods. Their strategies also coordinate model-specific collective setup, tuning and session lifetime.

| Path | Execution |
| --- | --- |
| Target Decode and Verify | Record the full target in `_sessions`. Verify can publish a `VocabShard` when the host supports it and all ranks agree. Decode and remaining buckets return full logits. |
| Fused Draft | `NpuEagleDraftRuntime` selects an exact bucket before host staging. Replay checks the staged addresses and returns the complete token chain. Local top-1 packs values and index words into one AllGather for compatible unpadded TP shards of width 19360 and 5 to 16 rows. Other shapes use full logits. |
| Stepwise Draft | Select a single-step graph from `_step_sessions` for the live batch before padding. Validate all carried indices, KV slots and per-step metadata before approving the round. The host EAGLE loop and logits processor handle sampling. |

The shared runtime checks current PD handoffs. The GLM-5.3-Flash step planner conservatively declines PD rounds. A missing bucket or a padded batch stays on the host. Address drift raises `AddressChangedError` before replay. Output buffers alternate between two generations.

## Capture and communication

- `TargetCacheGuard` checks per-layer KV, KDA and KPool views before refresh. Detached views keep distinct offsets. KPool refresh uses a constant number of vectorized operations, although scratch selection can compare up to a quadratic number of row pairs.
- Triton handles KDA refresh, KDA preseed and KPool reads and writes for eligible shapes. A separate four-step Draft kernel supports warmup and eager fallback. Verify requires at least one scratch slot per row. Multi-row Decode validates a contiguous active prefix on each call before updating persistent state.
- `StaticSession` rejects unrecorded writes and missing dependencies. The shared native registry maps `aten::where.self` to SelectV2 and `aten::gather` to GatherElements. A failed export can leave an eager result without a recorded producer, so the dependency check must remain enabled.
- TP ranks compare plans and binary SHA-256 digests over the CPU group. Unsupported layouts decline collectively. Unclassified capture failures abort publication. Invalid tuning settings fail across ranks. Inconsistent settings or missing capabilities disable tuning.
- [Target Verify](../sgl_npu_mega/models/glm53_flash/glm53_flash_target_graph.py) enables `kda_conv_recurrent_onorm` by default for contiguous supported inputs with any positive batch size, eight local heads, head dimension 128 and width 4, 6 or 8. The kernel launches eight vector blocks per batch row, up to 64 blocks. Set `SGLANG_GLM53_FLASH_MK_FUSE_KDA=0` before capture to use the native chain. Decode and Draft are unaffected.
- Verify uses OneShot through 192 KiB inclusive. At TP8 with five speculative steps, BS4 uses OneShot (192 KiB) and BS8/BS16 use TwoShot (384/768 KiB). The aligned TP8 Draft suffix on 64 lanes retains its 64 KiB OneShot ceiling. TwoShot uses a separate 9 MiB channel and supports aligned payloads up to 2 MiB. Graph owners coordinate peer closure before freeing exported storage. Failed releases disable the channel and retain the handles.
- Narrow projections use Cube kernels. Every batch uses CANN `MoeInitRoutingV3`. Verify projections and packed Draft top-1 gathers use CANN Slice. PoolKeyIndexer uses the installed CANN operator. Capability checks inspect OPP metadata for fused KDA and quantization kernels.

## Launch and historical measurements

```bash
MODEL=/path/to/GLM-5.3-Flash-w8a8-mxfp8 MODEL_PROFILE=glm53_flash TP_SIZE=8 MEM=0.65 STEPS=5 \
  MAX_RUNNING_REQUESTS=16 CUDA_GRAPH_BS=1,4,8,16 CONTEXT_LENGTH=32768 CHUNKED_PREFILL_SIZE=7680 \
  bash scripts/launch.sh mega_spec_fused_draft
```

The following results come from the 2026-12-15 comparison of `ddae295a` and Native on 4.10 using eight Ascend 950DT devices, MTP 5, BS16 and 1K input and output lengths. They predate the current integration.

| Metric | Historical result |
| --- | --- |
| Full mean ITL | 28.45 ms, 15.09% lower than Native |
| CW mean ITL | 28.13 ms, 16.76% lower than Native |
| TPOT and output rate | 9.1 ms, 109.89 tokens/s per user, 1,436.46 tokens/s total |
| Mean acceptance length | 3.173, with no Verify or Draft fallback on any rank |
| GSM8K | 125/128 (97.66%, no unparsed answers), 97.04% on all 1,319 questions versus 96.82% for Native |

See the [environment list](envs_list.md) for `SGLANG_NPU_MK_DRAFT_DECODE`, `SGLANG_NPU_FUSE_DRAFT_DECODE` and `SGLANG_GLM53_FLASH_MK_STATIC_TUNING`.
