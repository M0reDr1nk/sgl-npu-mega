# indexer_rope

`indexer_rope` is an A5 BlockRT graph operator for the GLM-5.2 DSA indexer.
It follows `RotaryPositionEmbedding` interleave mode from CANN ops-transformer
and SGLang's GPT-J-style path selected by GLM-5.2
`indexer_rope_interleave=True`.

The A5 vector function lives in `register/op_kernel/arch35/` and follows the
arch35 `InterleaveModeVF` structure: `__local_mem__`, `__VEC_SCOPE__`, MicroAPI
register loads/stores, FP32 arithmetic, and BF16 `CAST_RINT`.  It does not use
the legacy `pipe_barrier` API.

For every 128-value query/key head, it applies pairwise RoPE to the first 64 values and
copies the final 64 NoPE values unchanged.  The cache uses the compact layout
`[cos(32), sin(32)]`; the position input selects one cache row per token.

The operator is intentionally separate from the repository's generic `rope`:
the latter was not usable on the A5 runtime used for GLM-5.2 alignment.

## Build and test on A5

```bash
cd /path/to/megakernel
source set_env.sh
bash build.sh -p A5 -c

export DEVICE_ID=0
python python/blockrt/ops_test/test_indexer_rope.py
```

The test covers the TP=1 GLM layout (`Q heads=64`, `K heads=1`), nontrivial
positions, BF16 precision, and exact NoPE passthrough.
