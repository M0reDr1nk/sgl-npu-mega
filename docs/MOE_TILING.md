# MoE experts per tile

> **现行契约（2026-12-07 按代码核对）。** 插件侧已没有 `operators/python/moe_tiling.py`；
> 这个值现在由 blade 在编译期写进 `SessionDesc.dynamicCallback.moeExpertsPerTile`
> （`blade/graph/compile/runtime.py`）：遍历所有 routed 节点，读取其 `expert_tile_count`
> 属性，要求全图只有一个值，否则报错；没有 routed 节点时取 1。
>
> 只在**动态调度**下设置：`blade.graph.compile.scheduling.moe_callback_options()` 在
> `SCHEDULING_MODE=static` 时返回 `callback=None`，静态执行不调用 AICPU 回调，
> 该字段保持默认 1 且不参与调度。服务路径是 `static`。
>
> 下面保留开源样例原文。其中
> `experts_per_tile = ceil(min(num_experts, batch_size * topk) / 32)`
> 已废弃，它会随 batch 变化；原文里的 `operators/python` 路径同样已撤销。


The group width is always derived from the captured routed row count
(`batch_size * topk`):

```text
experts_per_tile = ceil(min(num_experts, batch_size * topk) / 32)
```

This keeps the maximum number of active groups at 32. For example, draft with
`batch_size=1, topk=8` uses one expert per tile, while verify with
`batch_size=8, topk=8` uses two experts per tile.

The computed value applies to W4A8 gate/up, grouped SwiGLU+MX quantization,
and W4A8 down. Direct C++ graph callers can supply the `experts_per_tile` op
attribute; use the same value throughout the routed up/SwiGLU/down chain and
the callback context.

For E experts and width G, each operator has ceil(E/G) scheduler tiles.
With 256 experts, G=4 reduces the three operators from 768 to 192 static tiles.
At runtime the callback compacts active experts into leading group tiles. GMM
preserves each selected expert's individual weight and scale offsets; SwiGLU
processes the corresponding contiguous routed-row range. Partial final groups
are supported. Larger groups reduce parallelism, which is why automatic mode
keeps draft at G=1 and only groups when the maximum active-expert count exceeds
the 32 available AIC cores.

The device argument ABI has changed. Rebuild and install matching host and
device artifacts using the repository's A5 build/install workflow before use;
do not mix old kernel objects with new host tiling. Restart the process after
changing the setting, since already captured graphs retain their tiling.

CPU regression tests (after building the two registration targets):

```bash
python3 -m unittest tests.operators.host.test_moe_tiling_config -v
for test in test_moe_expert_tiles test_moe_ub_fusion; do
  g++ -std=c++17 -O0 -Iblade/builder/include -Iblade/runtime/include \
    -Iexamples/operators -I"$ASCEND_TOOLKIT_HOME/include" \
    "tests/operators/host/$test.cpp" \
    build/examples/operators/register_grouped_matmul_w4a8.o \
    build/examples/operators/register_swiglu_group_quant.o \
    -Loutput/lib -lmk_system_builder -Wl,-rpath,"$PWD/output/lib" \
    -o "/tmp/$test" && "/tmp/$test" "$PWD/output"
done
```

The expert-tile test lowers the real three-op graph and checks tile counts,
matching dependency edges, default configuration, non-divisible tails, and
invalid widths. The UB test checks the fused up/down schemas, tiling ABI,
attributes and dependency edges. Neither executes device kernels or validates
numerical output.
