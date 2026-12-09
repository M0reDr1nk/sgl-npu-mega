"""Tensor dumps for the GLM-5.2 MegaKernel target model.

Dump is a best-effort diagnostic path. These helpers live outside the runtime
module so that forward/replay code does not carry the dump control flow.
"""

import os
import re
import sys
from dataclasses import dataclass

import numpy as np
import torch


def tensor_to_numpy(t: torch.Tensor):
    """Copy a device tensor to host as a numpy array, casting non-numpy dtypes
    (bfloat16 / float8) to float32 so ``.npy`` save always succeeds.

    NPU tensors in an internal format (e.g. FRACTAL_NZ) cannot be copied to
    host directly — ``.detach().cpu()`` raises ``copy_`` not-supported.  Such
    tensors are first ``npu_format_cast`` back to ``ACL_FORMAT_ND`` (2) so the
    host copy sees a plain dense layout.
    """
    t = t.detach()
    # NPU internal-format tensors (FRACTAL_NZ etc.) must be cast to ND before
    # the host copy; otherwise torch_npu raises "copy_ do not support internal
    # format".  Guard with try/except: non-NPU or already-ND tensors are a
    # no-op for npu_format_cast, but some shapes/dtypes still reject the cast.
    if t.is_npu:
        try:
            t = torch.ops.npu.npu_format_cast(t, 2)  # ACL_FORMAT_ND = 2
        except Exception:
            pass
    t = t.cpu()
    if t.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e8m0fnu):
        t = t.to(torch.float32)
    return t.numpy()


def dump_tensor(path: str, t: torch.Tensor) -> None:
    """Dump a tensor to ``path`` as ``.npy``, never raising.

    Dump is best-effort: a single tensor that cannot be copied to host
    (e.g. an NPU internal-format tensor that rejects format_cast, or a
    quantized dtype with no host representation) must not abort the
    entire per-op dump.  Failures are logged to stderr and skipped.
    """
    try:
        np.save(path, tensor_to_numpy(t))
    except Exception as e:
        print(
            f"[dump] skipped {path}: {type(e).__name__}: {e}",
            file=sys.stderr, flush=True,
        )


def parse_ranges(value: str) -> set[int]:
    """Parse ``"0,2-4"`` into a set of layer indices."""
    result = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start, end = item.split("-", 1)
            result.update(range(int(start), int(end) + 1))
        else:
            result.add(int(item))
    return result


@dataclass
class DumpContext:
    """Resolved dump options shared by every dump path."""

    dump_dir: str
    dump_inputs: bool
    dump_weights: bool
    selected_layers: set[int] | None
    name_filter: re.Pattern | None
    parameter_storage: set[tuple[int, int]]

    def selected(self, stage: str, op_name: str) -> bool:
        """Whether a stage/op pair passes the layer and name filters."""
        if self.selected_layers is not None and stage.startswith("layer"):
            try:
                if int(stage[5:]) not in self.selected_layers:
                    return False
            except ValueError:
                return False
        return self.name_filter is None or self.name_filter.search(op_name) is not None

    def dump(self, filename: str, tensor: torch.Tensor) -> None:
        """Dump ``tensor`` under the dump directory with ``filename``."""
        dump_tensor(os.path.join(self.dump_dir, filename), tensor)

    def is_parameter(self, tensor: torch.Tensor) -> bool:
        """Whether the tensor aliases one of the model parameters."""
        return (int(tensor.data_ptr()), int(tensor.numel())) in self.parameter_storage


def dump_embedding(node, idx: int, ctx: DumpContext) -> None:
    """Dump the token-embedding op's input and output tensors.

    The embedding op is ``gather_v2(weight, indices)`` where ``indices``
    are the raw token ids and ``weight`` the embedding table.  Both its
    output (embedding vectors) and inputs (weight + token ids) are saved
    so the embedding stage is fully covered by the per-op dump.
    """
    for j, t in enumerate(node.outputs):
        suffix = f"_output{j}" if len(node.outputs) > 1 else ""
        ctx.dump(f"embed_{node.op_name}_{idx}{suffix}.npy", t)
    if ctx.dump_inputs:
        for j, t in enumerate(node.inputs):
            if not ctx.dump_weights and ctx.is_parameter(t):
                continue
            ctx.dump(f"embed_{node.op_name}_{idx}_input{j}.npy", t)


def dump_layer_semantics(layers, ctx: DumpContext) -> None:
    """Dump per-layer tensors captured at SGLang's semantic boundaries."""
    for layer in layers:
        stage = f"layer{layer.layer_idx}"
        for name, tensor in layer._semantic_dump_tensors.items():
            if ctx.selected(stage, name):
                ctx.dump(f"{stage}_{name}.npy", tensor)


def dump_final_outputs(last_hidden_states, outs, ctx: DumpContext) -> None:
    """Dump the target model's final-normalized hidden states and LM output."""
    for stage, name, tensor in (
        ("final_norm", "output", last_hidden_states),
        ("lm_head", "output", outs),
    ):
        if tensor is not None and ctx.selected(stage, name):
            ctx.dump(f"{stage}_{name}.npy", tensor)


def dump_kv_written_rows(stage: str, cache, slots, ctx: DumpContext) -> None:
    """Dump the packed KV cache rows written by slot_mapping."""
    name = "attention_packed_kv_cache_written"
    if not ctx.selected(stage, name):
        return
    # Preserve the packed 656-byte ABI exactly.  Dumping FP8 numerically would
    # discard the embedded BF16 RoPE and FP32 scale payloads in the same row.
    cache_bytes = cache.view(torch.uint8).reshape(-1, 656)
    written_rows = cache_bytes.index_select(0, slots)
    ctx.dump(f"{stage}_{name}.npy", written_rows)


def dump_kv_consumed_rows(stage: str, layer, cache, info, ctx: DumpContext) -> None:
    """Dump packed KV rows selected by sparse-attention top-k via the page table.

    Sparse attention also consumes prefix/history rows that are not part of
    slot_mapping, so the cache state itself can be compared across runtimes.
    """
    block_tables = info.block_tables
    topk = layer._semantic_dump_tensors.get("attention_topk_indices")
    if topk is None or block_tables is None or block_tables.shape[0] != 1:
        return
    name = "attention_packed_kv_cache_consumed"
    if not ctx.selected(stage, name):
        return
    cache_bytes = cache.view(torch.uint8).reshape(-1, 656)
    logical = topk.reshape(-1).to(torch.long)
    # Native dumps selected rows in sorted logical-index order. Preserve
    # duplicates, which represent repeated selections by different queries.
    logical = torch.sort(logical[logical >= 0]).values
    block_size = int(cache.shape[1])
    logical_blocks = torch.div(logical, block_size, rounding_mode="floor")
    physical_blocks = block_tables[0].index_select(0, logical_blocks)
    physical_slots = (
        physical_blocks.to(torch.long) * block_size
        + torch.remainder(logical, block_size)
    )
    consumed_rows = cache_bytes.index_select(0, physical_slots)
    ctx.dump(f"{stage}_{name}.npy", consumed_rows)


def dump_kv_cache_state(info, layers, ctx: DumpContext) -> None:
    """Dump written and top-k-consumed KV cache rows for every layer."""
    if info is None:
        return
    slots = info.slot_mapping.reshape(-1).to(torch.long)
    for layer_idx, cache in enumerate(info.k_cache):
        stage = f"layer{layer_idx}"
        dump_kv_written_rows(stage, cache, slots, ctx)
        dump_kv_consumed_rows(stage, layers[layer_idx], cache, info, ctx)


def dump_semantic_anchors(kernel, ctx: DumpContext) -> None:
    """Dump semantic-boundary tensors, final outputs and KV cache state."""
    dump_layer_semantics(kernel.model.model.layers, ctx)
    dump_final_outputs(kernel.last_hidden_states, kernel.outs, ctx)
    dump_kv_cache_state(kernel._last_forward_batch_info, kernel.model.model.layers, ctx)


def dump_op_tensors(node, idx: int, ctx: DumpContext) -> None:
    """Dump one captured node's outputs and, optionally, its inputs."""
    if node.layer_id == "embed":  # token-embedding lookup
        dump_embedding(node, idx, ctx)
        return
    for j, t in enumerate(node.outputs):
        suffix = f"_output{j}" if len(node.outputs) > 1 else ""
        ctx.dump(f"{node.layer_id}_{node.op_name}_{idx}{suffix}.npy", t)
    if ctx.dump_inputs:
        for j, t in enumerate(node.inputs):
            if not ctx.dump_weights and ctx.is_parameter(t):
                continue
            ctx.dump(f"{node.layer_id}_{node.op_name}_{idx}_input{j}.npy", t)


def dump_graph_ops(graph, ctx: DumpContext) -> None:
    """Dump per-op tensors with stable per-stage occurrence indices."""
    op_counts: dict[tuple[str, str], int] = {}
    for node in graph.nodes:
        if node.layer_id == "":  # untagged node — should never happen
            raise RuntimeError(
                f"Op '{node.op_name}' captured without a stage label; "
                "tag its region with layer_scope()"
            )
        key = (node.layer_id, node.op_name)
        op_counts[key] = op_counts.get(key, 0) + 1
        idx = op_counts[key]
        if not ctx.selected(node.layer_id, node.op_name):
            continue
        dump_op_tensors(node, idx, ctx)


def dump_layer_outputs(
    kernel, dump_dir: str, *, dump_mode=None, layers=None, name_regex=None
) -> None:
    """Implement ``Glm52MegaKernel.dump_layer_outputs``; see that method."""
    if kernel._last_graph is None:
        raise RuntimeError(
            "build_graph_for() and replay_unit() must be called before "
            "dump_layer_outputs()."
        )
    capture_stats = getattr(kernel._last_graph, "_capture_memory_stats", {})
    if not capture_stats.get("tensor_dump_enabled", False):
        raise RuntimeError(
            "Cannot dump MegaKernel graph intermediates because this graph "
            "was built by a blade_rt library without tensor-dump "
            "support. Clean-rebuild with `./build.sh -c -t Dump`, verify "
            "`python3 -c \"import blade; import blade_rt; print(blade_rt.__file__, "
            "blade_rt.TENSOR_DUMP_ENABLED)\"`, and restart serving."
        )
    torch.npu.synchronize()
    os.makedirs(dump_dir, exist_ok=True)

    dump_mode = (dump_mode or os.getenv("MK_DUMP_MODE", "semantic")).strip().lower()
    if dump_mode not in {"semantic", "ops", "both"}:
        raise ValueError(
            "MK_DUMP_MODE must be one of semantic, ops, both; "
            f"got {dump_mode!r}"
        )
    layer_filter_value = (
        layers if layers is not None else os.getenv("MK_DUMP_LAYERS", "")
    ).strip()
    selected_layers = (
        parse_ranges(layer_filter_value) if layer_filter_value else None
    )
    name_filter_value = (
        name_regex if name_regex is not None else os.getenv("MK_DUMP_NAME_REGEX", "")
    ).strip()
    name_filter = re.compile(name_filter_value) if name_filter_value else None
    dump_inputs = os.getenv("MK_DUMP_INPUTS", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }
    dump_weights = os.getenv("MK_DUMP_WEIGHTS", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }
    parameter_storage = {
        (int(t.data_ptr()), int(t.numel())) for t in kernel.param_dict.values()
    }
    ctx = DumpContext(
        dump_dir=dump_dir,
        dump_inputs=dump_inputs,
        dump_weights=dump_weights,
        selected_layers=selected_layers,
        name_filter=name_filter,
        parameter_storage=parameter_storage,
    )

    if dump_mode in {"semantic", "both"}:
        dump_semantic_anchors(kernel, ctx)
        if dump_mode == "semantic":
            return
    dump_graph_ops(kernel._last_graph, ctx)
