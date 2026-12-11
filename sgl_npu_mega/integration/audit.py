"""Opt-in synchronous numerical diagnostics; never enable during timing."""

from pathlib import Path

import torch

from sgl_npu_mega.integration.env import env_int


def directory(npu_binding):
    """Return (and create) the per-TP-rank audit directory."""
    from sglang.srt.runtime_context import get_parallel

    dest = Path(npu_binding.audit) / f"tp{get_parallel().tp_rank}"
    dest.mkdir(exist_ok=True, parents=True)
    return dest


def write_metadata(npu_binding, route, infos, select):
    """Persist routed step metadata and optional selected rows for offline audit."""
    number = npu_binding.counters.get(route, 0)
    if number >= env_int("MK_AUDIT_ROUNDS", default=4, minimum=0, strict=True):
        return
    npu_binding.counters[route] = number + 1
    fields = (
        "index_rope_positions",
        "slot_mapping",
        "block_tables",
        "q_seq_len",
        "kv_seq_len",
    )
    rows = [
        {name: getattr(info, name).detach().cpu() for name in fields} for info in infos
    ]
    torch.save(
        (rows, None if select is None else select.detach().cpu()),
        directory(npu_binding) / f"{route}-{number:05}.pt",
    )


def write_binding(npu_binding, model):
    """Write host and runtime weight layouts for zero-copy binding checks."""
    import json

    def layout(tensor):
        return [
            tensor.data_ptr(),
            list(tensor.shape),
            list(tensor.stride()),
            str(tensor.dtype),
        ]

    cache = npu_binding.bridge._shared_cache
    report = {
        field: [layout(tensor) for tensor in getattr(cache, field)]
        for field in ("k_cache", "index_k_buffer", "index_k_scale_buffer")
    }
    for key, obj in (("host", model), ("blockrt", npu_binding.runtime.model)):
        report[key] = {
            name: layout(tensor)
            for name, tensor in obj.named_parameters()
            if not name.startswith("_megakernel")
            and (
                "q_b_proj" in name
                or name.endswith(("embed_tokens.weight", "lm_head.weight"))
            )
        }
    (directory(npu_binding) / f"bind-{npu_binding.role}.json").write_text(
        json.dumps(report, indent=2)
    )
