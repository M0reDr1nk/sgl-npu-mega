"""CPU fixtures for host graph capture, collective providers and GLM-5.3-Flash cache views."""

import os
import sys
from contextlib import contextmanager, nullcontext
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import torch

import sgl_npu_mega.integration as integration
import sgl_npu_mega.models.glm52 as glm52


def warmup_modules():
    if find_spec("sglang") is None:
        modules = {
            "sglang.srt.runtime_context": NS(get_parallel=Mock()),
            "sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend": NS(NPUCudaGraphBackend=type("HostBackend", (), {})),
            "sglang.srt.model_executor.forward_context": NS(
                ForwardContext=NS, forward_context=nullcontext, get_forward_context=Mock(),
                get_req_to_token_pool=Mock(), get_token_to_kv_pool=Mock(),
            ),
            "sglang.srt.speculative.eagle_utils": NS(per_step_draft_out_cache_loc=Mock()),
        }
        with patch.dict(sys.modules, modules), patch.dict(vars(integration)), patch.dict(vars(glm52)):
            return _load()
    return _load()


def _load():
    from sgl_npu_mega.integration import graph_backend
    from sgl_npu_mega.models.glm52 import sglang_bridge

    return graph_backend, sglang_bridge


def _cpu_collectives():
    """Load the real capture and provider code with isolated SDK import stubs."""
    path = Path(__file__).resolve().parents[2] / "sgl_npu_mega/operators/collectives/__init__.py"
    spec = spec_from_file_location("_cpu_ops.collectives", path)
    module = module_from_spec(spec)
    stubs = {
        spec.name: module,
        "_cpu_ops.native._helpers": NS(register=lambda name, handler: handler),
        "_cpu_ops.native.toolkit": NS(_vector_core_count=Mock()),
        "torch_npu": NS(),
        "fcntl": NS(),
        "bladert.graph.capture.node": NS(OpNode=NS(from_capture=Mock())),
        "bladert.graph.capture.registry": NS(UnsupportedNativeCapture=type("UnsupportedNativeCapture", (RuntimeError,), {})),
        "bladert.graph.compile.native_child": NS(native_kernel_bundle=Mock()),
        "bladert.graph.compile.cache_paths": NS(CACHE_ROOT=Path(".")),
        "bladert.graph.compile.native_resources": NS(child_vector_resources=Mock()),
        "bladert.graph.compile.tiled_arguments": NS(tensor_layout=Mock()),
        "bladert.graph.ops.tiled": NS(_toolkit=Mock()),
    }
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


def collectives_module():
    if find_spec("bladert") is None or find_spec("torch_npu") is None:
        return _cpu_collectives()
    from sgl_npu_mega.operators import collectives

    return collectives


def require_host_deps(case) -> None:
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == "":
        case.skipTest("SGLang NPU imports require visible devices")
    for dep in ("bladert", "sglang", "torch_npu"):
        if find_spec(dep) is None:
            case.skipTest(f"requires {dep}")


@contextmanager
def tp_group(backend="gloo"):
    tp = NS(world_size=2, cpu_group=object(), device_group=object())
    modules = {
        "sglang.srt.runtime_context": NS(get_parallel=lambda: NS(tp_group=tp, attn_tp_group=tp)),
        "sglang.srt.layers.moe.utils": NS(post_experts_reduction_group=lambda: tp, post_experts_sum_is_one_all_reduce=lambda: True),
    }
    with (
        patch.dict(sys.modules, modules),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_backend", return_value=backend),
        patch("torch.distributed.get_world_size", return_value=tp.world_size),
        patch("torch.distributed.get_rank", return_value=0),
    ):
        yield tp


def hybrid_backend(pool, **linear):
    return NS(full_attn_backend=NS(token_to_kv_pool=pool), linear_attn_backend=NS(**linear))


def physical_pool(*, wrapped=True, compressed=True):
    def buffers(*shape):
        return [torch.empty(shape, dtype=torch.bfloat16) for _ in range(2)]

    kv = NS(
        k_buffer=buffers(1, 512, 1, 512), start_layer=3, layer_transfer_counter=None,
        dtype=torch.bfloat16, store_dtype=torch.bfloat16, kpool_use_compress=compressed,
        indexer_layer_id_to_slot={3: 1, 4: 0}, index_k_buffer=buffers(4, 128),
        _compress_tail_k=buffers(2, 10, 128), _compress_tail_score=buffers(2, 10, 128),
    )
    if compressed:
        kv.physical_page_size = 128
    kv._kv_local_offset = lambda layer: layer - kv.start_layer

    def get_kv(layer):
        raw = kv.k_buffer[kv._kv_local_offset(layer)]
        return (raw.view(-1, kv.physical_page_size, 1, 512) if kv.kpool_use_compress else raw), None

    kv.get_kv_buffer = MagicMock(side_effect=get_kv)
    kv.get_index_k_buffer = MagicMock(side_effect=lambda i: kv.index_k_buffer[kv.indexer_layer_id_to_slot[i]])
    kv.get_compress_tail_buffers = MagicMock(side_effect=lambda i: (
        kv._compress_tail_k[i - kv.start_layer], kv._compress_tail_score[i - kv.start_layer],
    ))
    if not wrapped:
        return kv, kv
    pool = NS(full_kv_pool=kv, full_attention_layer_id_mapping={7: 4, 11: 3}, layer_transfer_counter=None)
    pool.get_kv_buffer = MagicMock(side_effect=lambda i: pool.full_kv_pool.get_kv_buffer(pool.full_attention_layer_id_mapping[i]))
    router = pool.layer_router = NS(_pool=pool, _layers={i: NS(view=kv, view_layer_id=j) for i, j in pool.full_attention_layer_id_mapping.items()})
    router.read = MagicMock(side_effect=lambda i: router._layers[i])
    return pool, kv


def replicated_embedding():
    return NS(tp_size=1, weight=torch.empty((154880, 4096), device="meta", dtype=torch.bfloat16),
              quant_method=type("UnquantizedEmbeddingMethod", (), {})())


def draft_worker(steps=5, **kwargs):
    return NS(speculative_num_steps=steps, speculative_num_draft_tokens=steps + 1, topk=1,
              seed_dsa_topk_from_draft_extend=True, **kwargs)


def draft_buffers(rows, *, hidden=16, topk=2051, **metadata):
    return NS(topk_index=torch.zeros(rows, 1, dtype=torch.int64), hidden_states=torch.zeros(rows, hidden, dtype=torch.bfloat16),
              dsa_seed_topk=torch.zeros(rows, topk, dtype=torch.int32), **metadata)


def draft_batch(buffers, *, rows=None, clone=False, **metadata):
    def select(t):
        if rows is not None:
            t = t[:rows]
        return t.clone() if clone else t

    seed = NS(topk_index=select(buffers.topk_index), hidden_states=select(buffers.hidden_states),
              dsa_topk_indices=select(buffers.dsa_seed_topk))
    fields = {k: v for k, v in vars(buffers).items() if k not in ("topk_index", "hidden_states", "dsa_seed_topk")}
    return NS(batch_size=seed.topk_index.shape[0], spec_info=seed, **(fields | metadata))
