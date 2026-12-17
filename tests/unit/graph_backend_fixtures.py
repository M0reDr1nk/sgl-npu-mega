"""Shared CPU fixtures for host graph warmup, collective providers and replicated embeddings."""

import sys
from contextlib import contextmanager, nullcontext
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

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


def replicated_embedding():
    return NS(tp_size=1, weight=torch.empty((154880, 4096), device="meta", dtype=torch.bfloat16),
              quant_method=type("UnquantizedEmbeddingMethod", (), {})())
