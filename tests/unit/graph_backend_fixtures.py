"""Load CPU warmup tests without importing the optional SGLang device stack."""

from contextlib import nullcontext
from importlib.util import find_spec
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch  # noqa: F401  # Load native extensions outside the temporary module map.

import sgl_npu_mega.integration as integration
import sgl_npu_mega.models.glm52 as glm52


def warmup_modules():
    if find_spec("sglang") is None:
        modules = {
            "sglang.srt.runtime_context": NS(get_parallel=Mock()),
            "sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend": NS(NPUCudaGraphBackend=object),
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
