"""AscendC operators and their ``torch.ops.mk_ascendc`` registrations.

The shared ``blockrt_ops.so`` is loaded first so each module can use both the
pybind11 eager entry points and the operator payload. Importing a module then
runs its ``@register`` decorator; there is no central define/impl table.
"""

import importlib.machinery
import importlib.util
import os

import torch

from sgl_npu_mega.paths import blockrt_ops_so, ensure_operator_home

ensure_operator_home()
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_so_path = str(blockrt_ops_so())
_loader = importlib.machinery.ExtensionFileLoader("blockrt_ops", _so_path)
_spec = importlib.util.spec_from_loader("blockrt_ops", _loader)
blockrt_ops = importlib.util.module_from_spec(_spec)
_loader.exec_module(blockrt_ops)

# Registration side effects. Keep these after blockrt_ops is assigned: modules
# import it from this package during their own initialization.
from . import grouped_matmul_w4a8 as _grouped_matmul_w4a8  # noqa: E402,F401
from . import grouped_matmul_w4a8_swiglu_quant as _grouped_matmul_w4a8_swiglu_quant  # noqa: E402,F401
from . import mask_embedding as _mask_embedding  # noqa: E402,F401
from . import masked_fill as _masked_fill  # noqa: E402,F401
from . import matmul as _matmul  # noqa: E402,F401
from . import matmul_mxfp8 as _matmul_mxfp8  # noqa: E402,F401
from . import matmul_rope as _matmul_rope  # noqa: E402,F401
from . import moe_ep as _moe_ep  # noqa: E402,F401
from . import moe_finalize_routing_v2 as _moe_finalize_routing_v2  # noqa: E402,F401
from . import moe_init_routing as _moe_init_routing  # noqa: E402,F401
from . import moe_sort_expertidx_and_token_count as _moe_sort_expertidx_and_token_count  # noqa: E402,F401
from . import rms_norm_rope_scatter as _rms_norm_rope_scatter  # noqa: E402,F401
from . import swiglu_group_quant as _swiglu_group_quant  # noqa: E402,F401

__all__ = ["blockrt_ops"]
