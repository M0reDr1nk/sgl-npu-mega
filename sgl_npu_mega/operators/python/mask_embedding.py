"""mask_embedding — AscendC op (BaseOp + ``@register`` paradigm).

Under capture it records an ``OpNode`` with the pre-compiled kernel; in
eager mode it calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.python import blockrt_ops

ELEMENTWISE = OpType.register("ELEMENTWISE")


@register("mk_ascendc", op_type=ELEMENTWISE, kernel_type=KernelType.AscendC_VEC)
class MaskEmbeddingOp(AscendCOp):
    schema = "mask_embedding(Tensor x, int org_vocab_start_index, int org_vocab_end_index, int num_org_vocab_padding, int added_vocab_start_index, int added_vocab_end_index) -> (Tensor, Tensor)"
    kernel = "mask_embedding"

    def capture(self, x: Tensor, org_vocab_start_index: int, org_vocab_end_index: int, num_org_vocab_padding: int, added_vocab_start_index: int, added_vocab_end_index: int,):
        y = torch.empty_like(x)
        mask = torch.zeros(
            x.shape, dtype=torch.uint8, device=x.device,
        )
        return CaptureResult(inputs=[x], outputs=[y, mask], options={"attrs": {'org_vocab_start_index': int(org_vocab_start_index), 'org_vocab_end_index': int(org_vocab_end_index), 'num_org_vocab_padding': int(num_org_vocab_padding), 'added_vocab_start_index': int(added_vocab_start_index), 'added_vocab_end_index': int(added_vocab_end_index)}})

    def eager(self, x: Tensor, org_vocab_start_index: int, org_vocab_end_index: int, num_org_vocab_padding: int, added_vocab_start_index: int, added_vocab_end_index: int,):
        return blockrt_ops.mask_embedding(
            x,
            org_vocab_start_index,
            org_vocab_end_index,
            num_org_vocab_padding,
            added_vocab_start_index,
            added_vocab_end_index,
        )
