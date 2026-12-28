"""A5 ConcatD for dense inputs along the last axis."""

import torch

from ._helpers import a5_op, derive_op, register

_CONCAT_TENSORS = {
    'attribute_values': {'concat_dim': (-1, 1)},
    'dimension_sums': {'column': ('left_width', 'right_width')},
    'input_tensor_list': 'x',
    'input_tensor_list_count': 'N',
    'torch_parameter_aliases': {'tensors': 'x', 'dim': 'concat_dim'},
    'inputs': [['left', 'bfloat16', ['row', 'left_width']],
               ['right', 'bfloat16', ['row', 'right_width']]],
    'outputs': [['y', 'bfloat16', ['row', 'column']]],
}

_CONCAT_MIXED_WIDTH = a5_op(
    'ConcatD', {**_CONCAT_TENSORS, 'workspace_count': 1},
    coarse={'vector': '*'}, torch_attributes=('concat_dim', 'N'),
)
_CONCAT_PURE_COPY = derive_op(_CONCAT_MIXED_WIDTH, core_num=8)

ConcatD = a5_op('ConcatD', {  # pylint: disable=invalid-name
    **_CONCAT_TENSORS,
    'tail_by_key': {'32112': None},
    'constexpr_tiling': 'ConcatTilingDataCompact',
    'extents': {'row': 'ubFactorDim0', 'column': 'catDim1',
                'left_width': 'sameShapeTensorDim1', 'right_width': 'sameShapeTensorDim1'},
    'steps': {'row': 'ubFactorDim0'},
    'loop_partitions': {
        'column': ('blockFactor', 'tailBlockFactor', 'ubFactorDim1', 'tailUbFactorDim1')
    },
    'tiling_checks': {'dim': 1, 'tensorNum': 2, 'dtypeSize': 2, 'isNonContiguous': 0,
                      'isFP4Type': 0, 'tailUbFactorDim0': 'ubFactorDim0', 'uoDim0': 1},
    'reads': {'left': ['row', None], 'right': ['row', None]},
}, core_num=8, torch_attributes=('concat_dim', 'N'), variants=(
    ({'left_width': 512, 'right_width': 64}, _CONCAT_MIXED_WIDTH),
    ({'row': range(14, 33), 'left_width': 6144, 'right_width': 6144}, _CONCAT_PURE_COPY),
))

class _CatDispatch:
    """Select the 2-way bf16 ConcatD contract; reject every other cat shape."""

    def capture_torch(self, capture, function, args, kwargs):
        from bladert.graph.capture.registry import UnsupportedNativeCapture

        tensors = args[0] if args else kwargs.get('tensors')
        if not isinstance(tensors, (list, tuple)) or not tensors:
            raise UnsupportedNativeCapture(f'{function} needs a non-empty tensor list')
        dtypes = {getattr(tensor, 'dtype', None) for tensor in tensors}
        if len(tensors) == 2 and dtypes == {torch.bfloat16}:
            return ConcatD.capture_torch(capture, function, args, kwargs)
        rendered = ', '.join(sorted(str(dtype) for dtype in dtypes))
        raise UnsupportedNativeCapture(
            f'{function} has no ConcatD contract for {len(tensors)} tensors of dtype {rendered}'
        )


# BladeRT keys list arguments only by length, so aten::cat uses this dispatcher
# to keep a 2-way fp32 cat off the bf16 ConcatD contract.
register('aten::cat', _CatDispatch())
