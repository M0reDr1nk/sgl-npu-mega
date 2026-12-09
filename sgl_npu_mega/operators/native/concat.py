"""A5 ConcatD for dense inputs along the last axis."""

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

ConcatDKVBytes = a5_op('ConcatD', {  # pylint: disable=invalid-name
    'workspace_count': 1,
    'attribute_values': {'concat_dim': (-1, 1)},
    'input_tensor_list': 'x',
    'input_tensor_list_count': 'N',
    'torch_parameter_aliases': {'tensors': 'x', 'dim': 'concat_dim'},
    'inputs': [['latent', 'uint8', ['row', 512]], ['rope', 'uint8', ['row', 128]],
               ['scale', 'uint8', ['row', 16]]],
    'outputs': [['y', 'uint8', ['row', 656]]],
}, coarse={'vector': '*'}, core_num=8, torch_attributes=('concat_dim', 'N'))

register('aten::cat', {2: ConcatD, 3: ConcatDKVBytes}, dispatch=0)
