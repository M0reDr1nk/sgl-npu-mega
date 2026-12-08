"""A5 ConcatD for dense inputs along the last axis."""

from blade.graph.ops import TiledOperator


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

# The SDK chooses a distinct tiling key for the unequal-width query components.
_CONCAT_MIXED_WIDTH = TiledOperator('ConcatD', {
    **_CONCAT_TENSORS,
    'coarse_keys': {'vector': {'32122': tuple(range(1, 65))}},
    'workspace_count': 1,
}, architecture='dav-c310', torch_attributes=('concat_dim', 'N'))

# Draft extend can select the SDK's column-split pure copy across eight AIVs;
# each AIV copies independently, and the concatenated output is published only
# after all copies finish.
_CONCAT_PURE_COPY = TiledOperator('ConcatD', {
    **_CONCAT_TENSORS,
    'coarse_keys': {'vector': {'20004': 8}},
    'workspace_count': 1,
}, architecture='dav-c310', core_num=8, torch_attributes=('concat_dim', 'N'))

ConcatD = TiledOperator('ConcatD', {  # pylint: disable=invalid-name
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
}, architecture='dav-c310', core_num=8, torch_attributes=('concat_dim', 'N'),
    variants=(({'left_width': 512, 'right_width': 64}, _CONCAT_MIXED_WIDTH),
              ({'row': range(14, 33), 'left_width': 6144, 'right_width': 6144}, _CONCAT_PURE_COPY)))


ConcatDKVBytes = TiledOperator('ConcatD', {  # pylint: disable=invalid-name
    'coarse_keys': {'vector': {'22221': 1, '32221': tuple(range(1, 9))}},
    'workspace_count': 1,
    'attribute_values': {'concat_dim': (-1, 1)},
    'input_tensor_list': 'x',
    'input_tensor_list_count': 'N',
    'torch_parameter_aliases': {'tensors': 'x', 'dim': 'concat_dim'},
    'inputs': [['latent', 'uint8', ['row', 512]], ['rope', 'uint8', ['row', 128]],
               ['scale', 'uint8', ['row', 16]]],
    'outputs': [['y', 'uint8', ['row', 656]]],
}, architecture='dav-c310', core_num=8, torch_attributes=('concat_dim', 'N'))
