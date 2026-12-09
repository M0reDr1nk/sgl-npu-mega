"""CANN transposed batch matmul with independent attention-head tiles."""

from blade.graph.ops import TiledOperator


_ATTRIBUTES = ('perm_x1', 'perm_x2', 'perm_y', 'enable_hf32', 'batch_split_factor')
_OUTPUT = ['row', 'head', 'column']
_TENSORS = {
    'independent_cube': True,
    'torch_parameter_aliases': {'input': 'x1', 'weight': 'x2'},
    'omitted_optional_inputs': ('bias', 'scale'),
    'fixed_attributes': {'enable_hf32': False},
    # These permutations map the physical rows and heads to the tile axes below.
    'attribute_values': {'perm_x1': ([1, 0, 2],), 'perm_x2': ([0, 1, 2],),
                         'perm_y': ([1, 0, 2],), 'batch_split_factor': (1,)},
    # A dense attention output keeps its byte order when viewed as a batch matrix.
    'input_layouts': {'x1': ('ND', ['row', 'head', 'inner'])},
    'inputs': [['x1', 'bfloat16', ['row', 'head', 'inner']],
               ['x2', 'bfloat16', ['head', 'inner', 'column']]],
    'outputs': [['y', 'bfloat16', _OUTPUT]],
}

# With eight logical Cube blocks, one complete M x N matrix belongs to each
# head. Only accept CANN tilings where each head independently completes a full
# output matrix; reject smaller M/N tiles, broadcast or SDK tail splitting.
_CUBE = 'matMulTilingData.tCubeTiling.'
_MATMUL_HEADS = TiledOperator('TransposeBatchMatMul', {
    **_TENSORS,
    'tail_by_key': {'8193': None},
    'aggregate_tiling': 'BatchMatMulV3TilingData',
    'extents': {'row': _CUBE + 'M', 'column': _CUBE + 'N',
                'inner': _CUBE + 'Ka', 'head': 'cBatchDimAll'},
    'steps': {'row': 'mL1', 'column': 'nL1', 'head': 'batchSplitFactor'},
    'tiling_checks': {
        'batchSplitFactor': 1, 'aBatchDimAll': 8, 'bBatchDimAll': 8,
        'cBatchDimAll': 8, 'matMulTilingData.mBaseTailSplitCnt': 1,
        'matMulTilingData.nBaseTailSplitCnt': 1,
        'matMulTilingData.mTailCnt': 1, 'matMulTilingData.nTailCnt': 1,
        'srcNdStride': 1, 'innerBatch': 0,
    },
    'reads': {'x1': ['row', 'head', None], 'x2': ['head', None, 'column']},
}, architecture='dav-c310', core_num=8, torch_attributes=_ATTRIBUTES)


TransposeBatchMatMul = TiledOperator('TransposeBatchMatMul', {  # pylint: disable=invalid-name
    **_TENSORS,
    'coarse_keys': {'cube': {'8193': (28, 32)}},
}, architecture='dav-c310', torch_attributes=_ATTRIBUTES, variants=(
    ({'row': range(1, 33), 'head': 8, 'inner': 512, 'column': 256}, _MATMUL_HEADS),
))
