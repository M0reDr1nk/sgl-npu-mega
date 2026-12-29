"""CANN transposed batch matmul with independent attention-head tiles."""

from ._helpers import a5_op, register

_ATTRIBUTES = ('perm_x1', 'perm_x2', 'perm_y', 'enable_hf32', 'batch_split_factor')
_TENSORS = {
    'independent_cube': True,
    'torch_parameter_aliases': {'input': 'x1', 'weight': 'x2'},
    'omitted_optional_inputs': ('bias', 'scale'),
    'fixed_attributes': {'enable_hf32': False},
    'attribute_values': {'perm_x1': ([1, 0, 2],), 'perm_x2': ([0, 1, 2],),
                         'perm_y': ([1, 0, 2],), 'batch_split_factor': (1,)},
    'input_layouts': {'x1': ('ND', ['row', 'head', 'inner'])},
    'inputs': [['x1', 'bfloat16', ['row', 'head', 'inner']],
               ['x2', 'bfloat16', ['head', 'inner', 'column']]],
    'outputs': [['y', 'bfloat16', ['row', 'head', 'column']]],
}

_CUBE = 'matMulTilingData.tCubeTiling.'
_MATMUL_HEADS = a5_op('TransposeBatchMatMul', {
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
}, core_num=8, torch_attributes=_ATTRIBUTES)

_K_TRANSPOSED = a5_op('TransposeBatchMatMul', {
    **_TENSORS,
    'attribute_values': {**_TENSORS['attribute_values'], 'perm_x2': ([0, 2, 1],)},
    'inputs': [_TENSORS['inputs'][0], ['x2', 'bfloat16', ['head', 'column', 'inner']]],
}, coarse={'cube': '*'}, torch_attributes=_ATTRIBUTES)

TransposeBatchMatMul = register(  # pylint: disable=invalid-name
    'npu::npu_transpose_batchmatmul',
    [a5_op('TransposeBatchMatMul', _TENSORS, coarse={'cube': '*'},
          torch_attributes=_ATTRIBUTES, variants=(
              ({'row': range(1, 129), 'head': 8, 'inner': 512, 'column': 256}, _MATMUL_HEADS),
          )), _K_TRANSPOSED],
)
