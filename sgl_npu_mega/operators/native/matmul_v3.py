"""CANN BF16 MatMulV3 with whole-output dependencies."""

from ._helpers import a5_op, derive_op, register

_COLMAJOR_BASE = a5_op('MatMulV3', {
    'inputs': [['x1', 'bfloat16', ['row', 'inner']], ['x2', 'bfloat16', ['column', 'inner']]],
    'outputs': [['y', 'bfloat16', ['row', 'column']]],
    'attribute_values': {'transpose_x1': (False,), 'transpose_x2': (True,)},
    'independent_cube': True,
}, coarse={'cube': '*'}, torch_attributes=None)

# Indexer wk (6144→128) has a tiny output width; split it across CANN's M/N
# tiles instead of serializing on one cube core. 32 switches MatMulV3 to the
# MIX kernel, which independent_cube rejects, so cap at the largest cube
# tiling accepted for this shape (up to 24 tiles).
_INDEXER_WK = derive_op(_COLMAJOR_BASE, core_num=24)
# weights_proj (6144→32) stays on its existing single-core contract.
_INDEXER_WEIGHTS = derive_op(_COLMAJOR_BASE, core_num=1)
_WIDE_PROJECTION = derive_op(_COLMAJOR_BASE, core_num=32)
_ROUTER_BF16 = derive_op(_COLMAJOR_BASE, {
    'coarse_keys': {'cube': '*', 'mix': '*'},
    'allow_sync_all': True,
    'workspace_count': 1,
}, core_num=32)

_COLMAJOR = derive_op(_COLMAJOR_BASE, variants=(
    ({'row': range(1, 129), 'inner': 6144, 'column': 128}, _INDEXER_WK),
    ({'row': range(1, 129), 'inner': 6144, 'column': 32}, _INDEXER_WEIGHTS),
    ({'row': range(1, 129), 'inner': 6144, 'column': 256}, _ROUTER_BF16),
    ({'row': range(1, 129), 'inner': 6144, 'column': 19360}, _WIDE_PROJECTION),
    ({'row': range(1, 129), 'inner': 12288, 'column': 6144}, _WIDE_PROJECTION),
))

_ROUTER = derive_op(_ROUTER_BF16, {
    'inputs': [['x1', 'bfloat16', ['row', 6144]], ['x2', 'bfloat16', [256, 6144]]],
    'outputs': [['y', 'float32', ['row', 256]]],
    'dimension_maximums': {'row': 128},
})

_ROW_MAJOR = derive_op(_WIDE_PROJECTION, {
    'inputs': [['x1', 'bfloat16', ['row', 6144]], ['x2', 'bfloat16', [6144, 6144]]],
    'outputs': [['y', 'bfloat16', ['row', 6144]]],
    'attribute_values': {'transpose_x1': (False,), 'transpose_x2': (False,)},
    'dimension_maximums': {'row': 128},
})

MatMulV3 = register(  # pylint: disable=invalid-name
    ('aten::linear', 'aten::matmul', 'aten::mm', 'aten::mm.dtype'),
    [_COLMAJOR, _ROUTER, _ROW_MAJOR],
)
