"""CANN BF16 MatMulV3 with whole-output dependencies."""

from ._helpers import a5_op, derive_op, register

_COLMAJOR_BASE = a5_op('MatMulV3', {
    'inputs': [['x1', 'bfloat16', ['row', 'inner']], ['x2', 'bfloat16', ['column', 'inner']]],
    'outputs': [['y', 'bfloat16', ['row', 'column']]],
    'attribute_values': {'transpose_x1': (False,), 'transpose_x2': (True,)},
    'independent_cube': True,
}, coarse={'cube': '*'}, torch_attributes=None)

_INDEXER = derive_op(_COLMAJOR_BASE, core_num=1)
_WIDE_PROJECTION = derive_op(_COLMAJOR_BASE, core_num=32)
_ROUTER_BF16 = derive_op(_COLMAJOR_BASE, {
    'coarse_keys': {'cube': '*', 'mix': '*'},
    'allow_sync_all': True,
    'workspace_count': 1,
}, core_num=32)

_COLMAJOR = derive_op(_COLMAJOR_BASE, variants=(
    ({'row': range(1, 129), 'inner': 6144, 'column': (32, 128)}, _INDEXER),
    ({'row': range(1, 129), 'inner': 6144, 'column': 256}, _ROUTER_BF16),
    ({'row': range(1, 129), 'inner': 6144, 'column': (19360, 38720, 77440, 154880)}, _WIDE_PROJECTION),
    ({'row': range(1, 129), 'inner': 12288, 'column': 6144}, _WIDE_PROJECTION),
    # DeepSeek-V4.1-Flash (hidden=5120): router (128/384), kv/q/engram (512..5120), and TP8/full lm_head
    ({'row': range(1, 129), 'inner': 5120, 'column': (32, 64, 128, 256, 384, 512, 1024, 1280, 4096, 5120)}, _ROUTER_BF16),
    ({'row': range(1, 129), 'inner': 5120, 'column': (16000, 16128, 16160, 16384, 128000, 129024, 129280)}, _WIDE_PROJECTION),
))

_ROUTER = derive_op(_ROUTER_BF16, {
    'inputs': [['x1', 'bfloat16', ['row', 6144]], ['x2', 'bfloat16', [256, 6144]]],
    'outputs': [['y', 'float32', ['row', 256]]],
    'dimension_maximums': {'row': 128},
})

_ROUTER_DSV41 = derive_op(_ROUTER_BF16, {
    'inputs': [['x1', 'bfloat16', ['row', 5120]], ['x2', 'bfloat16', [384, 5120]]],
    'outputs': [['y', 'float32', ['row', 384]]],
    'dimension_maximums': {'row': 128},
})

_INDEXER_DSV41_F32 = derive_op(_ROUTER_BF16, {
    'inputs': [['x1', 'bfloat16', ['row', 5120]], ['x2', 'bfloat16', [512, 5120]]],
    'outputs': [['y', 'float32', ['row', 512]]],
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
    [_COLMAJOR, _ROUTER, _ROUTER_DSV41, _INDEXER_DSV41_F32, _ROW_MAJOR],
)
