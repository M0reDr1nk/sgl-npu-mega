"""CANN BF16 MatMulV3 with whole-output dependencies."""

from blade.graph.ops import TiledOperator


_COLMAJOR_ATTRS = {'transpose_x1': (False,), 'transpose_x2': (True,)}
_COLMAJOR_IO = {
    'inputs': [['x1', 'bfloat16', ['row', 'inner']],
               ['x2', 'bfloat16', ['column', 'inner']]],
    'outputs': [['y', 'bfloat16', ['row', 'column']]],
    'attribute_values': _COLMAJOR_ATTRS,
}
_INDEXER = TiledOperator('MatMulV3', {
    **_COLMAJOR_IO, 'coarse_keys': {'cube': {'65602': 1}}, 'independent_cube': True,
}, architecture='dav-c310', torch_attributes=None, core_num=1)
_HADAMARD_128 = TiledOperator('MatMulV3', {
    **_COLMAJOR_IO, 'coarse_keys': {'cube': {'66': tuple(range(1, 33))}}, 'independent_cube': True,
}, architecture='dav-c310', torch_attributes=None)
_ROUTER_BF16 = TiledOperator('MatMulV3', {
    **_COLMAJOR_IO,
    'coarse_keys': {'mix': {'4162': (28, 32)}, 'cube': {'65602': (1, 28, 32)}},
    'allow_sync_all': True,
    'independent_cube': True,
    'workspace_count': 1,
}, architecture='dav-c310', torch_attributes=None, core_num=32)
_WIDE_PROJECTION = TiledOperator('MatMulV3', {
    **_COLMAJOR_IO, 'coarse_keys': {'cube': {'65602': 32}}, 'independent_cube': True,
}, architecture='dav-c310', torch_attributes=None, core_num=32)
_COLMAJOR = TiledOperator('MatMulV3', {
    # Ordinary projections and the shape variants share the independent Cube
    # parameter and instruction checks.
    **_COLMAJOR_IO, 'coarse_keys': {'cube': {'65602': (28, 32)}},
    'independent_cube': True,
}, architecture='dav-c310', torch_attributes=None, variants=(
    ({'row': range(1, 1025), 'inner': 128, 'column': 128}, _HADAMARD_128),
    ({'row': range(1, 33), 'inner': 6144, 'column': (32, 128)}, _INDEXER),
    ({'row': range(1, 33), 'inner': 6144, 'column': 256}, _ROUTER_BF16),
    ({'row': range(1, 33), 'inner': 6144,
      'column': (19360, 38720, 77440, 154880)}, _WIDE_PROJECTION),
    ({'row': range(1, 33), 'inner': 12288, 'column': 6144}, _WIDE_PROJECTION),
))
_ROUTER = TiledOperator('MatMulV3', {
    'inputs': [['x1', 'bfloat16', ['row', 6144]], ['x2', 'bfloat16', [256, 6144]]],
    'outputs': [['y', 'float32', ['row', 256]]],
    'attribute_values': _COLMAJOR_ATTRS, 'dimension_maximums': {'row': 32},
    'coarse_keys': {'mix': {'4162': (28, 32)}, 'cube': {'65602': (1, 28, 32)}},
    'allow_sync_all': True,
    'independent_cube': True,
    'workspace_count': 1,
}, architecture='dav-c310', torch_attributes=None, core_num=32)
_ROW_MAJOR = TiledOperator('MatMulV3', {
    'inputs': [['x1', 'bfloat16', ['row', 6144]], ['x2', 'bfloat16', [6144, 6144]]],
    'outputs': [['y', 'bfloat16', ['row', 6144]]],
    'attribute_values': {'transpose_x1': (False,), 'transpose_x2': (False,)},
    'dimension_maximums': {'row': 32},
    'coarse_keys': {'cube': {'2': 32}}, 'independent_cube': True,
}, architecture='dav-c310', torch_attributes=None, core_num=32)


MatMulV3 = [_COLMAJOR, _ROUTER, _ROW_MAJOR]  # pylint: disable=invalid-name
