"""A5 SDK Add for equal-shaped dense BF16 residuals."""

from blade.graph.ops import TiledOperator


_AXES = ['row', 'column']
Add = TiledOperator('Add', {  # pylint: disable=invalid-name
    'coarse_keys': {'vector': {'8': tuple(range(1, 65))}},
    'linear_partitions': {'8': {
        'tiling_prefix': 'BroadcastOneDimTilingDataAdvance',
        'loop_fields': ('blockNum', 'dimLen', 'tileNum'),
        'checks': {'scalarFlag': 0},
        'elements_per_unit': 1,
    }},
    'torch_optional_capture': True,
    'torch_defaults': {'alpha': 1},
    'torch_parameter_aliases': {'self': 'x1', 'other': 'x2'},
    'inputs': [['x1', 'bfloat16', _AXES], ['x2', 'bfloat16', _AXES]],
    'outputs': [['y', 'bfloat16', _AXES]],
    'reads': {'x1': _AXES, 'x2': _AXES},
}, architecture='dav-c310', torch_attributes=())

AddIndex = {
    dtype: TiledOperator('Add', {
        'coarse_keys': {'vector': {'8': 1}},
        'dimension_maximums': {'row': 64},
        'torch_optional_capture': True,
        'torch_defaults': {'alpha': 1},
        'torch_parameter_aliases': {'self': 'x1', 'other': 'x2'},
        'inputs': [['x1', dtype, ['row', 1]], ['x2', dtype, ['row', 1]]],
        'outputs': [['y', dtype, ['row', 1]]],
    }, architecture='dav-c310', torch_attributes=())
    for dtype in ('int32', 'int64')
}
