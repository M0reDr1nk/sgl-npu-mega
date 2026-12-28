"""A5 SDK Add for equal-shaped dense BF16 residuals."""

from ._helpers import a5_op, register

_AXES = ['row', 'column']
Add = a5_op('Add', {  # pylint: disable=invalid-name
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
}, coarse={'vector': '*'})

AddIndex = {
    dtype: a5_op('Add', {
        'dimension_maximums': {'row': 128},
        'torch_optional_capture': True,
        'torch_defaults': {'alpha': 1},
        'torch_parameter_aliases': {'self': 'x1', 'other': 'x2'},
        'inputs': [['x1', dtype, ['row', 1]], ['x2', dtype, ['row', 1]]],
        'outputs': [['y', dtype, ['row', 1]]],
    }, coarse={'vector': '*'})
    for dtype in ('int32', 'int64')
}

register('aten::add.Tensor', {'bfloat16': Add, **AddIndex}, dispatch=0)
