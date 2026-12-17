"""A5 ScatterNdUpdate for index-cache and draft-token writes."""

from ._helpers import a5_op, derive_op, register

# The SDK FP32 body can copy INT32 bit patterns without conversion.
ScatterNdUpdate = {
    storage: a5_op('ScatterNdUpdate', {
        'dimension_maximums': {'rows': 128},
        'fixed_attributes': {'use_locking': False},
        'torch_parameter_aliases': {'input': 'var'},
        'torch_output_aliases': {0: 0},
        'input_layouts': {'var': ('ND', ['slots', columns]), 'updates': ('ND', ['rows', columns])},
        'inputs': [['var', dtype, ['slots', columns]], ['indices', 'int64', ['rows', 1]],
                   ['updates', dtype, ['rows', columns]]],
        'outputs': [['var_out', dtype, ['slots', columns]]],
        **({
            'same_input_dtypes': (('var', 'updates'),),
            'input_storage_dtypes': {'var': storage, 'updates': storage},
            'output_storage_dtypes': {'var_out': storage},
        } if dtype != storage else {}),
    }, coarse={'vector': '*'}, core_num=2, torch_attributes=('use_locking',))
    for storage, dtype, columns in (
        ('float8_e4m3fn', 'float8_e4m3fn', 128),
        ('float32', 'float32', 1),
        ('int32', 'float32', 'columns'),
    )
}

ScatterNdUpdate[('float8_e4m3fn', 3)] = derive_op(ScatterNdUpdate['float8_e4m3fn'], {
    'input_layouts': {'var': ('ND', ['slots', 1, 656]), 'updates': ('ND', ['rows', 1, 656])},
    'inputs': [['var', 'float8_e4m3fn', ['slots', 1, 656]], ['indices', 'int64', ['rows', 1]],
               ['updates', 'float8_e4m3fn', ['rows', 1, 656]]],
    'outputs': [['var_out', 'float8_e4m3fn', ['slots', 1, 656]]],
})

register('npu::npu_scatter_nd_update_', ScatterNdUpdate, dispatch=0)
