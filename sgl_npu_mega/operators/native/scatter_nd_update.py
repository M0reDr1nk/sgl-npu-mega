"""A5 ScatterNdUpdate for index-cache and draft-token writes."""

from blade.graph.ops import TiledOperator


# The SDK FP32 body can copy INT32 bit patterns without conversion.
# SDK 的 FP32 子函数可原样复制 INT32 位模式。
ScatterNdUpdate = {
    storage: TiledOperator('ScatterNdUpdate', {
        'coarse_keys': {'vector': {'100': blocks}},
        'dimension_maximums': {'rows': 32},
        'fixed_attributes': {'use_locking': False},
        'torch_parameter_aliases': {'input': 'var'},
        'torch_output_aliases': {0: 0},
        # The destination rows are chosen at replay, so publish the full update.
        # 目标行在回放时确定，消费者等待整次写回完成。
        'input_layouts': {'var': ('ND', ['slots', columns]), 'updates': ('ND', ['rows', columns])},
        'inputs': [['var', dtype, ['slots', columns]], ['indices', 'int64', ['rows', 1]],
                   ['updates', dtype, ['rows', columns]]],
        'outputs': [['var_out', dtype, ['slots', columns]]],
        **({
            'same_input_dtypes': (('var', 'updates'),),
            'input_storage_dtypes': {'var': storage, 'updates': storage},
            'output_storage_dtypes': {'var_out': storage},
        } if dtype != storage else {}),
    }, architecture='dav-c310', core_num=2, torch_attributes=('use_locking',))
    for storage, dtype, columns, blocks in (
        ('float8_e4m3fn', 'float8_e4m3fn', 128, 2),
        ('float32', 'float32', 1, 1),
        ('int32', 'float32', 'columns', 1),
    )
}


ScatterNdUpdate[('float8_e4m3fn', 3)] = TiledOperator('ScatterNdUpdate', {
    **ScatterNdUpdate['float8_e4m3fn'].contract,
    'input_layouts': {'var': ('ND', ['slots', 1, 656]), 'updates': ('ND', ['rows', 1, 656])},
    'inputs': [['var', 'float8_e4m3fn', ['slots', 1, 656]], ['indices', 'int64', ['rows', 1]],
               ['updates', 'float8_e4m3fn', ['rows', 1, 656]]],
    'outputs': [['var_out', 'float8_e4m3fn', ['slots', 1, 656]]],
}, architecture='dav-c310', core_num=2, torch_attributes=('use_locking',))
