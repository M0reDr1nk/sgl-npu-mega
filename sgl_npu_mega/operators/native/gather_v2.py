"""A5 GatherV2 tile contracts for embedding and indexed row selection."""

from blade.graph.ops import TiledOperator


_GATHER_ROWS = {
    'input_constants': {'axis': [0]},
    'torch_constant_inputs': ('axis',),
    'reads': {'x': [None, None], 'indices': ['rows'], 'axis': [None]},
}
# Key 2000000008 copies contiguous 64-bit units with SIMT.
# 该分支按 64 位搬运单元切分输出。
_PARTITION_FIELDS = ('needCoreNum', 'innerSize', 'perCoreElements', 'lastCoreElements')

GatherV2 = {
    dtype: TiledOperator('GatherV2', {
        **_GATHER_ROWS,
        # SIMD/SIMT block counts follow SDK tiling; rectangular SIMT ranges stay fine-grained.
        # 核数由 SDK 决定；可表示为矩形的 SIMT 分块继续使用细粒度依赖。
        'coarse_keys': {'vector': {key: tuple(range(1, 65))
                                   for key in ('2000000008', '1000000299')}},
        'linear_partitions': {'2000000008': {
            'fields': _PARTITION_FIELDS, 'elements_per_unit': 4,
        }},
        'fixed_attributes': {'batch_dims': 0, 'negative_index_support': False},
        'inputs': [['x', 'bfloat16', ['vocab', 'width']],
                   ['indices', dtype, ['rows']], ['axis', 'int64', [1]]],
        'outputs': [['y', 'bfloat16', ['rows', 'width']]],
        'torch_parameter_aliases': {'weight': 'x'},
        'torch_defaults': {'padding_idx': -1, 'scale_grad_by_freq': False, 'sparse': False},
    }, architecture='dav-c310', torch_attributes=('batch_dims', 'negative_index_support'))
    for dtype in ('int32', 'int64')
}

GatherRows = {
    dtype: TiledOperator('GatherV2', {
        **_GATHER_ROWS,
        'coarse_keys': {'vector': {
            '2000000008': (), **({'2000000004': (1, 2)} if dtype == 'int32' else {}),
        }},
        'linear_partitions': {'2000000008': {
            'fields': _PARTITION_FIELDS, 'elements_per_unit': elements,
        }},
        'fixed_attributes': {'batch_dims': 0, 'negative_index_support': True},
        'inputs': [['x', dtype, ['vocab', 'width']],
                   ['indices', 'int64', ['rows']], ['axis', 'int64', [1]]],
        'outputs': [['y', dtype, ['rows', 'width']]],
        # A flattened indexer output can retain its dense NCHW tag.
        # Indexer 输出展平后仍可能保留稠密的 NCHW 标记。
        **({'input_layouts': {'x': ('ND', ['vocab', 'width'])}} if dtype == 'int32' else {}),
        'torch_single_tensor_list': 'indices',
    }, architecture='dav-c310', torch_attributes=('batch_dims', 'negative_index_support'))
    for dtype, elements in (('bfloat16', 4), ('int32', 2), ('int64', 1))
}


GatherColumns = TiledOperator('GatherV2', {  # pylint: disable=invalid-name
    'coarse_keys': {'vector': {'10000000000000000010': tuple(range(1, 65)),
                               '2000000002': tuple(range(1, 65))}},
    'workspace_count': 1,
    'input_constants': {'axis': [2]},
    'torch_constant_inputs': ('axis',),
    'fixed_attributes': {'batch_dims': 0, 'negative_index_support': False},
    'torch_interleaves_attributes': True,
    'torch_defaults': {'dim': 2},
    'torch_parameter_aliases': {'index': 'indices'},
    'inputs': [['x', 'bfloat16', ['row', 'head', 'width']],
               ['indices', 'int32', ['columns']], ['axis', 'int64', [1]]],
    'input_layouts': {'x': ('ND', ['row', 'head', 'width'])},
    'outputs': [['y', 'bfloat16', ['row', 'head', 'columns']]],
}, architecture='dav-c310', torch_attributes=('batch_dims', 'negative_index_support'))
