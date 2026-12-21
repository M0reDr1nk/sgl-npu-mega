"""A5 GatherV2 tile contracts for embedding and indexed row selection."""

from ._helpers import a5_op, register

_GATHER_ROWS = {
    'input_constants': {'axis': [0]},
    'torch_constant_inputs': ('axis',),
    'reads': {'x': [None, None], 'indices': ['rows'], 'axis': [None]},
}
_PARTITION_FIELDS = ('needCoreNum', 'innerSize', 'perCoreElements', 'lastCoreElements')
_GATHER_ATTRS = ('batch_dims', 'negative_index_support')

GatherV2 = register(  # pylint: disable=invalid-name
    'aten::embedding',
    {
        dtype: a5_op('GatherV2', {
            **_GATHER_ROWS,
            'linear_partitions': {'2000000008': {
                'fields': _PARTITION_FIELDS, 'elements_per_unit': 4,
            }},
            'fixed_attributes': {'batch_dims': 0, 'negative_index_support': False},
            'inputs': [['x', 'bfloat16', ['vocab', 'width']],
                       ['indices', dtype, ['rows']], ['axis', 'int64', [1]]],
            'outputs': [['y', 'bfloat16', ['rows', 'width']]],
            'torch_parameter_aliases': {'weight': 'x'},
            'torch_defaults': {'padding_idx': -1, 'scale_grad_by_freq': False, 'sparse': False},
        }, coarse={'vector': '*'}, torch_attributes=_GATHER_ATTRS)
        for dtype in ('int32', 'int64')
    },
    dispatch=1,
)

GatherRows = register(  # pylint: disable=invalid-name
    'aten::index.Tensor',
    {
        dtype: a5_op('GatherV2', {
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
            **({'input_layouts': {'x': ('ND', ['vocab', 'width'])}} if dtype == 'int32' else {}),
            'torch_single_tensor_list': 'indices',
        }, torch_attributes=_GATHER_ATTRS)
        for dtype, elements in (('bfloat16', 4), ('int32', 2), ('int64', 1))
    },
    dispatch=0,
)

GatherColumns = register(  # pylint: disable=invalid-name
    'aten::index_select',
    a5_op('GatherV2', {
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
    }, coarse={'vector': '*'}, torch_attributes=_GATHER_ATTRS),
)
