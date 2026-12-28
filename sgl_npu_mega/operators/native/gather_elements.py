"""A5 int64 GatherElements for grouped Draft vocabulary reduction."""

from ._helpers import a5_op, register

GatherElements = register(  # pylint: disable=invalid-name
    'aten::gather',
    a5_op('GatherElements', {
        'dimension_maximums': {'batch': 16, 'segments': 16},
        'attribute_values': {'dim': (1,)},
        'torch_optional_capture': True,
        'torch_interleaves_attributes': True,
        'torch_defaults': {'sparse_grad': False},
        'inputs': [['x', 'int64', ['batch', 'segments']], ['index', 'int64', ['batch', 1]]],
        'outputs': [['y', 'int64', ['batch', 1]]],
    }, coarse={'vector': '*'}, torch_attributes=('dim',)),
)
