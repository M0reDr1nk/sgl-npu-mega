"""A5 int64 GatherElements for grouped Draft vocabulary reduction."""

from blade.graph.ops import TiledOperator


GatherElements = TiledOperator('GatherElements', {  # pylint: disable=invalid-name
    'coarse_keys': {'vector': {'201': 1}},
    'dimension_maximums': {'batch': 4, 'segments': 16},
    'attribute_values': {'dim': (1,)},
    'torch_optional_capture': True,
    'torch_interleaves_attributes': True,
    'torch_defaults': {'sparse_grad': False},
    'inputs': [['x', 'int64', ['batch', 'segments']], ['index', 'int64', ['batch', 1]]],
    'outputs': [['y', 'int64', ['batch', 1]]],
}, architecture='dav-c310', torch_attributes=('dim',))
