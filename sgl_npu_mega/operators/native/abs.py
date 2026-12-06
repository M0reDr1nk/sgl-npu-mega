"""A5 routing row normalization using CANN Abs."""

from blade.graph.ops import TiledOperator


Abs = TiledOperator('Abs', {  # pylint: disable=invalid-name
    'coarse_keys': {'vector': {'102': 1}},
    'inputs': [['x', 'int32', ['rows']]],
    'outputs': [['y', 'int32', ['rows']]],
}, architecture='dav-c310', torch_attributes=())
