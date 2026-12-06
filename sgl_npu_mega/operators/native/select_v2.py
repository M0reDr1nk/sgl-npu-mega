"""A5 SelectV2 for row-wise masking."""

from blade.graph.ops import TiledOperator


SelectV2 = TiledOperator('SelectV2', {  # pylint: disable=invalid-name
    'coarse_keys': {'vector': {key: tuple(range(1, 65)) for key in ('0', '8')}},
    'torch_parameter_aliases': {'self': 'x1', 'other': 'x2'},
    'inputs': [['condition', 'bool', ['rows', 1]], ['x1', 'bfloat16', [1]],
               ['x2', 'bfloat16', ['rows', 'columns']]],
    'outputs': [['y', 'bfloat16', ['rows', 'columns']]],
}, architecture='dav-c310')
