"""A5 Transpose tiles for a dense BF16 permutation of the leading axes."""

from blade.graph.ops import TiledOperator


Transpose = TiledOperator('Transpose', {  # pylint: disable=invalid-name
    'coarse_keys': {'vector': {key: (56, 64) for key in ('10001', '10004')}},
    'input_constants': {'perm': [1, 0, 2]},
    'torch_parameter_aliases': {'dims': 'perm'},
    'torch_optional_capture': True,
    'inputs': [['x', 'bfloat16', ['first', 'second', 'width']], ['perm', 'int64', [3]]],
    'outputs': [['y', 'bfloat16', ['second', 'first', 'width']]],
}, architecture='dav-c310', torch_attributes=())
