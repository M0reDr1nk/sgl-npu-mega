"""A5 Transpose tiles for a dense BF16 permutation of the leading axes."""

from ._helpers import a5_op, register

Transpose = register(  # pylint: disable=invalid-name
    'aten::permute_copy',
    a5_op('Transpose', {
        'input_constants': {'perm': [1, 0, 2]},
        'torch_parameter_aliases': {'dims': 'perm'},
        'torch_optional_capture': True,
        'inputs': [['x', 'bfloat16', ['first', 'second', 'width']], ['perm', 'int64', [3]]],
        'outputs': [['y', 'bfloat16', ['second', 'first', 'width']]],
    }, coarse={'vector': '*'}),
)
