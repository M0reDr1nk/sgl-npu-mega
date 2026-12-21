"""A5 SelectV2 for row-wise masking."""

from ._helpers import a5_op, register

SelectV2 = register(  # pylint: disable=invalid-name
    'aten::where.self',
    a5_op('SelectV2', {
        'torch_parameter_aliases': {'self': 'x1', 'other': 'x2'},
        'inputs': [['condition', 'bool', ['rows', 1]], ['x1', 'bfloat16', [1]],
                   ['x2', 'bfloat16', ['rows', 'columns']]],
        'outputs': [['y', 'bfloat16', ['rows', 'columns']]],
    }, coarse={'vector': '*'}),
)
