"""A5 Equal of position IDs with a scalar tensor."""

from ._helpers import a5_op, register

Equal = register(  # pylint: disable=invalid-name
    'aten::eq.Tensor',
    {
        dtype: a5_op('Equal', {
            'torch_parameter_aliases': {'self': 'x1', 'other': 'x2'},
            'inputs': [['x1', dtype, ['rows', 1]], ['x2', dtype, [1]]],
            'outputs': [['y', 'bool', ['rows', 1]]],
        }, coarse={'vector': '*'})
        for dtype in ('int32', 'int64')
    },
    dispatch=0,
)
