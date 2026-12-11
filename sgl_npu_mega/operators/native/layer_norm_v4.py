"""CANN LayerNormV4 with a compile-time normalized dimension."""

from ._helpers import a5_op, register

LayerNormV4 = register(  # pylint: disable=invalid-name
    'aten::native_layer_norm',
    a5_op('LayerNormV4', {
        'tail_by_key': {'520': None},
        'extents': {'row': 'a', 'column': 'r'},
        'steps': {'row': 'aBlockFactor'},
        'tiling_checks': {'nullptrGamma': 0, 'nullptrBeta': 0},
        'inputs': [['x', 'bfloat16', ['row', 'column']], ['normalized_shape', 'int64', [1]],
                   ['gamma', 'float32', ['column']], ['beta', 'float32', ['column']]],
        'input_constants': {'normalized_shape': ['column']},
        'torch_parameter_aliases': {'weight': 'gamma', 'bias': 'beta', 'eps': 'epsilon'},
        'outputs': [['y', 'bfloat16', ['row', 'column']], ['mean', 'float32', ['row', 1]],
                    ['rstd', 'float32', ['row', 1]]],
        'reads': {'x': ['row', None], 'normalized_shape': [None], 'gamma': [None], 'beta': [None]},
    }, torch_attributes=('epsilon',)),
)
