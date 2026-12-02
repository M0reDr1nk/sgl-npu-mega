"""A5 Equal of position IDs with a scalar tensor."""

from blade.graph.ops import TiledOperator


Equal = {
    dtype: TiledOperator('Equal', {
        'coarse_keys': {'vector': {'8': 1}},
        'torch_parameter_aliases': {'self': 'x1', 'other': 'x2'},
        'inputs': [['x1', dtype, ['rows', 1]], ['x2', dtype, [1]]],
        'outputs': [['y', 'bool', ['rows', 1]]],
    }, architecture='dav-c310')
    for dtype in ('int32', 'int64')
}
