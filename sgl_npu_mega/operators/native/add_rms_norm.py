"""A5 CANN AddRmsNorm with row tiles for static scheduling."""

from blade.graph.ops import TiledOperator


# Both Vector bodies assign block i the rows starting at i * blockFactor.
# Key 2000 processes the columns in chunks within the same block.
AddRmsNorm = TiledOperator('AddRmsNorm', {  # pylint: disable=invalid-name
    'tail_by_key': {'1000': None, '2000': None},
    'extents': {'row': 'numRow', 'column': 'numCol'},
    'axis': 'row', 'step': 'blockFactor',
    'inputs': [['x1', 'bfloat16', ['row', 'column']], ['x2', 'bfloat16', ['row', 'column']],
               ['gamma', 'bfloat16', ['column']]],
    'outputs': [['y', 'bfloat16', ['row', 'column']], ['rstd', 'float32', ['row', 1]],
                ['x', 'bfloat16', ['row', 'column']]],
    'reads': {'x1': ['row', None], 'x2': ['row', None], 'gamma': [None]},
}, architecture='dav-c310', torch_attributes=('epsilon',))
