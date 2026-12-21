"""A5 CANN AddRmsNorm with row tiles for static scheduling."""

from ._helpers import a5_op, register

# Both Vector bodies assign block i the rows starting at i * blockFactor.
# Key 2000 processes the columns in chunks within the same block.
AddRmsNorm = register(  # pylint: disable=invalid-name
    'npu::npu_add_rms_norm',
    a5_op('AddRmsNorm', {
        'tail_by_key': {'1000': None, '2000': None},
        'extents': {'row': 'numRow', 'column': 'numCol'},
        'axis': 'row', 'step': 'blockFactor',
        'inputs': [['x1', 'bfloat16', ['row', 'column']], ['x2', 'bfloat16', ['row', 'column']],
                   ['gamma', 'bfloat16', ['column']]],
        'outputs': [['y', 'bfloat16', ['row', 'column']], ['rstd', 'float32', ['row', 1]],
                    ['x', 'bfloat16', ['row', 'column']]],
        'reads': {'x1': ['row', None], 'x2': ['row', None], 'gamma': [None]},
    }, torch_attributes=('epsilon',)),
)
