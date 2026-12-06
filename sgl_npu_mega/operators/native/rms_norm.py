"""A5 CANN RmsNorm with a verified row partition for static scheduling."""

from blade.graph.ops import TiledOperator


# Both SDK bodies start block i at row i * block_factor and clip the final
# block to num_row. Key 5000 also records the final row count in its tiling data.
_TILE_CONTRACT = {
    'tail_by_key': {'2001': None, '5000': 'last_block_factor'},
    'extents': {'row': 'num_row', 'column': 'num_col'},
    'axis': 'row', 'step': 'block_factor',
    'inputs': [['x', 'bfloat16', ['row', 'column']], ['gamma', 'bfloat16', ['column']]],
    'outputs': [['y', 'bfloat16', ['row', 'column']], ['rstd', 'float32', ['row', 1]]],
    'reads': {'x': ['row', None], 'gamma': [None]},
}

RmsNorm = TiledOperator(  # pylint: disable=invalid-name
    'RmsNorm', _TILE_CONTRACT, architecture='dav-c310',
    torch_attributes=('epsilon',),
)
