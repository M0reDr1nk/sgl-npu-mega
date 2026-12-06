"""A5 CANN BF16 scalar multiplication with an explicit rounding boundary."""

from blade.graph.ops import TiledOperator


Muls = TiledOperator('Muls', {  # pylint: disable=invalid-name
    'coarse_keys': {'vector': {'0': tuple(range(1, 65))}},
    'linear_partitions': {'0': {
        'tiling_prefix': 'MulsTilingData', 'leading_member': ('EleBaseTilingData', 'baseTiling'),
        'block_fields': (
            'blockNum', 'dim0', 'blockFormer', 'ubFormer',
            'ubLoopOfFormerBlock', 'ubLoopOfTailBlock',
            'ubTailOfFormerBlock', 'ubTailOfTailBlock',
        ),
        'elements_per_unit': 1,
    }},
    'reads': {'x': ['rows', 'columns']},
    'allow_sync_all': False,
    'workspace_count': 1,
    'torch_parameter_aliases': {'self': 'x'},
    'torch_scalar_arguments': ('other',),
    'inputs': [['x', 'bfloat16', ['rows', 'columns']]],
    'outputs': [['y', 'bfloat16', ['rows', 'columns']]],
}, architecture='dav-c310', torch_attributes=None)
