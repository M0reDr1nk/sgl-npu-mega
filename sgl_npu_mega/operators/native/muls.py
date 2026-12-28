"""A5 CANN BF16 scalar multiplication with an explicit rounding boundary."""

from ._helpers import a5_op, register

Muls = register(  # pylint: disable=invalid-name
    ('aten::mul.Scalar', 'aten::mul.Tensor'),
    a5_op('Muls', {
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
    }, coarse={'vector': '*'}, torch_attributes=None),
)
