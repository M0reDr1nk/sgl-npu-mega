"""CANN Vector finalize for BF16 routed expert values."""

from ._helpers import a5_op, register

MoeFinalizeRoutingV2 = register(  # pylint: disable=invalid-name
    'npu::npu_moe_finalize_routing',
    [
        a5_op('MoeFinalizeRoutingV2', {
            'tail_by_key': {key: 'rowOfTailBlock' for key in keys},
            'extents': {'rows': 'row', 'hidden': 'h'},
            'axis': 'rows', 'step': 'rowOfFormerBlock',
            'reads': {
                'expanded_x': [None, None],
                **({'x1': ['rows', None]} if with_skip1 else {}),
                'scales': [None, None],
                'expanded_row_idx': [None],
                'expert_idx': [None, None],
            },
            'allow_sync_all': False,
            'dimension_multiples': {'routes': ('rows', 8)},
            'dimension_maximums': {'rows': 128},
            'torch_parameter_aliases': {
                'expanded_permuted_rows': 'expanded_x',
                'skip1': 'x1', 'skip2': 'x2',
                'expanded_src_to_dst_row': 'expanded_row_idx',
                'export_for_source_row': 'expert_idx',
            },
            'attribute_values': {
                'drop_pad_mode': modes, 'k': (1,),
                'zero_expert_range': ((),), 'copy_expert_range': ((),), 'constant_expert_range': ((),),
            },
            'omitted_optional_inputs': ('x2', 'bias') if with_skip1 else ('x1', 'x2', 'bias'),
            'fixed_attributes': {
                'zero_expert_range': (), 'copy_expert_range': (), 'constant_expert_range': (),
            },
            'inputs': [
                ['expanded_x', 'bfloat16', ['routes', 'hidden']],
                *([['x1', 'bfloat16', ['rows', 'hidden']]] if with_skip1 else []),
                ['scales', dtype, ['rows', 8]],
                ['expanded_row_idx', 'int32', ['routes']],
                ['expert_idx', 'int32', ['rows', 8]],
            ],
            'outputs': [['y', 'bfloat16', ['rows', 'hidden']]],
        }, torch_attributes=('drop_pad_mode', 'k'))
        for dtype, keys, modes, with_skip1 in (
            ('bfloat16', ('40002',), (0,), False),
            ('float32', ('30020', '40000', '40020'), (0, 2), False),
            ('float32', ('10000', '10020', '30020', '40000', '40020'), (0, 2), True),
        )
    ],
)
