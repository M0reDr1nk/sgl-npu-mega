"""A5 CANN sigmoid TopK row partitions."""

from ._helpers import a5_op, register

MoeGatingTopK = register(  # pylint: disable=invalid-name
    'npu::npu_moe_gating_top_k',
    a5_op('MoeGatingTopK', {
        'attribute_values': {'k': (8,), 'k_group': (1,), 'group_count': (1,), 'group_select_mode': (1,),
                             'renorm': (1,), 'norm_type': (1,), 'out_flag': (False,)},
        'omitted_optional_inputs': ('input_ids', 'tid2eid'),
        'torch_interleaves_attributes': True,
        'tail_by_key': {'10005': 'lastCoreRowCount'},
        'tiling_prefix': 'MoeGatingTopKRegbaseTilingData',
        'extents': {'rows': 'rowCount'},
        'steps': {'rows': 'perCoreRowCount'},
        'tile_counts': {'rows': 'needCoreNum'},
        'tiling_checks': {'expertCount': 256, 'addBias': 1, 'k': 8, 'outFlag': 0},
        'reads': {'x': ['rows', None], 'bias': [None]},
        'inputs': [['x', 'float32', ['rows', 256]], ['bias', 'float32', [256]]],
        'outputs': [['y', 'float32', ['rows', 8]], ['expert_idx', 'int32', ['rows', 8]],
                    ['out', 'float32', ['rows', 256]]],
    }, retained_outputs=('y', 'expert_idx', 'out'), torch_attributes=(
        'k', 'k_group', 'group_count', 'group_select_mode', 'renorm', 'norm_type',
        'out_flag', 'routed_scaling_factor', 'eps',
    )),
)
