"""A5 CANN sigmoid TopK row partitions."""

from blade.graph.ops import TiledOperator


MoeGatingTopK = TiledOperator('MoeGatingTopK', {  # pylint: disable=invalid-name
    # Block i starts at i * perCoreRowCount; the last block clips to rowCount.
    # Each block reads its own logits rows and the full bias, and writes the
    # weights and expert IDs for those rows.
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
}, architecture='dav-c310', retained_outputs=('y', 'expert_idx', 'out'), torch_attributes=(
    'k', 'k_group', 'group_count', 'group_select_mode', 'renorm', 'norm_type',
    'out_flag', 'routed_scaling_factor', 'eps',
))
