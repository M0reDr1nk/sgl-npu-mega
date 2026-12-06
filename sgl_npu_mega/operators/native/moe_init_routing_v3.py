"""A5 CANN MXFP8 token routing with a resident AIV barrier."""

from blade.graph.ops import TiledOperator


# Keep the SIMT-written inverse map private through FinalizeRouting.
# 逆索引由 SIMT 分散写入，保留独立存储直至 FinalizeRouting 消费。
_ROW_MAP = ('expanded_row_idx',)

_ROUTE_COUNTS = TiledOperator('MoeInitRoutingV3', {
    'coarse_keys': {'vector': {'10030000': None}},
    'resident_vector_sync': True,
    'workspace_count': 1,
    'dimension_multiples': {'routes': ('tokens', 8)},
    'dimension_maximums': {'tokens': 32},
    'attribute_values': {
        'expert_capacity': (-1,), 'expert_num': (256,), 'drop_pad_mode': (0,),
        'expert_tokens_num_type': (1,), 'expert_tokens_num_flag': (True,),
        'quant_mode': (3,), 'active_expert_range': ([0, 256],), 'row_idx_type': (0,),
    },
    'torch_defaults': {'x_dtype': None},
    'omitted_optional_inputs': ('scale', 'offset'),
    'inputs': [['x', 'bfloat16', ['tokens', 6144]], ['expert_idx', 'int32', ['tokens', 8]]],
    'outputs': [['expanded_x', 'float8_e4m3fn', ['routes', 6144]],
                ['expanded_row_idx', 'int32', ['routes']],
                ['expert_tokens_count_or_cumsum', 'int64', [256]],
                ['expanded_scale', 'float8_e8m0', ['routes', 192]]],
}, architecture='dav-c310', retained_outputs=_ROW_MAP, reuse_workspace=False, torch_attributes=(
    'active_num', 'expert_capacity', 'expert_num', 'drop_pad_mode', 'expert_tokens_num_type',
    'expert_tokens_num_flag', 'quant_mode', 'active_expert_range', 'row_idx_type',
))

_ROUTE = TiledOperator('MoeInitRoutingV3', {
    **_ROUTE_COUNTS.contract,
    'dimension_minimums': {'tokens': 6},
    'attribute_values': dict(
        _ROUTE_COUNTS.contract['attribute_values'], expert_tokens_num_type=(0,)
    ),
}, architecture='dav-c310', retained_outputs=_ROW_MAP, reuse_workspace=False,
   torch_attributes=_ROUTE_COUNTS.torch_attributes)


MoeInitRoutingV3 = [_ROUTE_COUNTS, _ROUTE]  # pylint: disable=invalid-name
