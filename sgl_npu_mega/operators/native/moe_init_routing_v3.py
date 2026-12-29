"""A5 CANN MXFP8 token routing with a resident AIV barrier."""

from ._helpers import a5_op, derive_op, register

# SIMT scatter writes the inverse map; keep it in separate storage until
# FinalizeRouting consumes it.
_ROW_MAP = ('expanded_row_idx',)

_ROUTE_COUNTS = a5_op('MoeInitRoutingV3', {
    'coarse_keys': {'vector': {'10030000': None}},
    'resident_vector_sync': True,
    'workspace_count': 1,
    'dimension_multiples': {'routes': ('tokens', 8)},
    'dimension_maximums': {'tokens': 128},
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
}, retained_outputs=_ROW_MAP, reuse_workspace=True, torch_attributes=(
    'active_num', 'expert_capacity', 'expert_num', 'drop_pad_mode', 'expert_tokens_num_type',
    'expert_tokens_num_flag', 'quant_mode', 'active_expert_range', 'row_idx_type',
))

# TorchNPU defaults expert_tokens_num_type to 0 (cumsum). GLM serving uses 1
# (counts), but capture still has to match the default contract.
_ROUTE = derive_op(_ROUTE_COUNTS, {
    'dimension_minimums': {'tokens': 6},
    'attribute_values': dict(_ROUTE_COUNTS.contract['attribute_values'], expert_tokens_num_type=(0,)),
})

MoeInitRoutingV3 = register(  # pylint: disable=invalid-name
    'npu::npu_moe_init_routing_v2',
    [_ROUTE_COUNTS, _ROUTE],
)
