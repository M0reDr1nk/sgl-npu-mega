"""CANN GroupedMatmul for MXFP expert projections."""

from blade.graph.ops import TiledOperator


_GROUPED_MATMUL = TiledOperator('GroupedMatmul', {
    'coarse_keys': {'mix': {'74530817': (28, 32)}},
    'allow_sync_all': False, 'workspace_count': 1,
    'attribute_values': {'split_item': (3,), 'transpose_weight': (True,), 'transpose_x': (False,),
                         'group_type': (0,), 'group_list_type': (0, 1), 'act_type': (0,)},
    'input_list_slots': ('x', 'weight', 'antiquant_scale'),
    'empty_input_lists': {
        'bias': 'bfloat16', 'scale': 'uint64', 'offset': 'float32',
        'antiquant_offset': 'bfloat16',
    },
    'output_list_slots': ('y',),
    'dimension_divisors': {'k_bytes': ('inner', 2), 'k32': ('inner', 32), 'k64': ('inner', 64),
                           'n16': ('columns', 16)},
    'input_storage_formats': {'weight': ('FRACTAL_NZ_C0_16',)},
    'input_storage_dtypes': {
        'weight': 'uint8', 'antiquant_scale': 'uint8', 'per_token_scale': 'uint8',
    },
    'input_layouts': {'weight': ('FRACTAL_NZ', ['experts', 'columns', 'inner']),
                      'antiquant_scale': ('ND', ['experts', 'columns', 'k64', 2])},
    'packed_input_shapes': {'weight': ['experts', 'k32', 'n16', 16, 32]},
    'inputs': [['x', 'float8_e4m3fn', ['rows', 'inner']],
               ['weight', 'float4_e2m1', ['experts', 'columns', 'k_bytes']],
               ['antiquant_scale', 'float8_e8m0', ['experts', 'columns', 'k64', 2]],
               ['group_list', 'int64', ['experts']],
               ['per_token_scale', 'float8_e8m0', ['rows', 'k64', 2]]],
    'outputs': [['y', 'bfloat16', ['rows', 'columns']]],
}, architecture='dav-c310', torch_attributes=None)


_GROUPED_MATMUL_MXFP8 = TiledOperator('GroupedMatmul', {
    'coarse_keys': {'cube': {'1': 32}},
    'independent_cube': True,
    'workspace_count': 1,
    'attribute_values': _GROUPED_MATMUL.contract['attribute_values'],
    'input_list_slots': ('x', 'weight', 'scale'),
    'empty_input_lists': {'bias': 'float32', 'offset': 'float32',
                          'antiquant_scale': 'float16', 'antiquant_offset': 'float16'},
    'output_list_slots': ('y',),
    'dimension_divisors': {'k64': ('inner', 64)},
    'input_layouts': {'weight': ('ND', ['experts', 'columns', 'inner']),
                      'scale': ('ND', ['experts', 'columns', 'k64', 2])},
    'inputs': [['x', 'float8_e4m3fn', ['rows', 'inner']],
               ['weight', 'float8_e4m3fn', ['experts', 'columns', 'inner']],
               ['scale', 'float8_e8m0', ['experts', 'columns', 'k64', 2]],
               ['group_list', 'int64', ['experts']],
               ['per_token_scale', 'float8_e8m0', ['rows', 'k64', 2]]],
    'outputs': [['y', 'bfloat16', ['rows', 'columns']]],
}, architecture='dav-c310', torch_attributes=None)


GroupedMatmul = [_GROUPED_MATMUL, _GROUPED_MATMUL_MXFP8]  # pylint: disable=invalid-name
