"""Public A5 GroupedMatmulSwigluQuantV2 with MXFP8 or packed MXFP4 weights."""

from ._helpers import a5_op, register

_GATEUP = {
    'workspace_count': 1, 'allow_sync_all': False,
    'input_list_slots': ('weight', 'weight_scale'),
    'empty_input_lists': {'weight_assist_matrix': 'float32'},
    'dimension_divisors': {'k64': ('inner', 64), 'column': ('gate_up', 2), 'n64': ('column', 64)},
    'input_layouts': {'weight_scale': ('ND', ['experts', 'gate_up', 'k64', 2])},
    'input_storage_dtypes': {'weight_scale': 'uint8', 'x_scale': 'uint8'},
    'outputs': [
        ['y', 'float8_e4m3fn', ['row', 'column']],
        ['y_scale', 'float8_e8m0', ['row', 'n64', 2]],
    ],
}

GroupedMatmulSwigluQuantV2 = register(  # pylint: disable=invalid-name
    'npu::npu_grouped_matmul_swiglu_quant_v2',
    [
        a5_op('GroupedMatmulSwigluQuantV2', {
            **_GATEUP,
            'dimension_divisors': {
                **_GATEUP['dimension_divisors'],
                'k_bytes': ('inner', 2), 'k32': ('inner', 32), 'n16': ('gate_up', 16),
            },
            'input_layouts': {
                **_GATEUP['input_layouts'],
                'weight': ('FRACTAL_NZ', ['experts', 'gate_up', 'inner']),
            },
            'input_storage_formats': {'weight': ('FRACTAL_NZ_C0_16',)},
            'input_storage_dtypes': {**_GATEUP['input_storage_dtypes'], 'weight': 'uint8'},
            'packed_input_shapes': {'weight': ['experts', 'k32', 'n16', 16, 32]},
            'inputs': [['x', 'float8_e4m3fn', ['row', 'inner']],
                       ['weight', 'float4_e2m1', ['experts', 'gate_up', 'k_bytes']],
                       ['weight_scale', 'float8_e8m0', ['experts', 'gate_up', 'k64', 2]],
                       ['x_scale', 'float8_e8m0', ['row', 'k64', 2]],
                       ['group_list', 'int64', ['experts']]],
        }, coarse={'mix': '*'}, torch_attributes=None),
        a5_op('GroupedMatmulSwigluQuantV2', {
            **_GATEUP,
            # The SDK MXFP8 implementation synchronizes the whole MIX wave.
            'allow_sync_all': True,
            'input_storage_formats': {'weight': ('ND',)},
            'inputs': [['x', 'float8_e4m3fn', ['row', 'inner']],
                       ['weight', 'float8_e4m3fn', ['experts', 'gate_up', 'inner']],
                       ['weight_scale', 'float8_e8m0', ['experts', 'gate_up', 'k64', 2]],
                       ['x_scale', 'float8_e8m0', ['row', 'k64', 2]],
                       ['group_list', 'int64', ['experts']]],
        }, coarse={'mix': '*'}, torch_attributes=None),
    ],
)
