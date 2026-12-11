"""CANN DynamicMxQuant with matched data and scale tiles on A5."""

from ._helpers import a5_op, register

DYNAMIC_MX_QUANT_ATTRIBUTES = {
    'axis': -1, 'round_mode': 'rint', 'dst_type': 36, 'blocksize': 32,
    'scale_alg': 0, 'dst_type_max': 0.0, 'max_low_bound': 0.0,
}

DynamicMxQuant = register(  # pylint: disable=invalid-name
    'npu::npu_dynamic_mx_quant',
    a5_op('DynamicMxQuant', {
        # The regular and full-mantissa algorithms use the same tile fields.
        'tail_by_key': {'33': None, '65': None},
        'attribute_values': {
            **{name: (value,) for name, value in DYNAMIC_MX_QUANT_ATTRIBUTES.items()},
            'scale_alg': (0, 1),
        },
        'torch_parameter_aliases': {'block_size': 'blocksize'},
        # Torch ScalarType::Float8_e4m3fn = 24, CANN GE DT_FLOAT8_E4M3FN = 36.
        'torch_attribute_enums': {'dst_type': {24: 36, 292: 36}},
        'output_storage_dtypes': {'mxscale': 'uint8'},
        'extents': {'row': 'rowNum', 'column': 'colNum'},
        'steps': {'row': 'rowNormalBlockNum', 'column': ('colNormalBlockNum', 256)},
        'tile_counts': {'row': 'rowTileNum', 'column': 'colTileNum'},
        'tile_tails': {'row': 'rowTailLen', 'column': 'colTailLen'},
        'tiling_checks': {'blockSize': 32},
        # Each 64 input elements have two adjacent E8M0 scales.
        'dimension_divisors': {'scale_group': ('column', 64)},
        'inputs': [['x', 'bfloat16', ['row', 'column']]],
        'outputs': [['y', 'float8_e4m3fn', ['row', 'column']],
                    ['mxscale', 'float8_e8m0', ['row', 'scale_group', 2]]],
        'reads': {'x': ['row', 'column']},
    }, core_num='row', torch_attributes=tuple(DYNAMIC_MX_QUANT_ATTRIBUTES)),
)
