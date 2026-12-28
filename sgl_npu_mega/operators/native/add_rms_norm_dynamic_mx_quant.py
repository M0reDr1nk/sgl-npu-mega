"""A5 CANN fused AddRmsNorm and MXFP8 quantization row tiles."""

from ._helpers import FLOAT8_E4M3FN_DST_TYPE, a5_op, register

AddRmsNormDynamicMxQuant = register(  # pylint: disable=invalid-name
    'npu::npu_add_rms_norm_dynamic_mx_quant',
    a5_op('AddRmsNormDynamicMxQuant', {
        'tail_by_key': {'0': None},
        'omitted_optional_inputs': ('beta',),
        'fixed_attributes': {'output_rstd': False},
        'torch_attribute_enums': {'dst_type': FLOAT8_E4M3FN_DST_TYPE},
        'attribute_values': {'dst_type': (36,), 'scale_alg': (0,), 'round_mode': ('rint',)},
        'output_storage_dtypes': {'mxscale': 'uint8'},
        'empty_torch_outputs': (3,),
        'extents': {'row': 'numRow', 'column': 'numCol'},
        'axis': 'row', 'step': 'blockFactor',
        'tiling_checks': {'mxBlockSize': 32, 'betaFlag': 0, 'rstdFlag': 0},
        'dimension_divisors': {'scale_group': ('column', 64)},
        'inputs': [['x1', 'bfloat16', ['row', 'column']],
                   ['x2', 'bfloat16', ['row', 'column']],
                   ['gamma', 'bfloat16', ['column']]],
        'outputs': [['y', 'float8_e4m3fn', ['row', 'column']],
                    ['x', 'bfloat16', ['row', 'column']],
                    ['mxscale', 'float8_e8m0', ['row', 'scale_group', 2]],
                    ['rstd', 'float32', ['row', 1]]],
        'reads': {'x1': ['row', None], 'x2': ['row', None], 'gamma': [None]},
    }, torch_attributes=('epsilon', 'scale_alg', 'round_mode', 'dst_type')),
)
