"""CANN SwiGlu with an independently schedulable row-major Vector grid."""

from ._helpers import FLOAT8_E4M3FN_DST_TYPE, a5_op, derive_op, register

SwiGlu = register(  # pylint: disable=invalid-name
    'npu::npu_swiglu',
    a5_op('SwiGlu', {
        'tail_by_key': {'27': None},
        'attribute_values': {'dim': (-1, 1)},
        'extents': {'row': 'rowLen', 'column': 'colLen'},
        'dimension_multiples': {'gate_up_column': ('column', 2)},
        'steps': {'row': 'baseRowLen', 'column': 'baseColLen'},
        'inputs': [['x', 'bfloat16', ['row', 'gate_up_column']]],
        'outputs': [['y', 'bfloat16', ['row', 'column']]],
        'reads': {'x': ['row', None]},
    }, torch_attributes=('dim',)),
)

_MX_BASE = a5_op('SwigluMxQuant', {
    'tail_by_key': {'40': None},
    'omitted_optional_inputs': ('group_index',),
    'torch_attribute_enums': {'activate_dim': {-1: 1, 1: 1}, 'dst_type': FLOAT8_E4M3FN_DST_TYPE},
    'attribute_values': {'activate_left': (True,), 'swiglu_mode': (0,), 'group_mode': (0,),
                         'axis': (-1,), 'dst_type': (36,), 'round_mode': ('rint',),
                         'scale_alg': (0,), 'max_dtype_value': (0.,)},
    'output_storage_dtypes': {'mxscale': 'uint8'},
    'extents': {'row': 'inputDim1', 'column': 'inputDim2'},
    'dimension_multiples': {'gate_up_column': ('column', 2)},
    'dimension_divisors': {'scale_group': ('column', 64)},
    'balanced_partitions': {'row': ('inputDim1', 'mCorePerB', 1),
                            'column': ('dimNBlockNum', 'nCoreNum', 256)},
    'tiling_checks': {'inputDim0': 1, 'dimNTail': 256,
                      'groupIndexNum': 0, 'activateLeft': 1, 'swigluMode': 0, 'scaleAlg': 0},
    'inputs': [['x', 'bfloat16', ['row', 'gate_up_column']]],
    'outputs': [['y', 'float8_e4m3fn', ['row', 'column']],
                ['mxscale', 'float8_e8m0', ['row', 'scale_group', 2]]],
    'reads': {'x': ['row', None]},
}, torch_attributes=(
    'activate_dim', 'activate_left', 'swiglu_mode', 'clamp_limit', 'glu_alpha', 'glu_bias',
    'group_mode', 'axis', 'dst_type', 'round_mode', 'scale_alg', 'max_dtype_value',
))

SwigluMxQuant = register(  # pylint: disable=invalid-name
    'npu::npu_swiglu_mx_quant',
    derive_op(_MX_BASE, variants=(
        ({'gate_up_column': 3072, 'row': range(9, 33)}, derive_op(_MX_BASE, core_num=32)),
    )),
)
