"""CANN DynamicQuantV2 per-token FP8 quantization on A5."""

from ._helpers import a5_op, derive_op, register

DynamicQuantV2 = register(  # pylint: disable=invalid-name
    'npu::npu_dynamic_quant_asymmetric',
    a5_op('DynamicQuantV2', {
        'attribute_values': {'dst_type': (36,), 'is_symmetrical': (False,),
                             'quant_mode': ('pertoken',), 'dst_type_max': (0,)},
        'fixed_attributes': {'is_symmetrical': False},
        'omitted_optional_inputs': ('smooth_scales', 'group_index'),
        # Torch ScalarType::Float8_e4m3fn = 24, CANN GE DT_FLOAT8_E4M3FN = 36.
        'torch_attribute_enums': {'dst_type': {24: 36, 292: 36}},
        'tail_by_key': {'1': None},
        'extents': {'column': 'rowLen'},
        'head_tail': {'row': ('coreNum', 'headCoreNum', 'rowPerHeadCore', 'rowPerTailCore')},
        'inputs': [['x', 'bfloat16', ['row', 'column']]],
        # A flat view of a dense BF16 producer can retain its NCHW storage tag.
        'input_layouts': {'x': ('ND', ['row', 'column'])},
        'outputs': [['y', 'float8_e4m3fn', ['row', 'column']],
                    ['scale', 'float32', ['row']],
                    ['offset', 'float32', ['row']]],
        'reads': {'x': ['row', None]},
    }, torch_attributes=('dst_type', 'is_symmetrical', 'quant_mode', 'dst_type_max')),
)

# The symmetric-quant Torch overload returns two tensors; the SDK ABI still
# keeps an offset pointer.
DynamicQuant = register(  # pylint: disable=invalid-name
    'npu::npu_dynamic_quant',
    derive_op(DynamicQuantV2, {
        'attribute_values': dict(DynamicQuantV2.contract['attribute_values'], is_symmetrical=(True,)),
        'fixed_attributes': {'is_symmetrical': True},
        'tail_by_key': {'65': None},
        'torch_parameter_aliases': {'input': 'x'},
        'torch_output_order': (0, 1),
        'torch_unused_sdk_outputs': (2,),
    }),
)
