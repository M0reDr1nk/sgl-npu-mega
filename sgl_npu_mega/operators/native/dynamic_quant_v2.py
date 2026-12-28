"""CANN DynamicQuantV2 per-token FP8 quantization on A5."""

from ._helpers import FLOAT8_E4M3FN_DST_TYPE, a5_op, register

_DYNAMIC_QUANT_BASE = a5_op('DynamicQuantV2', {
    'attribute_values': {'dst_type': (36,), 'is_symmetrical': (True,),
                         'quant_mode': ('pertoken',), 'dst_type_max': (0,)},
    'fixed_attributes': {'is_symmetrical': True},
    'omitted_optional_inputs': ('smooth_scales', 'group_index'),
    'torch_attribute_enums': {'dst_type': FLOAT8_E4M3FN_DST_TYPE},
    'tail_by_key': {'65': None},
    'extents': {'column': 'rowLen'},
    'head_tail': {'row': ('coreNum', 'headCoreNum', 'rowPerHeadCore', 'rowPerTailCore')},
    'inputs': [['x', 'bfloat16', ['row', 'column']]],
    # A flat view of a dense BF16 producer can retain its NCHW storage tag.
    'input_layouts': {'x': ('ND', ['row', 'column'])},
    'outputs': [['y', 'float8_e4m3fn', ['row', 'column']],
                ['scale', 'float32', ['row']],
                ['offset', 'float32', ['row']]],
    'reads': {'x': ['row', None]},
    'torch_parameter_aliases': {'input': 'x'},
    # The symmetric-quant Torch overload returns two tensors; the SDK ABI still
    # keeps an offset pointer.
    'torch_output_order': (0, 1),
    'torch_unused_sdk_outputs': (2,),
}, torch_attributes=('dst_type', 'is_symmetrical', 'quant_mode', 'dst_type_max'))

DynamicQuant = register(  # pylint: disable=invalid-name
    'npu::npu_dynamic_quant',
    _DYNAMIC_QUANT_BASE,
)
