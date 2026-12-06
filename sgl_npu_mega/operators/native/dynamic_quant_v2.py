"""CANN DynamicQuantV2 per-token FP8 quantization on A5."""

from blade.graph.ops import TiledOperator


DynamicQuantV2 = TiledOperator('DynamicQuantV2', {  # pylint: disable=invalid-name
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
    # BF16 稠密张量展平后可能保留原 NCHW 标记。
    'input_layouts': {'x': ('ND', ['row', 'column'])},
    'outputs': [['y', 'float8_e4m3fn', ['row', 'column']],
                ['scale', 'float32', ['row']],
                ['offset', 'float32', ['row']]],
    'reads': {'x': ['row', None]},
}, architecture='dav-c310', torch_attributes=(
    'dst_type', 'is_symmetrical', 'quant_mode', 'dst_type_max',
))


# The SDK ABI keeps an offset pointer even for the two-output Torch overload.
# 对称量化的 Torch 重载返回两个张量，SDK 仍保留 offset 参数。
DynamicQuant = TiledOperator('DynamicQuantV2', {  # pylint: disable=invalid-name
    **DynamicQuantV2.contract,
    'attribute_values': dict(DynamicQuantV2.contract['attribute_values'], is_symmetrical=(True,)),
    'fixed_attributes': {'is_symmetrical': True},
    'tail_by_key': {'65': None},
    'torch_parameter_aliases': {'input': 'x'},
    'torch_output_order': (0, 1),
    'torch_unused_sdk_outputs': (2,),
}, architecture='dav-c310', torch_attributes=DynamicQuantV2.torch_attributes)
