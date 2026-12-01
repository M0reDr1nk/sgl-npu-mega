"""A5 native casts for contiguous router matrices and Draft token IDs."""

from blade.graph.ops import TiledOperator


Cast = {
    src: TiledOperator('Cast', {
        'inputs': [['x', src, shape]],
        'outputs': [['y', dst, shape]],
        'coarse_keys': {'vector': {'0': tuple(range(1, 65))}},
        'attribute_values': {'dst_type': (sdk_type,)},
        'torch_parameter_aliases': {'dtype': 'dst_type'},
        'torch_attribute_enums': {'dst_type': {torch_type: sdk_type}},
        'torch_defaults': {'input_dtype': None},
    }, architecture='dav-c310', torch_attributes=('dst_type',))
    # Torch ScalarType -> CANN GE DataType
    for src, dst, torch_type, sdk_type, shape in (
        ('bfloat16', 'float32', 6, 0, ['rows', 'columns']),
        ('float32', 'bfloat16', 15, 27, ['rows', 'columns']),
        ('int64', 'int32', 3, 3, ['rows']),
        ('int32', 'int64', 4, 9, ['rows']),
    )
}
