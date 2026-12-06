"""A5 public Torch vocabulary reduction contracts."""

from blade.graph.ops import TiledOperator


ArgMaxV2 = TiledOperator('ArgMaxV2', {  # pylint: disable=invalid-name
    'coarse_keys': {'vector': {'10001': (1, 2)}},
    'input_constants': {'dimension': [1]},
    'fixed_attributes': {'dtype': 9},
    'torch_parameter_aliases': {'dim': 'dimension'},
    'torch_defaults': {'keepdim': False},
    'torch_optional_capture': True,
    'inputs': [['x', 'bfloat16', ['rows', 'width']], ['dimension', 'int64', [1]]],
    'outputs': [['y', 'int64', ['rows']]],
}, architecture='dav-c310', core_num=2, torch_attributes=('dtype',))


_MAX_ATTRS = ('dimension', 'keep_dims', 'indice_dtype')
_MAX_CONTRACT = {
    'fixed_attributes': {'indice_dtype': 9},
    'attribute_values': {'dimension': (1,), 'keep_dims': (False,)},
    'torch_parameter_aliases': {'dim': 'dimension', 'keepdim': 'keep_dims', 'indices': 'indice'},
    'torch_optional_capture': True,
    'torch_output_order': (1, 0),
    'dimension_maximums': {'rows': 64, 'width': 19360},
    'inputs': [['x', 'bfloat16', ['rows', 'width']]],
    'outputs': [['indice', 'int64', ['rows']], ['values', 'bfloat16', ['rows']]],
}
_MAX_ONE_CORE = TiledOperator('ArgMaxWithValue', {
    **_MAX_CONTRACT, 'coarse_keys': {'vector': {'10001': 2}},
}, architecture='dav-c310', core_num=2, torch_attributes=_MAX_ATTRS)
ArgMaxWithValue = TiledOperator('ArgMaxWithValue', {  # pylint: disable=invalid-name
    **_MAX_CONTRACT, 'coarse_keys': {'vector': {'10001': 16}},
}, architecture='dav-c310', core_num=16, torch_attributes=_MAX_ATTRS, variants=(
    ({'rows': 8, 'width': 19360}, _MAX_ONE_CORE),
))
