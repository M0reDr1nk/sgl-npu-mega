"""A5 public Torch vocabulary reduction contracts."""

from ._helpers import a5_op, derive_op, register

ArgMaxV2 = register(  # pylint: disable=invalid-name
    'aten::argmax',
    a5_op('ArgMaxV2', {
        'input_constants': {'dimension': [1]},
        'fixed_attributes': {'dtype': 9},
        'torch_parameter_aliases': {'dim': 'dimension'},
        'torch_defaults': {'keepdim': False},
        'torch_optional_capture': True,
        'inputs': [['x', 'bfloat16', ['rows', 'width']], ['dimension', 'int64', [1]]],
        'outputs': [['y', 'int64', ['rows']]],
    }, coarse={'vector': '*'}, core_num=2, torch_attributes=('dtype',)),
)

_MAX_BASE = a5_op('ArgMaxWithValue', {
    'fixed_attributes': {'indice_dtype': 9},
    'attribute_values': {'dimension': (1,), 'keep_dims': (False,)},
    'torch_parameter_aliases': {'dim': 'dimension', 'keepdim': 'keep_dims', 'indices': 'indice'},
    'torch_optional_capture': True,
    'torch_output_order': (1, 0),
    'dimension_maximums': {'rows': 128, 'width': 19360},
    'inputs': [['x', 'bfloat16', ['rows', 'width']]],
    'outputs': [['indice', 'int64', ['rows']], ['values', 'bfloat16', ['rows']]],
}, coarse={'vector': '*'}, core_num=16, torch_attributes=('dimension', 'keep_dims', 'indice_dtype'))

ArgMaxWithValue = register(  # pylint: disable=invalid-name
    'aten::max.dim',
    derive_op(_MAX_BASE, variants=(
        ({'rows': 8, 'width': 19360}, derive_op(_MAX_BASE, core_num=2)),
        # GLM-5.2 Draft logits are 19360-wide shards; row-scaled core counts
        # use the whole vector core budget for BS2..BS16 segment reductions.
        ({'rows': range(1, 129), 'width': 19360}, derive_op(_MAX_BASE, core_num='rows')),
    )),
)
