"""A5 native casts for contiguous router matrices and Draft token IDs."""

import torch

from ._helpers import TORCH_TO_GE_DTYPE, _scalar_type_key, a5_op, register

Cast = register(  # pylint: disable=invalid-name
    'npu::npu_dtype_cast',
    {
        src: a5_op('Cast', {
            'inputs': [['x', src, shape]],
            'outputs': [['y', dst, shape]],
            'attribute_values': {'dst_type': (TORCH_TO_GE_DTYPE[torch_type],)},
            'torch_parameter_aliases': {'dtype': 'dst_type'},
            'torch_attribute_enums': {'dst_type': {torch_type: TORCH_TO_GE_DTYPE[torch_type]}},
            'torch_defaults': {'input_dtype': None},
        }, coarse={'vector': '*'}, torch_attributes=('dst_type',))
        for src, dst, torch_type, shape in (
            ('bfloat16', 'float32', _scalar_type_key(torch.float32, 6), ['rows', 'columns']),
            ('float32', 'bfloat16', _scalar_type_key(torch.bfloat16, 15), ['rows', 'columns']),
            ('int64', 'int32', _scalar_type_key(torch.int32, 3), ['rows']),
            ('int32', 'int64', _scalar_type_key(torch.int64, 4), ['rows']),
        )
    },
    dispatch=0,
)
