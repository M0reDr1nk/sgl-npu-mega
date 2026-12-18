"""A5 paired interleaved RoPE with token-level tiles."""

from ._helpers import a5_op, register

ApplyRotaryPosEmb = register(  # pylint: disable=invalid-name
    'npu::npu_apply_rotary_pos_emb',
    a5_op('ApplyRotaryPosEmb', {
        'attribute_values': {'layout': (1,), 'rotary_mode': ('interleave',)},
        'torch_attribute_enums': {'layout': {'BSND': 1}},
        # TorchNPU returns the two inputs after writing them in place.
        'torch_output_aliases': {0: 0, 1: 1},
        'torch_schema_omits_aliases': True,
        'dimension_maximums': {'token': 128},
        'tiling_prefix': 'ApplyRotaryPosEmbRegbaseABTilingData',
        'tail_by_key': {'20030': 'blockTailBS'},
        'extents': {'token': 'S', 'query_heads': 'QN', 'width': 'D', 'coefficients': 'realDim'},
        'axis': 'token', 'step': 'blockFactorBS',
        'tile_counts': {'token': 'blockNumBS'},
        'tiling_checks': {'B': 1, 'CosB': 1, 'KN': 1},
        'reads': {'query': [None, 'token', None, None], 'key': [None, 'token', None, None],
                  'cos': [None, 'token', None, None], 'sin': [None, 'token', None, None]},
        'inputs': [['query', 'bfloat16', [1, 'token', 'query_heads', 'width']],
                   ['key', 'bfloat16', [1, 'token', 1, 'width']],
                   ['cos', 'bfloat16', [1, 'token', 1, 'coefficients']],
                   ['sin', 'bfloat16', [1, 'token', 1, 'coefficients']]],
        'input_layouts': {'query': ('ND', [1, 'token', 'query_heads', 'width']),
                          'key': ('ND', [1, 'token', 1, 'width']),
                          'cos': ('ND', [1, 'token', 1, 'coefficients']),
                          'sin': ('ND', [1, 'token', 1, 'coefficients'])},
        'outputs': [['query_out', 'bfloat16', [1, 'token', 'query_heads', 'width']],
                    ['key_out', 'bfloat16', [1, 'token', 1, 'width']]],
    }, torch_attributes=('layout', 'rotary_mode')),
)
