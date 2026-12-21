"""Capture the SDK's packed-KV sparse attention with its MIX block geometry."""

from ._helpers import a5_op, register

_CACHE = ['pages', 128, 1, 656]
_SDK_ARCH35 = ("opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/"
               "kv_quant_sparse_flash_attention/op_kernel/arch35/")

KvQuantSparseFlashAttention = register(  # pylint: disable=invalid-name
    'npu::npu_kv_quant_sparse_flash_attention',
    {
        layout: a5_op('KvQuantSparseFlashAttention', {
            'workspace_count': 1,
            'allow_sync_all': True,
            'omitted_optional_inputs': ('key_dequant_scale', 'value_dequant_scale'),
            'torch_defaults': {'key_dtype': None, 'value_dtype': None},
            'attribute_values': {
                'key_quant_mode': (2,), 'value_quant_mode': (2,), 'layout_query': (layout,),
                'layout_kv': ('PA_BSND',), 'sparse_mode': (3,), 'attention_mode': (2,),
                'sparse_block_size': (1,), 'quant_scale_repo_mode': (1,),
                'tile_size': (128,), 'rope_head_dim': (64,),
            },
            # Release Cube resources before the following MIX child starts.
            'required_sdk_source': {
                _SDK_ARCH35 + 'kv_quant_sparse_flash_attention_kernel_mla_arch35.h': (
                    '\n    FreeEvent();', 'cubeBlock.UninitLocalBuffer();',
                ),
                _SDK_ARCH35 + 'kv_quant_sparse_flash_attention_service_cube_mla_arch35.h': (
                    'l1QBuffers.Uninit(', 'mmL0ABuffers.Uninit(',
                    'mmL0BBuffers.Uninit(', 'mmL0CBuffers.Uninit(',
                ),
            },
            'inputs': [['query', 'bfloat16', [*axes, 'heads', 576]],
                       ['key', 'float8_e4m3fn', _CACHE], ['value', 'float8_e4m3fn', _CACHE],
                       ['sparse_indices', 'int32', [*axes, 1, 2048]],
                       ['block_table', 'int32', ['batch', 'page_slots']],
                       ['actual_seq_lengths_query', 'int32', ['batch']],
                       ['actual_seq_lengths_kv', 'int32', ['batch']]],
            'input_layouts': {'query': ('ND', [*axes, 'heads', 576]), 'key': ('ND', _CACHE),
                              'value': ('ND', _CACHE), 'sparse_indices': ('ND', [*axes, 1, 2048])},
            'outputs': [['attention_out', 'bfloat16', [*axes, 'heads', 512]]],
        }, coarse={'mix': '*'}, torch_attributes=(
            'scale_value', 'key_quant_mode', 'value_quant_mode', 'sparse_block_size',
            'layout_query', 'layout_kv', 'sparse_mode', 'pre_tokens', 'next_tokens',
            'attention_mode', 'quant_scale_repo_mode', 'tile_size', 'rope_head_dim',
        ))
        for layout, axes in (('BSND', ('batch', 'tokens')), ('TND', ('tokens',)))
    },
    dispatch='layout_query',
)
