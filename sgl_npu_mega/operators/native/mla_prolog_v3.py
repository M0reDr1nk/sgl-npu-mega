"""CANN MLAPrologV3 tiles for packed FP8 paged KV."""

from ._helpers import a5_op, derive_op, register

_TORCH_MLA_PROLOG = a5_op('MlaPrologV3', {
    'workspace_count': 1,
    # The kernel synchronizes across cores. BladeRT 0.3.2.dev20261228 detects
    # this from the disassembly; older builds reject this contract.
    'allow_sync_all': True,
    'dimension_multiples': {'head_blocks': ('heads', 8), 'q_width': ('heads', 256)},
    'empty_sdk_slots': ('kr_cache', 'kr_cache_out', 'dequant_scale_q_nope',
                        'query_norm', 'dequant_scale_q_norm'),
    'attribute_values': {'cache_mode': ('PA_BSND',), 'query_norm_flag': (False,),
                         'weight_quant_mode': (3,), 'kv_cache_quant_mode': (3,),
                         'query_quant_mode': (0,), 'ckvkr_repo_mode': (1,),
                         'quant_scale_repo_mode': (1,), 'tile_size': (128,)},
    'input_layouts': {
        'weight_dq': ('FRACTAL_NZ', [6144, 2048]),
        'weight_uq_qr': ('FRACTAL_NZ', [2048, 'q_width']),
        'weight_dkv_kr': ('FRACTAL_NZ', [6144, 576]),
        'kv_cache': ('ND', ['pages', 128, 1, 656]),
        'kr_cache': ('ND', [1, 1, 1, 0]),
    },
    'inputs': [
        ['token_x', 'float8_e4m3fn', ['tokens', 6144]],
        ['weight_dq', 'float8_e4m3fn', [64, 384, 16, 32]],
        ['weight_uq_qr', 'float8_e4m3fn', ['head_blocks', 128, 16, 32]],
        ['weight_uk', 'bfloat16', ['heads', 192, 512]],
        ['weight_dkv_kr', 'float8_e4m3fn', [18, 384, 16, 32]],
        ['rmsnorm_gamma_cq', 'bfloat16', [2048]], ['rmsnorm_gamma_ckv', 'bfloat16', [512]],
        ['rope_sin', 'bfloat16', ['tokens', 64]], ['rope_cos', 'bfloat16', ['tokens', 64]],
        ['kv_cache', 'float8_e4m3fn', ['pages', 128, 1, 656]],
        ['kr_cache', 'bfloat16', [1, 1, 1, 0]],
        ['cache_index', 'int64', ['tokens']], ['dequant_scale_x', 'float8_e8m0', ['tokens', 192]],
        ['dequant_scale_w_dq', 'float8_e8m0', [2048, 192]],
        ['dequant_scale_w_uq_qr', 'float8_e8m0', ['q_width', 64]],
        ['dequant_scale_w_dkv_kr', 'float8_e8m0', [576, 192]],
    ],
    'outputs': [
        ['query', 'bfloat16', ['tokens', 'heads', 512]],
        ['query_rope', 'bfloat16', ['tokens', 'heads', 64]],
        ['kv_cache_out', 'float8_e4m3fn', ['pages', 128, 1, 656]],
        ['kr_cache_out', 'bfloat16', [1, 1, 1, 0]], ['dequant_scale_q_nope', 'float32', [0]],
        ['query_norm', 'float8_e4m3fn', [0]], ['dequant_scale_q_norm', 'float8_e8m0', [0]],
    ],
    'omitted_optional_inputs': ('quant_scale_ckv', 'quant_scale_ckr', 'smooth_scales_cq',
                                'actual_seq_len', 'k_nope_clip_alpha'),
    'fixed_attributes': {'do_rope': True},
    'torch_defaults': {'token_x_dtype': None, 'weight_dq_dtype': None, 'weight_uq_qr_dtype': None,
                       'weight_dkv_kr_dtype': None, 'kv_cache_dtype': None},
    'torch_output_aliases': {2: 9, 3: 10},
    'torch_output_order': (0, 1, 4, 5, 6),
    'empty_torch_outputs': (4, 5, 6),
}, coarse={'mix': '*'}, torch_attributes=(
    'rmsnorm_epsilon_cq', 'rmsnorm_epsilon_ckv', 'cache_mode', 'query_norm_flag',
    'weight_quant_mode', 'kv_cache_quant_mode', 'query_quant_mode', 'ckvkr_repo_mode',
    'quant_scale_repo_mode', 'tile_size', 'qc_qr_scale', 'kc_scale', 'do_rope',
))

_TORCH_MLA_PROLOG_WITH_NORM = derive_op(_TORCH_MLA_PROLOG, {
    'attribute_values': dict(_TORCH_MLA_PROLOG.contract['attribute_values'], query_norm_flag=(True,)),
    'empty_sdk_slots': ('kr_cache', 'kr_cache_out', 'dequant_scale_q_nope'),
    'empty_torch_outputs': (4,),
    'outputs': [
        *_TORCH_MLA_PROLOG.contract['outputs'][:5],
        ['query_norm', 'float8_e4m3fn', ['tokens', 2048]],
        ['dequant_scale_q_norm', 'float8_e8m0', ['tokens', 64]],
    ],
})

MlaPrologV3 = register(  # pylint: disable=invalid-name
    'npu::npu_mla_prolog_v3',
    {False: _TORCH_MLA_PROLOG, True: _TORCH_MLA_PROLOG_WITH_NORM},
    dispatch='query_norm_flag',
)
