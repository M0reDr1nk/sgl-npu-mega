"""Capture the SDK group-32 MXFP8 projections."""

from ._helpers import MXFP8_GROUP_SIZE, a5_op, derive_op, register

_MX_ATTRIBUTES = {'group_size': (MXFP8_GROUP_SIZE,), 'transpose_x1': (False,)}

_ND_TENSORS = {
    'attribute_values': {**_MX_ATTRIBUTES, 'transpose_x2': (True,)},
    'dimension_divisors': {'scale_group': ('inner', 64)},
    'input_storage_dtypes': {'scale': 'uint8', 'pertoken_scale': 'uint8'},
    'inputs': [['x1', 'float8_e4m3fn', ['row', 'inner']],
               ['x2', 'float8_e4m3fn', ['column', 'inner']],
               ['scale', 'float8_e8m0', ['column', 'scale_group', 2]],
               ['pertoken_scale', 'float8_e8m0', ['row', 'scale_group', 2]]],
    'outputs': [['y', 'bfloat16', ['row', 'column']]],
}

_COLUMN_MATMUL = a5_op('QuantBatchMatmulV3', {
    **_ND_TENSORS,
    'independent_cube': True,
    'tail_by_key': {'131092': None, '131348': None},
    'aggregate_tiling': 'DequantBmm::QuantBatchMatmulV3TensorAPIWithoutBatchTilingData',
    'extents': {'row': 'm', 'column': 'n', 'inner': 'k'},
    'steps': {'row': 'baseM', 'column': 'baseN'},
    'tiling_checks': {
        'mTailTile': 1, 'nTailTile': 1, 'mBaseTailSplitCnt': 1,
        'nBaseTailSplitCnt': 1, 'groupSizeM': 1, 'groupSizeN': 1,
        'groupSizeK': 32, 'isBias': 0,
    },
    'reads': {'x1': ['row', None], 'x2': ['column', None],
              'scale': ['column', None, None], 'pertoken_scale': ['row', None, None]},
}, torch_attributes=None, core_num=32)

_SHARED_GATE_UP = derive_op(_COLUMN_MATMUL, core_num=16)

_NZ_MATMUL = a5_op('QuantBatchMatmulV3', {
    'independent_cube': True,
    'allow_sync_all': True,
    'attribute_values': {**_MX_ATTRIBUTES, 'transpose_x2': (False,)},
    'dimension_divisors': {'scale_group': ('inner', 64)},
    'input_layouts': {'x2': ('FRACTAL_NZ', ['inner', 'column'])},
    'input_storage_dtypes': {'scale': 'uint8', 'pertoken_scale': 'uint8'},
    'inputs': [['x1', 'float8_e4m3fn', ['row', 'inner']],
               ['x2', 'float8_e4m3fn', ['column_blocks', 'inner_blocks', 16, 32]],
               ['scale', 'float8_e8m0', ['scale_group', 'column', 2]],
               ['pertoken_scale', 'float8_e8m0', ['row', 'scale_group', 2]]],
    'outputs': [['y', 'float32', ['row', 'column']]],
}, coarse={'cube': '*', 'mix': '*'}, torch_attributes=None)

_NZ_MATMUL_BF16 = derive_op(_NZ_MATMUL, {'outputs': [['y', 'bfloat16', ['row', 'column']]]})

_ND_MATMUL = a5_op('QuantBatchMatmulV3', {
    **_ND_TENSORS,
    'independent_cube': True,
}, coarse={'cube': '*'}, torch_attributes=None, variants=(
    ({'row': range(1, 129), 'inner': (256, 2048), 'column': 6144}, _COLUMN_MATMUL),
    # tiling_key 131092 uses n-outer (col-major) blocks when m > baseM (48);
    # row > 48 falls back to coarse _ND_MATMUL so TileGraph stays sound.
    ({'row': range(1, 49), 'inner': 6144, 'column': 512}, _SHARED_GATE_UP),
    # GLM-5.2 ND MXFP8 projections. tiling_key 131092 launches m-inner tiles,
    # matching the tile plan only while m <= baseM (one row tile); q_a is
    # capped at 96 rows, the other shapes keep baseM >= row through 128.
    ({'row': range(1, 97), 'inner': 6144, 'column': 2048}, _COLUMN_MATMUL),
    ({'row': range(1, 129), 'inner': 2048, 'column': 4096}, _COLUMN_MATMUL),
    ({'row': range(1, 129), 'inner': 6144, 'column': 3072}, _COLUMN_MATMUL),
    ({'row': range(1, 129), 'inner': 1536, 'column': 6144}, _COLUMN_MATMUL),
))

QuantBatchMatmulV3 = register(  # pylint: disable=invalid-name
    'npu::npu_quant_matmul',
    [_ND_MATMUL, _NZ_MATMUL, _NZ_MATMUL_BF16],
)
