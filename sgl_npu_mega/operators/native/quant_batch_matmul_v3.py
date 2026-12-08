"""Capture the SDK group-32 MXFP8 projections."""

from blade.graph.ops import TiledOperator


# CANN packs the Torch group sizes [1, 1, 32] into one integer.
_GROUP_SIZE = (1 << 32) | (1 << 16) | 32
_MX_ATTRIBUTES = {'group_size': (_GROUP_SIZE,), 'transpose_x1': (False,)}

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

# One unsplit row block and one round of Cube scheduling. In one round each
# Cube block writes only its own output columns and reads the matching
# weight/scale slices.
_COLUMN_MATMUL = TiledOperator('QuantBatchMatmulV3', {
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
}, architecture='dav-c310', torch_attributes=None, core_num=32)
_SHARED_GATE_UP = TiledOperator('QuantBatchMatmulV3', _COLUMN_MATMUL.contract,
                               architecture='dav-c310', torch_attributes=None, core_num=16)

_NZ_CUBE_KEYS = {'131088': (16, 18, 32), '131344': 32}

_NZ_MATMUL = TiledOperator('QuantBatchMatmulV3', {
    # For FP32 N=576 the SDK emits 18 blocks of 32 columns or five blocks of up
    # to 128. These Cube-only tilings stay independent, so each block publishes
    # only its own output tile.
    'coarse_keys': {'cube': {**_NZ_CUBE_KEYS, '131088': (5, *_NZ_CUBE_KEYS['131088'])},
                    'mix': {'133904': 32}},
    'independent_cube': True,
    # M>16 verify rows make the SDK emit a MIX (1:2) child that synchronizes
    # across AIC/AIV; declare it so the mixed linker publishes the whole output
    # only after every block finishes.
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
}, architecture='dav-c310', torch_attributes=None)

_NZ_MATMUL_BF16 = TiledOperator('QuantBatchMatmulV3', {
    **_NZ_MATMUL.contract,
    'coarse_keys': {'cube': _NZ_CUBE_KEYS, 'mix': {'133904': 32}},
    'outputs': [['y', 'bfloat16', ['row', 'column']]],
}, architecture='dav-c310', torch_attributes=None)

_ND_MATMUL = TiledOperator('QuantBatchMatmulV3', {
    **_ND_TENSORS,
    'independent_cube': True,
    'coarse_keys': {'cube': {'131092': (26, 28, 32), '131348': 32}},
}, architecture='dav-c310', torch_attributes=None, variants=(
    ({'row': range(1, 33), 'inner': (256, 2048), 'column': 6144}, _COLUMN_MATMUL),
    ({'row': range(1, 33), 'inner': 6144, 'column': 512}, _SHARED_GATE_UP),
))

QuantBatchMatmulV3 = [_ND_MATMUL, _NZ_MATMUL, _NZ_MATMUL_BF16]  # pylint: disable=invalid-name
