"""CANN SwiGlu with an independently schedulable row-major Vector grid."""

from blade.graph.ops import TiledOperator


SwiGlu = TiledOperator('SwiGlu', {  # pylint: disable=invalid-name
    'tail_by_key': {'27': None},
    'attribute_values': {'dim': (-1, 1)},
    'extents': {'row': 'rowLen', 'column': 'colLen'},
    'dimension_multiples': {'gate_up_column': ('column', 2)},
    'steps': {'row': 'baseRowLen', 'column': 'baseColLen'},
    'inputs': [['x', 'bfloat16', ['row', 'gate_up_column']]],
    'outputs': [['y', 'bfloat16', ['row', 'column']]],
    # An output column tile reads both gate and up. Describe that input row
    # conservatively until the schema can express the two disjoint slices.
    'reads': {'x': ['row', None]},
}, architecture='dav-c310', torch_attributes=('dim',))


_MX_ATTRIBUTES = (
    'activate_dim', 'activate_left', 'swiglu_mode', 'clamp_limit', 'glu_alpha', 'glu_bias',
    'group_mode', 'axis', 'dst_type', 'round_mode', 'scale_alg', 'max_dtype_value',
)
_MX_CONTRACT = {
    'tail_by_key': {'40': None},
    'omitted_optional_inputs': ('group_index',),
    'torch_attribute_enums': {'activate_dim': {-1: 1, 1: 1}, 'dst_type': {24: 36, 292: 36}},
    'attribute_values': {'activate_left': (True,), 'swiglu_mode': (0,), 'group_mode': (0,),
                         'axis': (-1,), 'dst_type': (36,), 'round_mode': ('rint',),
                         'scale_alg': (0,), 'max_dtype_value': (0.,)},
    'output_storage_dtypes': {'mxscale': 'uint8'},
    'extents': {'row': 'inputDim1', 'column': 'inputDim2'},
    'dimension_multiples': {'gate_up_column': ('column', 2)},
    'dimension_divisors': {'scale_group': ('column', 64)},
    # SDK distributes both rows and column groups evenly across its core grid.
    # SDK 在核网格中均分行与列组；大 token 数下每个 block 可以处理多行。
    'balanced_partitions': {'row': ('inputDim1', 'mCorePerB', 1),
                            'column': ('dimNBlockNum', 'nCoreNum', 256)},
    'tiling_checks': {'inputDim0': 1, 'dimNTail': 256,
                      'groupIndexNum': 0, 'activateLeft': 1, 'swigluMode': 0, 'scaleAlg': 0},
    'inputs': [['x', 'bfloat16', ['row', 'gate_up_column']]],
    'outputs': [['y', 'float8_e4m3fn', ['row', 'column']],
                ['mxscale', 'float8_e8m0', ['row', 'scale_group', 2]]],
    'reads': {'x': ['row', None]},
}


# A smaller compile budget avoids over-partitioning wide Verify activations.
# 宽通道 Verify 的 token 数增长时，限制编译核数以减少分块和调度开销。
_MX_WIDE_VERIFY = TiledOperator(
    'SwigluMxQuant', _MX_CONTRACT, architecture='dav-c310',
    core_num=32, torch_attributes=_MX_ATTRIBUTES,
)
SwigluMxQuant = TiledOperator(  # pylint: disable=invalid-name
    'SwigluMxQuant', _MX_CONTRACT, architecture='dav-c310', torch_attributes=_MX_ATTRIBUTES,
    variants=(({'gate_up_column': 3072, 'row': range(9, 33)}, _MX_WIDE_VERIFY),),
)
