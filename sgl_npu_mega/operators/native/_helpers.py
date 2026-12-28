"""Shared helpers, decentralized registration, and developer guide for A5 native operators.

================================================================================
Native Operator Registration Guide / Native 算子注册开发手册
================================================================================

Overview / 概述
---------------
Each native CANN operator lives in its own module under ``operators/native/`` and
registers its Torch overload(s) into ``TORCH_CAPTURE`` via ``register(...)``.
To add a new operator:
  1. Create ``operators/native/<op_name>.py`` and call ``register(...)``.
  2. Import the module in ``operators/native/__init__.py`` (one line).

每个原生 CANN 算子保留在 ``operators/native/`` 下的独立模块中，并通过
``register(...)`` 自动注册到 ``TORCH_CAPTURE``。新增算子只需两步：
  1. 新建 ``operators/native/<op_name>.py`` 并调用 ``register(...)``；
  2. 在 ``operators/native/__init__.py`` 中加一行模块 import。

Three Registration Patterns / 三种常见注册模式
----------------------------------------------

1. Minimal Coarse Operator (auto IO + auto tiling key)
   极简粗粒度算子（自动推导 IO + 自动放行编译门禁通过的 tiling_key/blockDim）：
   Best for standard ``aten::`` / simple ops whose Torch schema matches CANN and
   supports PyTorch ``meta`` shape inference.

   >>> Abs = register(
   ...     'aten::abs',
   ...     a5_op('Abs', coarse='auto', infer_io=True),
   ... )

2. Coarse Operator with Explicit Contract (aliases, layouts, or Cube/MIX engines)
   显式契约粗粒度算子（含参数别名、FRACTAL_NZ 布局或 Cube/MIX 引擎）：
   Use ``coarse={'vector': '*'}`` / ``coarse={'cube': '*', 'mix': '*'}`` so you
   never have to hardcode SDK ``tiling_key`` or ``blockDim`` whitelists. The
   compiler in ``bladert.graph.compile.cann_compiler`` still enforces all safety
   gates (disassembly sync checks, ``independent_cube``, ``allow_sync_all``).

   >>> _BASE = a5_op('MatMulV3', {
   ...     'inputs': [['x1', 'bfloat16', ['row', 'inner']], ['x2', 'bfloat16', ['col', 'inner']]],
   ...     'outputs': [['y', 'bfloat16', ['row', 'col']]],
   ...     'independent_cube': True,
   ...     'allow_sync_all': True,
   ... }, coarse={'cube': '*', 'mix': '*'}, torch_attributes=None)
   >>> register(('aten::linear', 'aten::mm'), _BASE)

   Derive shape/core_num/dtype variants with ``derive_op(base, updates, **kw)``
   instead of copying ``base.contract`` manually:

   >>> _SMALL = derive_op(_BASE, core_num=1)

3. Fine-Grained Tiled Operator (per-tile dependency scheduling)
   细粒度分块算子（需要 tile 级流水线依赖，如 RmsNorm / SwiGlu / MoeFinalize）：
   Declare explicit ``tail_by_key``, ``extents``, ``axis``/``step`` (or
   ``steps`` / ``head_tail`` / ``balanced_partitions`` / ``loop_partitions``),
   and ``reads`` so Blade can emit per-tile scoreboard dependencies.

   >>> RmsNorm = register('npu::npu_rms_norm', a5_op('RmsNorm', {
   ...     'tail_by_key': {'2001': None, '5000': 'last_block_factor'},
   ...     'extents': {'row': 'num_row', 'column': 'num_col'},
   ...     'axis': 'row', 'step': 'block_factor',
   ...     'inputs': [['x', 'bfloat16', ['row', 'column']], ['gamma', 'bfloat16', ['column']]],
   ...     'outputs': [['y', 'bfloat16', ['row', 'column']], ['rstd', 'float32', ['row', 1]]],
   ...     'reads': {'x': ['row', None], 'gamma': [None]},
   ... }, torch_attributes=('epsilon',)))

Dispatch Key Conventions / ``register(..., dispatch=...)`` 分发键说明
---------------------------------------------------------------------
- ``dispatch=None`` (default): Direct 1-to-1 operator or list of candidate ops.
  默认：单个 ``TiledOperator`` 或候选列表。
- ``dispatch=<int>``: Dispatch dict keyed by input arg ``i``'s dtype, rank, or
  list length (e.g. ``dispatch=0`` for ``aten::add.Tensor``). List arguments
  are keyed only by length, so ``aten::cat`` uses a dtype-aware dispatcher.
  按第 ``i`` 个输入张量的 dtype、rank 或 list 长度查表分发。list 参数只按长度
  分发，因此 ``aten::cat`` 另做 dtype 守卫。
- ``dispatch='<attr>'``: Dispatch dict keyed by keyword/scalar attribute value
  (e.g. ``dispatch='layout_query'`` for BSND vs TND attention).
  按指定标量属性名的值查表分发（如 ``'BSND'`` / ``'TND'``）。

Notes / 注意事项
----------------
- ``torch_attributes=None`` routes capture through CANN export
  (``exported_capture.py``), used for MatMul / GroupedMatmul / Muls.
  ``torch_attributes=None`` 走 export 录图路径，适用于 MatMul 等复杂算子。
- Special physical formats (``FRACTAL_NZ``, FP4 ``packed_input_shapes``,
  ``uint8`` storage for ``float8_e8m0``) must still declare ``input_layouts`` /
  ``input_storage_dtypes`` explicitly.
  特殊物理排布（NZ、FP4 打包、uint8 存 e8m0）仍需显式声明。
- Non-CANN / SDK operators that manage their own compilation or runtime state
  (e.g. ``operators/collectives/``) live in a sibling subpackage and register
  via ``collective_op(...)`` (or any object implementing ``capture_torch(...)``).
  非 CANN 的自定义/SDK 算子（如 ``operators/collectives/``）放在同级子包中，
  通过 ``collective_op(...)``（或实现 ``capture_torch(...)``）调用 ``register(...)`` 接入。
"""

import torch
from bladert.graph.ops import TiledOperator

# Populated by each operator module via register(...).
TORCH_CAPTURE: dict = {}

# CANN GE DataType for Float8_e4m3fn.
GE_FLOAT8_E4M3FN = 36
# Torch ScalarType for Float8_e4m3fn on torch <= 2.4, kept for older dispatchers.
LEGACY_TORCH_FLOAT8_E4M3FN = 24


def _torch_scalar_type_id(dtype) -> int | None:
    """Best-effort ScalarType integer for a torch.dtype."""
    scalar_type = getattr(getattr(torch, "_C", None), "ScalarType", None)
    if scalar_type is None:
        return None
    name = str(dtype).removeprefix("torch.")
    enum_name = {
        "float32": "Float",
        "bfloat16": "BFloat16",
        "int32": "Int",
        "int64": "Long",
        "float8_e4m3fn": "Float8_e4m3fn",
    }.get(name)
    if enum_name is None or not hasattr(scalar_type, enum_name):
        return None
    return int(getattr(scalar_type, enum_name))


def _scalar_type_key(dtype, fallback: int) -> int:
    resolved = _torch_scalar_type_id(dtype)
    return fallback if resolved is None else resolved


# Torch ScalarType -> CANN GE DataType.
TORCH_TO_GE_DTYPE = {
    _scalar_type_key(torch.int32, 3): 3,       # int32 -> DT_INT32
    _scalar_type_key(torch.int64, 4): 9,       # int64 -> DT_INT64
    _scalar_type_key(torch.float32, 6): 0,     # float32 -> DT_FLOAT
    _scalar_type_key(torch.bfloat16, 15): 27,  # bfloat16 -> DT_BF16
}


def float8_e4m3fn_dst_type_map() -> dict:
    """Accept every dst_type encoding this stack uses for Float8_e4m3fn.

    Capture may see ``torch_npu.float8_e4m3fn`` (292 on torch_npu 2.13), the
    ``torch.float8_e4m3fn`` dtype object, or the legacy Torch ScalarType 24.
    All of them map to CANN GE 36.
    """
    mapping = {LEGACY_TORCH_FLOAT8_E4M3FN: GE_FLOAT8_E4M3FN}
    mapping[torch.float8_e4m3fn] = GE_FLOAT8_E4M3FN
    scalar = _torch_scalar_type_id(torch.float8_e4m3fn)
    if scalar is not None:
        mapping[scalar] = GE_FLOAT8_E4M3FN
    try:
        import torch_npu  # pylint: disable=import-outside-toplevel
    except Exception:  # pylint: disable=broad-exception-caught
        return mapping
    mapping[torch_npu.float8_e4m3fn] = GE_FLOAT8_E4M3FN
    return mapping


FLOAT8_E4M3FN_DST_TYPE = float8_e4m3fn_dst_type_map()

# CANN packs Torch MXFP8 group sizes [1, 1, 32] into one integer.
MXFP8_GROUP_SIZE = (1 << 32) | (1 << 16) | 32


def a5_op(op_type, contract=None, *, coarse=None, **kwargs):
    """Build an Ascend950 (dav-c310) TiledOperator with optional coarse wildcard."""
    merged = dict(contract) if contract is not None else {}
    if coarse is not None:
        merged["coarse_keys"] = coarse
    return TiledOperator(op_type, merged, architecture="dav-c310", **kwargs)


def derive_op(base, contract_updates=None, **kwargs):
    """Derive a variant TiledOperator from an existing one."""
    return base.derive(contract_updates, **kwargs)


def register(torch_ops, operator, *, dispatch=None):
    """Register one or more Torch op overloads into TORCH_CAPTURE."""
    entry = operator if dispatch is None else (dispatch, operator)
    names = (torch_ops,) if isinstance(torch_ops, str) else torch_ops
    for name in names:
        TORCH_CAPTURE[name] = entry
    return operator
