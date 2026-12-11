"""A5 routing row normalization using CANN Abs."""

from ._helpers import a5_op, register

Abs = register(  # pylint: disable=invalid-name
    'aten::abs',
    a5_op('Abs', coarse='auto', infer_io=True),
)
