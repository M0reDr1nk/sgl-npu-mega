"""RMSNorm variants used by the GLM-5.2 native model, including fused MXFP8 quant."""

import torch
from torch import nn

# Conservative row bound for RmsNormDynamicMxQuant's full-load tiling
# (mTailCores == 0) when the device's vector-core count is unknown.
RMS_NORM_DYNAMIC_MX_QUANT_MAX_ROWS = 54


def rms_norm_dynamic_mx_quant_rows_supported(rows: int, device=None) -> bool:
    """Whether the full-load fused tiling covers ``rows`` on ``device``."""
    if not isinstance(rows, int) or rows <= 0:
        return False
    if device is not None and getattr(device, "type", None) == "npu":
        try:
            from sgl_npu_mega.operators._device import _vector_core_count

            cores = _vector_core_count(getattr(device, "index", None))
        except Exception:  # pragma: no cover - fall back to the portable bound
            cores = 0
        if cores > 0:
            return rows <= cores or rows % cores == 0
    return rows <= RMS_NORM_DYNAMIC_MX_QUANT_MAX_ROWS


class RMSNorm(nn.Module):
    """RMSNorm with optional residual fusion through ``npu_add_rms_norm``."""

    def __init__(self,
                 hidden_size: int,
                 eps: float = 1e-6,
                 dtype: torch.dtype | None = None,
                 with_bias: bool = False
                 )->None:
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        weight_dtype = dtype or torch.get_default_dtype()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=weight_dtype))
        self.with_bias = with_bias
        if with_bias:
            self.bias = torch.nn.Parameter(
                torch.zeros(hidden_size, dtype=weight_dtype), requires_grad=False
            )

    def forward(
            self,
            x: torch.Tensor,
            residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Normalize ``x``, optionally fusing the residual add and returning it."""
        if residual is None:
            if x.device.type != "npu":
                y = torch.nn.functional.rms_norm(
                    x, self.weight.shape, self.weight, self.variance_epsilon
                )
            else:
                import torch_npu

                y, _ = torch_npu.npu_rms_norm(x, self.weight, epsilon=self.variance_epsilon)
            if self.with_bias:
                y = torch.add(y, self.bias)
            return y, x

        import torch_npu
        y, _, residual = torch_npu.npu_add_rms_norm(
            x, residual, self.weight, epsilon=self.variance_epsilon
        )
        if self.with_bias:
            y = torch.add(y, self.bias)
        return y, residual


class RMSNormDynamicMxFp8(nn.Module):
    """Fused RMSNorm + MXFP8 quantization returning FP8 output and E8M0 scales."""

    def __init__(
        self,
        hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.weight = nn.Parameter(
            torch.empty(hidden_size, dtype=dtype), requires_grad=False
        )

    def forward(
        self, x: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize ``x`` and return FP8 values with packed E8M0 scales."""
        import torch_npu

        if self.weight.dtype == torch.float32:
            self.weight = nn.Parameter(self.weight.to(torch.bfloat16), requires_grad=False)
        rows = x.numel() // x.shape[-1] if x.ndim >= 2 else 1
        if not rms_norm_dynamic_mx_quant_rows_supported(rows, x.device):
            normed, _ = torch_npu.npu_rms_norm(x, self.weight, epsilon=eps)
            y, scale = torch_npu.npu_dynamic_mx_quant(normed, dst_type=torch.float8_e4m3fn)
            return y, scale.view(torch.float8_e8m0fnu).reshape(*x.shape[:-1], -1)
        y, scale, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(
            x, self.weight, epsilon=eps, dst_type=torch.float8_e4m3fn,
        )
        # Keep the model scale ABI; the SDK stores the same E8M0 bytes as uint8.
        return y, scale.view(torch.float8_e8m0fnu).reshape(*x.shape[:-1], -1)


class LayerNorm(nn.Module):
    """LayerNorm wrapper backed by ``torch.native_layer_norm``."""

    def __init__(
        self,
        normalized_shape: int,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(
            torch.empty(normalized_shape, dtype=dtype), requires_grad=False
        )
        self.bias = nn.Parameter(
            torch.empty(normalized_shape, dtype=dtype), requires_grad=False
        )

    def forward(
        self, x: torch.Tensor, epsilon: float | None = None
    ) -> torch.Tensor:
        """Apply layer normalization with an optional per-call epsilon."""
        eps = self.eps if epsilon is None else epsilon
        return torch.native_layer_norm(x, self.weight.shape, self.weight, self.bias, eps)[0]
