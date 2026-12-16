"""MXFP8 quantized linear layer for W4A8 MLP.

Weights are loaded from 4-bit checkpoint (stored as MX4 or other W4 format)
and dequantized to FP8 during loading.  Activations are dynamically quantized
to FP8 by ``npu_rms_norm_dynamic_mx_quant`` (fused with the preceding layer-norm) or
by a standalone ``dynamic_quant_mxfp8`` operator.

Forward::

    x_fp8 (FP8)  → npu_quant_matmul → y (FP32/BF16)
    w_fp8 (FP8)  ↑
"""

import torch
from torch import nn
from torch import Tensor


def mxfp8_projection(x, weight, input_scale, weight_scale, output_dtype):
    """Project with a logical [K,N] weight and [K/64,N,2] E8M0 scales."""
    import torch_npu

    orig_shape = x.shape
    if x.ndim != 2:
        x = x.reshape(-1, orig_shape[-1])
    groups = x.shape[1] // 64
    if input_scale.shape != (x.shape[0], groups, 2):
        input_scale = input_scale.reshape(x.shape[0], groups, 2)
    out = torch.ops.npu.npu_quant_matmul(
        x, weight, weight_scale, pertoken_scale=input_scale,
        scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=output_dtype, group_sizes=[1, 1, 32],
    )
    return out if len(orig_shape) == 2 else out.reshape(*orig_shape[:-1], weight.shape[1])


def native_mx_linear_weights(module):
    """Return the post-load E4M3 transpose view and E8M0 scale without repacking."""
    weight = module.weight.detach()
    scale = module.weight_scale_inv.detach()
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("expected post-load E4M3 linear weight")
    k, n = weight.shape
    if (
        not k or not n or k % 64 or not weight.transpose(0, 1).is_contiguous()
        or scale.dtype != torch.uint8 or scale.device != weight.device
        or scale.shape != (k // 64, n, 2)
        or not scale.transpose(0, 1).is_contiguous()
    ):
        raise ValueError("unsupported E8M0 linear scale layout")
    return weight, scale


def mx_linear(hidden, weight, scale):
    """Project BF16 activations through the shared group-32 MXFP8 path."""
    flat = hidden.reshape(-1, hidden.shape[-1])
    quantized, token_scale = torch.ops.npu.npu_dynamic_mx_quant(
        flat, dst_type=torch.float8_e4m3fn
    )
    output = mxfp8_projection(quantized, weight, token_scale, scale, torch.bfloat16)
    return output.reshape(*hidden.shape[:-1], weight.shape[1])


def native_mxfp8_expert_weights(
    experts,
    tp_size: int,
    *,
    hidden_size: int,
    moe_intermediate_size: int,
    num_experts: int,
):
    """Validate and return post-load MXFP8 routed expert E4M3 weights and paired E8M0 scales."""
    if tp_size not in (1, 2, 4, 8):
        raise ValueError("Native MXFP8 experts require TP1, TP2, TP4 or TP8")
    inner = moe_intermediate_size // tp_size
    tensors = []
    device = experts.w13_weight.device
    for prefix, k, n in (("w13", hidden_size, 2 * inner), ("w2", inner, hidden_size)):
        weight = getattr(experts, f"{prefix}_weight")
        scale = getattr(experts, f"{prefix}_weight_scale")
        if (
            weight.shape != (num_experts, k, n) or weight.dtype != torch.float8_e4m3fn
            or scale.shape != (num_experts, k // 64, n, 2)
            or scale.dtype not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
            or weight.device != device or scale.device != device
            or weight.stride(1) != 1 or scale.stride(1) != 2 or scale.stride(3) != 1
        ):
            raise ValueError("Native MXFP8 MoE requires E4M3 transpose views and paired E8M0 scales")
        tensors.extend((weight, scale))
    return tuple(tensors)


class MXFP8Linear(nn.Module):
    """Linear layer with MXFP8 weights and FP8 * FP8 matmul.

    Args:
        in_features: Input dimension.
        out_features: Output dimension.
        block_size: MX block size for quantization (default 32).
    """
    def __init__(self, in_features: int, out_features: int, block_size: int = 32,
                 is_gate_up: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.is_gate_up = is_gate_up

        actual_out = out_features * 2 if is_gate_up else out_features
        self.weight = nn.Parameter(
            torch.empty(
                actual_out,
                in_features,
                dtype=torch.float8_e4m3fn
            ),
            requires_grad=False,
        )
        # Per-block scale (e8m0) — blocks run along the K (in_features) dimension,
        # NOT out_features.  n_blocks = K_bytes / block_size.
        n_blocks = (in_features + block_size - 1) // block_size
        self.weight_scale = nn.Parameter(
            torch.empty(actual_out, n_blocks, dtype=torch.uint8),
            requires_grad=False,
        )

    def forward(self, x: Tensor, x_scale: Tensor) -> Tensor:
        """Return BF16 projections for FP8 activations and their E8M0 scales.

        The leading dimensions follow x. A fused gate/up projection returns
        twice out_features in the last dimension.
        """
        weight_scale = self.weight_scale.reshape(self.weight.shape[0], -1, 2)
        return mxfp8_projection(
            x, self.weight.t(), x_scale, weight_scale.transpose(0, 1), torch.bfloat16,
        )


# ACL_FORMAT_FRACTAL_NZ = 29
_NZ_FORMAT = 29
MX_BLOCK_SIZE = 32


class NZMXFP8Linear(nn.Module):
    """MXFP8 linear layer with optional FRACTAL_NZ weight preprocessing.

    Used by attention/indexer projections that either run with pre-packed NZ
    ``[K, N]`` weights (``trans_b=False``) or logical transposed ND weights
    (``trans_b=True``).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        trans_b: bool = False,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = nn.Parameter(
            torch.empty(out_dim, in_dim, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        self.weight_scale = nn.Parameter(
            torch.empty(out_dim, in_dim // MX_BLOCK_SIZE, dtype=torch.uint8),
            requires_grad=False,
        )
        self.trans_b = trans_b
        self.register_buffer("_native_weight_scale", None, persistent=False)
        # register_buffer creates the attribute at runtime, but pylint only
        # recognizes an explicit assignment as the definition.
        self._native_weight_scale: Tensor | None = None

    def preprocess_weights(self):
        """Prepare logical [K,N] NZ weights and group-major scales after loading."""
        import torch_npu

        if self.trans_b or self._native_weight_scale is not None:
            return
        w = self.weight
        if w.ndim == 2:
            # ModelSlim can hand off a transposed view of an existing NZ [K,N].
            # Restore it before format_cast, which reuses already packed storage.
            logical = w.t()
            if not logical.is_contiguous():
                logical = torch_npu._npu_format_cast(w, 2).t().contiguous()
        elif w.shape == (self.out_dim // 32, self.in_dim // 16, 16, 32):
            if w.device.type == "npu" and torch_npu.get_npu_format(w) == _NZ_FORMAT:
                logical = w.view(self.in_dim, self.out_dim)
            else:
                # Older callers supply physically packed NZ bytes in an ND tensor.
                logical = w.permute(1, 2, 0, 3).reshape(self.in_dim, self.out_dim)
        else:
            raise ValueError(f"Unexpected MXFP8 projection weight shape {tuple(w.shape)}")

        nz = (
            logical
            if torch_npu.get_npu_format(logical) == _NZ_FORMAT
            else torch_npu._npu_format_cast(logical, _NZ_FORMAT)
        )
        self.weight = nn.Parameter(nz, requires_grad=False)
        pairs = self.weight_scale.reshape(self.out_dim, -1, 2)
        self._native_weight_scale = pairs.transpose(0, 1).contiguous()

    def forward(
        self,
        x: Tensor,
        x_scale: Tensor,
        *,
        prefer_bf16: bool = False,
    ) -> Tensor:
        """Run the MXFP8 projection on quantized activations."""
        if self.trans_b:
            scale = self.weight_scale.reshape(self.out_dim, -1, 2).transpose(0, 1)
            return mxfp8_projection(x, self.weight.t(), x_scale, scale, torch.bfloat16)
        if self._native_weight_scale is None:
            self.preprocess_weights()
        dtype = torch.bfloat16 if prefer_bf16 else torch.float32
        return mxfp8_projection(
            x, self.weight, x_scale, self._native_weight_scale, dtype,
        )
