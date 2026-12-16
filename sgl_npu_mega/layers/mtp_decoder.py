"""Model-agnostic MTP / NextN / EAGLE draft decoder primitives.

Provides reusable building blocks shared across speculative draft models:
* ``rms_norm`` / ``add_rms_norm`` / ``cast_token_ids`` NPU-first helpers with CPU fallback;
* ``MtpInputProjection``: dual-norm embedding + target-hidden concatenation projection;
* ``MtpDecoderLayer``: residual attention + MLP/MoE decoder block with injected submodules
  and TP reductions;
* ``run_draft_suffix``: multi-step autoregressive speculative suffix unroll loop.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def rms_norm(value: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Apply RMSNorm on NPU (``npu_rms_norm``) with a CPU PyTorch fallback."""
    if value.device.type == "npu":
        import torch_npu

        return torch_npu.npu_rms_norm(value, weight, epsilon=epsilon)[0]
    return F.rms_norm(value, weight.shape, weight, epsilon)


def add_rms_norm(
    value: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual add + RMSNorm on NPU (``npu_add_rms_norm``) with a CPU FP32 fallback."""
    if value.device.type == "npu":
        import torch_npu

        normalized, _, updated = torch_npu.npu_add_rms_norm(residual, value, weight, epsilon)
        return normalized, updated
    updated_fp32 = residual.float() + value.float()
    normalized = F.rms_norm(updated_fp32, weight.shape, weight.float(), epsilon)
    return normalized.to(value.dtype), updated_fp32.to(residual.dtype)


def cast_token_ids(tokens: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast token id tensors using ``npu_dtype_cast`` on NPU or ``.to`` on CPU."""
    if tokens.device.type == "npu":
        import torch_npu

        return torch_npu.npu_dtype_cast(tokens, dtype)
    return tokens.to(dtype)


class MtpInputProjection:
    """Borrow bias-free BF16 MTP/NextN prefix weights (enorm, hnorm, optional rotation, eh_proj)."""

    def __init__(self, model):
        embed_norm, hidden_norm = model.enorm, model.hnorm
        projection = model.eh_proj
        weight = projection.weight.detach()
        hidden_size = embed_norm.weight.numel()
        tensors = (embed_norm.weight, hidden_norm.weight, weight)
        if (
            not isinstance(projection, torch.nn.Linear)
            or projection.bias is not None
            or embed_norm.weight.shape != (hidden_size,)
            or hidden_norm.weight.shape != (hidden_size,)
            or weight.shape != (hidden_size, 2 * hidden_size)
            or any(
                t.dtype != torch.bfloat16 or t.device != weight.device or not t.is_contiguous()
                for t in tensors
            )
        ):
            raise ValueError("MTP draft input projection requires a bias-free BF16 NextN prefix")
        self.weight = weight
        self.embed_norm = embed_norm.weight.detach()
        self.hidden_norm = hidden_norm.weight.detach()
        self.embed_epsilon = embed_norm.variance_epsilon
        self.hidden_epsilon = hidden_norm.variance_epsilon
        rotation = getattr(model, "rot_weight", None)
        if rotation is not None and (
            rotation.shape != (hidden_size, hidden_size)
            or rotation.dtype != weight.dtype
            or rotation.device != weight.device
        ):
            raise ValueError("incompatible MTP draft rotation weight")
        self.rotation = None if rotation is None else rotation.detach()

    @property
    def borrowed(self) -> tuple[torch.Tensor, ...]:
        weights = (self.weight, self.embed_norm, self.hidden_norm, self.rotation)
        return tuple(weight for weight in weights if weight is not None)

    def __call__(self, embedding: torch.Tensor, previous_hidden: torch.Tensor) -> torch.Tensor:
        if self.rotation is not None:
            previous_hidden = previous_hidden @ self.rotation
        normalized = torch.cat(
            (
                rms_norm(embedding, self.embed_norm, self.embed_epsilon),
                rms_norm(previous_hidden, self.hidden_norm, self.hidden_epsilon),
            ),
            dim=-1,
        )
        return F.linear(normalized, self.weight)


class MtpDecoderLayer:
    """Model-agnostic single-layer MTP residual decoder composing attention, MLP/MoE, and norms."""

    def __init__(
        self,
        norms: tuple,
        attention,
        mlp,
        attention_reduce,
        mlp_reduce,
        *,
        fuse_input_norm: bool = False,
        hidden_size: int | None = None,
    ):
        if len(norms) != 3:
            raise ValueError("MtpDecoderLayer requires (input_norm, post_attention_norm, final_norm)")
        self.weights = tuple(norm.weight.detach() for norm in norms)
        expected_shape = (
            (hidden_size,) if hidden_size is not None else self.weights[0].shape
        )
        if (
            len(expected_shape) != 1
            or any(
                weight.shape != expected_shape
                or weight.dtype != torch.bfloat16
                or weight.device != self.weights[0].device
                or not weight.is_contiguous()
                for weight in self.weights
            )
        ):
            raise ValueError("MtpDecoderLayer requires three contiguous BF16 RMSNorm weights")
        self.epsilons = tuple(norm.variance_epsilon for norm in norms)
        self.attention = attention
        self.fuse_input_norm = fuse_input_norm
        self.mlp = mlp
        self.attention_sum = attention_reduce
        self.moe_sum = mlp_reduce

    @property
    def borrowed(self) -> tuple[torch.Tensor, ...]:
        return (*self.weights, *getattr(self.mlp, "borrowed", ()))

    def __call__(self, hidden: torch.Tensor, *attn_args, **attn_kwargs) -> torch.Tensor:
        gamma_in, eps_in = self.weights[0], self.epsilons[0]
        if self.fuse_input_norm:
            attn_partial = self.attention(
                hidden, *attn_args, input_norm=(gamma_in, eps_in), **attn_kwargs
            )
        else:
            attn_in = rms_norm(hidden, gamma_in, eps_in)
            attn_partial = self.attention(attn_in, *attn_args, **attn_kwargs)
        return self._finish(hidden, attn_partial)

    def _finish(self, hidden: torch.Tensor, attn_partial: torch.Tensor) -> torch.Tensor:
        _, gamma_mlp, gamma_out = self.weights
        _, eps_mlp, eps_out = self.epsilons
        mlp_in, residual = add_rms_norm(
            self.attention_sum(attn_partial), hidden, gamma_mlp, eps_mlp
        )
        mlp_partial = self.mlp(mlp_in)
        result, _ = add_rms_norm(
            self.moe_sum(mlp_partial), residual, gamma_out, eps_out
        )
        return result


def run_draft_suffix(
    embed,
    projection,
    decoder_step,
    logits,
    tokens,
    hidden,
    write_slots,
    *,
    step_inputs=None,
    retain=None,
    select_token=None,
):
    """Consume the host token seed and run the remaining speculative draft steps.

    The bound decoder receives one slot vector per step and only writes its
    draft cache. Preserves the host seed as column zero and chooses the first
    token on a tie. Carried indices are supplied in step_inputs.
    """
    candidate_rows = [tokens]
    if step_inputs is None:
        step_inputs = ((),) * len(write_slots)
    for slots, metadata in zip(write_slots, step_inputs, strict=True):
        projected = projection(embed(tokens), hidden)
        hidden = decoder_step(projected, slots, *metadata)
        tokens = logits(hidden).argmax(dim=1) if select_token is None else select_token(hidden)
        if tokens.dtype != candidate_rows[0].dtype:
            tokens = cast_token_ids(tokens, candidate_rows[0].dtype)
        if retain is not None:
            retain(tokens)
        candidate_rows.append(tokens)
    return tuple(candidate_rows)
