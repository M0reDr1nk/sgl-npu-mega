"""Read-only replicated embedding shared by Target and NextN."""

import torch
from torch.nn import functional as F

from .glm53_flash_model_args import ModelArgsGLM5_3Flash


class ReplicatedEmbedding:
    """Borrow the full host table without a shard map or a TP reduction."""

    def __init__(self, embedding):
        weight = getattr(embedding, "weight", None)
        if (
            getattr(embedding, "tp_size", None) != 1 or not isinstance(weight, torch.Tensor)
            or weight.shape != (ModelArgsGLM5_3Flash.vocab_size, ModelArgsGLM5_3Flash.hidden_size)
            or weight.dtype != torch.bfloat16 or not weight.is_contiguous()
            or getattr(embedding, "output_dtype", None) not in (None, torch.bfloat16)
            or type(getattr(embedding, "quant_method", None)).__name__ != "UnquantizedEmbeddingMethod"
        ):
            raise ValueError("require a replicated unquantized BF16 embedding, set SGLANG_ENABLE_EMBED_REPLICATION=1")
        self.weight = weight.detach()

    @property
    def borrowed(self):
        return (self.weight,)

    def __call__(self, tokens):
        if tokens.ndim == 1:
            return F.embedding(tokens, self.weight)
        return F.embedding(tokens.reshape(-1), self.weight).reshape(*tokens.shape, self.weight.shape[-1])
