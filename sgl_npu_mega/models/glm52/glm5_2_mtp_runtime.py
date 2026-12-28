"""MTP runtime classes for the GLM-5.2 MegaKernel.

Kept separate from ``glm5_2_kernel`` so the target kernel does not import the
MTP graph/model stack. ``glm5_2`` re-exports the public classes as a facade.
"""

import torch
from torch import nn

from sgl_npu_mega.models.glm52 import glm5_2_state_dict
from sgl_npu_mega.models.glm52 import glm5_2_weights
from sgl_npu_mega.models.glm52.glm5_2_kernel import Glm52MegaKernel
from sgl_npu_mega.models.glm52.glm5_2_model import Embedding
from sgl_npu_mega.models.glm52.glm5_2_mtp import (
    Glm52MTPDraftOutput,
    Glm52MTPModel,
    Glm52MTPProposer,
)
from sgl_npu_mega.models.glm52.glm5_2_mtp_graph import Glm52MTPGraphRunner
from sgl_npu_mega.models.glm52.model_args import ForwardBatchInfo, ModelArgsGLM5

class _Glm52MTPRuntimeModel(nn.Module):
    """Only the modules needed by the SGLang NextN worker."""

    def __init__(
        self,
        model_args: ModelArgsGLM5,
        tp_size: int,
        tp_rank: int,
    ) -> None:
        super().__init__()
        # Keep the embedding lookup inside the MegaKernel MTP DAG.  SGLang
        # passes the target-shared embedding Parameter through the MTP weight
        # dictionary; load_state_dict(assign=True) below binds this module to
        # that exact storage instead of allocating a second table.
        self.embed_tokens = Embedding(
            model_args.vocab_size,
            model_args.hidden_size,
        )
        self.mtp_model = Glm52MTPModel(
            model_args,
            tp_size=tp_size,
            tp_rank=tp_rank,
        )

    def forward(self, *args, **kwargs) -> None:
        """Reject direct calls: this module only groups the MTP submodules."""
        del args, kwargs
        raise NotImplementedError(
            "_Glm52MTPRuntimeModel is a container; call embed_tokens or "
            "mtp_model instead."
        )


def map_sglang_mtp_weight_name(name, mtp_start_layer_idx, num_mtp_layers):
    """Map post-processed SGLang NextN names to this runtime's names."""
    if name.startswith(("mtp_model.", "embed_tokens.")):
        return name

    # Prefix rewrites shared by every non-layer MTP tensor.
    prefix_map = {
        "model.embed_tokens.": "embed_tokens.",
        "lm_head.": "mtp_model.layers.0.shared_head.head.",
        "model.shared_head.": "mtp_model.layers.0.shared_head.",
        "model.enorm.": "mtp_model.layers.0.enorm.",
        "model.hnorm.": "mtp_model.layers.0.hnorm.",
        "model.eh_proj.": "mtp_model.layers.0.eh_proj.",
        "model.decoder.": "mtp_model.layers.0.mtp_block.",
    }
    for prefix, target_prefix in prefix_map.items():
        if name.startswith(prefix):
            return target_prefix + name[len(prefix):]

    layer_prefix = "model.layers."
    if not name.startswith(layer_prefix):
        return None
    layer_text, relative_name = name[len(layer_prefix):].split(".", 1)
    layer_offset = int(layer_text) - mtp_start_layer_idx
    if not 0 <= layer_offset < num_mtp_layers:
        return None
    if relative_name.startswith("embed_tokens."):
        return None
    local_prefix = f"mtp_model.layers.{layer_offset}."
    if not relative_name.startswith(
        ("enorm.", "hnorm.", "eh_proj.", "shared_head.")
    ):
        relative_name = "mtp_block." + relative_name
    return local_prefix + relative_name


class Glm52MTPMegaKernel:
    """Standalone MegaKernel runtime for an SGLang GLM-5.3/5.2 NextN worker.

    Unlike ``Glm52MegaKernel``, this class never constructs the target model's
    body/final norm/LM head. It owns the MTP layers plus a lightweight BladeRT
    embedding module whose Parameter aliases the target MegaKernel embedding
    storage. The lookup therefore executes inside the MTP DAG without a second
    embedding allocation.
    """

    _host_owned_storages: frozenset = frozenset()

    def mark_host_owned_storages(self, pointers) -> None:
        """Record the handed-over storage pointers so preprocessing keeps them."""
        self._host_owned_storages = frozenset(pointers)

    def _prepare_runtime_weights(self) -> None:
        """Finalize MTP attention weight layouts while preserving host storages."""
        for layer in self.model.mtp_model.layers:
            layer.mtp_block.self_attn.preprocess_weights(self._host_owned_storages)
        self.param_dict = dict(self.model.named_parameters())

    def __init__(
        self,
        model_args: ModelArgsGLM5,
        weight_dict,
        tp_size: int = 1,
        tp_rank: int = 0,
        *,
        share_host_q_a: bool = False,
    ) -> None:
        if int(model_args.num_nextn_predict_layers) <= 0:
            raise ValueError(
                "Glm52MTPMegaKernel requires num_nextn_predict_layers > 0"
            )
        Glm52MegaKernel._configure_routed_expert_quantization(
            model_args, weight_dict, tp_size
        )
        self._share_host_q_a = share_host_q_a
        self.device_id = torch.npu.current_device()
        self.model_args = model_args
        self.tp_size = int(tp_size)
        self.tp_rank = int(tp_rank)
        with torch.device("meta"):
            self.model = _Glm52MTPRuntimeModel(
                model_args,
                tp_size=tp_size,
                tp_rank=tp_rank,
            )
        device = torch.npu.current_stream().device
        with torch.device(device):
            self.load_weights(weight_dict)
            rotation = weight_dict.get("rot.weight")
            if rotation is not None:
                expected = (model_args.hidden_size, model_args.hidden_size)
                if tuple(rotation.shape) != expected or rotation.dtype != torch.bfloat16:
                    raise ValueError(f"Expected draft rotation {expected}/bfloat16")
                rotation = rotation.to(device).contiguous()
                for layer in self.model.mtp_model.layers:
                    layer.hidden_rotation = rotation

        self.param_dict = dict(self.model.named_parameters())
        self._mtp_proposer = getattr(self, "suffix_proposer", Glm52MTPProposer)(
            self.model.mtp_model,
            token_embedder=self.model.embed_tokens,
        )
        num_experts = int(getattr(model_args, "n_routed_experts", 0))
        self._mtp_graph_runner = Glm52MTPGraphRunner(
            proposer=self._mtp_proposer,
            device_id=self.device_id,
            num_experts=num_experts,
            skip_steps=2 if num_experts else 0,
        )

    def map_sglang_mtp_weight_name(self, name: str) -> str | None:
        """Map post-processed SGLang NextN names to this runtime's names."""
        return map_sglang_mtp_weight_name(
            name,
            int(self.model.mtp_model.mtp_start_layer_idx),
            int(self.model.mtp_model.num_mtp_layers),
        )

    def load_weights(self, weights_dict) -> None:
        mapped_weights = {}
        for source_name, tensor in dict(weights_dict).items():
            target_name = self.map_sglang_mtp_weight_name(source_name)
            if target_name is None:
                continue
            if target_name in mapped_weights:
                raise RuntimeError(
                    "Multiple SGLang MTP tensors map to the same MegaKernel "
                    f"parameter: {target_name!r}."
                )
            mapped_weights[target_name] = tensor

        print(
            "[Glm52MTPMegaKernel] mapped "
            f"{len(mapped_weights)}/{len(weights_dict)} SGLang state tensors",
            flush=True,
        )

        fix_fused_q_b_layout = getattr(self, "sglang_postprocessed_layout", False)
        sglang_postprocessed_weight_keys = (
            {
                key[: -len("weight_scale_inv")] + "weight"
                for key in mapped_weights
                if key.endswith("weight_scale_inv")
            }
            if fix_fused_q_b_layout else set()
        )

        q_b_hook = None
        if fix_fused_q_b_layout:
            def fix_q_b(key, source_weight, meta_t):
                if source_weight.dtype != torch.float8_e4m3fn:
                    return source_weight
                return glm5_2_state_dict.fix_q_b_square_orientation(
                    key,
                    source_weight,
                    meta_t,
                    sglang_postprocessed_weight_keys,
                    log_label="MTP q_b TP square fix",
                )
            q_b_hook = fix_q_b

        glm5_2_state_dict.install_state_dict(
            self.model,
            mapped_weights,
            glm5_2_weights.prepare_qkv_a_weights(
                self.model, mapped_weights, share_host=self._share_host_q_a,
            ),
            style="mtp",
            q_b_hook=q_b_hook,
        )
