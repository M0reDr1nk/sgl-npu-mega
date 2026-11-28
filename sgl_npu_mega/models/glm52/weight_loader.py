"""Weight loader for the GLM5.2 model.

Loads selected HuggingFace-format safetensors tensors, then prepares the
model's fused expert weights and device layouts. EP ranks read only their
contiguous routed expert range.

The returned ``weight_dict`` keeps the model's parameter names, including
fused routed expert names such as ``model.layers.{i}.mlp.experts.w13_weight``.
"""

import json
import math
import os
import re
from glob import glob
from typing import Dict, Optional
from concurrent.futures import ThreadPoolExecutor

import torch
import torch_npu
from safetensors import safe_open

from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5
from sgl_npu_mega.models.glm52.parallel import ExpertPartition, ParallelTopology

__all__ = [
    "WeightLoader",
    "load_glm5_2_weights",
]


def _weight_debug(message: str) -> None:
    """Emit verbose loader diagnostics only when explicitly requested."""
    if os.environ.get("GLM52_WEIGHT_DEBUG", "0") == "1":
        print(message, flush=True)


_ROUTED_EXPERT_KEY = re.compile(r"^model\.layers\.\d+\.mlp\.experts\.(\d+)\.")


class WeightLoader:
    """Load original GLM5.2 HuggingFace safetensors into a ``weight_dict``.

    Supports **selective shard loading**: when ``num_hidden_layers`` in
    ``model_args`` is less than the full model, only the shards containing
    the requested layers (plus embedding/norm/lm_head) are loaded,
    dramatically reducing I/O for partial-layer testing.
    """

    INDEX_CANDIDATES = (
        "model.safetensors.index.json",
        "quant_model_weights.safetensors.index.json",
    )

    def __init__(
        self,
        model_args: ModelArgsGLM5,
        model_dir: str,
    ) -> None:
        self.model_args = model_args
        self.model_dir = model_dir
        self._experts_pre_sharded = False

    def _check_dir(self) -> None:
        if not os.path.isdir(self.model_dir):
            raise ValueError(f"Model directory does not exist: {self.model_dir}")

    @staticmethod
    def _is_local_expert_key(key: str, partition: ExpertPartition) -> bool:
        match = _ROUTED_EXPERT_KEY.match(key)
        return match is None or partition.owns(int(match.group(1)))

    def _needed_shards_from_index(
        self, weight_map: Dict[str, str]
    ) -> list[str]:
        """Determine which shard files are needed for the configured layers."""
        n_layers = self.model_args.num_hidden_layers
        needed_prefixes = {f"model.layers.{i}." for i in range(n_layers)}
        needed_prefixes.add("model.embed_tokens")
        needed_prefixes.add("model.norm")
        needed_prefixes.add("lm_head")
        needed_prefixes.add("rot")
        needed_shards = set()
        for key, shard in weight_map.items():
            if any(key.startswith(p) for p in needed_prefixes):
                needed_shards.add(shard)
        return sorted(needed_shards)

    def _load_moe_tp_slice(
        self,
        tensor_reader,
        key: str,
        shape: list[int],
        weight_map: Dict[str, str],
        tp_size: int,
        tp_rank: int,
    ) -> torch.Tensor:
        """Materialize only this rank's slice of a checkpoint MoE tensor.

        Routed and shared gate/up tensors are concatenated before their
        output dimension is TP-sharded.  Down tensors are row-parallel and
        therefore shard their packed input/scale dimension.  Slicing through
        ``safe_open.get_slice`` avoids faulting the other ranks' pages from
        the 417 GB checkpoint into every process.
        """
        is_gate = ".gate_proj." in key
        is_up = ".up_proj." in key
        is_down = ".down_proj." in key

        if is_gate or is_up:
            # Older checkpoints may store only the up-projection scale.  That
            # scale is sharded directly rather than as a gate/up concatenation.
            gate_scale_key = key.replace(".up_proj.", ".gate_proj.")
            up_scale_without_gate = (
                is_up
                and key.endswith("weight_scale")
                and gate_scale_key not in weight_map
            )
            if up_scale_without_gate:
                part = shape[0] // tp_size
                start = tp_rank * part
                return tensor_reader[start:start + part]

            combined_size = shape[0] * 2
            if combined_size % tp_size != 0:
                raise RuntimeError(
                    f"MoE gate/up dimension is not TP divisible: "
                    f"key={key}, shape={shape}, tp_size={tp_size}"
                )
            part = combined_size // tp_size
            rank_start = tp_rank * part
            rank_end = rank_start + part
            projection_offset = 0 if is_gate else shape[0]
            local_start = max(rank_start, projection_offset) - projection_offset
            local_end = min(rank_end, projection_offset + shape[0]) - projection_offset
            local_start = max(0, local_start)
            local_end = max(local_start, min(shape[0], local_end))
            return tensor_reader[local_start:local_end]

        if is_down:
            if len(shape) < 2 or shape[1] % tp_size != 0:
                raise RuntimeError(
                    f"MoE down dimension is not TP divisible: "
                    f"key={key}, shape={shape}, tp_size={tp_size}"
                )
            part = shape[1] // tp_size
            start = tp_rank * part
            return tensor_reader[:, start:start + part]

        return tensor_reader[:]

    def _load_via_index(
        self,
        tp_size: int = 1,
        tp_rank: int = 0,
        partition: ExpertPartition | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Load needed tensors, pre-sharding MoE data directly from files."""
        index_path = ""
        for name in self.INDEX_CANDIDATES:
            candidate = os.path.join(self.model_dir, name)
            if os.path.exists(candidate):
                index_path = candidate
                break
        if not index_path:
            return {}

        with open(index_path, "r") as f:
            index = json.load(f)

        weight_map = index.get("weight_map", {})
        if not weight_map:
            return {}

        if partition is None:
            partition = ExpertPartition(self.model_args.n_routed_experts, 1, 0)

        n_layers = self.model_args.num_hidden_layers
        needed_prefixes = {f"model.layers.{i}." for i in range(n_layers)}
        needed_prefixes.update(("model.embed_tokens", "model.norm", "lm_head", "rot"))
        keys_by_shard: Dict[str, list[str]] = {}
        for key, shard_file in weight_map.items():
            if (any(key.startswith(prefix) for prefix in needed_prefixes)
                    and self._is_local_expert_key(key, partition)):
                keys_by_shard.setdefault(shard_file, []).append(key)

        weight_dict: Dict[str, torch.Tensor] = {}
        for shard_file in sorted(keys_by_shard):
            shard_path = os.path.join(self.model_dir, shard_file)
            if not os.path.exists(shard_path):
                raise FileNotFoundError(
                    f"Shard file listed in index not found: {shard_file}"
                )
            with safe_open(shard_path, framework="pt", device="cpu") as reader:
                for key in keys_by_shard[shard_file]:
                    is_moe_tensor = (
                        ".mlp.experts." in key
                        or ".mlp.shared_experts." in key
                    )
                    if tp_size > 1 and is_moe_tensor:
                        tensor_reader = reader.get_slice(key)
                        weight_dict[key] = self._load_moe_tp_slice(
                            tensor_reader,
                            key,
                            tensor_reader.get_shape(),
                            weight_map,
                            tp_size,
                            tp_rank,
                        )
                    else:
                        weight_dict[key] = reader.get_tensor(key)

        self._experts_pre_sharded = tp_size > 1
        return weight_dict

    def _load_via_glob(self, partition: ExpertPartition) -> Dict[str, torch.Tensor]:
        """Read only needed keys from shards without a checkpoint index."""
        shard_files = sorted(
            glob(os.path.join(self.model_dir, "model-*.safetensors"))
            + glob(os.path.join(self.model_dir, "quant_model_weights-*.safetensors"))
        )
        for single_name in ("model.safetensors", "quant_model_weights.safetensors"):
            single_file = os.path.join(self.model_dir, single_name)
            if os.path.exists(single_file) and single_file not in shard_files:
                shard_files.append(single_file)

        n_layers = self.model_args.num_hidden_layers
        needed_prefixes = {f"model.layers.{i}." for i in range(n_layers)}
        needed_prefixes.update(("model.embed_tokens", "model.norm", "lm_head", "rot"))
        weight_dict: Dict[str, torch.Tensor] = {}
        for shard_path in shard_files:
            with safe_open(shard_path, framework="pt", device="cpu") as reader:
                for key in reader.keys():
                    if (any(key.startswith(prefix) for prefix in needed_prefixes)
                            and self._is_local_expert_key(key, partition)):
                        weight_dict[key] = reader.get_tensor(key)
        return weight_dict

    def load(self, device: str = "cpu", tp_size: int = 1, tp_rank: int = 0,
             ep_size: int = 1, ep_rank: int = 0) -> Dict[str, torch.Tensor]:
        """Load GLM5.2 weights and return them as a ``weight_dict``.

        Only loads shards containing the configured ``num_hidden_layers``,
        plus embedding/norm/lm_head weights.

        When ``tp_size > 1``, expert and shared-expert weights are
        TP-split immediately after NZ format-cast so that only this rank's
        shard is retained on device, avoiding OOM from holding the full
        (un-split) expert tensors for all layers simultaneously.
        """
        self._check_dir()
        ParallelTopology.from_coords(
            ep_size=ep_size, ep_rank=ep_rank, tp_size=tp_size, tp_rank=tp_rank
        )
        partition = ExpertPartition(self.model_args.n_routed_experts, ep_size, ep_rank)

        weight_dict = self._load_via_index(
            tp_size=tp_size, tp_rank=tp_rank, partition=partition
        )
        if not weight_dict:
            self._experts_pre_sharded = False
            weight_dict = self._load_via_glob(partition)

        if not weight_dict:
            raise RuntimeError(
                f"No safetensors weights found in {self.model_dir}. "
                "Expected `model.safetensors`, `model-*.safetensors`, "
                "or ModelSlim `quant_model_weights*.safetensors`."
            )

        n_layers = self.model_args.num_hidden_layers
        n_dense_layers = self.model_args.first_k_dense_replace
        local_experts = partition.local_count

        needed_prefixes = {f"model.layers.{i}." for i in range(n_layers)}
        needed_prefixes.add("model.embed_tokens")
        needed_prefixes.add("model.norm")
        needed_prefixes.add("lm_head")
        needed_prefixes.add("rot")

        final_weight_dict = {}
        for k, v in weight_dict.items():
            if any(k.startswith(p) for p in needed_prefixes):
                if ".mlp.experts." in k or ".mlp.shared_experts." in k:
                    final_weight_dict[k] = v
                else:
                    final_weight_dict[k] = v.to(device)

        for layer_idx in range(n_layers):
            if layer_idx < n_dense_layers:
                continue
            prefix = f"model.layers.{layer_idx}.mlp.experts."
            shared_prefix = f"model.layers.{layer_idx}.mlp.shared_experts."

            # Output keys must match the model's parameter names exactly.
            # Glm52MoEExpert.up_proj  -> W4A8GroupedLinear (is_gate_up=True)
            #   parameter: up_proj.weight       [E, 2*intermediate, hidden]
            #   parameter: up_proj.weight_scale [E, 2*intermediate/block_size]
            # Glm52MoEExpert.down_proj -> W4A8GroupedLinear (is_gate_up=False)
            #   parameter: down_proj.weight       [E, hidden, intermediate]
            #   parameter: down_proj.weight_scale [E, hidden/block_size]
            # w13_weight_out = prefix + "up_proj.weight"
            # w13_scale_out  = prefix + "up_proj.weight_scale"
            fused_w13_weight_out = prefix + "w13_weight"
            fused_w13_scale_out = prefix + "w13_weight_scale"
            w2_weight_out  = prefix + "w2_weight"
            w2_scale_out   = prefix + "w2_weight_scale"

            first = partition.start
            gw0 = weight_dict[prefix + f"{first}.gate_proj.weight"]
            uw0 = weight_dict[prefix + f"{first}.up_proj.weight"]
            w2_0 = weight_dict[prefix + f"{first}.down_proj.weight"]
            has_sep_scales = (
                prefix + f"{first}.gate_proj.weight_scale" in weight_dict
                and prefix + f"{first}.up_proj.weight_scale" in weight_dict
            )
            gs0 = weight_dict[prefix + f"{first}.gate_proj.weight_scale"] if has_sep_scales else None
            us0 = weight_dict[prefix + f"{first}.up_proj.weight_scale"]
            w2s0 = weight_dict[prefix + f"{first}.down_proj.weight_scale"]

            fused_w13_weight = torch.empty(
                local_experts, gw0.shape[0] + uw0.shape[0], gw0.shape[1],
                dtype=gw0.dtype,
            )
            fused_w13_weight_scale = torch.empty(
                local_experts,
                (gs0.shape[0] if has_sep_scales else 0) + us0.shape[0],
                us0.shape[1] if us0.dim() > 1 else 1,
                dtype=us0.dtype,
            )
            fused_w2_weight = torch.empty(
                local_experts, *w2_0.shape, dtype=w2_0.dtype,
            )
            fused_w2_weight_scale = torch.empty(
                local_experts, *w2s0.shape, dtype=w2s0.dtype,
            )

            def _fill_expert(e):
                local_id = partition.local_id(e)
                gw = weight_dict[prefix + f"{e}.gate_proj.weight"]
                uw = weight_dict[prefix + f"{e}.up_proj.weight"]
                fused_w13_weight[local_id, :gw.shape[0]] = gw
                fused_w13_weight[local_id, gw.shape[0]:] = uw

                if has_sep_scales:
                    gs = weight_dict[prefix + f"{e}.gate_proj.weight_scale"]
                    us = weight_dict[prefix + f"{e}.up_proj.weight_scale"]
                    fused_w13_weight_scale[local_id, :gs.shape[0]] = gs
                    fused_w13_weight_scale[local_id, gs.shape[0]:] = us
                else:
                    us = weight_dict[prefix + f"{e}.up_proj.weight_scale"]
                    fused_w13_weight_scale[local_id] = us

                fused_w2_weight[local_id] = weight_dict[prefix + f"{e}.down_proj.weight"]
                fused_w2_weight_scale[local_id] = weight_dict[prefix + f"{e}.down_proj.weight_scale"]

            with ThreadPoolExecutor(max_workers=16) as pool:
                list(pool.map(_fill_expert, range(partition.start, partition.stop)))
            
            shared_up_weight_key = shared_prefix + f"up_proj.weight"
            shared_up_weight_scale_key = shared_prefix + f"up_proj.weight_scale"
            shared_gate_weight_key = shared_prefix + f"gate_proj.weight"
            shared_gate_weight_scale_key = shared_prefix + f"gate_proj.weight_scale"
            shared_gate_up_weight_key  = shared_prefix + f"gate_up_proj.weight"
            shared_gate_up_weight_scale_key = shared_prefix + f"gate_up_proj.weight_scale"
            shared_down_weight_key = shared_prefix + f"down_proj.weight"
            shared_down_weight_scale_key = shared_prefix + f"down_proj.weight_scale"

            shared_gate_weight = weight_dict[shared_gate_weight_key]
            shared_gate_weight_scale = weight_dict[shared_gate_weight_scale_key]
            shared_up_weight = weight_dict[shared_up_weight_key]
            shared_up_weight_scale = weight_dict[shared_up_weight_scale_key]
            shared_down_weight = weight_dict[shared_down_weight_key]
            shared_down_weight_scale = weight_dict[shared_down_weight_scale_key]

            ACL_FORMAT_FRACTAL_NZ = 29
            a0, b0 = 16, 32

            # Checkpoint tensors are packed ND [E,N,K/2].  Keep that order for
            # dtype-aware ND->NZ conversion, matching the verified dense path.
            if tp_size > 1 and not self._experts_pre_sharded:
                _n = fused_w13_weight.shape[1] // tp_size
                fused_w13_weight = fused_w13_weight[
                    :, tp_rank * _n:(tp_rank + 1) * _n, :
                ].contiguous()
            fused_w13_weight = fused_w13_weight.npu()
            fused_w13_weight = torch_npu.npu_format_cast(
                fused_w13_weight,
                ACL_FORMAT_FRACTAL_NZ,
                customize_dtype=torch.float8_e4m3fn,
                input_dtype=torch_npu.float4_e2m1fn_x2,
            )
            fused_w13_weight = fused_w13_weight.reshape([
                fused_w13_weight.shape[0],
                fused_w13_weight.shape[2] // b0,
                fused_w13_weight.shape[1] // a0,
                a0,
                b0,
            ])

            if tp_size > 1 and not self._experts_pre_sharded:
                _k = fused_w2_weight.shape[2] // tp_size
                fused_w2_weight = fused_w2_weight[
                    :, :, tp_rank * _k:(tp_rank + 1) * _k
                ].contiguous()
            fused_w2_weight = fused_w2_weight.npu()
            fused_w2_weight = torch_npu.npu_format_cast(
                fused_w2_weight,
                ACL_FORMAT_FRACTAL_NZ,
                customize_dtype=torch.float8_e4m3fn,
                input_dtype=torch_npu.float4_e2m1fn_x2,
            )
            fused_w2_weight = fused_w2_weight.reshape([
                fused_w2_weight.shape[0],
                fused_w2_weight.shape[2] // b0,
                fused_w2_weight.shape[1] // a0,
                a0,
                b0,
            ])

            shared_gate_up_weight = torch.cat((shared_gate_weight, shared_up_weight), 0)
            if tp_size > 1 and not self._experts_pre_sharded:
                _n = shared_gate_up_weight.shape[0] // tp_size
                shared_gate_up_weight = shared_gate_up_weight[
                    tp_rank * _n:(tp_rank + 1) * _n, :
                ].contiguous()
            shared_gate_up_weight = shared_gate_up_weight.npu()
            # shared_gate_up_weight = torch_npu.npu_format_cast(
            #     shared_gate_up_weight,
            #     ACL_FORMAT_FRACTAL_NZ,
            #     customize_dtype=torch.float8_e4m3fn,
            #     input_dtype=torch_npu.float4_e2m1fn_x2,
            # )
            # _weight_debug(f"[loader][NZ]{shared_gate_up_weight.shape=}")
            # shared_gate_up_weight = shared_gate_up_weight.reshape([
            #     shared_gate_up_weight.shape[1] // b0,
            #     shared_gate_up_weight.shape[0] // a0,
            #     a0,
            #     b0,
            #     ])
            # _weight_debug(f"[loader][NZ1]{shared_gate_up_weight.shape=}")
            if tp_size > 1 and not self._experts_pre_sharded:
                _k = shared_down_weight.shape[1] // tp_size
                shared_down_weight = shared_down_weight[
                    :, tp_rank * _k:(tp_rank + 1) * _k
                ].contiguous()
            shared_down_weight = shared_down_weight.npu()
            # shared_down_weight = torch_npu.npu_format_cast(
            #     shared_down_weight,
            #     ACL_FORMAT_FRACTAL_NZ,
            #     customize_dtype=torch.float8_e4m3fn,
            #     input_dtype=torch_npu.float4_e2m1fn_x2,
            # )
            # _weight_debug(f"[loader][NZ]{shared_down_weight.shape=}")
            # shared_down_weight = shared_down_weight.reshape([
            #     shared_down_weight.shape[1] // b0,
            #     shared_down_weight.shape[0] // a0,
            #     a0,
            #     b0,
            #     ])
            # _weight_debug(f"[loader][NZ1]{shared_down_weight.shape=}")

            routed_n = self.model_args.moe_intermediate_size // tp_size
            expected_packed_shapes = {
                "routed gate/up": (
                    local_experts,
                    self.model_args.hidden_size // b0 // 2,
                    routed_n * 2 // a0,
                    a0,
                    b0,
                ),
                "routed down": (
                    local_experts,
                    routed_n // b0 // 2,
                    self.model_args.hidden_size // a0,
                    a0,
                    b0,
                ),
                "shared gate/up": (
                    routed_n * 2,
                    self.model_args.hidden_size,
                ),
                "shared down": (
                    self.model_args.hidden_size,
                    routed_n,
                ),
            }
            packed_tensors = {
                "routed gate/up": fused_w13_weight,
                "routed down": fused_w2_weight,
                "shared gate/up": shared_gate_up_weight,
                "shared down": shared_down_weight,
            }
            for label, tensor in packed_tensors.items():
                expected = expected_packed_shapes[label]
                if tuple(tensor.shape) != expected:
                    raise RuntimeError(
                        f"MoE {label} packed NZ shape mismatch at layer "
                        f"{layer_idx}: actual={tuple(tensor.shape)}, "
                        f"expected={expected}"
                    )

            fused_w13_weight_scale = fused_w13_weight_scale.reshape([fused_w13_weight_scale.shape[0], fused_w13_weight_scale.shape[1], fused_w13_weight_scale.shape[2] // 2, 2])
            fused_w2_weight_scale = fused_w2_weight_scale.reshape([fused_w2_weight_scale.shape[0], fused_w2_weight_scale.shape[1], fused_w2_weight_scale.shape[2] // 2, 2])

            shared_gate_up_weight_scale = torch.cat((shared_gate_weight_scale, shared_up_weight_scale), 0)
            # shared_gate_up_weight_scale = shared_gate_up_weight_scale.reshape([shared_gate_up_weight_scale.shape[0], shared_gate_up_weight_scale.shape[1] // 2, 2])
            # shared_down_weight_scale = shared_down_weight_scale.reshape([shared_down_weight_scale.shape[0], shared_down_weight_scale.shape[1] // 2, 2])


            if tp_size > 1 and not self._experts_pre_sharded:
                _n = fused_w13_weight_scale.shape[1] // tp_size
                fused_w13_weight_scale = fused_w13_weight_scale[:, tp_rank * _n:(tp_rank + 1) * _n, :, :].clone()
                _n = fused_w2_weight_scale.shape[2] // tp_size
                fused_w2_weight_scale = fused_w2_weight_scale[:, :, tp_rank * _n:(tp_rank + 1) * _n, :].clone()
                _n = shared_gate_up_weight_scale.shape[0] // tp_size
                shared_gate_up_weight_scale = shared_gate_up_weight_scale[tp_rank * _n:(tp_rank + 1) * _n, ...].clone()
                _n = shared_down_weight_scale.shape[1] // tp_size
                shared_down_weight_scale = shared_down_weight_scale[:, tp_rank * _n:(tp_rank + 1) * _n].clone()

            final_weight_dict[fused_w13_weight_out] = fused_w13_weight.to(device)
            final_weight_dict[fused_w13_scale_out]  = fused_w13_weight_scale.to(device)
            final_weight_dict[w2_weight_out]  = fused_w2_weight.to(device)
            final_weight_dict[w2_scale_out]   = fused_w2_weight_scale.to(device)
            # print(f"{shared_up_weight_key=}")
            # print(f"{shared_down_weight_key=}")
            final_weight_dict[shared_gate_up_weight_key] = shared_gate_up_weight.to(device)
            final_weight_dict[shared_down_weight_key] = shared_down_weight.to(device)
            final_weight_dict[shared_gate_up_weight_scale_key] = shared_gate_up_weight_scale.to(device)
            final_weight_dict[shared_down_weight_scale_key] = shared_down_weight_scale.to(device)

            # Remove the now-fused per-expert keys to avoid stale duplicates.
            for expert_idx in range(partition.start, partition.stop):
                for suffix in (
                    "gate_proj.weight", "gate_proj.weight_scale",
                    "up_proj.weight", "up_proj.weight_scale",
                    "down_proj.weight", "down_proj.weight_scale",
                ):
                    stale_key = prefix + f"{expert_idx}.{suffix}"
                    final_weight_dict.pop(stale_key, None)

        weight_dict = final_weight_dict
        return weight_dict


def _is_dense_mlp_weight(key: str, layer_idx: int) -> bool:
    """Check if a key is a DenseMLP quantized linear weight (uses batchmatmul)."""
    prefix = f"model.layers.{layer_idx}.mlp."
    return any(
        key == f"{prefix}{proj}.{suffix}"
        for proj in ("gate_proj", "up_proj", "down_proj")
        for suffix in ("weight", "weight_scale")
    )


def load_glm5_2_weights(
    model_dir: str,
    model_args: Optional[ModelArgsGLM5] = None,
    device: str = "cpu",
    tp_size: int = 1,
    tp_rank: int = 0,
    ep_size: int = 1,
    ep_rank: int = 0,
) -> Dict[str, torch.Tensor]:
    """Convenience wrapper to load GLM5.2 weights into a ``weight_dict``.

    Args:
        model_dir: Path to a HuggingFace-format GLM5.2 model directory.
        model_args: Optional ``ModelArgsGLM5`` instance. Defaults to a
            fresh instance if ``None``.
        device: Target device (``"cpu"`` by default).
        tp_size: Tensor parallelism degree (1 = no TP).
        tp_rank: Rank within the TP group.
        ep_size: Expert parallelism degree (1 = all routed experts local).
        ep_rank: Rank within the EP group.

    Returns:
        Dictionary mapping model parameter names to tensors, including
        fused local routed experts. Quantized weights are converted to the
        runtime NZ layout via ``npu_format_cast``.
    """
    _weight_debug(f"[load_glm5_2_weights]{tp_size=}")
    if model_args is None:
        model_args = ModelArgsGLM5()
    weight_dict = WeightLoader(model_args, model_dir).load(
        device=device, tp_size=tp_size, tp_rank=tp_rank,
        ep_size=ep_size, ep_rank=ep_rank,
    )

    n_layers = model_args.num_hidden_layers
    n_dense = min(model_args.first_k_dense_replace, n_layers)

    # ── TP splitting (before format_cast) ────────────────────────────────
    def safe_clone(t):
        try:
            return t.clone()
        except Exception:
            return t
    if tp_size > 1:
        # lm_head: column parallel (split dim 0 = vocab_size)
        w_key = "lm_head.weight"
        if w_key in weight_dict:
            w = weight_dict[w_key]
            n_part = w.shape[0] // tp_size
            weight_dict[w_key] = w[
                tp_rank * n_part:(tp_rank + 1) * n_part
            ].clone()

        for layer_idx in range(n_layers):
            # q_b_proj: column parallel (split dim 0)
            w_key = f"model.layers.{layer_idx}.self_attn.q_b_proj.weight"
            if w_key in weight_dict:
                w = weight_dict[w_key]
                n_part = w.shape[0] // tp_size
                local_w = w[
                    tp_rank * n_part:(tp_rank + 1) * n_part
                ].clone()
                # TP8 produces a square q_b shard [2048, 2048].  On the
                # current A5 loading path that square tensor reaches the
                # MXFP8 NZ packer in [in, out] order; shape adaptation cannot
                # detect the reversal because both dimensions are equal.
                # Native ModelSlim retains the checkpoint source as
                # [out, in].  Restore that contract before NZ packing while
                # leaving weight_scale in its checkpoint [out, in/32] order.
                # Non-square TP shards (for example TP4 [4096, 2048]) already
                # have an unambiguous, validated orientation and are unchanged.
                if local_w.shape[0] == local_w.shape[1]:
                    local_w = local_w.transpose(0, 1).contiguous()
                    _weight_debug(
                        f"[q_b TP square orientation] {w_key=} "
                        f"{tp_size=} {tp_rank=} shape={tuple(local_w.shape)}"
                    )
                weight_dict[w_key] = local_w
            s_key = f"model.layers.{layer_idx}.self_attn.q_b_proj.weight_scale"
            if s_key in weight_dict:
                s = weight_dict[s_key]
                n_part = s.shape[0] // tp_size
                weight_dict[s_key] = s[
                    tp_rank * n_part:(tp_rank + 1) * n_part
                ].clone()

            # kv_b_proj: column parallel (split dim 0)
            w_key = f"model.layers.{layer_idx}.self_attn.kv_b_proj.weight"
            if w_key in weight_dict:
                w = weight_dict[w_key]
                n_part = w.shape[0] // tp_size
                weight_dict[w_key] = w[
                    tp_rank * n_part:(tp_rank + 1) * n_part
                ].clone()

            # o_proj: row parallel (split dim 1)
            w_key = f"model.layers.{layer_idx}.self_attn.o_proj.weight"
            if w_key in weight_dict:
                w = weight_dict[w_key]
                if w.shape[1] % tp_size != 0:
                    raise ValueError(
                        f"Attention o_proj input dimension {w.shape[1]} is "
                        f"not divisible by tp_size={tp_size}: key={w_key}, "
                        f"shape={tuple(w.shape)}"
                    )
                k_part = w.shape[1] // tp_size
                weight_dict[w_key] = w[
                    :, tp_rank * k_part:(tp_rank + 1) * k_part
                ].clone()
            s_key = f"model.layers.{layer_idx}.self_attn.o_proj.weight_scale"
            if s_key in weight_dict:
                s = weight_dict[s_key]
                if s.shape[1] % tp_size != 0:
                    raise ValueError(
                        f"Attention o_proj scale K dimension {s.shape[1]} is "
                        f"not divisible by tp_size={tp_size}: key={s_key}, "
                        f"shape={tuple(s.shape)}"
                    )
                k_part = s.shape[1] // tp_size
                weight_dict[s_key] = s[
                    :, tp_rank * k_part:(tp_rank + 1) * k_part
                ].clone()

        for layer_idx in range(n_dense):
            for proj in ("gate_proj", "up_proj"):
                w_key = f"model.layers.{layer_idx}.mlp.{proj}.weight"
                if w_key in weight_dict:
                    # Checkpoint FP4 weights are packed ND [N, K/2].
                    # gate/up are column-parallel, so shard the original N
                    # dimension.  Do not transpose here: the subsequent
                    # ND->NZ conversion expects the checkpoint's [N, K/2]
                    # element order.
                    w = weight_dict[w_key]
                    if w.shape[0] % tp_size != 0:
                        raise ValueError(
                            f"Dense {proj} output dimension {w.shape[0]} is "
                            f"not divisible by tp_size={tp_size}: key={w_key}, "
                            f"shape={tuple(w.shape)}"
                        )
                    print(f"[gate_proj/up_proj]w{w.shape=}")
                    n_part = w.shape[0] // tp_size
                    weight_dict[w_key] = w[
                        tp_rank * n_part:(tp_rank + 1) * n_part, :
                    ].clone()
                print(f"[gate_proj/up_proj]{weight_dict[w_key].shape=}")

                s_key = f"model.layers.{layer_idx}.mlp.{proj}.weight_scale"
                if s_key in weight_dict:
                    s = weight_dict[s_key]
                    if s.shape[0] % tp_size != 0:
                        raise ValueError(
                            f"Dense {proj} scale output dimension {s.shape[0]} "
                            f"is not divisible by tp_size={tp_size}: "
                            f"key={s_key}, shape={tuple(s.shape)}"
                        )
                    print(f"[gate_proj/up_proj]s{weight_dict[s_key].shape=}")
                    n_part = s.shape[0] // tp_size
                    weight_dict[s_key] = s[tp_rank * n_part:(tp_rank + 1) * n_part].clone()
                _weight_debug(f"[gate_proj/up_proj]{weight_dict[s_key].shape=}")

            w_key = f"model.layers.{layer_idx}.mlp.down_proj.weight"
            if w_key in weight_dict:
                # down_proj is row-parallel.  Its checkpoint layout is also
                # [N, K/2], so shard packed K in dim 1 and preserve N.
                w = weight_dict[w_key]
                if w.shape[1] % tp_size != 0:
                    raise ValueError(
                        f"Dense down_proj packed K dimension {w.shape[1]} is "
                        f"not divisible by tp_size={tp_size}: key={w_key}, "
                        f"shape={tuple(w.shape)}"
                    )
                k_part = w.shape[1] // tp_size
                weight_dict[w_key] = w[
                    :, tp_rank * k_part:(tp_rank + 1) * k_part
                ].clone()

            s_key = f"model.layers.{layer_idx}.mlp.down_proj.weight_scale"
            if s_key in weight_dict:
                s = weight_dict[s_key]
                if s.shape[1] % tp_size != 0:
                    raise ValueError(
                        f"Dense down_proj scale K dimension {s.shape[1]} is "
                        f"not divisible by tp_size={tp_size}: key={s_key}, "
                        f"shape={tuple(s.shape)}"
                    )
                kg_part = s.shape[1] // tp_size
                weight_dict[s_key] = s[:, tp_rank * kg_part:(tp_rank + 1) * kg_part].clone()
                

        # Expert & shared-expert TP split is done inside WeightLoader.load()
        # (early split after NZ format-cast) to avoid OOM from holding the
        # full un-split expert tensors for all layers on device at once.

    # ── Convert DenseMLP quantized weights to NZ format ──────────────────
    # Checkpoint stores FP4 packed weight as 2D [N, K/2] uint8.
    # The batchmatmul kernel needs 4D NZ format [N/16, K/32, 16, 32].
    # This matches what vLLM provides after its process_weights_after_loading.
    for layer_idx in range(n_dense):
        gate_w = weight_dict[f"model.layers.{layer_idx}.mlp.gate_proj.weight"]
        up_w = weight_dict[f"model.layers.{layer_idx}.mlp.up_proj.weight"]
        if gate_w.shape != up_w.shape:
            raise RuntimeError(
                "Dense gate/up packed weight shapes do not match: "
                f"layer={layer_idx}, gate={tuple(gate_w.shape)}, "
                f"up={tuple(up_w.shape)}"
            )
        # gate_w/up_w are [N/tp_size, packed_K] after TP slicing. SwiGLU
        # fuses the two output projections, so concatenate N (dim 0), not the
        # packed input dimension. For TP=1 this is [24576, 3072].
        fused = torch.empty(
            [gate_w.shape[0] * 2, gate_w.shape[1]],
            dtype=gate_w.dtype,
            device=gate_w.device,
        )
        fused[: gate_w.shape[0], :] = gate_w
        fused[gate_w.shape[0] :, :] = up_w
        # print(f"{gate_w.shape=} {fused.shape=}", flush=True)
        wkey = f"model.layers.{layer_idx}.mlp.gate_up_proj.weight"
        weight_dict[wkey] = fused
        _weight_debug(f"[FUSED W] {wkey=} {fused.shape=}")
        gate_ws = weight_dict[f"model.layers.{layer_idx}.mlp.gate_proj.weight_scale"]
        up_ws = weight_dict[f"model.layers.{layer_idx}.mlp.up_proj.weight_scale"]
        if gate_ws.shape != up_ws.shape:
            raise RuntimeError(
                "Dense gate/up scale shapes do not match: "
                f"layer={layer_idx}, gate={tuple(gate_ws.shape)}, "
                f"up={tuple(up_ws.shape)}"
            )
        fused_s =  torch.empty([gate_ws.shape[0] * 2, gate_ws.shape[1]], dtype=gate_ws.dtype, device=gate_ws.device)
        # print(f"{gate_ws.shape=} {fused.shape=}", flush=True)
        fused_s[:gate_ws.shape[0],:] = gate_ws
        fused_s[gate_ws.shape[0]:,:] = up_ws
        s_key = f"model.layers.{layer_idx}.mlp.gate_up_proj.weight_scale"
        weight_dict[s_key] = fused_s

        _weight_debug(f"[FUSED WS] {s_key=} {fused_s.shape=}")
        # for proj in ("gate_up_proj", "down_proj"):
        #     w_key = f"model.layers.{layer_idx}.mlp.{proj}.weight"
        #     if w_key in weight_dict:
        #         w = weight_dict[w_key]
        #         #少一次转置(加快速度，结果不进行精度对比)
        #         w = torch_npu.npu_format_cast(
        #             w, 29,
        #             customize_dtype=torch.float8_e4m3fn,
        #             input_dtype=torch_npu.float4_e2m1fn_x2,
        #         )
        #         # npu_format_cast keeps the checkpoint's 2D PyTorch shape.
        #         # Reshape it to exactly the 4D parameter layout declared by
        #         # Glm52DenseMLP/Linear. FP4x2 packs two logical values in one
        #         # byte, which is why the first outer dimension is halved.
        #         gate_n = model_args.intermediate_size // tp_size
        #         if proj == "gate_up_proj":
        #             expected_shape = (
        #                 model_args.hidden_size // 32 // 2,
        #                 gate_n * 2 // 16,
        #                 16,
        #                 32,
        #             )
        #         else:
        #             expected_shape = (
        #                 gate_n // 32 // 2,
        #                 model_args.hidden_size // 16,
        #                 16,
        #                 32,
        #             )
        #         expected_numel = math.prod(expected_shape)
        #         if w.numel() != expected_numel:
        #             raise RuntimeError(
        #                 "Dense packed weight cannot be reshaped to the model "
        #                 f"layout: key={w_key}, source_shape={tuple(w.shape)}, "
        #                 f"source_numel={w.numel()}, target_shape={expected_shape}, "
        #                 f"target_numel={expected_numel}"
        #             )
        #         weight_dict[w_key] = w.view(expected_shape)
        #
        #     # ── Scale: checkpoint [N, S] → kernel [N, ceil(K/64), 2] ────
        #     # The kernel's MX scale layout uses group_size=64 with
        #     # MX_SCALE_COPY_GROUP_NUM=2 copies per group for vectorized access.
        #     s_key = f"model.layers.{layer_idx}.mlp.{proj}.weight_scale"
        #     if s_key in weight_dict:
        #         s = weight_dict[s_key]
        #         # # Activation K for each projection:
        #         # #   gate/up: hidden_size (not halved by dynamic_mx_quant, not TP-split)
        #         # #   down:    ffn_size // tp_size (row-parallel, split by TP + column-parallel cascade)
        #         # ffn_size = model_args.intermediate_size // 2
        #         # k_dim = (
        #         #     model_args.hidden_size
        #         #     if proj in ("gate_proj", "up_proj")
        #         #     else ffn_size // tp_size
        #         # )
        #         # n_groups_kernel = (k_dim + 63) // 64  # ceil(K / 64)
        #         # n_groups_ckpt = s.shape[-1]
        #
        #         # if n_groups_ckpt != n_groups_kernel:
        #         #     # Checkpoint stores finer-grained scales (e.g. group_size=16).
        #         #     # Merge adjacent groups via max (conservative for E8M0).
        #         #     factor = n_groups_ckpt // n_groups_kernel
        #         #     s = s.reshape(*s.shape[:-1], n_groups_kernel, factor).amax(dim=-1)
        #         _weight_debug(f"[RESHAPE S]{s_key=} {s.shape=}")
        #         if len(s.shape) == 2:
        #             s = s.reshape(s.shape[0], s.shape[1] // 2, 2)
        #         # Add MX scale copy group dimension: [N, ceil(K/64)] → [N, ceil(K/64), 2]
        #         weight_dict[s_key] = s#s.unsqueeze(-1).expand(-1, -1, 2).clone()

    return weight_dict
