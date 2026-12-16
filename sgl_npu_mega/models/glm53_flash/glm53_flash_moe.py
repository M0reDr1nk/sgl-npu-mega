"""GLM-5.3-Flash TP-local MoE executor (shared by Verify and Draft) and Verify MoE capture contracts."""

from types import SimpleNamespace

import torch

from sgl_npu_mega.layers.quant_linear import native_mxfp8_expert_weights
from .glm53_flash_model_args import MAX_SERVING_BATCH_SIZE, ModelArgsGLM5_3Flash
from .operators import cast_tensor
from .operators.glm53_flash_moe_ops import extract_glm53_flash_mx_mlp_weights, forward_glm53_flash_fused_mx_mlp

# Built-in CANN MoeInitRoutingV3 outperforms direct route at BS16 (768 routes); keep AscendC for <=512 routes.
_DIRECT_ROUTE_MAX_ROUTES = 512
MTP5_BS16_ROWS = 16 * (5 + 1)
_SHARED_ROUTE_ROWS = frozenset(bs * (steps + 1) for bs in (1, 2, 4, 8, 16) for steps in range(3, 8))


def _unquantized_gate(gate):
    if any(getattr(gate, name, None) is not None for name in ("weight_scale", "weight_scale_inv", "input_scale", "scale")):
        return False
    method = getattr(gate, "quant_method", None)
    if method is None:
        return True
    try:
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    except ImportError:
        return False
    return type(method) is UnquantizedLinearMethod


def _router_logits(gate, hidden, num_experts):
    weight = getattr(gate, "weight", None)
    if (
        hidden.device.type == "npu" and hidden.ndim == 2 and getattr(gate, "bias", None) is None
        and isinstance(weight, torch.Tensor) and weight.ndim == 2 and weight.is_contiguous()
        and weight.device == hidden.device and weight.dtype == hidden.dtype == torch.bfloat16
        and weight.shape == (num_experts, hidden.shape[-1]) and hasattr(torch.ops.aten.mm, "dtype")
        and _unquantized_gate(gate)
    ):
        return torch.ops.aten.mm.dtype(hidden, weight.t(), out_dtype=torch.float32)
    return cast_tensor(gate(hidden, None), torch.float32)


def _route_quant(hidden):
    import torch_npu
    from bladert.graph.capture import UnsupportedNativeCapture

    x, scale = torch_npu.npu_dynamic_mx_quant(hidden, dst_type=torch.float8_e4m3fn, scale_alg=1)
    rows, width = hidden.shape
    if scale.shape not in ((rows, width // 32), (rows, width // 64, 2)) or not scale.is_contiguous():
        raise UnsupportedNativeCapture("GLM-5.3-Flash requires contiguous group-32 MX scales")
    return x, scale.view(rows, width // 64, 2)


class Glm53FlashLocalMoE:
    """Execute local expert compute over read-only borrowed host MoE weights; outer Decoder handles TP reduction."""

    def __init__(self, moe, *, max_rows=MAX_SERVING_BATCH_SIZE):
        weights = self.validate_weights(moe)
        self.moe, self.max_rows, self.device = moe, max_rows, weights[0].device
        raw_bias = getattr(getattr(getattr(moe, "topk", None), "topk_config", None), "correction_bias", None)
        self._correction_bias_fp32 = (
            (raw_bias.detach() if raw_bias.dtype == torch.float32 else raw_bias.detach().to(torch.float32).contiguous())
            if isinstance(raw_bias, torch.Tensor) else None
        )
        self.borrowed = (*moe.parameters(), *moe.buffers(), *((self._correction_bias_fp32,) if self._correction_bias_fp32 is not None else ()))
        self._shared_mx_weights = extract_glm53_flash_mx_mlp_weights(moe.shared_experts)

    @staticmethod
    def validate_weights(moe):
        from sglang.srt.layers.moe import get_moe_a2a_backend

        if (
            not get_moe_a2a_backend().is_none() or moe.reduce_results or moe.tp_size not in (1, 2, 4, 8)
            or moe.shared_experts is None or (moe.tp_size > 1 and moe._shared_expert_tp1)
            or moe._fuse_shared_experts_inside_sbo or moe.num_fused_shared_experts != 0 or getattr(moe, "is_hash", False)
        ):
            raise ValueError("GLM-5.3-Flash requires local routed and TP-sharded shared experts")
        cfg = ModelArgsGLM5_3Flash
        return native_mxfp8_expert_weights(
            moe.experts, moe.tp_size, hidden_size=cfg.hidden_size,
            moe_intermediate_size=cfg.moe_intermediate_size, num_experts=cfg.n_routed_experts,
        )

    def _forward_shared(self, capture, hidden, *, pre_quant=None):
        if capture is not None and hidden.device.type == "npu":
            if (fused := forward_glm53_flash_fused_mx_mlp(capture, self.moe.shared_experts, hidden, extracted=self._shared_mx_weights, pre_quant=pre_quant)) is not None:
                return fused
        return self.moe._forward_shared_experts(hidden)

    def _forward_fused_finalize(self, hidden, *, capture):
        """Fold routed_scaling_factor into MoeGatingTopK and fuse shared_experts via MoeFinalizeRoutingV2 skip1."""
        moe = self.moe
        scale, gate, topk, experts = (getattr(moe, n, None) for n in ("routed_scaling_factor", "gate", "topk", "experts"))
        topk_cfg = getattr(topk, "topk_config", None)
        if (
            isinstance(scale, bool) or not isinstance(scale, (int, float)) or gate is None or topk_cfg is None or experts is None
            or getattr(topk_cfg, "scoring_func", None) != "sigmoid" or getattr(topk_cfg, "top_k", None) != 8
            or getattr(topk_cfg, "num_shared_topk_slots", 0) != 0 or getattr(experts, "expert_location_dispatch_info", None) is not None
            or getattr(experts, "_dwdp_bound", False) or getattr(experts, "moe_ep_size", 1) != 1
        ):
            return None
        from sglang.srt.hardware_backend.npu.moe import standard_dispatch as ascend_dispatch
        from sglang.srt.hardware_backend.npu.moe.routing import npu_moe_init_routing
        from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo, AscendRunnerInput
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
        from sglang.srt.layers.moe.topk import routing_simulation_enabled

        if routing_simulation_enabled() or type(getattr(experts, "dispatcher", None)) is not StandardDispatcher:
            return None
        if any(getattr(experts.dispatcher, n, None) for n in ("_pre_dispatch_hooks", "_post_dispatch_hooks", "_pre_combine_hooks", "_post_combine_hooks")):
            return None
        runner = getattr(getattr(experts, "quant_method", None), "runner", None)
        runner_core = getattr(runner, "runner_core", None)
        if runner is None or runner_core is None or getattr(runner, "lora_enabled", False) or not getattr(runner, "runner_backend", None) or not runner.runner_backend.is_ascend():
            return None
        quant_mode, tp_all_gather, group_list_type = ascend_dispatch.get_routing(experts)
        bias = topk_cfg.correction_bias
        if tp_all_gather or bias is None:
            return None

        router_logits = _router_logits(gate, hidden, experts.moe_runner_config.num_experts)
        bias = self._correction_bias_fp32 if (self._correction_bias_fp32 is not None and self._correction_bias_fp32.device == bias.device) else cast_tensor(bias, torch.float32)
        use_grouped = bool(topk_cfg.use_grouped_topk)
        topk_weights, topk_ids, _ = torch.ops.npu.npu_moe_gating_top_k(
            router_logits, topk_cfg.top_k, bias=bias,
            k_group=topk_cfg.topk_group if use_grouped else 1, group_count=topk_cfg.num_expert_group if use_grouped else 1,
            group_select_mode=1 if use_grouped else 0, renorm=0, norm_type=1, out_flag=False, routed_scaling_factor=float(scale), eps=1e-20,
        )
        routed = shared_pre_quant = None
        if quant_mode == 3 and group_list_type == 1 and topk_ids.numel() <= _DIRECT_ROUTE_MAX_ROUTES:
            from sgl_npu_mega.operators.ascendc.moe_init_routing import ASCENDC_OPS, _within_direct_window, try_direct_route

            num_experts = experts.moe_runner_config.num_experts
            if ASCENDC_OPS is not None and self._shared_mx_weights is not None and _within_direct_window(hidden, topk_ids, num_experts, capture, max_routes=_DIRECT_ROUTE_MAX_ROUTES):
                shared_pre_quant = _route_quant(hidden)
            direct = try_direct_route(
                hidden, topk_ids, num_experts, capture, pre_quant=shared_pre_quant, max_routes=_DIRECT_ROUTE_MAX_ROUTES,
                share_rows=hidden.shape[1] == ModelArgsGLM5_3Flash.hidden_size and hidden.shape[0] in _SHARED_ROUTE_ROWS,
            )
            if direct is not None:
                routed = SimpleNamespace(hidden_states=direct[0], expanded_row_idx=direct[1], expert_tokens=direct[2], scale=direct[3])
        if (
            routed is None and capture is not None and quant_mode == 3 and group_list_type == 1
            and hidden.shape[0] == MTP5_BS16_ROWS and self._shared_mx_weights is not None
        ):
            # Use the direct path's full-mantissa scales for both expert branches.
            shared_pre_quant = _route_quant(hidden)
            routed = npu_moe_init_routing(
                shared_pre_quant[0], topk_ids, experts.moe_runner_config.num_experts,
                quant_mode=3, scale=shared_pre_quant[1], active_num=topk_ids.numel(),
            )
        elif routed is None:
            routed = npu_moe_init_routing(hidden, topk_ids, experts.moe_runner_config.num_experts, quant_mode=quant_mode, active_num=topk_ids.numel())
        # Run shared experts after routing to avoid overlapping workspace lifetimes and keep BS16 within the 960 MiB shared arena.
        shared = self._forward_shared(capture, hidden, pre_quant=shared_pre_quant)
        if not isinstance(shared, torch.Tensor) or shared.dtype != torch.bfloat16 or shared.shape != hidden.shape:
            raise ValueError("GLM-5.3-Flash shared_experts output mismatch in overlap MoE path")
        quant_info = AscendQuantInfo(
            w13_weight=experts.w13_weight, w2_weight=experts.w2_weight,
            w13_weight_scale=experts.w13_weight_scale, w2_weight_scale=experts.w2_weight_scale,
            **{k: getattr(experts, k, None) for k in ("w13_weight_offset", "w2_weight_offset", "w13_scale_bias", "w2_scale_bias", "w2_weight_bias")},
        )
        runner_input = AscendRunnerInput(
            hidden_states=routed.hidden_states, hidden_states_scale=routed.scale,
            expert_tokens=routed.expert_tokens, group_list_type=group_list_type,
        )
        runner_output = runner_core.run(runner_input, quant_info, {})
        return torch.ops.npu.npu_moe_finalize_routing(
            runner_output.hidden_states.contiguous(), skip1=shared.contiguous(), skip2=None, bias=None,
            scales=topk_weights.contiguous(), expanded_src_to_dst_row=routed.expanded_row_idx,
            export_for_source_row=topk_ids, drop_pad_mode=2,
        )

    def __call__(self, hidden):
        if hidden.ndim != 2 or not 1 <= hidden.shape[0] <= self.max_rows or hidden.shape[1] != ModelArgsGLM5_3Flash.hidden_size or hidden.dtype != torch.bfloat16 or hidden.device != self.device:
            raise ValueError("GLM-5.3-Flash local MoE received an incompatible BF16 token batch")
        try:
            from bladert.graph.capture import current_capture
            capture = current_capture()
        except ImportError:
            capture = None
        if capture is not None and hidden.device.type == "npu":
            if (fused := self._forward_fused_finalize(hidden, capture=capture)) is not None:
                return fused
        return self.moe.experts(hidden, self.moe._gate_and_topk(hidden, None, None, False)) * self.moe.routed_scaling_factor + self._forward_shared(capture, hidden)


def glm53_flash_verify_moe_ops(rows):
    from sgl_npu_mega.operators.native.clipped_swiglu import LazyClippedSwiglu
    from sgl_npu_mega.operators.native.matmul_v3 import MatMulV3
    from sgl_npu_mega.operators.native.swiglu_group_quant import swiglu_group_quant
    from .operators.glm53_flash_native_contracts import (
        Glm53FlashFinalize, Glm53FlashGroupedMatmul, Glm53FlashMoeGatingTopK,
        Glm53FlashPreQuantRoute, Glm53FlashRoute, Glm53FlashRouterMatMul,
    )
    from .operators.glm53_flash_target_ops import Glm53FlashVerifyMatMul

    ops = {
        "npu::npu_clipped_swiglu": LazyClippedSwiglu(max_gate_up=24576),
        "npu::npu_moe_init_routing_v2": Glm53FlashRoute,
        "npu::npu_grouped_matmul": Glm53FlashGroupedMatmul,
        "npu::swiglu_group_quant": swiglu_group_quant(routed_rows=rows * 8, num_experts=ModelArgsGLM5_3Flash.n_routed_experts),
        "npu::npu_moe_finalize_routing": Glm53FlashFinalize,
        "npu::npu_moe_gating_top_k": Glm53FlashMoeGatingTopK,
        **{n: [*Glm53FlashRouterMatMul, Glm53FlashVerifyMatMul, *MatMulV3[1:]] for n in ("aten::linear", "aten::matmul", "aten::mm", "aten::mm.dtype")},
    }
    if rows == MTP5_BS16_ROWS:
        from sgl_npu_mega.operators.native.rms_norm_dynamic_mx_quant import RmsNormDynamicMxQuant

        ops["npu::npu_moe_init_routing_v2"] = (0, {
            "float8_e4m3fn": Glm53FlashPreQuantRoute,
            "bfloat16": ops["npu::npu_moe_init_routing_v2"],
        })
        # Two rows per AIV on all A5 variants, keeping the mTailCores == 0 check.
        ops["npu::npu_rms_norm_dynamic_mx_quant"] = RmsNormDynamicMxQuant.derive(core_num=rows // 2)
    return ops
