"""GLM-5.3-Flash MXFP8 projections, local experts and native MoE capture."""

import torch

from sgl_npu_mega.layers.quant_linear import (
    mx_linear,
    mxfp8_projection,
    native_mx_linear_weights,
)

from .glm53_flash_bridge import MAX_SERVING_BATCH_SIZE, ModelArgsGLM5_3Flash
from .glm53_flash_cache import cast_tensor
from .glm53_flash_compat import direct_route_enabled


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


def extract_glm53_flash_mx_mlp_weights(mlp):
    gate_up, down = getattr(mlp, "gate_up_proj", None), getattr(mlp, "down_proj", None)
    if getattr(mlp, "swiglu_limit", None) != 10.0 or gate_up is None or down is None or getattr(gate_up, "bias", None) is not None or getattr(down, "bias", None) is not None:
        return None
    try:
        w_gu, s_gu = native_mx_linear_weights(gate_up)
        w_down, s_down = native_mx_linear_weights(down)
    except (AttributeError, ValueError):
        return None
    if w_gu.device != w_down.device or w_gu.shape[1] % 128 != 0 or w_down.shape[0] * 2 != w_gu.shape[1]:
        return None
    return (gate_up, down, gate_up.weight, gate_up.weight_scale_inv, down.weight, down.weight_scale_inv, w_gu, s_gu, w_down, s_down)


def forward_glm53_flash_fused_mx_mlp(capture, mlp, hidden, *, extracted=None, pre_quant=None):
    from bladert.graph.capture import UnsupportedNativeCapture

    from sgl_npu_mega.operators.native.swiglu_mx_quant import record_swiglu_mx_quant, supports_swiglu_mx_quant

    extracted = extract_glm53_flash_mx_mlp_weights(mlp) if extracted is None else extracted
    if extracted is None:
        return None
    gu_m, dn_m, w_gu_o, s_gu_o, w_dn_o, s_dn_o, w_gu, s_gu, w_dn, s_dn = extracted
    if (
        gu_m.weight is not w_gu_o or gu_m.weight_scale_inv is not s_gu_o or dn_m.weight is not w_dn_o or dn_m.weight_scale_inv is not s_dn_o
        or not isinstance(hidden, torch.Tensor) or hidden.device.type != "npu" or hidden.device != w_gu.device
        or hidden.dtype != torch.bfloat16 or hidden.ndim != 2 or not 1 <= hidden.shape[0] <= 128
        or hidden.shape[1] != w_gu.shape[0] or not hidden.is_contiguous()
        or (pre_quant is None and not supports_swiglu_mx_quant())
    ):
        return None
    if pre_quant is not None:
        x_q, x_s = pre_quant
        if x_q.device != w_gu.device or x_s.device != w_gu.device or x_q.dtype != torch.float8_e4m3fn or x_q.shape != hidden.shape or x_s.shape != (hidden.shape[0], hidden.shape[1] // 64, 2):
            return None
        gate_up = mxfp8_projection(x_q, w_gu, x_s, s_gu, torch.bfloat16)
    else:
        gate_up = mx_linear(hidden, w_gu, s_gu)
    try:
        act_q, act_s = record_swiglu_mx_quant(capture, gate_up, clamp_limit=float(mlp.swiglu_limit))
    except UnsupportedNativeCapture:
        if callable(act_fn := getattr(mlp, "act_fn", None)):
            return mx_linear(act_fn(gate_up), w_dn, s_dn)
        raise
    return mxfp8_projection(act_q, w_dn, act_s, s_dn, torch.bfloat16)


MTP5_BS16_ROWS = 16 * (5 + 1)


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
        self.direct_route = direct_route_enabled()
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

    def _forward_fused_finalize(self, hidden, *, capture, allow_direct=True):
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

        num_experts = experts.moe_runner_config.num_experts
        router_logits = _router_logits(gate, hidden, num_experts)
        bias = self._correction_bias_fp32 if (self._correction_bias_fp32 is not None and self._correction_bias_fp32.device == bias.device) else cast_tensor(bias, torch.float32)
        use_grouped = bool(topk_cfg.use_grouped_topk)
        topk_weights, topk_ids, _ = torch.ops.npu.npu_moe_gating_top_k(
            router_logits, topk_cfg.top_k, bias=bias,
            k_group=topk_cfg.topk_group if use_grouped else 1, group_count=topk_cfg.num_expert_group if use_grouped else 1,
            group_select_mode=1 if use_grouped else 0, renorm=0, norm_type=1, out_flag=False, routed_scaling_factor=float(scale), eps=1e-20,
        )
        shared_pre_quant = None
        direct = None
        if (
            allow_direct and self.direct_route and capture is not None and quant_mode == 3 and group_list_type == 1
            and 0 < topk_ids.numel() <= 512 and topk_ids.shape == (hidden.shape[0], 8)
            and num_experts == ModelArgsGLM5_3Flash.n_routed_experts
            and bias.shape == (num_experts,) and bias.dtype == torch.float32
            and bias.device == hidden.device and bias.is_contiguous()
        ):
            from sgl_npu_mega.operators.ascendc.moe_init_routing import try_direct_route

            direct = try_direct_route(hidden, topk_ids, num_experts, capture, share_rows=True, max_routes=512)
        if direct is not None:
            # Match GroupedMatmul's E8M0 scale pairs and I64 counts, and Finalize's row-major inverse.
            expanded, inverse, counts, expanded_scale = direct
        else:
            if (
                capture is not None and quant_mode == 3 and group_list_type == 1
                and hidden.shape[0] == MTP5_BS16_ROWS and self._shared_mx_weights is not None
            ):
                # Reuse the quantized input for both expert branches at 96 rows.
                shared_pre_quant = _route_quant(hidden)
                routed = npu_moe_init_routing(
                    shared_pre_quant[0], topk_ids, num_experts,
                    quant_mode=3, scale=shared_pre_quant[1], active_num=topk_ids.numel(),
                )
            else:
                routed = npu_moe_init_routing(hidden, topk_ids, num_experts, quant_mode=quant_mode, active_num=topk_ids.numel())
            expanded, inverse, counts, expanded_scale = (
                routed.hidden_states, routed.expanded_row_idx, routed.expert_tokens, routed.scale,
            )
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
            hidden_states=expanded, hidden_states_scale=expanded_scale,
            expert_tokens=counts, group_list_type=group_list_type,
        )
        runner_output = runner_core.run(runner_input, quant_info, {})
        return torch.ops.npu.npu_moe_finalize_routing(
            runner_output.hidden_states.contiguous(), skip1=shared.contiguous(), skip2=None, bias=None,
            scales=topk_weights.contiguous(), expanded_src_to_dst_row=inverse,
            export_for_source_row=topk_ids, drop_pad_mode=2,
        )

    def __call__(self, hidden, *, allow_direct=True):
        if hidden.ndim != 2 or not 1 <= hidden.shape[0] <= self.max_rows or hidden.shape[1] != ModelArgsGLM5_3Flash.hidden_size or hidden.dtype != torch.bfloat16 or hidden.device != self.device:
            raise ValueError("GLM-5.3-Flash local MoE received an incompatible BF16 token batch")
        try:
            from bladert.graph.capture import current_capture
            capture = current_capture()
        except ImportError:
            capture = None
        if capture is not None and hidden.device.type == "npu":
            if (fused := self._forward_fused_finalize(hidden, capture=capture, allow_direct=allow_direct)) is not None:
                return fused
        return self.moe.experts(hidden, self.moe._gate_and_topk(hidden, None, None, False)) * self.moe.routed_scaling_factor + self._forward_shared(capture, hidden)


def dense_rms_mx_quant_core_num(rows: int, device=None, *, vector_cores: int | None = None) -> int | None:
    """根据当前设备实际 VectorCore 核数推导满足 mTailCores==0 约束的均衡核数。"""
    if rows <= 0:
        return None
    cores = vector_cores
    if cores is None:
        try:
            from sgl_npu_mega.operators.native.toolkit import _vector_core_count

            if isinstance(device, int):
                dev_index = device
            elif device is not None and getattr(device, "index", None) is not None:
                dev_index = device.index
            else:
                dev_index = torch.npu.current_device()
            cores = _vector_core_count(dev_index)
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError):
            return None
    if cores <= 0:
        return None
    if rows <= cores:
        return rows
    if rows % cores == 0:
        return cores
    # 在 54/64/72 等较大核数设备上保留 96 行 2 行/核融合覆盖，不退化。
    if rows == MTP5_BS16_ROWS and cores >= rows // 2:
        return rows // 2
    return None


def glm53_flash_verify_moe_ops(rows, *, device=None, vector_cores: int | None = None):
    from sgl_npu_mega.operators.native.clipped_swiglu import LazyClippedSwiglu
    from sgl_npu_mega.operators.native.matmul_v3 import MatMulV3
    from sgl_npu_mega.operators.native.swiglu_group_quant import swiglu_group_quant

    from .glm53_flash_ops import (
        Glm53FlashFinalize,
        Glm53FlashGroupedMatmul,
        Glm53FlashMoeGatingTopK,
        Glm53FlashPreQuantRoute,
        Glm53FlashRoute,
        Glm53FlashRouterMatMul,
        Glm53FlashVerifyMatMul,
    )

    ops = {
        "npu::npu_clipped_swiglu": LazyClippedSwiglu(max_gate_up=24576),
        "npu::npu_moe_init_routing_v2": Glm53FlashRoute,
        "npu::npu_grouped_matmul": Glm53FlashGroupedMatmul,
        "npu::swiglu_group_quant": swiglu_group_quant(routed_rows=rows * 8, num_experts=ModelArgsGLM5_3Flash.n_routed_experts),
        "npu::npu_moe_finalize_routing": Glm53FlashFinalize,
        "npu::npu_moe_gating_top_k": Glm53FlashMoeGatingTopK,
        **{n: [*Glm53FlashRouterMatMul, Glm53FlashVerifyMatMul, *MatMulV3[1:]] for n in ("aten::linear", "aten::matmul", "aten::mm", "aten::mm.dtype")},
    }
    if (core_num := dense_rms_mx_quant_core_num(rows, device=device, vector_cores=vector_cores)) is not None:
        from sgl_npu_mega.operators.native.rms_norm_dynamic_mx_quant import RmsNormDynamicMxQuant

        ops["npu::npu_rms_norm_dynamic_mx_quant"] = RmsNormDynamicMxQuant.derive(core_num=core_num)
    if rows == MTP5_BS16_ROWS:
        ops["npu::npu_moe_init_routing_v2"] = (0, {
            "float8_e4m3fn": Glm53FlashPreQuantRoute,
            "bfloat16": ops["npu::npu_moe_init_routing_v2"],
        })
    return ops
