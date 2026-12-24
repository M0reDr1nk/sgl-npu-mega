# SPDX-License-Identifier: Apache-2.0
"""Single-layer golden parity & micro-latency test for mk_dsv41_moe_layer_sk (world=1)."""

from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F

try:
    import bladert as _bladert_probe  # noqa: F401
except ImportError:
    if "/home/xupengpeng/dsv41-vllm-mk/blade-private" not in sys.path:
        sys.path.insert(0, "/home/xupengpeng/dsv41-vllm-mk/blade-private")

from sgl_npu_mega.operators.ascendc.dsv41_moe_layer_sk import (
    get_dsv41_moe_layer_sk_obj,
    pack_mxfp8_scale_l0b,
    pack_w4a8_moe_scales,
    pack_w4a8_w13_tiles,
    pack_w4a8_w2_tiles,
    record_dsv41_moe_layer_sk,
)


def _ref_moe_layer(
    x_hc: torch.Tensor,
    hc_pre: torch.Tensor,
    hc_post: torch.Tensor,
    hc_comb: torch.Tensor,
    norm_w: torch.Tensor,
    router_w: torch.Tensor,
    router_bias: torch.Tensor,
    shd_w13_f: torch.Tensor,
    shd_w2_f: torch.Tensor,
    w13_f: torch.Tensor,
    w2_f: torch.Tensor,
    *,
    top_k: int = 6,
    clamp_limit: float = 10.0,
    routed_scale: float = 1.5,
    eps: float = 1e-20,
) -> torch.Tensor:
    T, H = hc_pre.shape[0], x_hc.shape[1]
    x4 = x_hc.float().view(T, 4, H)
    # 1. HcCollapse + RMSNorm
    xc = torch.einsum("tm,tmh->th", hc_pre.float(), x4)
    inv_rms = torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn = (xc * inv_rms * norm_w.float()).to(torch.bfloat16).float()

    # 2. Router + SqrtSoftplus + Bias + TopK
    logits = F.linear(xn, router_w.float())
    scores = torch.sqrt(F.softplus(logits))
    choice = scores + router_bias.float()
    _, topk_ids = torch.topk(choice, k=top_k, dim=-1)
    raw_w = torch.gather(scores, -1, topk_ids)
    topk_w = raw_w / (raw_w.sum(dim=-1, keepdim=True) + 1e-20) * routed_scale

    # 3. Shared expert
    shd_gu = F.linear(xn, shd_w13_f)
    g, u = shd_gu.chunk(2, dim=-1)
    g = g.clamp(max=clamp_limit)
    u = u.clamp(min=-clamp_limit, max=clamp_limit)
    shd_act = F.silu(g) * u
    shd_out = F.linear(shd_act, shd_w2_f)

    # 4. Routed experts (accepts either float [E, ...] or compact uint8 sign [P, ...] indexed by e % P)
    routed_sum = torch.zeros_like(shd_out)
    p13 = w13_f.shape[0]
    p2 = w2_f.shape[0]
    for t in range(T):
        for k in range(top_k):
            e = int(topk_ids[t, k].item())
            w13_e = w13_f[e % p13].float()
            w2_e = w2_f[e % p2].float()
            gu = F.linear(xn[t : t + 1], w13_e)
            ge, ue = gu.chunk(2, dim=-1)
            ge = ge.clamp(max=clamp_limit)
            ue = ue.clamp(min=-clamp_limit, max=clamp_limit)
            act = F.silu(ge) * ue
            routed_sum[t : t + 1] += topk_w[t, k] * F.linear(act, w2_e)

    # 5. Finalize + HcPost
    y = shd_out + routed_sum
    out4 = torch.einsum("th,ti->tih", y, hc_post.float()) + torch.einsum(
        "tjh,tji->tih", x4, hc_comb.float().view(T, 4, 4)
    )
    return out4.view(T * 4, H).to(torch.bfloat16)


def main() -> None:
    obj = get_dsv41_moe_layer_sk_obj()
    assert obj is not None and obj.is_file(), "Failed to compile mk_dsv41_moe_layer_sk.o"
    print(f"COMPILED_OK: {obj}")

    if not torch.npu.is_available():
        print("NO_NPU: compile-only check passed.")
        return

    import bladert
    from bladert.graph.capture.dag import MegaCapture

    torch.manual_seed(42)
    device = torch.device("npu:0")
    T, H, E, K = 6, 5120, 384, 6
    N_real_g, N_half_g, K2_pad = 9, 10, 320
    shd_n = 288

    # Synthetic small-magnitude inputs/weights (exact 0/1 FP4 values so dequant reference is clean)
    x_hc = (torch.randn((T * 4, H), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    hc_pre = torch.softmax(torch.randn((T, 4), dtype=torch.float32, device=device), dim=-1).contiguous()
    hc_post = torch.softmax(torch.randn((T, 4), dtype=torch.float32, device=device), dim=-1).contiguous()
    hc_comb = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(T, 1, 1).reshape(T, 16).contiguous()
    norm_w = (torch.ones((H,), dtype=torch.bfloat16, device=device) * 0.8).contiguous()
    router_w = (torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
    router_bias = (torch.randn((E,), dtype=torch.float32, device=device) * 0.01).contiguous()

    # Shared expert NON-ZERO MXFP8 weights (small random FP8 values, unit scale = 127)
    shd_w13_f = (torch.randn((shd_n * 2, H), dtype=torch.float32, device=device) * 0.04).to(torch.float8_e4m3fn)
    shd_w13 = shd_w13_f.contiguous()
    shd_w13_sc = pack_mxfp8_scale_l0b(torch.full((shd_n * 2, H // 32), 127, dtype=torch.uint8, device=device))
    shd_w2_f = (torch.randn((H, shd_n), dtype=torch.float32, device=device) * 0.04).to(torch.float8_e4m3fn)
    shd_w2 = shd_w2_f.contiguous()
    shd_w2_sc = pack_mxfp8_scale_l0b(torch.full((H, shd_n // 32), 127, dtype=torch.uint8, device=device))

    # Routed expert NON-ZERO W4A8MXFP weights using SGLang's EXACT prepare_w4a8_mxfp_weight (ZERO-COPY FRACTAL_NZ_C0_16!)
    from sglang.srt.hardware_backend.npu.quantization.moe_utils import prepare_w4a8_mxfp_weight
    P = 16
    sign_13_p = torch.randint(0, 2, (P, N_half_g * 64, H), dtype=torch.uint8, device=device)
    nib_13_p = torch.where(sign_13_p == 0, torch.tensor(0x2, dtype=torch.uint8, device=device), torch.tensor(0xA, dtype=torch.uint8, device=device))
    w13_raw_e = (nib_13_p[..., 0::2] | (nib_13_p[..., 1::2] << 4)).repeat(E // P, 1, 1).contiguous()
    w13_sc_e = torch.full((E, N_half_g * 64, H // 32), 128, dtype=torch.uint8, device=device)
    w13_nz, w13_sc_z = prepare_w4a8_mxfp_weight(w13_raw_e, w13_sc_e)
    w13_sc_raw = w13_sc_z.transpose(1, 2).contiguous()
    w13_f_ref = torch.cat([
        torch.where(sign_13_p[:, : N_real_g * 32, :] == 0, 0.03125, -0.03125),
        torch.where(sign_13_p[:, N_half_g * 32 : (N_half_g + N_real_g) * 32, :] == 0, 0.03125, -0.03125),
    ], dim=1).to(torch.bfloat16)

    sign_2_p = torch.randint(0, 2, (P, H, K2_pad), dtype=torch.uint8, device=device)
    nib_2_p = torch.where(sign_2_p == 0, torch.tensor(0x2, dtype=torch.uint8, device=device), torch.tensor(0xA, dtype=torch.uint8, device=device))
    nib_2_p[:, :, N_real_g * 32 :] = 0  # zero padded K columns 288..319
    w2_raw_e = (nib_2_p[..., 0::2] | (nib_2_p[..., 1::2] << 4)).repeat(E // P, 1, 1).contiguous()
    w2_sc_e = torch.full((E, H, K2_pad // 32), 128, dtype=torch.uint8, device=device)
    w2_nz, w2_sc_z = prepare_w4a8_mxfp_weight(w2_raw_e, w2_sc_e)
    w2_sc_raw = w2_sc_z.transpose(1, 2).contiguous()
    w2_f_ref = torch.where(sign_2_p[:, :, : N_real_g * 32] == 0, 0.03125, -0.03125).to(torch.bfloat16)

    w13_sc_mx, w2_sc_mx = pack_w4a8_moe_scales(
        w13_sc_raw, w2_sc_raw, H=H, N_real_groups=N_real_g, N_half_groups=N_half_g, K2_pad=K2_pad
    )
    peer_ptrs = torch.zeros((8,), dtype=torch.int64, device=device)

    # 1. Test mk_dsv41_attn_pre_sk FIRST (simpler 5-stage FFTS superkernel)
    from sgl_npu_mega.operators.ascendc.dsv41_attn_pre_sk import (
        get_dsv41_attn_pre_sk_obj,
        record_dsv41_attn_pre_sk,
    )
    aobj = get_dsv41_attn_pre_sk_obj()
    assert aobj is not None and aobj.is_file()
    print(f"ATTN_PRE_COMPILED_OK: {aobj}", flush=True)

    wq_a = torch.zeros((1280, H), dtype=torch.float8_e4m3fn, device=device)
    wq_a_sc = pack_mxfp8_scale_l0b(torch.full((1280, H // 32), 127, dtype=torch.uint8, device=device))
    qa_norm_w = torch.ones((1280,), dtype=torch.bfloat16, device=device)
    wq_b = torch.zeros((4096, 1280), dtype=torch.float8_e4m3fn, device=device)
    wq_b_sc = pack_mxfp8_scale_l0b(torch.full((4096, 1280 // 32), 127, dtype=torch.uint8, device=device))
    wkv = torch.zeros((512, H), dtype=torch.float8_e4m3fn, device=device)
    wkv_sc = pack_mxfp8_scale_l0b(torch.full((512, H // 32), 127, dtype=torch.uint8, device=device))
    k_norm_w = torch.ones((448,), dtype=torch.bfloat16, device=device)
    cos_tab = torch.ones((T, 64), dtype=torch.float32, device=device)
    sin_tab = torch.zeros((T, 64), dtype=torch.float32, device=device)

    class _DummyLayer:
        pass

    acap = MegaCapture()
    alayer = _DummyLayer()
    res = record_dsv41_attn_pre_sk(
        acap, layer=alayer, x_hc=x_hc, hc_pre=hc_pre, in_norm_w=norm_w,
        wq_a=wq_a, wq_a_sc=wq_a_sc, qa_norm_w=qa_norm_w,
        wq_b=wq_b, wq_b_sc=wq_b_sc, wkv=wkv, wkv_sc=wkv_sc,
        k_norm_w=k_norm_w, cos_tab=cos_tab, sin_tab=sin_tab,
    )
    assert res is not None
    q_out, kv_out = res
    acap.retain_output(q_out)
    acap.retain_output(kv_out)
    print("ATTN_PRE_BUILDING...", flush=True)
    aunit = acap.build(device_id=0)
    print("ATTN_PRE_RUNNING...", flush=True)
    aunit.run()
    torch.npu.synchronize()
    print(f"ATTN_PRE_SK PARITY (T={T}): q_max={q_out.float().abs().max().item():.6f}, kv_max={kv_out.float().abs().max().item():.6f}", flush=True)
    iters = 50
    for _ in range(10):
        aunit.run()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        aunit.run()
    torch.npu.synchronize()
    adt_us = (time.perf_counter() - t0) * 1e6 / iters
    print(f"ATTN_PRE_SK LATENCY (T={T}, 32c MIX, 1-kernel AttnPre): {adt_us:.2f} us", flush=True)
    if hasattr(aunit, "close"):
        aunit.close()

    # 2. Test mk_dsv41_moe_layer_sk
    layer = _DummyLayer()
    cap = MegaCapture()
    out_hc = record_dsv41_moe_layer_sk(
        cap,
        layer=layer,
        x_hc=x_hc,
        hc_pre=hc_pre,
        hc_post=hc_post,
        hc_comb=hc_comb,
        norm_w=norm_w,
        router_w=router_w,
        router_bias=router_bias,
        shd_w13=shd_w13,
        shd_w13_sc=shd_w13_sc,
        shd_w2=shd_w2,
        shd_w2_sc=shd_w2_sc,
        w13_nz=w13_nz,
        w13_sc_mx=w13_sc_mx,
        w2_nz=w2_nz,
        w2_sc_mx=w2_sc_mx,
        peer_ptrs=peer_ptrs,
        world_size=1,
        rank=0,
    )
    assert out_hc is not None
    cap.retain_output(out_hc)
    print("MOE_BUILDING...", flush=True)
    unit = cap.build(device_id=0)
    print("MOE_RUNNING...", flush=True)
    unit.run()
    torch.npu.synchronize()

    ref = _ref_moe_layer(
        x_hc, hc_pre, hc_post, hc_comb, norm_w, router_w, router_bias,
        shd_w13_f.float(),
        shd_w2_f.float(),
        w13_f_ref,
        w2_f_ref,
    )
    max_diff = (out_hc.float() - ref.float()).abs().max().item()
    cos = F.cosine_similarity(out_hc.float().flatten(), ref.float().flatten(), dim=0).item()
    print(f"MOE_LAYER_SK PARITY (T={T}): cos={cos:.6f}, max_diff={max_diff:.6f}, out_absmax={out_hc.float().abs().max().item():.4f}, ref_absmax={ref.float().abs().max().item():.4f}", flush=True)
    for t in range(T):
        tc = F.cosine_similarity(out_hc[t*4:(t+1)*4].float().flatten(), ref[t*4:(t+1)*4].float().flatten(), dim=0).item()
        print(f"  tok[{t}]: cos={tc:.6f} out_max={out_hc[t*4:(t+1)*4].float().abs().max().item():.4f} ref_max={ref[t*4:(t+1)*4].float().abs().max().item():.4f}", flush=True)
    o0, r0 = out_hc[0].float(), ref[0].float()
    for c in range(0, 640, 80):
        print(f"  cols[{c}:{c+80}]: cos={F.cosine_similarity(o0[c:c+80], r0[c:c+80], dim=0).item():.5f} out_max={o0[c:c+80].abs().max().item():.3f} ref_max={r0[c:c+80].abs().max().item():.3f}", flush=True)
    print("  o0[:8]:", [round(v, 4) for v in o0[:8].tolist()], "r0[:8]:", [round(v, 4) for v in r0[:8].tolist()], flush=True)
    print("  o0_ev_cos:", F.cosine_similarity(o0[0::2], r0[0::2], dim=0).item(), "o0_od_cos:", F.cosine_similarity(o0[1::2], r0[1::2], dim=0).item(), flush=True)

    for _ in range(10):
        unit.run()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        unit.run()
    torch.npu.synchronize()
    dt_us = (time.perf_counter() - t0) * 1e6 / iters
    print(f"MOE_LAYER_SK LATENCY (T={T}, 32c MIX, 1-kernel MoE layer): {dt_us:.2f} us", flush=True)
    if hasattr(unit, "close"):
        unit.close()


if __name__ == "__main__":
    main()
