# SPDX-License-Identifier: Apache-2.0
"""Single-layer golden parity & micro-latency test for mk_dsv41_attn_pre_sk (non-zero MXFP8)."""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

try:
    import bladert as _bladert_probe  # noqa: F401
except ImportError:
    if "/home/xupengpeng/dsv41-vllm-mk/blade-private" not in sys.path:
        sys.path.insert(0, "/home/xupengpeng/dsv41-vllm-mk/blade-private")

from sgl_npu_mega.operators.ascendc.dsv41_attn_pre_sk import (
    get_dsv41_attn_pre_sk_obj,
    record_dsv41_attn_pre_sk,
)
from sgl_npu_mega.operators.ascendc.dsv41_moe_layer_sk import pack_mxfp8_scale_l0b


def _interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [..., 64], cos/sin: [T, 64] (interleaved pairs)
    xe = x[..., 0::2]
    xo = x[..., 1::2]
    ce = cos[..., 0::2]
    co = cos[..., 1::2]
    se = sin[..., 0::2]
    so = sin[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = xe * ce - xo * se
    out[..., 1::2] = xo * co + xe * so
    return out


def _ref_attn_pre(
    x_hc: torch.Tensor,
    hc_pre: torch.Tensor,
    in_norm_w: torch.Tensor,
    wq_a_f: torch.Tensor,
    qa_norm_w: torch.Tensor,
    wq_b_f: torch.Tensor,
    wkv_f: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_tab: torch.Tensor,
    sin_tab: torch.Tensor,
    *,
    orig_heads: int = 8,
    target_heads: int = 16,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    T, H = hc_pre.shape[0], x_hc.shape[1]
    x4 = x_hc.float().view(T, 4, H)
    xc = torch.einsum("tm,tmh->th", hc_pre.float(), x4)
    inv_rms = torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn = (xc * inv_rms * in_norm_w.float()).to(torch.bfloat16).float()

    # q_a -> q_a_norm -> q_b -> Q-RoPE -> pad 8->16
    qa = F.linear(xn, wq_a_f).to(torch.bfloat16).float()
    qa_inv = torch.rsqrt(qa.pow(2).mean(dim=-1, keepdim=True) + eps)
    qa_n = (qa * qa_inv * qa_norm_w.float()).to(torch.bfloat16).float()
    q_raw = F.linear(qa_n, wq_b_f).to(torch.bfloat16).float().view(T, orig_heads, 512)
    q_nope = q_raw[..., :448]
    q_rope = _interleaved_rope(q_raw[..., 448:], cos_tab.unsqueeze(1), sin_tab.unsqueeze(1))
    q_cat = torch.cat([q_nope, q_rope], dim=-1)
    q_out = torch.zeros((T, target_heads, 512), dtype=torch.float32, device=x_hc.device)
    q_out[:, :orig_heads, :] = q_cat

    # kv -> full kv_norm(512) + K-RoPE(64) (matches SGLang DeepSeek-V4.1-Flash!)
    kv_raw = F.linear(xn, wkv_f).to(torch.bfloat16).float()
    k_inv = torch.rsqrt(kv_raw.pow(2).mean(dim=-1, keepdim=True) + eps)
    kv_n = (kv_raw * k_inv * k_norm_w.float()).to(torch.bfloat16).float()
    k_rope = _interleaved_rope(kv_n[:, 448:], cos_tab, sin_tab)
    kv_out = torch.cat([kv_n[:, :448], k_rope], dim=-1)
    return q_out.to(torch.bfloat16), kv_out.to(torch.bfloat16)


def main() -> None:
    obj = get_dsv41_attn_pre_sk_obj()
    assert obj is not None and obj.is_file(), "Failed to compile mk_dsv41_attn_pre_sk.o"
    print(f"COMPILED_OK: {obj}")

    if not torch.npu.is_available():
        print("NO_NPU: compile-only check passed.")
        return

    import bladert  # noqa: F401
    from bladert.graph.capture.dag import MegaCapture

    torch.manual_seed(123)
    device = torch.device("npu:0")
    T, H, QL, KV, OH, TH = 6, 5120, 1280, 512, 8, 16

    x_hc = (torch.randn((T * 4, H), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    hc_pre = torch.softmax(torch.randn((T, 4), dtype=torch.float32, device=device), dim=-1).contiguous()
    in_norm_w = (torch.ones((H,), dtype=torch.bfloat16, device=device) * 0.9).contiguous()
    qa_norm_w = (torch.ones((QL,), dtype=torch.bfloat16, device=device) * 1.1).contiguous()
    k_norm_w = (torch.ones((512,), dtype=torch.bfloat16, device=device) * 0.85).contiguous()

    theta = torch.randn((T, 64), dtype=torch.float32, device=device)
    cos_tab = torch.cos(theta).contiguous()
    sin_tab = torch.sin(theta).contiguous()

    # Non-zero MXFP8 weights (unit scale=127)
    wq_a = (torch.randn((QL, H), dtype=torch.float32, device=device) * 0.04).to(torch.float8_e4m3fn).contiguous()
    wq_a_sc = pack_mxfp8_scale_l0b(torch.full((QL, H // 32), 127, dtype=torch.uint8, device=device))
    wq_b = (torch.randn((OH * 512, QL), dtype=torch.float32, device=device) * 0.04).to(torch.float8_e4m3fn).contiguous()
    wq_b_sc = pack_mxfp8_scale_l0b(torch.full((OH * 512, QL // 32), 127, dtype=torch.uint8, device=device))
    wkv = (torch.randn((KV, H), dtype=torch.float32, device=device) * 0.04).to(torch.float8_e4m3fn).contiguous()
    wkv_sc = pack_mxfp8_scale_l0b(torch.full((KV, H // 32), 127, dtype=torch.uint8, device=device))

    q_ref, kv_ref = _ref_attn_pre(
        x_hc, hc_pre, in_norm_w, wq_a.float(), qa_norm_w, wq_b.float(),
        wkv.float(), k_norm_w, cos_tab, sin_tab, orig_heads=OH, target_heads=TH,
    )

    layer = SimpleNamespace()
    with MegaCapture() as cap:
        res = record_dsv41_attn_pre_sk(
            cap,
            layer=layer,
            x_hc=x_hc, hc_pre=hc_pre, in_norm_w=in_norm_w,
            wq_a=wq_a, wq_a_sc=wq_a_sc, qa_norm_w=qa_norm_w,
            wq_b=wq_b, wq_b_sc=wq_b_sc, wkv=wkv, wkv_sc=wkv_sc,
            k_norm_w=k_norm_w, cos_tab=cos_tab, sin_tab=sin_tab,
            has_hc=True, do_kv=True, orig_heads=OH, target_heads=TH,
        )
        assert res is not None, "record_dsv41_attn_pre_sk returned None"
        q_out, kv_out = res
        cap.retain_output(q_out)
        cap.retain_output(kv_out)

    unit = cap.build(device_id=0)
    unit.run()
    torch.npu.synchronize()

    q_cos = F.cosine_similarity(q_out[:, :OH].float().flatten(), q_ref[:, :OH].float().flatten(), dim=0).item()
    q_pad_max = q_out[:, OH:].float().abs().max().item()
    kv_cos = F.cosine_similarity(kv_out.float().flatten(), kv_ref.float().flatten(), dim=0).item()
    q_max = (q_out.float() - q_ref.float()).abs().max().item()
    kv_max = (kv_out.float() - kv_ref.float()).abs().max().item()
    print(f"PARITY: q_cos={q_cos:.6f} q_max={q_max:.4f} q_pad_max={q_pad_max:.6f} | kv_cos={kv_cos:.6f} kv_max={kv_max:.4f}")
    for t in range(T):
        tc_q = F.cosine_similarity(q_out[t, :OH].float().flatten(), q_ref[t, :OH].float().flatten(), dim=0).item()
        tc_kv = F.cosine_similarity(kv_out[t].float().flatten(), kv_ref[t].float().flatten(), dim=0).item()
        print(f"  tok[{t}]: q_cos={tc_q:.6f} q_absmax={q_out[t,:OH].float().abs().max().item():.4f} (ref={q_ref[t,:OH].float().abs().max().item():.4f}) | kv_cos={tc_kv:.6f}")
    assert q_cos > 0.99 and kv_cos > 0.99 and q_pad_max == 0.0, "Parity check failed!"

    for _ in range(20):
        unit.run()
    torch.npu.synchronize()
    iters = 200
    t0 = time.perf_counter()
    for _ in range(iters):
        unit.run()
    torch.npu.synchronize()
    us = (time.perf_counter() - t0) * 1e6 / iters
    print(f"ATTN_PRE_SK_LATENCY (T={T}, 32c MIX, SIMD+DB): {us:.2f} us/call")


if __name__ == "__main__":
    main()
