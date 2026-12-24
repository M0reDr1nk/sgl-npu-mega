# SPDX-License-Identifier: Apache-2.0
"""Stage-by-stage cycle breakdown profiler for mk_dsv41_moe_layer_sk on Ascend 950DT."""
import time
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from bladert.graph.capture.dag import MegaCapture

from sgl_npu_mega.operators.ascendc.dsv41_moe_layer_sk import (
    _SYNC_BUF_CACHE,
    pack_mxfp8_scale_l0b,
    pack_w4a8_moe_scales,
    record_dsv41_moe_layer_sk,
)


def main():
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    T, H, E, K, shd_n = 6, 5120, 384, 6, 288
    N_real_g, N_half_g, K2_pad = 9, 10, 320

    x_hc = (torch.randn((T * 4, H), dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
    hc_pre = torch.softmax(torch.randn((T, 4), dtype=torch.float32, device=dev), dim=-1).contiguous()
    hc_post = torch.softmax(torch.randn((T, 4), dtype=torch.float32, device=dev), dim=-1).contiguous()
    hc_comb = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).repeat(T, 1, 1).reshape(T, 16).contiguous()
    norm_w = torch.ones((H,), dtype=torch.bfloat16, device=dev)
    router_w = (torch.randn((E, H), dtype=torch.bfloat16, device=dev) * 0.05).contiguous()
    router_bias = torch.zeros((E,), dtype=torch.float32, device=dev)
    shd_w13 = (torch.randn((shd_n * 2, H), dtype=torch.float32, device=dev) * 0.02).to(torch.float8_e4m3fn).contiguous()
    shd_w13_sc = pack_mxfp8_scale_l0b(torch.full((shd_n * 2, H // 32), 127, dtype=torch.uint8, device=dev))
    shd_w2 = (torch.randn((H, shd_n), dtype=torch.float32, device=dev) * 0.02).to(torch.float8_e4m3fn).contiguous()
    shd_w2_sc = pack_mxfp8_scale_l0b(torch.full((H, shd_n // 32), 127, dtype=torch.uint8, device=dev))
    w13_nz = torch.zeros((E, H // 32, N_half_g * 4, 16, 16), dtype=torch.uint8, device=dev)
    w13_sc_z = torch.full((E, H // 64, N_half_g * 64, 2), 127, dtype=torch.uint8, device=dev)
    w2_nz = torch.zeros((E, K2_pad // 32, H // 16, 16, 16), dtype=torch.uint8, device=dev)
    w2_sc_z = torch.full((E, K2_pad // 64, H, 2), 127, dtype=torch.uint8, device=dev)
    w13_sc_mx, w2_sc_mx = pack_w4a8_moe_scales(
        w13_sc_z.transpose(1, 2).contiguous(),
        w2_sc_z.transpose(1, 2).contiguous(),
        H=H,
        N_real_groups=N_real_g,
        N_half_groups=N_half_g,
        K2_pad=K2_pad,
    )
    peer_ptrs = torch.zeros((8,), dtype=torch.int64, device=dev)

    cap = MegaCapture()
    record_dsv41_moe_layer_sk(
        cap,
        layer=SimpleNamespace(),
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
    rt = cap.build(device_id=0)
    for _ in range(10):
        rt.run()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        rt.run()
    torch.npu.synchronize()
    lat_us = (time.perf_counter() - t0) * 1e6 / 100

    sb = _SYNC_BUF_CACHE[dev][16:26].cpu().tolist()
    names = [
        "1A_NormQ",
        "1B_Router",
        "1B_TopK",
        "1B_WaitShdGU",
        "1C_ShdSwiGLU",
        "1C_WaitShdDn",
        "2_W4A8_AIV",
        "2_WaitAIC",
        "3_FinalizeHcPost",
    ]
    diffs = [(sb[i + 1] - sb[i]) & 0xFFFFFFFF for i in range(9)]
    tot = sum(diffs) or 1
    print(f"MOE_1CARD_LAT: {lat_us:.2f} us | total_cycles={tot}")
    for n, d in zip(names, diffs):
        print(f"  {n:18s}: {d:8d} cyc ({100.0 * d / tot:5.1f}%, ~{lat_us * d / tot:6.1f} us)")


if __name__ == "__main__":
    main()
