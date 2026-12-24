# SPDX-License-Identifier: Apache-2.0
"""8-card TP8 P2P AllReduce + W4A8MXFP + SharedExpert golden parity test for mk_dsv41_moe_layer_sk."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sgl_npu_mega.operators.ascendc.dsv41_moe_layer_sk import (
    get_dsv41_moe_layer_sk_obj,
    pack_mxfp8_scale_l0b,
    pack_w4a8_moe_scales,
    record_dsv41_moe_layer_sk,
)
from sgl_npu_mega.operators.collectives.provider import NativeCollectives


def main() -> None:
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "8"))
    torch.npu.set_device(rank)
    device = torch.device(f"npu:{rank}")
    dist.init_process_group(backend="hccl", rank=rank, world_size=world)

    obj = get_dsv41_moe_layer_sk_obj()
    assert obj is not None and obj.is_file()

    # Dedicated 6 MiB 8-card P2P channel via NativeCollectives
    provider = NativeCollectives.create(dist.group.WORLD)
    assert provider is not None, f"NativeCollectives.create failed on rank {rank}"
    if not hasattr(provider, "_dsv41_moe_p2p_state"):
        setattr(provider, "_dsv41_moe_p2p_state", None)
    state = provider._init_p2p_channel(
        dist.group.WORLD,
        state_attr="_dsv41_moe_p2p_state",
        artifact_resolver=lambda: provider._root / "p2p_allreduce_bfloat16.bin",
        entry="mk_p2p_allreduce_bfloat16",
        buffer_bytes=6 * 1024 * 1024,
        label="DSv41 MoE P2P",
    )
    assert state is not None and state.get("peer_ptrs"), f"P2P init failed on rank {rank}"
    padded = [*state["peer_ptrs"], *([0] * (8 - world))]
    peer_ptrs = torch.tensor(padded, dtype=torch.int64, device=device)

    from bladert.graph.capture.dag import MegaCapture

    # Same inputs across all 8 ranks, rank-distinct weights to test real 8-card AllReduce!
    torch.manual_seed(42)
    T, H, E, K, shd_n = 6, 5120, 384, 6, 288
    N_real_g, N_half_g, K2_pad = 9, 10, 320
    x_hc = (torch.randn((T * 4, H), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    hc_pre = torch.softmax(torch.randn((T, 4), dtype=torch.float32, device=device), dim=-1).contiguous()
    hc_post = torch.softmax(torch.randn((T, 4), dtype=torch.float32, device=device), dim=-1).contiguous()
    hc_comb = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(T, 1, 1).reshape(T, 16).contiguous()
    norm_w = (torch.ones((H,), dtype=torch.bfloat16, device=device) * 0.8).contiguous()
    router_w = (torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
    router_bias = (torch.randn((E,), dtype=torch.float32, device=device) * 0.01).contiguous()

    # Rank-specific SharedExpert weights (scale by 1/world so 8-rank sum stays ~O(1))
    torch.manual_seed(100 + rank)
    shd_w13 = (torch.randn((shd_n * 2, H), dtype=torch.float32, device=device) * 0.02).to(torch.float8_e4m3fn).contiguous()
    shd_w13_sc = pack_mxfp8_scale_l0b(torch.full((shd_n * 2, H // 32), 127, dtype=torch.uint8, device=device))
    shd_w2 = (torch.randn((H, shd_n), dtype=torch.float32, device=device) * 0.02).to(torch.float8_e4m3fn).contiguous()
    shd_w2_sc = pack_mxfp8_scale_l0b(torch.full((H, shd_n // 32), 127, dtype=torch.uint8, device=device))

    # Zero routed weights in FRACTAL_NZ_C0_16 layout directly (zero sgl_kernel_npu dependency)
    w13_nz = torch.zeros((E, H // 32, N_half_g * 4, 16, 16), dtype=torch.uint8, device=device)
    w13_sc_z = torch.full((E, H // 64, N_half_g * 64, 2), 127, dtype=torch.uint8, device=device)
    w2_nz = torch.zeros((E, K2_pad // 32, H // 16, 16, 16), dtype=torch.uint8, device=device)
    w2_sc_z = torch.full((E, K2_pad // 64, H, 2), 127, dtype=torch.uint8, device=device)
    w13_sc_mx, w2_sc_mx = pack_w4a8_moe_scales(
        w13_sc_z.transpose(1, 2).contiguous(),
        w2_sc_z.transpose(1, 2).contiguous(),
        H=H, N_real_groups=N_real_g, N_half_groups=N_half_g, K2_pad=K2_pad,
    )

    # Exact 8-card reference via dist.all_reduce
    x4 = x_hc.float().view(T, 4, H)
    xc = torch.einsum("tm,tmh->th", hc_pre.float(), x4)
    xn = (xc * torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + 1e-20) * norm_w.float()).to(torch.bfloat16).float()
    g, u = F.linear(xn, shd_w13.float()).chunk(2, dim=-1)
    y_local = F.linear(F.silu(g.clamp(max=10.0)) * u.clamp(-10.0, 10.0), shd_w2.float())
    y_sum = y_local.clone()
    dist.all_reduce(y_sum)
    ref = (
        torch.einsum("th,ti->tih", y_sum, hc_post.float())
        + torch.einsum("tjh,tji->tih", x4, hc_comb.float().view(T, 4, 4))
    ).view(T * 4, H).to(torch.bfloat16)

    cap = MegaCapture()
    out_hc = record_dsv41_moe_layer_sk(
        cap, layer=SimpleNamespace(), x_hc=x_hc, hc_pre=hc_pre, hc_post=hc_post, hc_comb=hc_comb,
        norm_w=norm_w, router_w=router_w, router_bias=router_bias,
        shd_w13=shd_w13, shd_w13_sc=shd_w13_sc, shd_w2=shd_w2, shd_w2_sc=shd_w2_sc,
        w13_nz=w13_nz, w13_sc_mx=w13_sc_mx, w2_nz=w2_nz, w2_sc_mx=w2_sc_mx,
        peer_ptrs=peer_ptrs, world_size=world, rank=rank,
    )
    cap.retain_output(out_hc)
    unit = cap.build(device_id=rank)
    dist.barrier()
    unit.run()
    torch.npu.synchronize()

    cos = F.cosine_similarity(out_hc.float().flatten(), ref.float().flatten(), dim=0).item()
    max_diff = (out_hc.float() - ref.float()).abs().max().item()
    # Verify 10 consecutive ping-pong epochs!
    for _ in range(10):
        unit.run()
    torch.npu.synchronize()
    cos10 = F.cosine_similarity(out_hc.float().flatten(), ref.float().flatten(), dim=0).item()

    dist.barrier()
    t0 = time.perf_counter()
    iters = 50
    for _ in range(iters):
        unit.run()
    torch.npu.synchronize()
    us = (time.perf_counter() - t0) * 1e6 / iters
    if rank == 0:
        print(f"TP8_MOE_LAYER_SK PARITY: cos1={cos:.6f} cos10={cos10:.6f} max_diff={max_diff:.4f} | latency={us:.2f} us", flush=True)
    assert cos > 0.995 and cos10 > 0.995, f"rank={rank} cos1={cos} cos10={cos10}"
    if hasattr(unit, "close"):
        unit.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
