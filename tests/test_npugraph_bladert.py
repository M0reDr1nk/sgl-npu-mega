# SPDX-License-Identifier: Apache-2.0
"""Verify torch.npu.NPUGraph can directly capture & replay BladeRT SuperKernel unit.run()."""

from __future__ import annotations

import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from bladert.graph.capture.dag import MegaCapture
from sgl_npu_mega.operators.ascendc.dsv41_attn_pre_sk import record_dsv41_attn_pre_sk
from sgl_npu_mega.operators.ascendc.dsv41_moe_layer_sk import pack_mxfp8_scale_l0b


def main() -> None:
    torch.manual_seed(123)
    dev = torch.device("npu:0")
    T, H, QL, KV, OH, TH = 6, 5120, 1280, 512, 8, 16
    x_hc = (torch.randn((T * 4, H), dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
    hc_pre = torch.softmax(torch.randn((T, 4), dtype=torch.float32, device=dev), dim=-1).contiguous()
    in_norm_w = (torch.ones((H,), dtype=torch.bfloat16, device=dev) * 0.9).contiguous()
    qa_norm_w = (torch.ones((QL,), dtype=torch.bfloat16, device=dev) * 1.1).contiguous()
    k_norm_w = (torch.ones((448,), dtype=torch.bfloat16, device=dev) * 0.85).contiguous()
    cos_tab = torch.ones((T, 64), dtype=torch.float32, device=dev)
    sin_tab = torch.zeros((T, 64), dtype=torch.float32, device=dev)
    wq_a = (torch.randn((QL, H), dtype=torch.float32, device=dev) * 0.04).to(torch.float8_e4m3fn).contiguous()
    wq_a_sc = pack_mxfp8_scale_l0b(torch.full((QL, H // 32), 127, dtype=torch.uint8, device=dev))
    wq_b = (torch.randn((OH * 512, QL), dtype=torch.float32, device=dev) * 0.04).to(torch.float8_e4m3fn).contiguous()
    wq_b_sc = pack_mxfp8_scale_l0b(torch.full((OH * 512, QL // 32), 127, dtype=torch.uint8, device=dev))
    wkv = (torch.randn((KV, H), dtype=torch.float32, device=dev) * 0.04).to(torch.float8_e4m3fn).contiguous()
    wkv_sc = pack_mxfp8_scale_l0b(torch.full((KV, H // 32), 127, dtype=torch.uint8, device=dev))

    with MegaCapture() as cap:
        res = record_dsv41_attn_pre_sk(
            cap, layer=SimpleNamespace(), x_hc=x_hc, hc_pre=hc_pre, in_norm_w=in_norm_w,
            wq_a=wq_a, wq_a_sc=wq_a_sc, qa_norm_w=qa_norm_w, wq_b=wq_b, wq_b_sc=wq_b_sc,
            wkv=wkv, wkv_sc=wkv_sc, k_norm_w=k_norm_w, cos_tab=cos_tab, sin_tab=sin_tab,
        )
        assert res is not None
        q_out, kv_out = res
        cap.retain_output(q_out)
        cap.retain_output(kv_out)

    unit = cap.build(device_id=0)
    unit.run()
    torch.npu.synchronize()
    q_ref = q_out.clone()
    kv_ref = kv_out.clone()
    q_out.zero_()
    kv_out.zero_()

    g = torch.npu.NPUGraph()
    s = torch.npu.Stream()
    with torch.npu.stream(s):
        with torch.npu.graph(g, stream=s):
            unit.run()
    torch.npu.synchronize()
    g.replay()
    torch.npu.synchronize()

    q_cos = F.cosine_similarity(q_out.float().flatten(), q_ref.float().flatten(), dim=0).item()
    kv_cos = F.cosine_similarity(kv_out.float().flatten(), kv_ref.float().flatten(), dim=0).item()
    t0 = time.perf_counter()
    for _ in range(100):
        g.replay()
    torch.npu.synchronize()
    us = (time.perf_counter() - t0) * 1e6 / 100
    print(f"NPUGRAPH_BLADERT_OK: q_cos={q_cos:.6f} kv_cos={kv_cos:.6f} latency={us:.2f} us", flush=True)
    assert q_cos > 0.9999 and kv_cos > 0.9999


if __name__ == "__main__":
    main()
