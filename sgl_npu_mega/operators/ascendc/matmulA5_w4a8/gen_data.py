#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import argparse
import os
from typing import Tuple

import torch


WORKSPACE = os.path.dirname(os.path.abspath(__file__))
BLOCK_SIZE = 32
FP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _scale_for_blocks(blocks: torch.Tensor, emax: int) -> torch.Tensor:
    max_abs = blocks.abs().amax(dim=-1)
    exponent = torch.floor(torch.log2(max_abs.clamp_min(1e-12))) - emax
    exponent = torch.where(max_abs < 1e-12, torch.zeros_like(exponent), exponent)
    return torch.exp2(exponent.clamp(-128, 127))


def _pad_scale_groups(scale: torch.Tensor) -> torch.Tensor:
    if scale.shape[-1] % 2 == 0:
        return scale
    padded = torch.ones(
        (*scale.shape[:-1], scale.shape[-1] + 1),
        dtype=scale.dtype,
        device=scale.device,
    )
    padded[..., :-1] = scale
    return padded


def quantize_a(matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = matrix.shape
    padded_k = (k + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
    padded = torch.zeros((m, padded_k), dtype=torch.float32)
    padded[:, :k] = matrix
    blocks = padded.view(m, -1, BLOCK_SIZE)

    scale = _scale_for_blocks(blocks, emax=8)
    scaled = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    quantized = scaled.to(torch.float8_e4m3fn)
    dequantized = quantized.float() * scale.unsqueeze(-1)

    quantized = quantized.reshape(m, padded_k)[:, :k].contiguous()
    dequantized = dequantized.reshape(m, padded_k)[:, :k].contiguous()
    scale = _pad_scale_groups(scale)
    return quantized, scale.to(torch.float8_e8m0fnu), dequantized


def quantize_b(matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    k, n = matrix.shape
    padded_k = (k + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
    padded = torch.zeros((padded_k, n), dtype=torch.float32)
    padded[:k, :] = matrix
    blocks = padded.view(-1, BLOCK_SIZE, n).permute(0, 2, 1)

    scale = _scale_for_blocks(blocks, emax=2)
    scaled = blocks / scale.unsqueeze(-1)
    indices = (scaled.unsqueeze(-1) - FP4_E2M1_LUT).abs().argmin(dim=-1)
    quantized_blocks = FP4_E2M1_LUT[indices]
    dequantized_blocks = quantized_blocks * scale.unsqueeze(-1)

    indices = indices.permute(0, 2, 1).reshape(padded_k, n)[:k, :].contiguous()
    dequantized = dequantized_blocks.permute(0, 2, 1).reshape(padded_k, n)[:k, :].contiguous()
    scale = _pad_scale_groups(scale.transpose(0, 1)).transpose(0, 1)
    return indices.to(torch.uint8), scale.to(torch.float8_e8m0fnu), dequantized


def pack_fp4_weight_nz(indices: torch.Tensor) -> torch.Tensor:
    k, n = indices.shape
    padded_k = (k + 31) // 32 * 32
    padded_n = (n + 15) // 16 * 16

    # Physical ND view is [N, K] for trans_b=1. Weight4BitnZ stores
    # [K/32, N/16, 16, 32], then packs adjacent FP4 values on the K axis.
    nd = torch.zeros((padded_n, padded_k), dtype=torch.uint8)
    nd[:n, :k] = indices.t()
    nz = nd.reshape(padded_n // 16, 16, padded_k // 32, 32).permute(2, 0, 1, 3).contiguous()
    return nz[..., 0::2] | (nz[..., 1::2] << 4)

def raw_int8(tensor: torch.Tensor):
    return torch.tensor(tensor.contiguous().flatten().untyped_storage(), dtype=torch.int8).numpy()


def gen_data(batch: int, m: int, n: int, k: int, trans_a: int, trans_b: int) -> None:
    if batch <= 0 or min(m, n, k) <= 0:
        raise ValueError("batch, m, n and k must be positive")
    if k % 2 != 0:
        raise ValueError("k must be even because two FP4 values are packed into one byte")
    if trans_a != 0 or trans_b != 1:
        raise ValueError("this example supports only trans_a=0 and trans_b=1")

    data_dir = os.path.join(WORKSPACE, "data")
    os.makedirs(data_dir, exist_ok=True)

    a_values = []
    b_values = []
    a_scales = []
    b_scales = []
    golden = []

    for _ in range(batch):
        a_q, a_scale, a_dequant = quantize_a(torch.randn((m, k), dtype=torch.float32) * 10)
        b_indices, b_scale, b_dequant = quantize_b(torch.randn((k, n), dtype=torch.float32))

        a_values.append(a_q)
        b_values.append(pack_fp4_weight_nz(b_indices))
        a_scales.append(a_scale.reshape(m, -1, 2))
        b_scales.append(b_scale.reshape(-1, 2, n).permute(2, 0, 1))
        golden.append(a_dequant @ b_dequant)

    raw_int8(torch.stack(a_values)).tofile(os.path.join(data_dir, "a_8.bin"))
    raw_int8(torch.stack(b_values)).tofile(os.path.join(data_dir, "b_4.bin"))
    raw_int8(torch.stack(a_scales)).tofile(os.path.join(data_dir, "a_scale.bin"))
    raw_int8(torch.stack(b_scales)).tofile(os.path.join(data_dir, "b_scale.bin"))
    torch.stack(golden).numpy().tofile(os.path.join(data_dir, "expected_data.bin"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=int)
    parser.add_argument("m", type=int)
    parser.add_argument("n", type=int)
    parser.add_argument("k", type=int)
    parser.add_argument("trans_a", type=int)
    parser.add_argument("trans_b", type=int)
    args = parser.parse_args()
    gen_data(args.batch, args.m, args.n, args.k, args.trans_a, args.trans_b)
