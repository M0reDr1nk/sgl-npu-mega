#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import argparse
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate MBK x BKN -> MBN data for example 45."
    )
    parser.add_argument("batch", type=int, help="Batch dimension B")
    parser.add_argument("m", type=int, help="M dimension")
    parser.add_argument("n", type=int, help="N dimension")
    parser.add_argument("k", type=int, help="K dimension")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    args = parser.parse_args()
    if min(args.batch, args.m, args.n, args.k) <= 0:
        parser.error("batch, m, n, and k must all be greater than 0")
    return args


def main() -> None:
    args = parse_args()
    generator = torch.Generator(device="cpu").manual_seed(args.seed)

    # Quantize inputs to fp16 first, matching the NPU input element type.
    a = torch.empty((args.m, args.batch, args.k), dtype=torch.float32)
    b = torch.empty((args.batch, args.k, args.n), dtype=torch.float32)
    a.uniform_(-1.0, 1.0, generator=generator)
    b.uniform_(-1.0, 1.0, generator=generator)
    a = a.to(torch.float16).contiguous()
    b = b.to(torch.float16).contiguous()

    # Accumulate in fp32 and retain the physical MBN output order.
    golden = torch.einsum("mbk,bkn->mbn", a.float(), b.float()).contiguous()
    golden2 = (a.float().transpose(0, 1) @ b.float()).transpose(0, 1).contiguous()
    print(golden[:10])
    print(golden2[:10])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    a.numpy().tofile(args.output_dir / "a.bin")
    b.numpy().tofile(args.output_dir / "b.bin")
    golden.numpy().astype(np.float32, copy=False).tofile(
        args.output_dir / "golden.bin"
    )
    np.asarray(
        [args.batch, args.m, args.n, args.k], dtype=np.uint32
    ).tofile(args.output_dir / "shape.bin")

    print(f"A:      shape={tuple(a.shape)}, dtype={a.dtype}")
    print(f"B:      shape={tuple(b.shape)}, dtype={b.dtype}")
    print(f"Golden: shape={tuple(golden.shape)}, dtype={golden.dtype}")
    print(f"Data written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
