# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Check shared Q-A and split NZ KV-A on one NPU using an offline MXFP8 checkpoint."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
import torch_npu

# Initialize the registry before importing its concrete NPU implementation.
import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import NPUMXFP8LinearMethod

from sgl_npu_mega.models.glm52.glm5_2_attention import Glm52Attention
from sgl_npu_mega.models.glm52.glm5_2_state_dict import install_state_dict
from sgl_npu_mega.models.glm52.glm5_2_weights import prepare_qkv_a_weights
from sgl_npu_mega.models.glm52.model_args import ModelArgsGLM5


def _load_pair(root, index, layer_id, attr):
    tensors = []
    for proj in ("q_a_proj", "kv_a_proj_with_mqa"):
        name = f"model.layers.{layer_id}.self_attn.{proj}.{attr}"
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            tensors.append(shard.get_tensor(name))
    return nn.Parameter(torch.cat(tensors).npu(), requires_grad=False)


def _borrow(layer, share):
    args = ModelArgsGLM5()
    args.hidden_size = layer.weight.shape[0]
    with torch.device("meta"):
        model = nn.Module()
        model.layer = nn.Module()
        model.layer.self_attn = Glm52Attention(args, 0, tp_size=1, tp_rank=0)
    prefix = "layer.self_attn.fused_qkv_a_proj_with_mqa."
    source = {k: v for k, v in model.state_dict().items()
              if ".q_a_proj." not in k and ".kv_a_proj_with_mqa." not in k}
    source.update({prefix + k: v for k, v in layer.state_dict().items()})
    target = prepare_qkv_a_weights(model, source, share_host=share)
    install_state_dict(model, source, target)
    attention = model.layer.self_attn
    q, kv = attention.q_a_proj, attention.kv_a_proj_with_mqa
    if share:
        assert q.weight.data_ptr() == layer.weight.data_ptr()
        assert q.weight_scale.data_ptr() == layer.weight_scale_inv.data_ptr()
    assert q.trans_b == share and not kv.trans_b
    q.preprocess_weights()
    kv.preprocess_weights()
    return q, kv


@torch.inference_mode()
def check(root, layers, rows):
    torch.manual_seed(42)
    index = json.loads((root / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
    native = NPUMXFP8LinearMethod()
    for layer_id in layers:
        layer = nn.Module()
        layer.bias = None
        layer.weight = _load_pair(root, index, layer_id, "weight")
        layer.weight_scale = _load_pair(root, index, layer_id, "weight_scale")
        native.process_weights_after_loading(layer)
        q, kv = _borrow(layer, True)
        _, baseline_kv = _borrow(layer, False)
        for count in rows:
            x = torch.randn(count, layer.weight.shape[0], dtype=torch.bfloat16).npu()
            h, scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
            expected = native.apply(layer, x)[:, :q.out_dim]
            torch.testing.assert_close(q(h, scale).cpu(), expected.cpu(), rtol=0, atol=0)
            torch.testing.assert_close(kv(h, scale).cpu(), baseline_kv(h, scale).cpu(), rtol=0, atol=0)
            print(f"layer={layer_id} rows={count} shared Q and original NZ KV match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 36, 77])
    parser.add_argument("--rows", type=int, nargs="+", default=list(range(6, 49, 6)))
    options = parser.parse_args()
    check(options.model_path, options.layers, options.rows)
