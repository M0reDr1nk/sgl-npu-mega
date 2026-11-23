import torch
import torch_npu
import vllm
import vllm_ascend
import vllm_ascend.vllm_ascend_C

# export ASCEND_CUSTOM_OPP_PATH=/home/w30042267/python/vllm_ascend/_cann_ops_custom/vendors/custom_transformer:${ASCEND_CUSTOM_OPP_PATH}
# export LD_LIBRARY_PATH=/home/w30042267/python/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH}

# # 构造输入 [1, HIDDEN]
# with open('./x.bin', 'rb') as f:
#       raw = f.read()

# # raw 是 bytes，从内存直接创建 tensor
# hidden_states = torch.frombuffer(
#     bytearray(raw),
#     dtype=torch.bfloat16  # 直接读成 bf16
# )
# hidden_states = hidden_states.npu()
hidden_states = torch.randn(1, 512, dtype=torch.bfloat16).npu()
print(hidden_states)
print(f"input: {hidden_states.shape}, {hidden_states.dtype}")
swiglu_limit = 0
# 跑 npu_swiglu_group_quant
out, out_scale, aaa = torch.ops._C_ascend.npu_swiglu_group_quant(
    hidden_states,
    topk_weight=None,
    group_index=None,
    dst_type=torch.float8_e4m3fn,
    quant_mode=2,
    clamp_value=swiglu_limit,
)

print(torch.ops._C_ascend.npu_swiglu_group_quant)
print(vars(torch.ops._C_ascend.npu_swiglu_group_quant))

# 保存 golden（修复 TP8 storage 问题）
hs_cpu = hidden_states.clone().cpu()
out_cpu = out.clone().cpu()
scale_cpu = out_scale.clone().cpu()
origin_cpu = aaa.clone().cpu()

print(f"out: {out_cpu.to(torch.float)}, {out_cpu.dtype}")
print(f"out_scale: {scale_cpu.to(torch.float)}, {scale_cpu.dtype}")


hs_cpu.view(torch.uint8).numpy().tofile("x.bin")
out_cpu.view(torch.uint8).numpy().tofile("y.bin")
scale_cpu.view(torch.uint8).numpy().tofile("y_scale.bin")
origin_cpu.view(torch.uint8).numpy().tofile("y_origin.bin")

