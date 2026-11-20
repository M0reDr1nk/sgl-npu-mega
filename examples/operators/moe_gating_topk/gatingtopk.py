import torch
import torch_npu
import numpy as np



x = np.random.uniform(0, 2, (8, 256)).astype(np.float32)
bias = np.random.uniform(0, 2, (256,)).astype(np.float32)
x.tofile("./x.bin")
bias.tofile("./bias.bin")
# torch.set_printoptions(
#       threshold=float('inf'),   # 打印所有元素
#       linewidth=200,            # 每行更宽，减少换行
#       precision=4,              # 4 位小数
#       sci_mode=False,           # 不用科学计数法
#   )
# x = np.fromfile("./x.bin", dtype=np.float32).reshape(8, 256)
# bias = np.fromfile("./bias.bin", dtype=np.float32)

x_tensor = torch.tensor(x).to("npu:0")
bias_tensor = torch.tensor(bias).to("npu:0")

# The Mega kernel accepts FP32 router logits, but the GLM5.2 accuracy path
# intentionally materializes the values through BF16 before applying the
# sigmoid/softplus activation.  Keep x.bin in FP32 (that is still the kernel
# input ABI), and reproduce the kernel's internal BF16 round trip only for the
# torch_npu golden calculation.
x_golden_tensor = x_tensor.to(torch.bfloat16).to(torch.float32)

k = 8
k_group = 1
group_count = 1
group_select_mode = 1
renorm = 1
norm_type = 1
out_flag = False
routed_scaling_factor = 2.5
eps = 1e-20

y_npu, expert_idx_npu, out_npu = torch_npu.npu_moe_gating_top_k(
    x_golden_tensor, k, bias=bias_tensor,
    k_group=k_group, group_count=group_count, group_select_mode=group_select_mode, 
    renorm=renorm, norm_type=norm_type, out_flag=out_flag, 
    routed_scaling_factor=routed_scaling_factor, eps=eps)

# The fixed Mega kernel stores selected FP32 weights through a BF16 boundary.
# The public output remains FP32, so mirror BF16 -> FP32 rather than changing
# the golden file dtype.
y_golden = y_npu.to(torch.bfloat16).to(torch.float32)
y_golden.cpu().numpy().tofile("./y.bin")  # fp32 with BF16-rounded values
expert_idx_npu.cpu().numpy().tofile("./expert_idx.bin") #int32
out_npu.cpu().numpy().tofile("./out.bin") #fp32
