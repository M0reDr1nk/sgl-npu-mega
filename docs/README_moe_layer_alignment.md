> 从 megakernel_oss `examples/models/glm_5_2` 原样搬来。还没按今天的算子重跑。设备重跑留到适配阶段 E。

# GLM-5.2 MoE 层分段精度对齐

该工具默认验证第一个 MoE 层 `layer3`。Mega 仍构建并执行完整原始图，但在以下边界
注入 SGLang Native reference，避免上游误差级联：

1. layer 3 decoder hidden/residual 输入；
2. attention 输出和 post-attention MLP 输入；
3. Native router logits 驱动 Mega top-k；
4. Native raw top-k IDs/weights 驱动 routed experts；
5. Native shared gate/up 输出驱动 shared SwiGLU；
6. Native shared SwiGLU 输出重新量化后驱动 shared down projection；
7. Native routed/shared 两支输出驱动最终 add/all-reduce。

脚本分别报告 Mega 自己计算的 router、top-k、routed experts、shared expert 内部
gate/up、SwiGLU、down、两支 add 和层尾 handoff。top-k 比较会在 CPU 上同时按 expert
ID 重排 IDs 和 weights，因此不受两个实现返回顺序不同影响。SGLang NPU dump 中的
top-k weight 是归一化后的 raw weight，Mega 的 `moe_gating_topk` 会把模型的
`routed_scaling_factor=2.5` 折入 weight；脚本会在注入和比较前完成这一步语义转换。

如果本次包含 `swiglu_group_quant` 的 `yOrigin` 修复，需要重新编译并安装 MegaKernel
算子。旧 kernel 虽然 `y/yScale` 单测能通过，但不会写第三个 BF16 `yOrigin` 输出。
更新后的单算子 C++ 会同时校验 `y_origin.bin`；`swiglu_group_quant.py` 的 golden
计算逻辑未修改。

## 1. 生成完整 Native dump

必须使用当前 SGLang 源码，并禁用 shared-expert fusion。GLM-5.2 的 Native 模型类
实际继承 `DeepseekV2ForCausalLM`，因此 MoE dump 的真实执行点在
`python/sglang/srt/models/deepseek_v2.py`，不是只看 `glm4_moe.py`。融合开启时 Native
把 shared expert 作为额外 routed expert，无法与 Mega 的独立 shared 分支逐段比较：

```bash
cd /workspace/sglang
export PYTHONPATH="${PWD}/python:${PYTHONPATH:-}"
export MK_DUMP_ENABLE=1
export MK_DUMP_MODE=semantic
export MK_DUMP_STEPS=0
export MK_DUMP_LAYERS=3
unset MK_DUMP_NAME_REGEX

# 在原有 Native server 启动参数中增加：
#   --disable-shared-experts-fusion
# 保持 --skip-server-warmup，并且不要使用 megakernel execution backend。
```

完全退出旧 server，删除或换一个空 dump 目录，再启动并发送与 Mega 相同的请求。
dump 是请求执行时生成的，不应使用 server 启动阶段留下的旧 `step_000`。

启动前检查加载路径和 semantic 白名单：

```bash
python - <<'PY'
from sglang.srt.models import deepseek_v2
from sglang.srt.utils import tensor_dump

required = {
    "input_moeOp", "input_gateOp", "output_gateOp",
    "moe_topk_ids", "moe_topk_weights",
    "input_routedExpertsOp", "output_routedExpertsOp",
    "output_scaledRoutedExpertsOp",
    "input_sharedExpertsOp", "output_sharedExpertsOp",
    "input_sharedExpertsGateUpProjOp",
    "output_sharedExpertsGateUpProjOp",
    "input_sharedExpertsSiluAndMulOp",
    "output_sharedExpertsSiluAndMulOp",
    "input_sharedExpertsDownProjOp",
    "output_sharedExpertsDownProjOp",
    "input_routedAddOp", "input_sharedAddOp", "output_addOp", "output_moeOp",
}
print("GLM-5.2 Native MoE implementation:", deepseek_v2.__file__)
print("tensor dump:", tensor_dump.__file__)
missing = required - tensor_dump._SEMANTIC_DUMP_NAMES
assert not missing, sorted(missing)
print("MoE semantic dump allowlist: OK")
PY
```

Native `step_000` 至少应包含：

```text
input_OpRunnerGatherV2Op.npy
input_positions.npy
layer3_input_decoderLayerOp.npy
layer3_residual_input_decoderLayerOp.npy
layer3_input_inputLayernormOp.npy
layer3_output_inputLayernormOp.npy
layer3_residual_after_inputLayernormOp.npy
layer3_output_selfAttnOp.npy
layer3_input_postAttnLayernormOp.npy
layer3_output_postAttnLayernormOp.npy
layer3_residual_after_postAttnLayernormOp.npy
layer3_input_mlpOp.npy
layer3_input_moeOp.npy
layer3_input_gateOp.npy
layer3_output_gateOp.npy
layer3_moe_topk_ids.npy
layer3_moe_topk_weights.npy
layer3_input_routedExpertsOp.npy
layer3_output_routedExpertsOp.npy
layer3_output_scaledRoutedExpertsOp.npy
layer3_input_sharedExpertsOp.npy
layer3_input_sharedExpertsGateUpProjOp.npy
layer3_output_sharedExpertsGateUpProjOp.npy
layer3_input_sharedExpertsSiluAndMulOp.npy
layer3_output_sharedExpertsSiluAndMulOp.npy
layer3_input_sharedExpertsDownProjOp.npy
layer3_output_sharedExpertsDownProjOp.npy
layer3_output_sharedExpertsOp.npy
layer3_input_routedAddOp.npy
layer3_input_sharedAddOp.npy
layer3_output_addOp.npy
layer3_output_moeOp.npy
layer3_output_mlpOp.npy
layer3_output_postprocessLayerOp.npy
layer3_residual_output_postprocessLayerOp.npy
```

快速检查：

```bash
STEP_DIR=/path/to/native/tp_1/rank_0/step_000
for name in input_OpRunnerGatherV2Op input_positions \
  layer3_input_decoderLayerOp layer3_residual_input_decoderLayerOp \
  layer3_output_selfAttnOp layer3_input_mlpOp layer3_output_gateOp \
  layer3_moe_topk_ids layer3_moe_topk_weights \
  layer3_output_scaledRoutedExpertsOp layer3_output_sharedExpertsOp \
  layer3_output_addOp layer3_output_moeOp; do
  test -f "${STEP_DIR}/${name}.npy" || echo "MISSING ${name}.npy"
done
```

## 2. 执行 Mega 对齐

```bash
cd /workspace/megakernel
chmod +x examples/models/glm_5_2/run_moe_layer_alignment.sh

MOE_LAYER=3 TP_SIZE=1 RANK=0 DEVICE_ID=0 \
examples/models/glm_5_2/run_moe_layer_alignment.sh \
  /path/to/native/tp_1/rank_0/step_000 \
  /path/to/GLM-5-mxw4a8-mtp \
  /path/to/moe_alignment_output
```

输出位于 `moe_alignment_output/rank_0/`：

```text
moe_layer_report.json
moe_layer_report.csv
canonical_topk/
layer3_*.npy
```

返回码 `0` 表示全部通过，`1` 表示存在精度失败，`2` 表示缺文件、参数或运行环境错误。
脚本打印的 `FIRST FAILURE` 是在分段注入条件下的首个独立失败点。

## 3. TP2

两个 rank 分别执行脚本，使用对应 Native rank 目录，并为每个进程设置不同
`RANK`/`DEVICE_ID`；`MASTER_ADDR` 和 `MASTER_PORT` 必须一致。TP2 下如果 Native 和
Mega 都产生 `input/output_moeAllReduceOp`，脚本会自动追加比较。
