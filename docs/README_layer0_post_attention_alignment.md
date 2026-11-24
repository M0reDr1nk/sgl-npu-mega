> 从 megakernel_oss `examples/models/glm_5_2` 原样搬来。还没按今天的算子重跑。设备重跑留到适配阶段 E。

# GLM-5.2 第一层 Attention 后精度对齐

该工具暂不判断 Attention/KV cache 精度。它从 SGLang Native dump 读取正确的
`layer0_output_selfAttnOp.npy`，在 MegaKernel 原始完整 graph 内替换 layer 0
Attention 交给 `post_attention_layernorm` 的值，然后继续验证：

1. post-attention AddRMSNorm；
2. layer 0 Dense MLP 的 gate/up projection；
3. SwiGLU；
4. down projection；
5. layer 0 返回的 MLP 分支和 residual 分支；
6. Native dump 包含 postprocess 输出时，额外验证 layer 0 到 layer 1 的双分支交接。

为按算子隔离误差，脚本会先保存并比较 Mega 自己计算的
`output_postAttnLayernormOp`，随后用 Native `input_mlpOp` 作为 Dense MLP 的实际输入。
因此 gate/up 的误差不包含上游 RMSNorm 已通过门限但非零的量化差异。
同理，Mega gate/up 的计算结果用于 `output_gateUpProjOp` 判断，但 Native gate/up
输出会作为实际 SwiGLU 输入；Mega SwiGLU 结果用于 `output_siluAndMulOp` 判断，Native
SwiGLU 输出会作为实际 down projection 输入。三个算子的结论互不级联污染。

Attention 本身仍会被 capture 和执行，因此没有删算子或改变原来的网络构图；只有
Attention 输出到后半层的边界被替换。Mega dump 会额外保存
`layer0_computed_output_selfAttnOp.npy`，用于观察被旁路的真实 Attention 输出，但它
不参与本阶段 PASS/FAIL。

## 1. Native dump 要求

当前 SGLang 已把 Dense MLP 和 postprocess 名称加入 semantic 白名单。为了得到两边
一致的完整清单，请完全退出旧 Native server，使用新空目录重新生成 `step_000`。
目录至少需要包含：

```text
input_OpRunnerGatherV2Op.npy
input_positions.npy
layer0_output_selfAttnOp.npy
layer0_input_postAttnLayernormOp.npy
layer0_output_postAttnLayernormOp.npy
layer0_residual_after_postAttnLayernormOp.npy
layer0_input_mlpOp.npy
layer0_output_gateUpProjOp.npy
layer0_output_siluAndMulOp.npy
layer0_output_downProjOp.npy
layer0_output_mlpOp.npy
layer0_input_postprocessLayerOp.npy
```

修复 Native semantic 白名单并重新生成后，还应包含下面四个内部输入 alias，脚本
会自动比较。为兼容旧 dump，它们缺失时仍只打印 `optional internal input skipped`：

```text
layer0_input_denseMlpOp.npy
layer0_input_gateUpProjOp.npy
layer0_input_siluAndMulOp.npy
layer0_input_downProjOp.npy
```

若还包含下面两个 layer 0 postprocess 文件，脚本会与 Mega 的同名文件直接比较，
检查第一层结束时的双分支状态；缺少时只跳过这
两个冗余交接检查，不影响 layer 0 内部对齐：

```text
layer0_output_postprocessLayerOp.npy
layer0_residual_output_postprocessLayerOp.npy
```

如需重新生成 reference，启动 SGLang Native 时使用：

```bash
cd /workspace/sglang
export PYTHONPATH="${PWD}/python:${PYTHONPATH:-}"
export MK_DUMP_ENABLE=1
export MK_DUMP_MODE=semantic
export MK_DUMP_STEPS=0
export MK_DUMP_LAYERS=0
unset MK_DUMP_NAME_REGEX
```

启动 server 前必须确认 Python 加载的是刚修改的仓库，并且白名单已经生效：

```bash
python - <<'PY'
from sglang.srt.models import deepseek_v2, glm4_moe
from sglang.srt.utils import tensor_dump

required = {
    "input_denseMlpOp",
    "input_gateUpProjOp",
    "output_gateUpProjOp",
    "input_siluAndMulOp",
    "output_siluAndMulOp",
    "input_downProjOp",
    "output_downProjOp",
}
print("tensor_dump loaded from:", tensor_dump.__file__)
print("GLM entry loaded from:", glm4_moe.__file__)
print("Native decoder/MLP loaded from:", deepseek_v2.__file__)
missing = required - tensor_dump._SEMANTIC_DUMP_NAMES
assert not missing, f"semantic allowlist is stale: {sorted(missing)}"
print("Native Dense MLP dump allowlist: OK")
PY
```

`tensor_dump loaded from` 必须指向当前 SGLang 源码目录下的
`python/sglang/srt/utils/tensor_dump.py`，`Native decoder/MLP loaded from` 必须指向
同一仓库的 `python/sglang/srt/models/deepseek_v2.py`，不能指向系统 `site-packages`。

GLM-5.2 的入口类 `GlmMoeDsaForCausalLM` 定义在 `glm4_moe.py`，但它继承
`DeepseekV2ForCausalLM`；Native decoder layer 和前三层 Dense MLP 实际执行
`deepseek_v2.py`。因此本阶段的内部算子 dump 点也维护在该真实执行路径中。

无需编译算子，但必须重启 Native server 才会加载更新后的 Python。仍需使用
`--skip-server-warmup`，并且不要添加 `--model-execution-backend megakernel`。请求内容、
token 数、position、模型权重和 TP 必须与 Mega 验证保持一致。

请求完成后可先检查本阶段的完整 Native 清单：

```bash
STEP_DIR=/workspace/dumps/glm52/native/tp_1/rank_0/step_000
for name in \
  output_selfAttnOp \
  input_postAttnLayernormOp output_postAttnLayernormOp \
  residual_after_postAttnLayernormOp input_mlpOp \
  input_denseMlpOp input_gateUpProjOp output_gateUpProjOp \
  input_siluAndMulOp output_siluAndMulOp \
  input_downProjOp output_downProjOp output_mlpOp \
  input_postprocessLayerOp output_postprocessLayerOp \
  residual_output_postprocessLayerOp; do
  test -f "${STEP_DIR}/layer0_${name}.npy" || echo "MISSING layer0_${name}.npy"
done
```

没有 `MISSING` 输出后再运行 Mega 对齐脚本。

## 2. 运行

修改包含 Python 构图侧逻辑，不新增 A5 kernel；同步代码后无需为这个旁路功能单独
clean build。若同时修改过算子实现，仍需按算子修改要求重编译并加载最新 `output`。

```bash
cd /workspace/megakernel/examples/models/glm_5_2
chmod +x run_layer0_post_attention_alignment.sh

DEVICE_ID=1 ./run_layer0_post_attention_alignment.sh \
  /mnt/share/chouweizhong/dump/native/tp_1/rank_0/step_000 \
  /mnt/share/weights/GLM-5-mxw4a8-mtp \
  /mnt/share/chouweizhong/dump/layer0_post_attention
```

TP2 时每个 rank 使用各自的 Native rank 目录，并设置对应环境变量：

```bash
TP_SIZE=2 RANK=0 DEVICE_ID=0 MASTER_PORT=4045 \
  ./run_layer0_post_attention_alignment.sh NATIVE_RANK0_DIR MODEL_PATH OUT_DIR

TP_SIZE=2 RANK=1 DEVICE_ID=1 MASTER_PORT=4045 \
  ./run_layer0_post_attention_alignment.sh NATIVE_RANK1_DIR MODEL_PATH OUT_DIR
```

两个进程需要同时启动。默认门限为 cosine >= `0.9999` 且 relative L2 <= `0.003`，
可以通过 `COSINE_THRESHOLD` 和 `REL_L2_THRESHOLD` 调整。

## 3. 输出与定位顺序

输出目录为 `OUT_DIR/rank_N/`：

```text
layer0_*.npy
layer0_output_postprocessLayerOp.npy
layer0_residual_output_postprocessLayerOp.npy
layer0_post_attention_report.json
layer0_post_attention_report.csv
```

返回码：`0` 表示全部通过，`1` 表示出现精度失败，`2` 表示输入/模型/设备/构图错误。
日志中的 `FIRST FAILURE` 是本阶段最早失配点，按以下顺序定位：

```text
injected attention output
  -> post-attention AddRMSNorm
  -> gate/up projection
  -> SwiGLU
  -> down projection
  -> output_mlp + residual
  -> layer 1 handoff（Native 提供时）
```

如果第一个点不是严格一致，优先检查是否混用了不同请求、step、rank 或 token 数的
Native dump；不要继续解释后续 MLP 误差。

## 4. 适用范围

- 该路径只给精度调试使用，不应作为正式推理的 Attention 实现。
- 当前只注入 layer 0；其他层仍使用 Mega 自己的 Attention/KV cache 结果。
- layer 0 还会在已比较的 post-attention norm 后注入 Native MLP 输入，用于分段定位。
- gate/up 与 SwiGLU 的 Native 输出分别只驱动下一算子；对应 Mega 计算结果仍单独 dump
  和比较，不会被注入值覆盖。
- 脚本只分析 layer 0。后续层即使执行，其结果也不属于本报告的精度结论。
- `layer0_computed_output_selfAttnOp.npy` 与注入值不同是预期现象，直到 Attention/KV
  cache 单独完成对齐。
