# GLM-5.3/5.2 调试与 dump 指南

本文记录 GLM-5.3/5.2 的 dump 与调试开关，以及用 dump 数据定位精度/接线问题的基本流程。这些开关不是部署开关，默认关闭；开启后可能打印日志、写盘或降低运行速度，不要用于性能测试或生产服务。

## 1. dump 变量

这些变量只在显式调用 `Glm52MegaKernel.dump_layer_outputs()` 时读取。服务进程不会自动触发 dump；仓内唯一调用点是 `tests/models/test_glm52_forward.py` 的 `--dump` 参数（`tests/models/test_glm52_forward.py:383`）。

| 变量 | 默认 / 取值 | 作用 | 读取位置 |
|---|---|---|---|
| `MK_DUMP_MODE` | `semantic`；`semantic` / `ops` / `both` | `semantic` 写层/语义锚点，`ops` 写图算子，`both` 两者都写 | `sgl_npu_mega/models/glm52/glm5_2_dump.py:252` |
| `MK_DUMP_LAYERS` | 空；支持 `0,2-4` | 层过滤；只作用于 `layerN` 阶段，`final_norm`/`lm_head` 不受影响 | `glm5_2_dump.py:259` |
| `MK_DUMP_NAME_REGEX` | 空 | 按 dump 名称正则过滤；`ops` 模式最常用，语义锚点也会被匹配；非法正则会抛 `re.error` | `glm5_2_dump.py:265` |
| `MK_DUMP_INPUTS` | `1`；`0/false/no/n/off` 关闭 | 是否 dump 算子输入 | `glm5_2_dump.py:270` |
| `MK_DUMP_WEIGHTS` | `0`；`1/true/yes/y/on` 打开 | 是否 dump 权重；`MK_DUMP_INPUTS=1` 时仍默认跳过参数张量，打开本变量才会写权重 | `glm5_2_dump.py:271` |

补充：

- `MK_DUMP_ENABLE` 是 BladeRT 侧变量，不是这里的 dump 触发开关。它的唯一读取点是 `megakernel/bladert/graph/capture/dag.py:86-92`，用于校验当前 `blade_rt` 是否具备 tensor-dump 能力；真正的 dump 能力由 Dump 构建决定。未设置 `MK_DUMP_ENABLE` 不影响本节变量，只要 `blade_rt.TENSOR_DUMP_ENABLED` 为真，显式调用 `dump_layer_outputs()` 仍可工作。
- dump 输出是 `.npy` 文件，目录由调用方传入；`dump_tensor()` 对单个张量失败只打印 `[dump] skipped ...` 并跳过，不中断整个 dump。
- 如果需要完整语义 dump，先确认图是按 Dump 版本构建的；否则 `dump_layer_outputs()` 会报错并提示重新构建。

## 2. 调试日志与审计变量

### 2.1 调试日志

| 变量 | 默认 / 取值 | 作用 | 读取位置 |
|---|---|---|---|
| `MK_GLM52_MTP_DEBUG` | 空；`1/true/yes/y/on` | MTP 合成 `ForwardBatchInfo` 时打印 shape 指纹，用于定位捕获期 shape/接线问题 | `sgl_npu_mega/models/glm52/glm5_2_mtp_graph.py:407` |
| `MK_GLM52_WEIGHT_DEBUG` | `0`；`1/true/yes/y/on` | 打印权重加载调试信息（tp size、融合权重形状等） | `sgl_npu_mega/models/glm52/weight_loader.py:33`；调用点 `:560,604,689,747,766` |
| `MK_DISPATCH_LOG_EVERY` | `0`；非负整数 | 每 N 次 dispatch 打一条路由计数日志；`0` 关闭 | `sgl_npu_mega/integration/binding.py:150-158`；使用 `:170` |
| `MK_VOTE_TIMING` | 空；`1/true/yes/y/on` | 打印每次 TP 投票的 `all_reduce` 耗时，用于定位投票开销 | `sgl_npu_mega/integration/routing.py:20`（import 时读一次） |

说明：

- `MK_GLM52_MTP_DEBUG` 由原 `MK_MTP_DEBUG` 改名而来；旧名不再读取。它只在 MTP 图捕获路径打印，普通 decode/replay 不会输出。
- `MK_GLM52_WEIGHT_DEBUG` 由原 `GLM52_WEIGHT_DEBUG` 改名而来，并改为统一 truthy 解析（`1/true/yes/y/on`）；旧名不再读取。
- `MK_DISPATCH_LOG_EVERY` 由 `SGLANG_NPU_MK_DISPATCH_LOG_EVERY` 降级改名而来；旧名不再读取。非法值在 `Binding` 构造期报 `ValueError`，开启后会产生周期性日志，不要用于性能计时。
- `MK_VOTE_TIMING` 由 `SGLANG_NPU_MK_VOTE_TIMING` 降级改名而来；旧名不再读取。它在 import 时读一次，必须进程启动前设置；只打印投票耗时，不要用于性能测试或生产计时。
- 这些变量都在进程启动、模型加载/捕获或 binding 构造阶段读取，建议在进程启动前设置。

### 2.2 数值审计

| 变量 | 默认 / 取值 | 作用 | 读取位置 |
|---|---|---|---|
| `MK_AUDIT_DIR` | 未设置=关；非空目录 | 按 TP rank 写路由元数据到 `<dir>/tp{rank}/<route>-NNNNN.pt`，含选中行，供离线审计 | `sgl_npu_mega/integration/binding.py:146`；写 `integration/audit.py:13,34-37` |
| `MK_AUDIT_ROUNDS` | `4`；非负整数 | 每条 route 最多写多少轮审计；仅在 `MK_AUDIT_DIR` 非空时生效 | `sgl_npu_mega/integration/audit.py:21` |

说明：

- 这两个变量由 `SGLANG_NPU_MK_AUDIT_DIR` / `SGLANG_NPU_MK_AUDIT_ROUNDS` 降级改名而来；旧名不再读取。
- 这两个变量只用于离线数值审计，默认关闭；**不要用于性能测试或生产计时**，开启后会同步写盘并明显降低运行速度。
- 审计目录按 TP rank 分开；多 rank 场景下每个 rank 写自己的 `tp{rank}/`。
- 审计文件是 PyTorch `.pt`，内容包含路由 step 元数据和可选选中行；不在正常服务路径消费。
- 这两个变量运行期读取：`AUDIT_DIR` 在 `Binding` 构造时读，`AUDIT_ROUNDS` 在每轮审计写入时读。

### 2.3 路由与投票

| 变量 | 默认 / 取值 | 作用 | 读取位置 |
|---|---|---|---|
| `SGLANG_NPU_MK_TP_VOTE` | `replicated`；`replicated` / `auto` / `always` | TP 逐 step 投票策略：`replicated` 依赖 batch 在 TP rank 间复制，跳过集合通信；`auto` 只在本地条件可能分叉时投票；`always` 每步投票。PD decode 强制 `always` 并忽略本变量（记 warning）；非法值在 `Binding` 构造期 `ValueError` | `sgl_npu_mega/integration/binding.py:128-141` |

说明：

- 这是**排障开关**，不是性能调优旋钮。默认 `replicated` 是生产口径；只有怀疑各 rank 路由分叉、或要对比投票开销时才改 `auto` / `always`。
- 它确实会改变路由/投票语义，和本文其它只读写日志的变量不同；测投票耗时配合 `MK_VOTE_TIMING` 使用。
- 变量在 `Binding` 构造（安装阶段）读取，必须在进程启动前设置。

## 3. 与生产开关的边界

- 除 `SGLANG_NPU_MK_TP_VOTE` 外，本文变量不参与 MK 准入、路由或图宽度计算；该变量只改变投票策略，默认值即生产口径。
- 图内 page table 宽度现在完全由 server args 自动推导（`context_length/page_size` 向上取 2 的幂，最小 128），不再提供环境变量覆盖。
- 生产部署只需关注根 README 的「运行期环境变量」；dump/调试/审计开关不应进入部署脚本。

## 4. 用 dump 数据调试

### 4.1 准备 Dump 版 blade_rt

dump 依赖 `blade_rt.TENSOR_DUMP_ENABLED`。普通 Release 构建不包含该能力，需要重新构建并安装 Dump 版 BladeRT：

```bash
cd /path/to/megakernel
source set_env.sh
bash scripts/build.sh -c -t Dump --install

# 确认能力已打开，且当前 Python 加载的是新构建
python3 -c "import blade_rt; print(blade_rt.__file__, blade_rt.TENSOR_DUMP_ENABLED)"
```

期望输出末尾为 `True`。如果安装后仍是旧版本，先确认 `blade_rt.__file__` 指向新 wheel 的 `blade/lib`，再重启 Python 进程。

### 4.2 跑一次带 dump 的 forward

仓内入口是 `tests/models/test_glm52_forward.py --dump`。dump 目录固定为当前工作目录下的 `mk_dump/`；每次运行前先清理，避免新旧文件混在一起：

```bash
cd /path/to/sgl-npu-mega
rm -rf mk_dump

MK_DUMP_MODE=semantic \
MK_DUMP_LAYERS=0,2-4 \
MK_DUMP_INPUTS=1 \
MK_DUMP_WEIGHTS=0 \
python tests/models/test_glm52_forward.py \
  --dump \
  --model-path /path/to/GLM-5.3/5.2-checkpoint \
  --device_id 0
```

TP/EP 场景按测试脚本原有参数加 `--tp_size`、`--rank`、`--device_id`；多 rank 时每个 rank 都会写自己的 `mk_dump/`，建议先单独跑单 rank 定位。

常用变体：

```bash
# 只看算子级 dump，并按名称过滤
MK_DUMP_MODE=ops MK_DUMP_NAME_REGEX='attention|moe|quant' \
python tests/models/test_glm52_forward.py --dump ...

# 同时看语义锚点和算子级 dump
MK_DUMP_MODE=both MK_DUMP_LAYERS=0,3-5 \
python tests/models/test_glm52_forward.py --dump ...
```

环境变量在 `dump_layer_outputs()` 调用时读取；在命令前设置即可，不需要改代码。`MK_DUMP_LAYERS`、`MK_DUMP_NAME_REGEX` 只影响本次 dump，不影响已捕获图。

### 4.3 文件命名

`MK_DUMP_MODE` 决定输出集合：

| 模式 | 文件名 | 内容 |
|---|---|---|
| `semantic` | `layer{N}_{name}.npy` | 每层语义锚点张量，如 attention/MoE 的输入输出 |
| `semantic` | `final_norm_output.npy`、`lm_head_output.npy` | 最终 norm 输出、LM head 输出 |
| `semantic` | `layer{N}_attention_packed_kv_cache_written.npy` | 按 `slot_mapping` 写入的 packed KV 行，uint8、每行 656 字节 |
| `semantic` | `layer{N}_attention_packed_kv_cache_consumed.npy` | sparse attention top-k 实际消费的 packed KV 行 |
| `ops` | `{layer_id}_{op_name}_{idx}[_outputN].npy` | 图算子输出；同一 stage/op 的第 idx 次出现 |
| `ops` | `{layer_id}_{op_name}_{idx}_inputN.npy` | 图算子输入，需 `MK_DUMP_INPUTS=1` |
| `ops` | `embed_{op_name}_{idx}[_inputN].npy` | embedding 的输入/输出特例 |

说明：

- `tensor_to_numpy()` 会把 bf16 / fp8 转到 float32 再保存；因此普通张量的 `.npy` dtype 是 float32，不能再用它判断原始量化 dtype。
- packed KV cache 行保留原始 ABI：uint8、每行 656 字节，包含 FP8 数值、BF16 RoPE 和 FP32 scale；比较时按字节或按解析后的字段比较，不要当普通 float 张量。
- 内部格式（FRACTAL_NZ 等）无法直接拷到 host 的张量会被 `dump_tensor()` 跳过，stderr 出现 `[dump] skipped ...`；关键张量被跳过时说明 dump 不完整。

### 4.4 快速检查和对比

先看文件是否齐全、shape/dtype 是否符合预期：

```python
import numpy as np
from pathlib import Path

dump_dir = Path("mk_dump")
for path in sorted(dump_dir.glob("*.npy"))[:20]:
    tensor = np.load(path)
    print(path.name, tensor.shape, tensor.dtype)
```

与参考实现/已知正确结果对比时，保证两边使用同一模型、同一输入、同一 TP/EP、同一层数和同一 dtype。按同名文件比较：

```python
import numpy as np


def compare(name, rtol=1e-2, atol=1e-2):
    actual = np.load(f"mk_dump/{name}")
    expected = np.load(f"ref_dump/{name}")
    print(name, "shape", actual.shape, expected.shape, "dtype", actual.dtype, expected.dtype)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


compare("final_norm_output.npy")
compare("layer0_attention_packed_kv_cache_written.npy", rtol=0, atol=0)  # uint8 行，按字节比较
```

注意：

- bf16/fp8 转成 float32 后仍有量化误差，先放宽容差（如 `rtol=1e-2, atol=1e-2`），确认量级一致后再收紧；不要直接用 `np.array_equal` 比较浮点张量。
- packed KV 行是 uint8 ABI，优先用 `np.array_equal` 或逐字段解析后比较。
- 文件名对不上时，先检查 `MK_DUMP_MODE`、`MK_DUMP_LAYERS`、`MK_DUMP_NAME_REGEX` 是否把目标过滤掉了。
- 多 rank 对比时确认比较的是同一 TP/EP rank 的 `mk_dump/`。

### 4.5 推荐排查顺序

1. 先看 `final_norm_output.npy` 和 `lm_head_output.npy`：确认是全局数值偏差还是局部层/算子问题。
2. 用 `MK_DUMP_LAYERS` 二分层范围，定位第一处出现差异的 `layer{N}_*.npy`。
3. 切到 `MK_DUMP_MODE=ops`，在该层用 `MK_DUMP_NAME_REGEX` 缩小到 attention/MoE/quant 等算子。
4. 对可疑算子打开 `MK_DUMP_INPUTS=1`；需要区分“输入就错”还是“算子算错”，再打开 `MK_DUMP_WEIGHTS=1` 检查参数是否加载正确。
5. MTP 相关 shape/接线问题先用 `MK_GLM52_MTP_DEBUG=1` 看 shape 指纹，再决定是否做 tensor dump；MTP 的算子级 dump 依赖同一个 Dump 版 `blade_rt`。
6. 精度问题定位到具体算子后，先核对输入 dtype/布局和量化 scale，再怀疑 kernel 实现；packed KV 问题优先比较 written/consumed 行。

### 4.6 常见失败

| 现象 | 原因/处理 |
|---|---|
| `Cannot dump ... without tensor-dump support` | 当前 `blade_rt` 不是 Dump 构建；按 4.1 重新构建并安装 |
| `dump_layer_outputs() must be called after build_graph_for() and replay_unit()` | 没有先构图/回放；使用测试脚本的 `--dump` 路径，不要直接调用空 kernel |
| stderr 出现 `[dump] skipped ...` | 该张量是内部格式或无法拷到 host；dump 不完整，需要换 dump 点或先做格式转换 |
| `mk_dump/` 里混有旧文件 | 每次运行前 `rm -rf mk_dump`，或按 run 目录分开保存 |
| `MK_DUMP_MODE=ops` 但没有算子文件 | 检查 `MK_DUMP_LAYERS`/`MK_DUMP_NAME_REGEX` 是否过滤过严，以及图是否真的被捕获 |
