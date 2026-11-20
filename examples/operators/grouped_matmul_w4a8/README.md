# WeightQuantA8W4GroupedMxMatmul Example Readme 
# MegaKernel 
> **注意**：社区包暂不支持 950 能力，后续支持的版本敬请期待。
引用自 Catlass WeightQuantA8W4GroupedMxMatmul 算子

## GLM5.2 W4A8 UB 融合

两段 UB 融合默认开启，无需设置环境变量。重新编译设备核和主机注册后启动即可。
以下开关可显式控制融合（默认均为 `1`）：

```bash
export MK_GLM52_FUSED_GATEUP_SWIGLU=1
export MK_GLM52_FUSED_GATEUP_UB=1
export MK_GLM52_FUSED_DOWN_FINALIZE=1
```

设置 `MK_GLM52_FUSED_GATEUP_UB=0` 或 `MK_GLM52_FUSED_DOWN_FINALIZE=0`
可分别关闭两段 UB 融合；设置 `MK_GLM52_FUSED_GATEUP_SWIGLU=0` 可关闭 gate/up 与 SwiGLU 的组合路径。

融合核使用两个结果槽。在预取下一块权重后，Vector 处理上一块结果；
Cube 仅在复用对应槽时等待归还，结束时排空未完成槽。结果槽与 Catlass
权重解包的 UB 区域分离。BF16 舍入、SwiGLU/MX 量化和 top-k 累加顺序保持不变。
Dump 构建保留 gate/up、SwiGLU origin 和 down 中间结果；普通构建只写实际消费的输出。

Gate/up 默认 N256。Down 在 N512 能形成完整且均衡的 32 核任务轮次、没有 N 尾块、
且 K 不超过两个 K128 权重槽时自动选择 N512，否则使用 N256。
N512 使用 K128 和一份 L0B 缓冲以满足片上容量；不能仅修改 N 常量。

设备验证脚本支持中间结果逐位对照、改变输入的 replay 和串联 MoE 图计时：

```bash
# 生产自动分块与双缓冲
python3 -m blockrt.ops_test.test_grouped_matmul_fusion \
  --device 0 --tokens 8 --experts 256 --replays 6 --vary-input \
  --benchmark 20 --graph-batch 8
# 原串行同步/N256 对照（两段仍为 UB 融合）
python3 -m blockrt.ops_test.test_grouped_matmul_fusion \
  --device 0 --tokens 8 --experts 256 --pipeline-depth 1 --down-n 256 \
  --benchmark 20 --graph-batch 8
```

`device_us` 是设备事件测得的串联图平均每段 MoE 耗时，包含 MegaKernel 内部调度。
测试显式保留并对照中间结果；计时另外使用关闭中间结果写出的图。
`--gate-n`、`--down-n` 和 `--pipeline-depth` 用于对照试验，不需要增加生产环境变量。
## 功能介绍
- 演示 Ascend 950 上的伪量化场景下的 Group Mx Matmul 矩阵乘法：左矩阵 A 与伪量化后的右矩阵 B 经 MX 缩放（`float8_e8m0`）后在 Cube 上完成乘加，输出为 FP16。
- 本示例中 A 元素类型为 `float8_e4m3_t`，B 元素类型为 `float4_e2m1x2_t`；缩放因子为 `float8_e8m0_t`。未启用 Bias（`ElementBias` 为 `void`）。
- 默认布局为 A `RowMajor`、B `Weight4BitnZ`、C `RowMajor`。
- B矩阵布局仅支持`Weight4BitnZ`, `ColumnMajor`。通常的fp4内部分型为16x64，但这里的Weight4BitnZ内部分型为16x32，和fp8分型保持一致，目的是为了方便vector将fp4 cast到fp8，省去的分型转换，提高算子性能，Weight4BitnZ分型结构如下图：

![image-20260716195802809](https://raw.gitcode.com/weixin_42818618/picture0/raw/main/image-20260716195802809.png)

## 代码组织 MegaKernel 版本
```text
├── grouped_matmul
│   ├── register                                        # CMake 编译文件
|   |   ├── op_kernel
|   |   |   ├─ grouped_matmul.cpp                       # 算子接口
|   |   |   ├─ weight_quant_a8w4_grouped_mx_matmul.hpp  # catlass 实现
|   |   ├─register_grouped_matmul.cpp                   # 算子Mega注册
|   |   ├─register_grouped_matmul.hpp
│   ├── README.md
│   ├── gen_data.py
│   └── grouped_matmul.cpp                              # 主测试文件

```
## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考 [quickstart](../../docs/zh/1_Practice/01_quick_start.md#编译执行)。本用例为 Ascend 950（3510）算子，编译时需加 `-DCATLASS_ARCH=3510`。
- 执行算子。
**编译指定用例：**
```bash
bash build.sh
```
**生成测试样例**（在 `data` 下生成 `input/` 与 `golden/`）：

```bash
python3 gen_data.py group_list 128,128 256 256 256 1
```

**gen_data.py脚本参数说明：**
| 参数 | 含义 |
| :--- | :--- |
| `group_m_list` | 每个专家对应的分组大小 |
| `expect_m_per_group` | 随机分组模式，按每组期望分组大小随机生成分组 |
| `group_num` | 专家数 / 分组数 |
| `expect_m_per_group` | 每组期望平均分组大小 |
| `m` | 总的 M 上限，要求 `m >= sum(group_m_list)` |
| `k` | 矩阵乘的 k 维 |
| `n` | 矩阵乘的 n 维 |
| `isNz` | 0 为 nd 布局，1 为 nZ 布局 |

需要注意的是，脚本可以生成任意大小n、k数据。
对于本例matmul，nd支持任意shape，Weight4BitnZ需要按分型对齐

**执行测试样例：**
因采用相对路径，需cd到exe所在位置再执行
```bash
cd build/examples/operators
./grouped_matmul_exe
```

执行结果如下，说明精度比对成功：
```text
Compare success.
```

## 使用说明

**算子计算逻辑**
本 example 完成 Grouped mx 量化矩阵乘：
```
C = (MxScaleA x A) * (MxScaleB x B) + Bias
```
- A、B 支持数据类型为 `float8_e4m3` 和 `float4_e2m1`，B 矩阵伪量化为 `float8_e4m3` 后参与 Cube 计算。
- `MxScaleA`、`MxScaleB` 支持数据类型为 `float8_e8m0`。

## 性能测试
本例性能对比如下表格所示
| group_num | m_per_expert | n | k | catlass(us) | 标杆(us) | 标杆/catlass |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 48 | 64 | 4096 | 1024 | 89.573 | 164.111 | 1.83214808 |
| 48 | 80 | 4096 | 1024 | 94.001 | 167.312 | 1.779895959 |
| 48 | 96 | 4096 | 1024 | 96.111 | 178.953 | 1.861940881 |
| 48 | 112 | 4096 | 1024 | 101.063 | 181.987 | 1.800728259 |
| 48 | 128 | 4096 | 1024 | 106.075 | 162.171 | 1.528833373 |

本例采用了动态 tiling、L2 Cache Hit、Double Buffer 等优化，实现性能提升 10%+。

### BS8 动态活跃专家数验证

Gate/up 在能够由总路由行数和非空专家数证明每个专家只需一个 M tile 时，
直接索引本 lane 的专家/N 任务，避免所有 lane 重复扫描整个活跃专家列表。
专家数在每次执行时读取，不固定为 50；不满足条件时使用原扫描路径。
GEMM 分块、任务所属 lane、SwiGLU/量化与 down/finalize 精度保持不变。

```bash
python3 -m blockrt.ops_test.test_grouped_matmul_fusion \
  --device 0 --tokens 8 --experts 256 --active-experts 50 \
  --replays 6 --vary-input --benchmark 100 --graph-batch 8
# --active-experts 可改为 40/48/49/56/64；--skewed 生成同样活跃数的偏斜路由。
```
