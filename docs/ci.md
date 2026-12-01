# CI

编排在 `scripts/ci/`，用例在 `tests/`。`scripts/build.sh`、`scripts/launch.sh`、`scripts/set_env.sh` 仍是构建和启动入口，CI 只调用它们。

这个分法和 SGLang 一样：`scripts/` 负责构建和安装，`scripts/ci/` 负责怎么跑，`tests/` 放用例。这里不引入 SGLang 的 workflow 矩阵和夜间评测。

## 目录

```text
scripts/
  build.sh                 # 编译、打包并安装 sgl-npu-mega 平台 wheel
  build_tests.sh           # 单算子 example 可执行文件
  launch.sh                # 起服务
  set_env.sh
  ci/
    ci.sh                  # 统一入口
    env.sh                 # CANN/SHMEM、空卡检查、无输出超时杀掉
    run_operator_tests.sh
    run_glm52.sh           # 整网 forward，然后 MTP
    run_glm52_mtp.sh
tests/
  unit/                    # 不占 NPU 的单元测试
  operators/operator_tests.py
  models/test_glm52_forward.py
  models/test_glm52_mtp.py
```

## 统一入口

在仓库根目录执行。不写阶段名时，三步都跑：编译出包、单算子、整网。前一步失败则停止。

```bash
bash scripts/ci/ci.sh
bash scripts/ci/ci.sh -c
bash scripts/ci/ci.sh build
bash scripts/ci/ci.sh ops
bash scripts/ci/ci.sh forward model=/path/to/GLM 0 1
bash scripts/ci/ci.sh build ops forward model=/path tp=2 deviceid=0,1
```

`-c` / `--clean` 传给 `scripts/build.sh`。`model=`、`tp=`、`deviceid=` 和设备号传给整网测试。其余参数传给单算子测试。

`weights=real` 的整网测试必须有 `model=`，或者事先 `export MODEL=`。`MODEL_PATH` 只在 `MODEL` 未设置时作为别名。没有 `MODEL`、也没有写 `weights=` 时，forward 和 MTP 使用 `weights=synthetic`：不读 checkpoint，参数在进程里构造。显式写法是 `bash scripts/ci/ci.sh forward weights=synthetic`。给了 `MODEL` 且没写 `weights=` 时仍是 `weights=real`。

## 编译出包

`scripts/build.sh` 做 CMake 安装，在临时目录打包并安装平台 wheel。单独运行原生 TP Forward 或 MTP 时，可在已安装 Blade 和纯 Python 插件 wheel 的环境执行，无需 SHMEM。

出包时 `BUILD_OPERATOR_EXAMPLES=OFF`。单算子阶段会再跑 `scripts/build_tests.sh`，用刚编出的 kernel 生成 `build/examples/operators/*_exe`。

## 设备检查

单算子和整网启动前都会调用 `ci_wait_devices_idle`：

- `npu-smi info` 里每张卡都没有进程。
- `top` 和 `npu-smi` 的进程名里没有 sglang。

不满足就每 8 秒再查（`CI_DEVICE_POLL_SEC`，限制在 5–10 秒）。脚本不会杀掉占卡进程。

某个 rank 的日志超过 `FORWARD_STALL_SEC`（默认 180 秒）没有增长，或者超过 `FORWARD_TIMEOUT`（默认 300 秒），会杀掉该进程组。单算子对应的是 `OP_TEST_STALL_SEC` 和 `OP_TEST_WALL_SEC`。

## 单独运行

```bash
bash scripts/ci/run_operator_tests.sh
bash scripts/ci/run_operator_tests.sh --build matmul_rope masked_fill
bash scripts/ci/run_glm52.sh model=/path/to/GLM 0 1
bash scripts/ci/run_glm52_mtp.sh 0 1
python tests/models/test_glm52_forward.py --tp_size 1 --rank 0 --device_id 0 --weights synthetic
pytest tests/unit
```

整网日志和 `forward_results.json` 写到 `report/`。单算子的 Markdown 和 TSV 也写到 `report/`。

## Native A5 回归

Native 用例直接调用 Torch/TorchNPU，经 Blade 录入 SDK 子函数；不编译或加载
`blockrt_ops.so`，不要求 Catlass 或 SHMEM。先安装 Blade 与纯 Python 插件 wheel，
在有 CANN、TorchNPU 的 A5 环境指定卡号后执行：

```bash
python -m unittest discover -s tests/unit -p 'test_*.py'
DEVICE_ID=0 python -m unittest discover -s tests/operators -p 'test_native_*.py'
```

| 用例 | 保留原因与检查范围 |
| --- | --- |
| `test_native_rms_norm_dynamic_mx_quant.py` | 检查三种模型宽度、E8M0 scale 视图及后续投影依赖，防止退回旧手写归一化 |
| `test_native_swiglu_mx_quant.py` | 检查量化融合的尾块与后续投影；BF16/MXFP8 Dense FFN 分别录成三/五节点，在 M=1、8 下验证构造、跨算子依赖与连续回放 |
| `test_native_grouped_matmul_swiglu_quant.py` | 检查 W4/W8 专家路由变化、计数与前缀和语义，覆盖 W8 全核同步 MIX 到原生 Cube Down 投影 |
| `test_native_gather.py` | 检查真实词表宽度下 SIMD/SIMT 的不同核数与非矩形分块；改变索引后验证 Embedding→RmsNorm 依赖和三个输出的连续回放 |
| `test_native_attention.py` | 检查 BSND/TND、变请求边界/页表/KV 长度，验证 Indexer→SparseAttention 连续 MIX 资源复用 |
| `test_glm52_handoff.py` / `test_decode_loop.py` | 检查 BS1–4 的请求/递推步布局、物理 KV 槽位、动态页表与逐请求准入；防止多请求错误复用首个请求的元数据 |
| `tests/unit/test_weights.py` | 检查宿主权重借用与 KV-B 重建，保留 BF16 FFN 的独立数学金标准，防止 gate/up 通道划分错误 |
| 其余 `tests/unit/` | 覆盖插件安装门禁、TP 录图一致提交与统一回退、输入更新、KV/输出所有权，以及可选手写载荷的路径隔离 |

算子用例用 SDK eager 输出校验 MK 回放，改变输入后再做连续无同步提交。
这些测试不替代真实权重的 TP8 Verify/Draft 生成与 GSM8K 对照；性能测试单独运行，
不与编译、算子回归或 profiling 并发。上文 `operator_tests.py` 专用于仍保留的
AscendC C++ examples，与 Native 回归分开执行。
