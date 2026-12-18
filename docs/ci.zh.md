# CI

> 统一入口是 `scripts/ci/ci.sh`，编排细节见下；`scripts/build.sh`、`scripts/launch.sh`、`scripts/set_env.sh` 仍是构建与启动入口。

编排在 `scripts/ci/`，用例在 `tests/`。这个分法和 SGLang 一样：`scripts/` 负责构建和安装，`scripts/ci/` 负责怎么跑，`tests/` 放用例。这里不引入 SGLang 的 workflow 矩阵和夜间评测；`.github/workflows/` 只放本仓自己的 CPU 门禁与 lint。

## 目录

```text
scripts/
  build.sh                 # CMake 构建 + 打 wheel + 安装 + 干净环境校验
  launch.sh                # 起 SGLang 服务（模式名 = target/draft 实现 × draft 是否融合）
  set_env.sh               # CANN / PYTHONPATH
  ci/
    ci.sh                  # 统一入口：build / unit / operators / forward / all
    env.sh                 # CANN、设备空闲检查、超时与杀进程
    unit_tests.py          # CPU 单测门禁（pytest 跑 tests/unit 与 benchmark/benchlib/tests）
    scope.py               # 按改动文件决定需要跑哪些阶段
    run_glm52.sh           # 整网 forward（每 rank 一个进程），随后跑 MTP
    run_glm52_mtp.sh       # MTP 单独入口
tests/
  unit/                    # 不占 NPU 的单元测试（AST 边界、路径、门禁、张量绑定等）
  operators/               # test_native_*.py：原生算子的设备用例
  models/
    test_glm52_forward.py  # 整网 forward 与 --benchmark
    test_glm52_mtp.py      # MTP 递推
  e2e/
    test_glm53_server.py   # 服务级冒烟：起服务、一次生成、日志里有 MegaKernel dispatch
.github/workflows/
  unit-test.yml            # 每次 PR 与 push 跑 CPU 门禁
  lint.yml                 # pylint，仅 error
```

`tools/` 目录已删除（旧的 `check_operator_parity.py`、`migrate_operators.py` 不再存在）。

## 统一入口

在仓库根目录执行。不写阶段名时，四段都跑：编译出包、CPU 单测、原生算子、整网。前一步失败则停止后续阶段。

```bash
bash scripts/ci/ci.sh                                   # build + unit + operators + forward
bash scripts/ci/ci.sh -c                                # 清 build/output/dist 后重建
bash scripts/ci/ci.sh build                             # 只跑 scripts/build.sh
bash scripts/ci/ci.sh unit                              # 只跑 CPU 单测门禁，不需要 NPU
bash scripts/ci/ci.sh operators                         # 只跑原生算子用例，需要卡
bash scripts/ci/ci.sh ops                               # unit + operators
bash scripts/ci/ci.sh forward weights=synthetic         # 整网，进程内构造权重
bash scripts/ci/ci.sh forward model=/path/to/GLM 0 1    # 真实权重，卡 0 和 1
bash scripts/ci/ci.sh --devices 3,4 operators forward   # 指定卡，跳过空卡等待
bash scripts/ci/ci.sh all -c                            # 显式写全四段
bash scripts/ci/ci.sh build ops forward model=/path tp=2 deviceid=0,1  # 显式阶段 + forward 参数
```

参数分类（`ci.sh` 的解析顺序）：

| 形式 | 去向 |
| --- | --- |
| `-c` / `--clean` | 传给 `scripts/build.sh` |
| `--devices <a,b>` 或 `<a-b>` | 钉住设备号，跳过空闲等待；forward 阶段自动补 `--no-preflight` 与 `deviceid=` |
| `model=` / `--model-path` / `tp=` / `deviceid=` / `weights=` / `--weights` / 纯数字 | 传给 `scripts/ci/run_glm52.sh` |
| 其它位置参数 | 作为测试模块名传给 `python3 -m unittest <args> -v`（替换默认的 `tests/operators` 发现） |

`weights=real` 必须有 `model=`，或事先 `export MODEL=`；`MODEL_PATH` 只在 `MODEL` 未设置时作为别名。没有 `MODEL`、也没写 `weights=` 时，forward 与 MTP 用 `weights=synthetic`（不读 checkpoint，参数在进程里构造）；给了 `MODEL` 且没写 `weights=` 时仍是 `weights=real`。

## 各阶段做什么

**build**：`ci_resolve_python` 找一个装了 `bladert` 的解释器，再 `PYTHON=<该解释器> bash scripts/build.sh`。`scripts/build.sh` 做 CMake 安装、在临时目录打 wheel、`pip install --force-reinstall`，并从 wheel 目录做干净环境校验（见[安装](../README.zh.md#安装)）。出包固定 `BUILD_OPERATOR_EXAMPLES=OFF`。

**unit**：跑 [scripts/ci/unit_tests.py](../scripts/ci/unit_tests.py)，即用 pytest 跑两个 suite，各用各的工作目录：`tests/unit` 在仓库根，`benchlib/tests` 在 `benchmark/`（harness 把 `benchlib` 当顶层包导入，`configs/...` 也相对该目录解析）。不导入 CANN/NPU 环境，也不等卡。带 `--base <ref>` 时会在 `<ref>` 的 worktree 里再跑一遍，只判相对它的新失败。

**operators**：先 `ci_bootstrap_operator_test_env`（导入 CANN/NPU 环境），再用 `ci_wait_devices_idle` 检查空卡（`--devices` 时改为 `ci_pin_devices`）。然后：

```bash
python3 -m unittest discover -s tests/operators -p "test_native_*.py" -v   # 有 ops 参数时改为 unittest <args>
```

**forward**：`ci_bootstrap_wheel_test_env` 后调用 [scripts/ci/run_glm52.sh](../scripts/ci/run_glm52.sh)。它每 rank 一个进程跑 `tests/models/test_glm52_forward.py`，然后用 [run_glm52_mtp.sh](../scripts/ci/run_glm52_mtp.sh) 跑 `tests/models/test_glm52_mtp.py`。

## CPU 门禁、契约测试与 e2e 冒烟

- `tests/unit` 里需要 `bladert`、`torch_npu` 或宿主 SGLang 的模块，用模块级 `unittest.SkipTest` 守卫自行跳过，因此同一套用例可以在 CPU runner 上被收集。门禁还会收集 `tests/unit/test_forward_warmup.py`（pytest 风格）与 `benchmark/benchlib/tests`，这两处 `unittest discover` 收不到。
- `tests/unit/test_sglang_contract.py` 用 AST 断言插件对外表面：`register` 入口、两个架构绑定、`TARGET` / `NEXTN`，以及 `MegaGraphBackend` / `Binding` 的方法面。宿主侧改为能力探测：三个带 NPU 钩子的宿主模块（`sglang.kernels.plugin_kernels.npu.spec`、`sglang.srt.kernel_plugins.npu`、`sglang.srt.model_executor.runner_backend.utils`）能导入就跑，导入不了就自行跳过并点名缺的是哪个：CPU runner 上的原版 SGLang 没有这些模块。`SGLANG_NPU_MEGA_HOST_CONTRACT=1` 保留严格模式：此时宿主模块导入不了、或宿主符号缺失，会让用例失败而不是跳过。
- `tests/e2e/test_glm53_server.py` 经 `scripts/launch.sh` 起服务（先 `eval "$(python -m bladert.env)"`），发一次 chat completion，并断言服务日志里出现 `Ascend MK dispatch=`。它需要 checkpoint（`MODEL`）和卡，`ci.sh` 不跑它。
- `.github/workflows/unit-test.yml` 在每次 PR 与 push 上跑 CPU 门禁；`lint.yml` 跑 pylint（仅 error）。
- `scripts/ci/scope.py` 按改动文件决定需要跑哪些阶段：纯文档改动不需要任何阶段，无法识别的路径按全阶段处理。

## 设备检查与超时

`ci_wait_devices_idle` 每 `CI_DEVICE_POLL_SEC`（默认 8，限制 5–10 秒）检查一次：

- `npu-smi info` 里每张卡都没有进程；
- `top` 与 `npu-smi` 的进程名里没有 sglang。

不满足就继续等，不会杀占卡进程。用 `--devices` 钉卡时跳过这段等待。

进程级保护：

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `FORWARD_STALL_SEC` | `180` | 某个 rank 的日志超过该秒数没有增长，杀掉该进程组 |
| `FORWARD_TIMEOUT` | `300` | 每个 rank / MTP 启动的墙钟上限 |
| `OP_TEST_STALL_SEC` | `120` | 原生算子用例的无输出上限 |
| `OP_TEST_WALL_SEC` | `600` | 原生算子用例的总墙钟上限 |
| `CI_DEVICE_POLL_SEC` | `8` | 空卡轮询间隔（5–10） |

## 单独运行

```bash
bash scripts/ci/run_glm52.sh                         # 至多 2 张可见卡，从 0 开始
bash scripts/ci/run_glm52.sh 0 1                     # TP2，卡 0 和 1
bash scripts/ci/run_glm52.sh tp=2 deviceid=0,1       # 与 megakernel CI 同形
bash scripts/ci/run_glm52.sh model=/path/to/GLM 0 1  # 真实 checkpoint
bash scripts/ci/run_glm52.sh weights=synthetic       # 不读 checkpoint
bash scripts/ci/run_glm52.sh --no-preflight 3 4      # 跳过空卡等待（调用方已钉卡）

bash scripts/ci/run_glm52_mtp.sh 0 1
python tests/models/test_glm52_forward.py --tp_size 1 --rank 0 --device_id 0 --weights synthetic
python3 scripts/ci/unit_tests.py                        # CPU 单测门禁
python3 scripts/ci/unit_tests.py --base origin/develop  # 只判相对基线的新失败
python3 -m pytest tests/unit/test_sglang_contract.py -v   # 宿主模块能导入就跑宿主侧
SGLANG_NPU_MEGA_HOST_CONTRACT=1 python3 -m pytest tests/unit/test_sglang_contract.py -v   # 严格模式：宿主模块或符号缺失即失败
MODEL=/path/to/GLM python3 -m pytest tests/e2e/test_glm53_server.py -v
```

`run_glm52.sh` 读取的环境变量：`MODEL` / `MODEL_PATH`、`GLM_WEIGHTS`（`real` | `synthetic`，未设置时跟随 `MODEL`）、`NUM_LAYERS`（15）、`ITERATIONS`（100）、`BATCH_SIZE`（8）、`MTP_TEST_ARGS`（`--iterations 100`）、`OUTPUT_DIR`（默认 `<repo>/report`），以及上表的超时变量。

整网日志与 `forward_results.json` 写到 `report/`。

## Native A5 回归

Native 用例直接调用 Torch/TorchNPU，经 BladeRT 录入 SDK 子函数；不编译也不加载
`ascendc_ops.so`（旧名 `blockrt_ops.so`），不要求 Catlass 或 SHMEM。先安装 BladeRT 与
纯 Python 插件 wheel，在有 CANN、TorchNPU 的 A5 环境指定卡号后执行：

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
| `test_glm52_bridge.py` / `test_decode_loop.py` | 检查 BS1–4 的请求/递推步布局、物理 KV 槽位、动态页表与逐请求准入；防止多请求错误复用首个请求的元数据 |
| `tests/unit/test_weights.py` | 检查宿主权重借用与 KV-B 重建，保留 BF16 FFN 的独立数学金标准，防止 gate/up 通道划分错误 |
| 其余 `tests/unit/` | 覆盖插件安装门禁、TP 录图一致提交与统一回退、输入更新、KV/输出所有权、路径解析与载荷探测，以及 `integration/` 不得 import `models/` 的 AST 边界 |

算子用例用 SDK eager 输出校验 MK 回放，改变输入后再做连续无同步提交。
这些测试不替代真实权重的 TP8 Verify/Draft 生成与 GSM8K 对照；性能测试单独运行，
不与编译、算子回归或 profiling 并发。
