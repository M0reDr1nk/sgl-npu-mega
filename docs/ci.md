# CI

编排在 `scripts/ci/`，用例在 `tests/`。`scripts/build.sh`、`scripts/launch.sh`、`scripts/set_env.sh` 仍是构建和启动入口，CI 只调用它们。

这个分法和 SGLang 一样：`scripts/` 负责构建和安装，`scripts/ci/` 负责怎么跑，`tests/` 放用例。这里不引入 SGLang 的 workflow 矩阵和夜间评测。

## 目录

```text
scripts/
  build.sh                 # 编译并打出 sgl-npu-mega wheel，复制到 dist/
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

`scripts/build.sh` 做 CMake 安装、`pip wheel`，并把 wheel 留在 `dist/`。`ci.sh` 在出包成功后执行：

```bash
python -m pip install --force-reinstall --no-deps dist/sgl_npu_mega-*.whl
```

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
bash scripts/ci/run_operator_tests.sh --build abs add
bash scripts/ci/run_glm52.sh model=/path/to/GLM 0 1
bash scripts/ci/run_glm52_mtp.sh 0 1
python tests/models/test_glm52_forward.py --tp_size 1 --rank 0 --device_id 0 --weights synthetic
pytest tests/unit
```

整网日志和 `forward_results.json` 写到 `report/`。单算子的 Markdown 和 TSV 也写到 `report/`。
