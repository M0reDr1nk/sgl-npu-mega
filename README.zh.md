# SGLang-NPU-Mega

[English](README.md)

这是面向昇腾 NPU 的 [SGLang](https://github.com/sgl-project/sglang) MegaKernel 插件。
插件通过 BladeRT 捕获和回放计算图，加速小批量请求的目标模型解码、推测解码验证和 NextN 草稿模型解码。

启动 SGLang 时添加 `--enable-npu-megakernel` 即可启用插件。
SGLang 继续负责 Prefill、Draft Extend、采样和 token 验收。
当前批次没有匹配的 MegaKernel 图时，SGLang 会回退到原生执行路径。

## 支持的模型

| 模型 | NPU | 并行配置 | 批大小 | 加速范围 |
| --- | --- | --- | --- | --- |
| GLM-5.3、GLM-5.2（ModelSlim W4A8） | Ascend 950 | TP8 | 1–16 | 目标模型解码与验证、NextN 草稿模型融合或逐步解码 |

两个模型均使用 `fp8_e4m3` KV 缓存，页大小为 128。NextN 支持 3、5 或 7 步 MTP。
融合草稿解码要求 top-k 为 1。

## 安装

### 环境要求

- **硬件** — 8 张 Ascend 950，使用 TP8。构建脚本默认面向 A5（`AICORE_ARCH=c310`）。
- **运行环境** — CANN 9.2.0 及以上版本，配套 Ascend HDK 25.6.rc3.1 及以上版本。
  CANN 9.2.0 配套环境使用 Python 3.12，插件自身要求 Python 3.10 及以上版本。
- **构建工具** — CMake 3.15 及以上版本、支持 C++17 的编译器、Python 开发头文件、
  `setuptools`、`wheel` 和 `pybind11`。

以下步骤假设已安装支持 [NPU MegaKernel 接口](https://github.com/sgl-project/sglang/pull/51708) 的 SGLang，
以及配套的 `torch`、`torch_npu`、Triton Ascend 和 `sgl-kernel-npu`。
SGLang、BladeRT 和插件应使用同一个 Python 解释器和同一套 CANN。

```bash
export CANN_DIR=/usr/local/Ascend/cann-9.2.0
unset MEGA_KERNEL_HOME MK_SOURCE_DIR
source "$CANN_DIR/set_env.sh"
python3 -m pip install 'setuptools>=64,<80' wheel pybind11
```

### 安装顺序

**SGLang → BladeRT → sgl-npu-mega**。构建后校验会导入 SGLang 图后端，
因此需要先准备好 SGLang 环境。

**1. 安装 BladeRT**

```bash
python3 -m pip install bladert==0.3.2.dev20261218 \
  --index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/
eval "$(python3 -m bladert.env)"
python3 -c 'from importlib.metadata import version; print(version("bladert"))'
```

快速开始使用静态调度，无需注册 AICPU。使用动态调度时，BladeRT 会在导入时尝试自动注册。
如果注册失败，请以对当前 CANN 目录有写权限的账号执行 `mk-install-cann`。

**2. 构建并安装 sgl-npu-mega**

```bash
git clone https://github.com/sgl-project/sgl-npu-mega.git
cd sgl-npu-mega
PYTHON="$(command -v python3)" bash scripts/build.sh
cd ..
```

构建脚本会编译 AscendC 算子、安装并校验插件，将 wheel 保存到 `dist/sgl_npu_mega-*.whl`。
如需清理旧产物后重新构建，在仓库根目录执行 `bash scripts/build.sh -c`。
如果设置了 `SGLANG_PLUGINS`，请在列表中加入 `npu_megakernel`。

## 快速开始

将 `MODEL` 设为本地 GLM-5.3 ModelSlim 权重目录。以下示例使用 8 张 Ascend 950 卡，
启用目标模型验证和 NextN 融合草稿解码，MTP 步数为 7，沿用 SGLang 默认的重叠调度。

```bash
eval "$(python3 -m bladert.env)"
export MODEL=/path/to/GLM-5.3-W4A8
export PORT=8000

export SCHEDULING_MODE=static
export SGLANG_ENABLE_EMBED_REPLICATION=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
export SGLANG_NPU_MK_DRAFT_DECODE=1    # 使用 MegaKernel 执行 NextN 草稿解码
export SGLANG_NPU_FUSE_DRAFT_DECODE=1  # 将后续草稿解码步骤融合到一张图中

python3 -m sglang.launch_server \
  --model-path "$MODEL" --trust-remote-code \
  --device npu --tp-size 8 --attention-backend ascend \
  --quantization modelslim --kv-cache-dtype fp8_e4m3 --page-size 128 \
  --context-length 16384 --max-running-requests 1 \
  --chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static 0.67 \
  --cuda-graph-config '{"decode":{"backend":"full","bs":[1]}}' \
  --speculative-algorithm NEXTN --speculative-eagle-topk 1 \
  --speculative-num-steps 7 --speculative-num-draft-tokens 8 \
  --speculative-draft-model-quantization modelslim \
  --speculative-draft-kv-cache-dtype fp8_e4m3 \
  --host 127.0.0.1 --port "$PORT" \
  --enable-npu-megakernel
```

## 目录结构

```text
sgl-npu-mega/
├── sgl_npu_mega/
│   ├── integration/          # graph_backend、draft、policy、binding、routing、arg_gate、env、supported_models、audit、graph_registry、profile_follow、pd_decode、tensor_bind
│   ├── models/glm52/         # GLM-5.3/5.2 target / NextN：adapter、build、spec、权重加载、MTP 图与运行时
│   ├── layers/               # communicator、layernorm、linear、moe、quant_linear
│   ├── operators/
│   │   ├── native/           # 服务路径的算子契约（每个 CANN 算子一个 TiledOperator）
│   │   └── ascendc/          # 手写 AscendC 算子源码（moe_init_routing、pack_scatter_dsa_c8_kv）+ 打包后的 runtime 载荷（ascendc_ops.so）
│   ├── paths.py              # 算子载荷解析（wheel payload / output/ascendc）
│   └── _runtime_env.py       # paths 的兼容导入路径
├── scripts/
│   ├── build.sh              # CMake 构建 + 打 wheel + 安装 + 干净环境校验
│   ├── set_env.sh            # CANN / PYTHONPATH
│   ├── launch.sh             # 起 SGLang 服务（模式名 = target/draft 实现 × draft 是否融合）
│   └── ci/                   # unit_tests.py（CPU 单测门禁）
├── tests/                    # unit（不占卡）、operators（test_native_*）、models（GLM forward / MTP）
└── docs/                     # 架构、接入、profile/日志、CI 等
```

## CI

`.github/workflows/unit-test.yml` 在每次 PR 和 push 上跑 CPU 单测门禁，`lint.yml` 只跑 pylint 的错误级检查。
门禁本身是 `python3 scripts/ci/unit_tests.py`，只需要 `pytest`、`pyyaml` 和 CPU 版 `torch`，不需要 NPU。

## 文档索引

| 主题 | 文档 |
| --- | --- |
| A5 原生融合架构、层边界、回放与输出所有权 | [docs/architecture.md](docs/architecture.md) |
| 图 backend 与混图 | [docs/graph_backend_mixed_graph.md](docs/graph_backend_mixed_graph.md) |
| 插件接入：契约、所有权、出包与部署 | [docs/megakernel-plugin-integration.md](docs/megakernel-plugin-integration.md) |
| Profile 采集操作：跟随窗口、输出与离线重跑 | [docs/profile_usage.md](docs/profile_usage.md) |
| Profile 与日志设计 | [docs/profile_and_logging_design.md](docs/profile_and_logging_design.md) |
| dump / 调试环境变量 | [docs/debug.md](docs/debug.md) |
| 环境变量清单 | [docs/envs_list.md](docs/envs_list.md) |

## License

Apache License 2.0，详见 [LICENSE](LICENSE)。
