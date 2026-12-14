# sgl-npu-mega（Ascend NPU MegaKernel for SGLang）

SGLang 的 NPU MegaKernel 插件：提供 GLM-5.3/5.2 target / NextN draft 的整网原生图、逐算子原生 tile 契约、按需手写的 AscendC/Triton 算子载荷，以及 SGLang 侧的图后端与 draft 钩子。运行时与 builder 来自 `bladert` 包。

## 已支持模型

| 模型 | 场景 | 硬件 | TP | PP | BS | Context | MTP steps | 量化方式 | KV cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM-5.3/5.2 | Target decode / verify | Atlas A5（Ascend950），CANN >= 9.2.0 | 8 | 1 | 1-16 | 16K / 64K / 256K | — | modelslim（W4A8） | fp8_e4m3 |
| GLM-5.3/5.2 | NextN MTP draft（fused / stepwise） | 同上 | 8 | 1 | 1-16 | 16K / 64K / 256K | 3/5/7 | modelslim（W4A8） | fp8_e4m3 |


## 安装

### 环境要求

- **平台**：Atlas A5（`ENABLE_PLATFORM_A5=ON`、`AICORE_ARCH=c310`）；`open_native_capture()` 还要求 `SCHEDULING_MODE=static` 且设备名以 `Ascend950` 开头。
- **CANN**：9.2.0 或更新；配套 Ascend HDK 25.6.rc3.1 或更新。
- **Python**：`>=3.10`，需已安装 `blade==0.3.2`（`pyproject.toml` 依赖）、`torch`、`torch_npu`、`pybind11`、`setuptools`、`wheel`。三仓必须同一解释器、同一 CANN。

### 三仓顺序

固定为 **sglang → bladert → sgl-npu-mega**：先装 sglang，因为本仓构建后的校验会导入 SGLang 插件路径；先装 `bladert`，因为本仓 CMake 用 `find_package(megakernel)` 且 `pyproject.toml` 依赖 `blade==0.3.2`。完整步骤（含 sglang 出包、blade 出包与 AICPU 注册）见 [bladert/README.md]。

公共环境：

```bash
export ROOT=/path/to/mega_oss
export PY=/path/to/python3
export CANN_DIR=/usr/local/Ascend/cann-9.2.0
source "$CANN_DIR/set_env.sh"
export PATH="$(dirname "$PY"):$PATH"
unset PYTHONPATH MEGA_KERNEL_HOME MK_SOURCE_DIR
```

### 本仓构建

```bash
cd "$ROOT/sgl-npu-mega"
PYTHON="$PY" JOBS=32 bash scripts/build.sh -c      # -c 清理 build/ output/ dist/ 后重建
```

wheel 里的 AscendC 载荷位于 `sgl_npu_mega/operators/runtime`（`packaged_ascendc_root()` 依次探测 `operators/runtime`、`operators/ascendc`、`ascendc`）。

### 部署与验证

```bash
source "$CANN_DIR/set_env.sh"
"$PY" -m pip install --force-reinstall --no-deps \
  sglang-*.whl blade-*.whl sgl_npu_mega-*.whl
eval "$("$PY" -m blade.env)"

cd /tmp
"$PY" - <<'PY'
import importlib.metadata as m
import sglang, blade, sgl_npu_mega
from sgl_npu_mega import operators
from sgl_npu_mega.integration.graph_backend import MegaGraphBackend
print(m.version("sglang"), m.version("blade"), m.version("sgl-npu-mega"))
print([e.name for e in m.entry_points(group="sglang.srt.plugins")])
PY
```

若设置 `SGLANG_PLUGINS`（逗号分隔白名单），必须包含 `npu_megakernel`，否则插件不会被加载。

开发 / 调试时可以改用可编辑安装（不覆盖上面的 wheel 部署路径）：

```bash
cd "$ROOT/sgl-npu-mega"
"$PY" -m pip install -e . --no-build-isolation --no-deps
```

- 可编辑安装不带 wheel 载荷，`resolve_operator_home()` 回退到 `<repo>/output/ascendc`；先跑一次 `bash scripts/build.sh`（或保证该目录里有 `ascendc_ops.so` 与 `kernels/`）。
- 验证：`sgl_npu_mega.__file__` 应指向仓库；`load_native()` + `ensure_operator_home()` 能解析到 `output/ascendc/ascendc_ops.so`；`python -m pytest tests/unit -q` 应当全部通过。
- 若之前装过 wheel 且旧安装的 `RECORD` 缺失，`pip uninstall sgl-npu-mega` 会报 `No files were found to uninstall`，`site-packages/sgl_npu_mega/` 会遮蔽 editable finder。先手动删除 `site-packages/sgl_npu_mega/`、`sgl_npu_mega-0.3.2.dist-info/`、`__editable__.sgl_npu_mega-0.3.2.pth`、`__editable___sgl_npu_mega_0_3_2_finder.py`，再重装。


### 算子载荷解析顺序

`sgl_npu_mega.paths.resolve_operator_home()`：

1. wheel 内的 `operators/runtime`；
2. 否则回退到 `<repo>/output/ascendc`。

不提供环境变量覆盖。`ensure_operator_home()` 在运行时初始化时把结果通过 `blade.graph.constants.set_operator_home()` 交给 blade，再通过 `blade.graph.artifacts.declare()` 把 `artifacts.json` / `kernels/*.o` 里的算子名绑定到绝对 `.o` 路径。载荷覆盖请安装不同的 wheel，而不是改环境变量。

## 快速开始

```bash
export MODEL=/path/to/GLM-5.3/5.2-ModelSlim        # 必填
bash scripts/launch.sh --print-config           # 只打印解析结果，不起服务
bash scripts/launch.sh sglang_spec              # 对照基线
bash scripts/launch.sh mega_spec_sglang_draft
bash scripts/launch.sh mega_spec_fused_draft    # 不带参数时的默认模式
```

`launch.sh` 固定 `--tp-size 8 --pp-size 1 --attention-backend ascend --quantization modelslim --kv-cache-dtype fp8_e4m3 --page-size 128`，默认 `--context-length 16384 --max-running-requests 1 --chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static 0.67 --port 18333`，capture batch 由 `--cuda-graph-config` 给出。可覆盖环境变量：`STEPS`（默认 7）、`MEM`、`CONTEXT_LENGTH`、`HOST`、`PORT`、`PYTHON`、`MAX_RUNNING_REQUESTS`、`CUDA_GRAPH_BS`（默认 1）。并发与 capture batch 必须一起调：被服务但没被 capture 的 batch 会走 eager，量级更慢且不可比。

## 使用

### 启动模式与开关

`scripts/launch.sh` 是本仓提供的参考启动脚本，模式名就是它的位置参数（例如 `bash scripts/launch.sh mega_spec_fused_draft`；不带参数时默认 `mega_spec_fused_draft`）。没有使用这个脚本时，按同一张表单独设置环境变量和启动参数即可。

模式区分**两个独立维度**：谁执行 target / draft 的模型计算（`sglang` / `mega`），以及 draft 的多步是否融合成一次 MK 图（`fused` / `unfused`）。表中后四列就是不用 `launch.sh` 时需要单独配置的对应关系：

| 模式（`launch.sh` 参数） | `SGLANG_NPU_MK_DRAFT_DECODE` | `SGLANG_NPU_FUSE_DRAFT_DECODE` | `--enable-npu-megakernel` | `--speculative-*` | 行为 |
| --- | ---: | ---: | --- | --- | --- |
| `sglang_nospec` | `0` | `0` | 不加 | 不加 | target / draft 都走 SGLang，无投机 |
| `sglang_spec` | `0` | `0` | 不加 | 加 | target 走 SGLang，draft 用宿主 EAGLE |
| `mega_nospec` | `0` | `0` | 加 | 不加 | target 走 MK，无投机 |
| `mega_spec_sglang_draft` | `0` | `0` | 加 | 加 | target 走 MK，draft 用宿主 EAGLE |
| `mega_spec_fused_draft` | `1` | `1` | 加 | 加 | target 与 draft 都走 MK，N−1 步融合成一次图 |
| `mega_spec_no_fuse_draft` | `1` | `0` | 加 | 加 | target 与 draft 都走 MK，每步一张图 |

- `SGLANG_NPU_MK_DRAFT_DECODE=1`：MK 执行 draft 模型（切模型实现）。
- `SGLANG_NPU_FUSE_DRAFT_DECODE=1`：把递推的 N−1 步融合成一次 MK 图（切 loop 归属）。
- 融合要求 MK 先接管 draft 模型：`FUSE=1` 且 `MK_DRAFT=0` 直接报错；`MK_DRAFT` 未设置时跟随 `FUSE`。
- 分步模式（`mega_spec_no_fuse_draft`）每轮选择一次单步 MK Session，命中后由 backend 回放每一步，原生 `draft_forward()` 循环负责采样。融合模式走 `MegaGraphBackend.replay()`，只支持 top-1。Draft Extend 继续走原生流程。

#### 在已有 sglang 启动命令上启用

`launch.sh` 只是把下面的“必选参数 + 模式开关 + 捕获配置”拼好；手工维护启动脚本时按同样三块加：

1. **环境变量（模式开关）**
   - `SGLANG_NPU_MK_DRAFT_DECODE`（0/1）：MK 是否执行 draft 模型；未设置时跟随 `SGLANG_NPU_FUSE_DRAFT_DECODE`。
   - `SGLANG_NPU_FUSE_DRAFT_DECODE`（0/1）：递推步是否融合成一次 MK 图；`FUSE=1` 必须同时 `DRAFT=1`，否则启动报错。
   - `SCHEDULING_MODE=static`（blade 在 import 时读取；默认就是 `static`，外部预设会覆盖）。
   - `SGLANG_ENABLE_EMBED_REPLICATION=1`、`SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0`：MK binding 的准入条件。
   - `SGLANG_PLUGINS`：只有用白名单时才需要设置，且必须包含 `npu_megakernel`。
   - 仅排障用：`SGLANG_NPU_MK_TP_VOTE`（`replicated` 默认 / `auto` / `always`），见 [docs/debug.md](docs/debug.zh.md)。
2. **必选启动参数**：`--device npu --tp-size 8 --pp-size 1 --attention-backend ascend --quantization modelslim --kv-cache-dtype fp8_e4m3 --page-size 128 --enable-npu-megakernel`（TP 约束由模型的 `ModelConstraints` 决定）。
3. **图捕获与 draft**：`--cuda-graph-config '{"decode":{"backend":"full","bs":[1,2,4,8]}}'`，`--max-running-requests` 不要超过已捕获的最大 bs。实际 batch 没有匹配的 MK Session 时，使用可用的原生图或原生 eager。启用 draft 时加 `--speculative-algorithm NEXTN --speculative-eagle-topk 1 --speculative-num-steps N --speculative-num-draft-tokens N+1 --speculative-draft-model-quantization modelslim --speculative-draft-kv-cache-dtype fp8_e4m3`。

融合 draft（`mega_spec_fused_draft`）的最小示例：

```bash
SCHEDULING_MODE=static \
SGLANG_ENABLE_EMBED_REPLICATION=1 \
SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0 \
SGLANG_NPU_MK_DRAFT_DECODE=1 \
SGLANG_NPU_FUSE_DRAFT_DECODE=1 \
"$PY" -m sglang.launch_server --model-path "$MODEL" --trust-remote-code \
  --device npu --tp-size 8 --pp-size 1 --attention-backend ascend \
  --quantization modelslim --kv-cache-dtype fp8_e4m3 --page-size 128 \
  --enable-npu-megakernel \
  --speculative-algorithm NEXTN --speculative-eagle-topk 1 \
  --speculative-num-steps 5 --speculative-num-draft-tokens 6 \
  --speculative-draft-model-quantization modelslim \
  --speculative-draft-kv-cache-dtype fp8_e4m3 \
  --cuda-graph-config '{"decode":{"backend":"full","bs":[1,2,4,8]}}' \
  --max-running-requests 8
```

分步 draft 把 `SGLANG_NPU_FUSE_DRAFT_DECODE` 改为 `0`；只要 target 走 MK（`mega_nospec`）就保留 `--enable-npu-megakernel` 并去掉 `--speculative-*`；纯 sglang 基线则不设这两个开关、也不加 `--enable-npu-megakernel`。

启动后看日志确认：出现 `NPU megakernel architecture=... role=... mode=...`，运行期有 `Ascend MK dispatch`。只有 decline 的 info/warning 而没有前者，说明该配置没有装上 MK，服务仍在原生 NPU 路径上。
- 启动模式只接受上表中的 canonical 名称；其他值直接报 `Unknown launch mode`。
- 启动模式名与 `integration/policy.py` 内部的 `draft_mode()` 是两套东西；`draft_mode()` 的取值不是启动别名，不要混用。
- `MK_FUSED_DRAFT`、`SGLANG_ASCEND_DRAFT_MODE` 是 retired 开关：只要出现在环境里，`draft_mode()` 直接报错。

CI 与测试的命令、阶段和环境变量见 [docs/ci.md](docs/ci.zh.md)。

## 仓库边界

| 仓库 | 拥有 | 文档 |
| --- | --- | --- |
| **bladert** | 公共录图、依赖图、原生子函数编译与缓存、设备静态/动态调度、AICPU 载荷 | [bladert/README.md](../megakernel/README.md) |
| **sgl-npu-mega**（本仓） | SGLang 插件入口、GLM-5.3/5.2 权重与 KV 零拷贝绑定、模型组图、逐算子原生 tile 契约、按需手写的 AscendC/Triton 载荷 | 本 README、[docs/architecture.md](docs/architecture.zh.md) |
| **sglang** | 框架、调度器、KV 池、图 runner 生命周期；只通过 `sglang.srt.plugins` entry point 发现插件 | [sglang/README.md](../sglang/README.md) |

`pyproject.toml` 在 `sglang.srt.plugins` 登记 `npu_megakernel = "sgl_npu_mega:register"`；`register()` 只发布 architecture → `models/glm52/spec.py` 的路径，并安装 profile-follow 与参数解析期告警门（`arg_gate`）；NextN 的 Draft runtime 由 `Binding.graph_backend()` 在创建 Draft 图 backend 时安装。它不导入模型、不初始化 NPU。SGLang 按架构延迟选择 Target / NextN provider。

## 目录结构

```text
sgl-npu-mega/
├── sgl_npu_mega/
│   ├── integration/          # graph_backend、draft/draft_step、policy、binding、routing、arg_gate、env、supported_models、audit、graph_registry、profile_follow、pd_decode、tensor_bind、preflight_log
│   ├── models/glm52/         # GLM-5.3/5.2 target / NextN：adapter、build、spec、权重加载、MTP 图与运行时
│   ├── layers/               # communicator、layernorm、linear、moe、quant_linear
│   ├── operators/
│   │   ├── native/           # 服务路径的算子契约（每个 CANN 算子一个 TiledOperator）
│   │   └── ascendc/          # 手写 AscendC 算子源码（当前仅 moe_init_routing）+ 打包后的 runtime 载荷（ascendc_ops.so）
│   ├── paths.py              # 算子载荷解析（wheel payload / output/ascendc）
│   └── _runtime_env.py       # paths 的兼容导入路径
├── scripts/
│   ├── build.sh              # CMake 构建 + 打 wheel + 安装 + 干净环境校验
│   ├── set_env.sh            # CANN / PYTHONPATH
│   ├── launch.sh             # 起 SGLang 服务（模式名 = target/draft 实现 × draft 是否融合）
│   └── ci/                   # ci.sh、env.sh、run_glm52.sh、run_glm52_mtp.sh
├── tests/                    # unit（不占卡）、operators（test_native_*）、models（GLM forward / MTP）
├── benchmark/                # bench CLI：perf + quality 套件、配置、报告
├── docs/                     # 架构、接入、profile/DFX、CI、已知问题等
└── report/                   # CI 输出目录（forward/MTP 日志与 JSON）
```

## Benchmark 测试

入口是 [benchmark/](benchmark/) 的 `bench` CLI。

```bash
cd benchmark
./bench config show -c configs/runs/sglang_perf_mtp5.yml
./bench plan        -c configs/runs/sglang_perf_mtp5.yml
./bench run         -c configs/runs/sglang_perf_mtp5.yml --dry-run
./bench run         -c configs/runs/sglang_perf_mtp5.yml --suite perf
./bench run         -c configs/runs/sglang_perf_mtp5.yml --suite perf --loadgen aiperf
./bench run         -c configs/runs/mega_quality_gsm8k_mtp5.yml --suite quality
./bench run         -c configs/runs/sglang_perf_mtp5.yml --resume --only isl1024 --no-stop
./bench report      results/<run-dir>

# 服务生命周期
./bench serve modes|start|status|stop -c <cfg>
./bench wait --check -c <cfg>
```

现成 `configs/runs/*.yml`：

- perf：`sglang_perf_mtp5.yml`、`mega_perf_mtp5.yml`
- quality：`sglang_quality_gsm8k_mtp5.yml`、`mega_quality_gsm8k_mtp5.yml`
- quick：`quick.yml`
- accept 稳定性：`accept_stability.yml`

运行结果在 `results/`；命令与产物说明见 [benchmark/docs/runbook.md](benchmark/docs/runbook.zh.md)、[benchmark/docs/artifacts.md](benchmark/docs/artifacts.zh.md)。

## 运行期环境变量

### 本仓读取

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `SGLANG_NPU_MK_DRAFT_DECODE` | 跟随 `FUSE` | `1` 表示 MK 执行 draft 模型；只能 `0`/`1`，其他值报错；`FUSE=1` 且本变量 `0` 会报错 |
| `SGLANG_NPU_FUSE_DRAFT_DECODE` | `0` | `1` 把递推 N−1 步融合成一次 MK 图；只能 `0`/`1`，其他值报错 |
| `MK_CACHE_DIR` | `${XDG_CACHE_HOME:-~/.cache}/megakernel` | blade 的编译/算子缓存根；指向已有缓存目录可复用编译产物，建议使用绝对路径并在进程启动前设置（import 时读取） |
| `SGLANG_ASCEND_MK_WORKSPACE_MAIN_MIB` | `0` | 主模型 MK 静态图共用工作区容量，单位 MiB |
| `SGLANG_ASCEND_MK_WORKSPACE_DRAFT_MIB` | `0` | MTP MK 静态图共用工作区容量，单位 MiB |
| `SGLANG_ASCEND_MK_SHARE_WORKSPACE_ROLES` | `0` | 设为 `1` 时主模型和 MTP 共用一块区，容量取两项中的较大值 |
| `MK_SHARE_HOST_W_VC` | `0` | 设为 `1` 时，经布局和逐值校验后借用原生 BF16 V 投影权重，校验失败时沿用插件权重 |
| `MK_CCU_ALLGATHER_BUFFER_MIB` | `200` | A5 SDK AllGather 的 HCCL 组缓冲配置，单位 MiB，可设 1–256。各 TP rank 使用相同配置；偏离默认值且载荷超限时，MK 捕获回退原生 |

注：`scripts/launch.sh` 在所有 MK 模式下默认开启上述显存优化（`SGLANG_ASCEND_MK_WORKSPACE_MAIN_MIB=896`、`SGLANG_ASCEND_MK_WORKSPACE_DRAFT_MIB=208`、`MK_SHARE_RECYCLABLE_INTERMEDIATES=1`、`MK_CCU_ALLGATHER_BUFFER_MIB=32`、`MK_SHARE_HOST_W_VC=1`），外部传入同名环境变量可覆盖。

投票策略 `SGLANG_NPU_MK_TP_VOTE` 属于排障开关（默认 `replicated`，PD decode 自动强制 `always`），不改变正常部署的推荐配置；语义与使用场景见 [docs/debug.md](docs/debug.zh.md)。

## 文档索引

| 主题 | 文档 |
| --- | --- |
| A5 原生融合架构、层边界、回放与输出所有权 | [docs/architecture.md](docs/architecture.zh.md) |
| Backend 插件与混图 | [docs/backend_plugin.md](docs/backend_plugin.zh.md) |
| Profile 采集 | [docs/profile.md](docs/profile.zh.md) |
| profile / DFX / 日志设计 | [docs/dfx_profile_log_design.md](docs/dfx_profile_log_design.zh.md) |
| dump / 调试环境变量 | [docs/debug.md](docs/debug.zh.md) |
| 环境变量清单 | [docs/envs_list.md](docs/envs_list.zh.md) |
| 双 whl 边界、出包与运行期环境变量 | [docs/packaging_and_wheel_build.md](docs/packaging_and_wheel_build.zh.md) |
| CI 编排 | [docs/ci.md](docs/ci.zh.md) |
| 已知问题 | [docs/known_issues.md](docs/known_issues.zh.md) |
| 性能与质量基准 | [benchmark/README.md](benchmark/README.zh.md)、[benchmark/docs/runbook.md](benchmark/docs/runbook.zh.md) |

## License

Apache License 2.0，详见 [LICENSE](LICENSE)。
