# sgl-npu-mega（Ascend NPU MegaKernel for SGLang）

SGLang 的 NPU MegaKernel 插件：提供 GLM-5.2 target / NextN draft 的整网原生图、逐算子原生 tile 契约、按需手写的 AscendC/Triton 算子载荷，以及 SGLang 侧的图后端与 draft 钩子。运行时与 builder 来自 `bladert` 包。

## 已支持模型

| 模型 | 场景 | 硬件 | TP | PP | BS | Context | MTP steps | KV cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM-5.2 | Target decode / verify | Atlas A5（Ascend950），CANN >= 9.2.0 | 8 | 1 | 1-8 | 16K / 64K / 256K | — | fp8_e4m3 |
| GLM-5.2 | NextN MTP draft（fused / stepwise） | 同上 | 8 | 1 | 1-8 | 16K / 64K / 256K | 3 / 5 / 7 | fp8_e4m3 |

## 安装

### 环境要求

- **平台**：Atlas A5（`ENABLE_PLATFORM_A5=ON`、`AICORE_ARCH=c310`）；`open_native_capture()` 还要求 `SCHEDULING_MODE=static` 且设备名以 `Ascend950` 开头。
- **CANN**：9.2.0 或更新；配套 Ascend HDK 25.6.rc3.1 或更新。
- **Python**：`>=3.10`，需已安装 `blade==0.3.2`（`pyproject.toml` 依赖）、`torch`、`torch_npu`、`pybind11`、`setuptools`、`wheel`。三仓必须同一解释器、同一 CANN。

### 三仓顺序

固定为 **sglang → megakernel（blade）→ sgl-npu-mega**：先装 sglang，因为本仓构建后的校验会导入 SGLang 插件路径；先装 `blade`，因为本仓 CMake 用 `find_package(megakernel)` 且 `pyproject.toml` 依赖 `blade==0.3.2`。完整步骤（含 sglang 出包、blade 出包与 AICPU 注册）见 [bladert/README.md]。

公共环境：

```bash
export ROOT=/path/to/mega_oss
export PY=/path/to/python3
export CANN_DIR=/usr/local/Ascend/cann-9.2.0
source "$CANN_DIR/set_env.sh"
export PATH="$(dirname "$PY"):$PATH"
unset PYTHONPATH MEGA_KERNEL_HOME MK_OPERATOR_HOME MK_SOURCE_DIR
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

### 算子载荷解析顺序

`sgl_npu_mega.paths.resolve_operator_home()`：

1. `MK_OPERATOR_HOME` 指向的目录若含 `ascendc_ops.so`（或 `lib/ascendc_ops.so`）则优先——旧布局的 `blockrt_ops.so` 仍被接受；与 wheel 内载荷不一致时发 `RuntimeWarning`；
2. 否则用 wheel 内的 `operators/runtime`；
3. 都没有则回退到 `<repo>/output/ascendc`。

`ensure_operator_home()` 在 import 时把结果写回 `MK_OPERATOR_HOME`，并通过 `blade.graph.artifacts.declare()` 把 `artifacts.json` / `kernels/*.o` 里的算子名绑定到绝对 `.o` 路径。

## 快速开始

```bash
export MODEL=/path/to/GLM-5.2-ModelSlim        # 必填
bash scripts/launch.sh --print-config           # 只打印解析结果，不起服务
bash scripts/launch.sh sglang_spec              # 对照基线
bash scripts/launch.sh mega_spec_sglang_draft
bash scripts/launch.sh mega_spec_fused_draft    # 不带参数时的默认模式
```

`launch.sh` 固定 `--tp-size 8 --pp-size 1 --attention-backend ascend --quantization modelslim --kv-cache-dtype fp8_e4m3 --page-size 128`，默认 `--context-length 16384 --max-running-requests 1 --chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static 0.67 --port 18333`，capture batch 由 `--cuda-graph-config` 给出。可覆盖环境变量：`STEPS`（默认 7）、`MEM`、`CONTEXT_LENGTH`、`HOST`、`PORT`、`PYTHON`、`MAX_RUNNING_REQUESTS`、`CUDA_GRAPH_BS`（默认 1）。并发与 capture batch 必须一起调：被服务但没被 capture 的 batch 会走 eager，量级更慢且不可比。

## 使用

### Dispatch

模式名区分**两个独立维度**：谁执行 target / draft 的模型计算（`sglang` / `mega`），以及 draft 的多步是否融合成一次 MK 图（`fused` / `unfused`）。

| 模式 | target 实现 | NextN | draft 实现 | 多步融合 | `MK_DRAFT` / `FUSE` |
| --- | --- | --- | --- | --- | --- |
| `sglang_nospec` | SGLang | 关 | — | — | `0` / `0` |
| `sglang_spec` | SGLang | 开 | SGLang host EAGLE | — | `0` / `0` |
| `mega_nospec` | MK | 关 | — | — | `0` / `0` |
| `mega_spec_sglang_draft` | MK | 开 | SGLang host EAGLE | — | `0` / `0` |
| `mega_spec_fused_draft` | MK | 开 | MK | 是（N−1 步一次图） | `1` / `1` |
| `mega_spec_no_fuse_draft` | MK | 开 | MK | 否（每步一次图） | `1` / `0` |

- `SGLANG_NPU_MK_DRAFT_DECODE=1`：MK 执行 draft 模型（切模型实现）。
- `SGLANG_NPU_FUSE_DRAFT_DECODE=1`：把递推的 N−1 步融合成一次 MK 图（切 loop 归属）。
- 融合要求 MK 先接管 draft 模型：`FUSE=1` 且 `MK_DRAFT=0` 直接报错；`MK_DRAFT` 未设置时跟随 `FUSE`。
- 分步模式（`mega_spec_no_fuse_draft`）由宿主两个声明式槽接线：`EagleDraftRuntime.owns_draft_round`（这一轮由 MK 跑，宿主让出自己的 draft 图）与 `run_draft_step`（替换 `draft_forward` 里的单步模型 forward）。SGLang 继续驱动循环、**sampler 留在 SGLang，支持 top-k / top-p / temperature**；单步 MK Session 由 `MegaGraphBackend` 的 `_step_sessions` 按 shape 托管。融合模式只支持 top-1；draft extend 仍由 SGLang 执行。
- 启动模式只接受上表中的 canonical 名称；其他值直接报 `Unknown launch mode`。
- 启动模式名与 `integration/policy.py` 内部的 `draft_mode()` 是两套东西；`draft_mode()` 的取值不是启动别名，不要混用。
- `MK_FUSED_DRAFT`、`SGLANG_ASCEND_DRAFT_MODE` 是 retired 开关：只要出现在环境里，`draft_mode()` 直接报错。

CI 与测试的命令、阶段和环境变量见 [docs/ci.md](docs/ci.md)。

## 仓库边界

| 仓库 | 拥有 | 文档 |
| --- | --- | --- |
| **bladert** | 公共录图、依赖图、原生子函数编译与缓存、设备静态/动态调度、AICPU 载荷 | [bladert/README.md](../megakernel/README.md) |
| **sgl-npu-mega**（本仓） | SGLang 插件入口、GLM-5.2 权重与 KV 零拷贝绑定、模型组图、逐算子原生 tile 契约、按需手写的 AscendC/Triton 载荷 | 本 README、[docs/architecture.md](docs/architecture.md) |
| **sglang** | 框架、调度器、KV 池、图 runner 生命周期；只通过 `sglang.srt.plugins` entry point 发现插件 | [sglang/README.md](../sglang/README.md) |

`pyproject.toml` 在 `sglang.srt.plugins` 登记 `npu_megakernel = "sgl_npu_mega:register"`；`register()` 只发布 architecture → `models/glm52/spec.py` 的路径并安装 profile-follow / draft-step 钩子，不导入模型、不初始化 NPU。SGLang 按架构延迟选择 Target / NextN provider。

## 目录结构

```text
sgl-npu-mega/
├── sgl_npu_mega/
│   ├── integration/          # graph_backend、draft/draft_step、policy、binding、routing、audit、graph_registry、profile_follow、pd_decode、tensor_bind
│   ├── models/glm52/         # GLM-5.2 target / NextN：adapter、build、spec、权重加载、MTP 图与运行时
│   ├── layers/               # communicator、layernorm、linear、moe、quant_linear
│   ├── operators/
│   │   ├── native/           # 服务路径的算子契约（每个 CANN 算子一个 TiledOperator）
│   │   ├── ascendc/          # 手写 AscendC 算子源码（当前仅 moe_init_routing）+ 打包后的 runtime 载荷（ascendc_ops.so）
│   │   └── triton/           # 预留，随后加入 Triton 算子
│   ├── paths.py              # 算子载荷解析（MK_OPERATOR_HOME / wheel payload / output/ascendc）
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
- smoke / quick：`quick.yml`、`smoke.yml`、`smoke_external.yml`
- stepwise：`stage4_mk_stepwise_mtp5_tp8.yml`、`stage4_mk_stepwise_mtp5_tp8_bs2.yml`
- accept 稳定性：`accept_stability.yml`

运行结果在 `results/`；命令与产物说明见 [benchmark/docs/runbook.md](benchmark/docs/runbook.md)、[benchmark/docs/artifacts.md](benchmark/docs/artifacts.md)。

## 运行期环境变量

### 本仓读取

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `SGLANG_NPU_MK_DRAFT_DECODE` | 跟随 `FUSE` | `1` 表示 MK 执行 draft 模型；只能 `0`/`1`，其他值报错；`FUSE=1` 且本变量 `0` 会报错 |
| `SGLANG_NPU_FUSE_DRAFT_DECODE` | `0` | `1` 把递推 N−1 步融合成一次 MK 图；只能 `0`/`1`，其他值报错 |
| `SGLANG_NPU_MK_TP_VOTE` | `replicated` | `auto` / `always` / `replicated`；PD decode 强制 `always` 并忽略本变量；其他值报错 |
| `SGLANG_NPU_MK_VOTE_TIMING` | 未设置 | `1/true/yes/on` 打开投票计时；import 时读一次，必须进程启动前设置 |
| `MK_OPERATOR_HOME` | 见上文解析顺序 | 指向含 `ascendc_ops.so`（旧名 `blockrt_ops.so`）的目录时覆盖 wheel 内载荷并告警 |

## 文档索引

| 主题 | 文档 |
| --- | --- |
| A5 原生融合架构、层边界、回放与输出所有权 | [docs/architecture.md](docs/architecture.md) |
| SGLang 接入方案与双模式设计 | [docs/SGLang接入.md](docs/SGLang接入.md) |
| 插件分层设计 | [docs/megakernel-plugin-layered-design.md](docs/megakernel-plugin-layered-design.md) |
| BlockRT 后端改造与混图 | [docs/blockrt_backend_改造与混图.md](docs/blockrt_backend_改造与混图.md) |
| Profile 采集 | [docs/profile.md](docs/profile.md) |
| profile / DFX / 日志设计 | [docs/dfx_profile_log_design.md](docs/dfx_profile_log_design.md) |
| dump / 调试环境变量 | [docs/debug.md](docs/debug.md) |
| 环境变量整改计划 | [docs/环境变量整改计划.md](docs/环境变量整改计划.md) |
| 双 whl 边界、出包与运行期环境变量 | [docs/packaging_and_wheel_build.md](docs/packaging_and_wheel_build.md) |
| CI 编排 | [docs/ci.md](docs/ci.md) |
| 已知问题 | [docs/known_issues.md](docs/known_issues.md) |
| GLM-5.2 模型侧记录 | [docs/models_glm52_design_drift.md](docs/models_glm52_design_drift.md)、[docs/models_glm52_layout_remediation.md](docs/models_glm52_layout_remediation.md) |
| 审核遗留 / 接入实施计划 | [docs/审核遗留.md](docs/审核遗留.md)、[docs/接入实施计划.md](docs/接入实施计划.md) |
| 性能与质量基准 | [benchmark/README.md](benchmark/README.md)、[benchmark/docs/runbook.md](benchmark/docs/runbook.md) |
| 运行时、builder、算子开发指南 | [../megakernel/README.md](../megakernel/README.md)、[../megakernel/docs/blade算子开发指南.md](../megakernel/docs/blade算子开发指南.md) |

## License

Apache License 2.0，详见 [LICENSE](LICENSE)。
