# sgl-npu-mega（Ascend NPU MegaKernel for SGLang）

SGLang 的 NPU MegaKernel 插件：提供 GLM-5.2 target / NextN draft 的整网原生图、逐算子原生 tile 契约、手写 AscendC 算子载荷，以及 SGLang 侧的图后端与 draft 钩子。运行时与 builder 来自 `blade` wheel（[megakernel](../megakernel/README.md)）。

## 仓库边界

| 仓库 | 拥有 | 文档 |
| --- | --- | --- |
| **megakernel** | 公共录图、依赖图、原生子函数编译与缓存、设备静态/动态调度、AICPU 载荷 | [../megakernel/README.md](../megakernel/README.md) |
| **sgl-npu-mega**（本仓） | SGLang 插件入口、GLM-5.2 权重与 KV 零拷贝绑定、模型组图、逐算子原生 tile 契约、手写 AscendC 载荷 | 本 README、[docs/architecture.md](docs/architecture.md) |
| **sglang** | 框架、调度器、KV 池、图 runner 生命周期；只通过 `sglang.srt.plugins` entry point 发现插件 | [../sglang/README.md](../sglang/README.md) |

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
│   │   ├── ascendc/          # 手写 AscendC 算子源码（当前仅 moe_init_routing）+ 打包后的 runtime 载荷
│   │   └── triton/           # 预留，当前为空
│   ├── paths.py              # 算子载荷解析（MK_OPERATOR_HOME / wheel payload / output/ascendc）
│   └── _runtime_env.py       # paths 的兼容导入路径
├── scripts/
│   ├── build.sh              # CMake 构建 + 打 wheel + 安装 + 干净环境校验
│   ├── set_env.sh            # CANN / SHMEM / PYTHONPATH
│   ├── launch.sh             # 起 SGLang 服务（模式名 = target/draft 实现 × draft 是否融合）
│   └── ci/                   # ci.sh、env.sh、run_glm52.sh、run_glm52_mtp.sh
├── tests/                    # unit（不占卡）、operators（test_native_*）、models（GLM forward / MTP）
├── benchmark/                # bench CLI：perf + quality 套件、配置、报告
├── docs/                     # 架构、接入、profile/DFX、CI、已知问题等
└── report/                   # CI 输出目录（forward/MTP 日志与 JSON）
```

`tools/` 目前只剩 `__pycache__`（`check_operator_parity.py`、`migrate_operators.py` 已删除），不要引用。

## 环境要求

- **平台**：Atlas A5（`ENABLE_PLATFORM_A5=ON`、`AICORE_ARCH=c310`）；`open_native_capture()` 还要求 `SCHEDULING_MODE=static` 且设备名以 `Ascend950` 开头。
- **CANN**：9.2.0 或更新；配套 Ascend HDK 25.6.rc3.1 或更新。
- **Python**：`>=3.10`，需已安装 `blade==0.3.1`（`pyproject.toml` 依赖）、`torch`、`torch_npu`、`pybind11`、`setuptools`、`wheel`。三仓必须同一解释器、同一 CANN。
- **SHMEM**：`scripts/build.sh` 与 `CMakeLists.txt` 都要求 `SHMEM_HOME_PATH` 指向含 `include/shmem.h` 的源码仓（或安装前缀下的 `shmem/include/shmem.h`）。不要用 pip 包 `cann-shmem`（1.8.0 wheel 缺 `src/host_device`），也不要 source shmem 自己的 `scripts/set_env.sh`（会改写该变量）。运行期还需要 `shmem` Python 模块（`blade.graph.compile.shmem`）。
- **Catlass**：不再 vendored（`3rdparty/catlass`、`3rdparty/catlass_a5` 子模块都已删除）。需要 catlass 头文件的算子用 CANN 自带 include（`$ASCEND_TOOLKIT_HOME/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/common/catlass/include`），blade 侧可用 `MK_CATLASS_ROOT` 覆盖。

## 安装

### 三仓顺序

固定为 **sglang → megakernel（blade）→ sgl-npu-mega**：先装 sglang，因为本仓构建后的校验会导入 SGLang 插件路径；先装 `blade`，因为本仓 CMake 用 `find_package(megakernel)` 且 `pyproject.toml` 依赖 `blade==0.3.1`。完整步骤（含 sglang 出包、blade 出包与 AICPU 注册）见 [../megakernel/README.md](../megakernel/README.md#配套三仓出包与安装a5--cann-920)。

公共环境：

```bash
export ROOT=/path/to/mega_oss
export PY=/path/to/python3
export CANN_DIR=/usr/local/Ascend/cann-9.2.0
export SHMEM_HOME_PATH=/path/to/shmem
source "$CANN_DIR/set_env.sh"
export PATH="$(dirname "$PY"):$PATH"
unset PYTHONPATH MEGA_KERNEL_HOME MEGA_KERNEL_DIR MK_OPERATOR_HOME MK_SOURCE_DIR MK_WHEEL_ARTIFACTS
```

### 本仓构建

```bash
cd "$ROOT/sgl-npu-mega"
PYTHON="$PY" JOBS=32 bash scripts/build.sh -c      # -c 清理 build/ output/ dist/ 后重建
```

[scripts/build.sh](scripts/build.sh) 做的事：

1. source `scripts/set_env.sh`；要求 `ASCEND_TOOLKIT_HOME` 与 `SHMEM_HOME_PATH`（校验 `include/shmem.h`）。
2. 固定 `ENABLE_PLATFORM_A5=ON`、`ENABLE_PRE_DISPATCH=${ENABLE_PRE_DISPATCH:-ON}`（不再需要初始化 Catlass 子模块）。
3. `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAICORE_ARCH=c310 -DBUILD_OPERATOR_EXAMPLES=OFF`，构建并 `cmake --install` 到 `output/ascendc/`（`blockrt_ops.so`、`kernels/*.o`、`artifacts.json`），并检查 `blockrt_ops.so` 与 `kernels/moe_init_routing.o` 存在。
4. `pip wheel --no-build-isolation --no-deps` + `pip install --force-reinstall --no-deps`（打包时清掉 `MK_OPERATOR_HOME` / `MEGA_KERNEL_HOME`，避免把开发树当载荷）。
5. 在干净环境（无 `PYTHONPATH`、无 `MK_OPERATOR_HOME`）里校验：`load_native()`、`sgl_npu_mega.paths.packaged_ascendc_root()`、`ensure_operator_home()` 写入的 `MK_OPERATOR_HOME`、`blockrt_ops.so` 归属、`artifacts.json` 里的 `moe_init_routing` kernel，以及 `sgl_npu_mega.operators` / `MegaGraphBackend` / `glm52.adapter` 可导入（后者在装了 sglang 时）。
6. 产物复制到 `dist/sgl_npu_mega-0.3.1-*.whl`。

wheel 里的 AscendC 载荷位于 `sgl_npu_mega/operators/runtime`（`packaged_ascendc_root()` 依次探测 `operators/runtime`、`operators/ascendc`、`ascendc`）。

> `docs/architecture.md` 与 `docs/packaging_and_wheel_build.md` 仍写着"本分支不含手写 AscendC/Triton 算子，`scripts/build.sh` 只打纯 Python wheel，不需要 CMake/SHMEM/Catlass"——与当前 `scripts/build.sh`、`CMakeLists.txt` 不一致，以脚本为准。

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

1. `MK_OPERATOR_HOME` / `MEGA_KERNEL_HOME` 指向的目录若含 `blockrt_ops.so`（或 `lib/blockrt_ops.so`）则优先；与 wheel 内载荷不一致时发 `RuntimeWarning`；
2. 否则用 wheel 内的 `operators/runtime`；
3. 都没有则回退到 `<repo>/output/ascendc`。

`ensure_operator_home()` 在 import 时把结果写回 `MK_OPERATOR_HOME`，并通过 `blade.graph.artifacts.declare()` 把 `artifacts.json` / `kernels/*.o` 里的算子名绑定到绝对 `.o` 路径。

## 使用

### 起服务

```bash
export MODEL=/path/to/GLM-5.2-ModelSlim        # 必填
bash scripts/launch.sh --print-config           # 只打印解析结果，不起服务
bash scripts/launch.sh sglang_spec              # 对照基线
bash scripts/launch.sh mega_spec_sglang_draft
bash scripts/launch.sh mega_spec_fused_draft    # 不带参数时的默认模式
```

`launch.sh` 固定 `--tp-size 8 --pp-size 1 --attention-backend ascend --quantization modelslim --kv-cache-dtype fp8_e4m3 --page-size 128`，默认 `--context-length 16384 --max-running-requests 1 --chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static 0.67 --port 18333`，capture batch 由 `--cuda-graph-config` 给出。可覆盖环境变量：`STEPS`（默认 7）、`MEM`、`CONTEXT_LENGTH`、`HOST`、`PORT`、`PYTHON`、`MAX_RUNNING_REQUESTS`、`CUDA_GRAPH_BS`（默认 1）。并发与 capture batch 必须一起调：被服务但没被 capture 的 batch 会走 eager，量级更慢且不可比。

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
- 分步模式（`mega_spec_no_fuse_draft`）由 `integration/draft_step.py` 接线：SGLang 继续用 `draft_forward` 驱动循环，**sampler 留在 SGLang，支持 top-k / top-p / temperature**；融合模式只支持 top-1。两个钩子都走 `HookRegistry`，不改 SGLang 源码；draft extend 仍由 SGLang 执行。
- 旧别名仍可用并打印提示：`mega_spec` / `mega_spec_fuse_draft` / `decode_loop` → `mega_spec_fused_draft`，`native` → `mega_spec_sglang_draft`，`off` → `sglang_spec`，`off_target` → `sglang_nospec`，`target` → `mega_nospec`。
- 启动模式名与 `integration/policy.py` 内部的 `draft_mode()`（`native` / `decode_loop`）是两套东西，不要混用。
- `MK_FUSED_DRAFT`、`SGLANG_ASCEND_DRAFT_MODE` 是 retired 开关：只要出现在环境里，`draft_mode()` 直接报错。

### 服务准入约束

`integration/policy.py:linear_config_failures()` 逐项检查（任一不满足则该进程拒绝走 MK）：

- `device == npu`、`page_size == 128`、`kv_cache_dtype == fp8_e4m3`、`tp_size == 8`；
- `disaggregation_mode ∈ {null, decode}`；`disable_overlap_schedule` 必须关闭（`launch.sh` 导出 `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0`）；
- `attn_dp_size` / `dwdp_size` / `pp_size` / `dp_size` / `ep_size` / `attn_cp_size` / `moe_dp_size` / `dcp_size` 必须为 1；
- 必须关闭：`enable_return_hidden_states`、`enable_return_routed_experts`、`enable_return_indexer_topk`、`enable_hisparse`、`enable_hierarchical_cache`、`enable_watermark`、`enable_lora`、`enable_two_batch_overlap`、`speculative_adaptive`、`enable_multi_layer_eagle`、`speculative_use_rejection_sampling`；`return_hidden_states_mode` 必须为 `None`；
- 投机参数：`speculative_algorithm ∈ {NEXTN, EAGLE}`、`speculative_eagle_topk == 1`、`speculative_num_steps > 1`、`speculative_num_draft_tokens == speculative_num_steps + 1`。

`greedy(batch)` 决定单个 batch 能否走 MK 图（必须 all-greedy、无 logit 编辑、无 grammar / logit processor / logit bias / penalty）。图内 page table 宽度由 `page_slots()` 决定：默认按 `context_length / page_size` 向上取 2 的幂（最小 128），可用 `SGLANG_NPU_MK_PAGE_SLOTS` 覆盖（必须是正的 2 的幂）。

### CI 与测试

```bash
# 统一入口：不写阶段名时 build + ops + forward 都跑，前一步失败即停
bash scripts/ci/ci.sh
bash scripts/ci/ci.sh -c                                     # 清理后重编
bash scripts/ci/ci.sh build
bash scripts/ci/ci.sh ops
bash scripts/ci/ci.sh forward model=/path/to/GLM 0 1
bash scripts/ci/ci.sh forward weights=synthetic               # 无 checkpoint，进程内构造权重
bash scripts/ci/ci.sh build ops forward model=/path tp=2 deviceid=0,1
bash scripts/ci/ci.sh --devices 3,4 ops forward              # 指定卡，跳过空卡等待
```

- `ops`：`python3 -m unittest discover -s tests/unit -p "test_*.py" -v`，再 `discover -s tests/operators -p "test_native_*.py" -v`（也可把具体模块名作为额外参数传入）。
- `forward`：[scripts/ci/run_glm52.sh](scripts/ci/run_glm52.sh) 每 rank 一个进程跑 `tests/models/test_glm52_forward.py`，然后 [run_glm52_mtp.sh](scripts/ci/run_glm52_mtp.sh) 跑 `tests/models/test_glm52_mtp.py`。可用环境变量：`NUM_LAYERS`（15）、`ITERATIONS`（100）、`BATCH_SIZE`（8）、`MTP_TEST_ARGS`（`--iterations 100`）、`FORWARD_TIMEOUT`（300）、`FORWARD_STALL_SEC`（180）、`CI_DEVICE_POLL_SEC`（8）、`OUTPUT_DIR`（默认 `<repo>/report`）、`MODEL` / `MODEL_PATH` / `GLM_WEIGHTS`（`real` | `synthetic`，有 checkpoint 默认 `real`）。
- `weights=real` 需要 `model=` 或已导出的 `MODEL`；没有 checkpoint 且没写 `weights=` 时用 `synthetic`。
- CI 编排说明见 [docs/ci.md](docs/ci.md)（其中提到的 `scripts/build_tests.sh`、`scripts/ci/run_operator_tests.sh`、`tests/operators/operator_tests.py` 当前已不存在）。

## Profile 采集

### SGLang 跟随窗口（推荐）

插件的 profile-follow 在 `SchedulerProfilerManager._start_profile` / `_stop_profile` 上挂 `HookRegistry` AFTER 钩子，跟随 SGLang v1 profiler 的同一个窗口：

```bash
# 起服务前保持关闭，让 HTTP 请求定义干净的窗口
export ENABLE_PROFILE=OFF ENABLE_PROFILE_AICORE=OFF
unset SGLANG_PROFILE_V2

# 开窗（端口以实际启动参数为准，launch.sh 默认 18333）
curl -X POST http://127.0.0.1:18333/start_profile \
  -H 'Content-Type: application/json' \
  -d '{"activities": ["MK"], "mk_filter_level": 3, "mk_aicore": true}'

# 发若干推理请求后关窗
curl -X POST http://127.0.0.1:18333/stop_profile
```

开窗时（`integration/profile_follow.py:open_window`）自动写入：`ENABLE_PROFILE=ON`、`ENABLE_PROFILE_AICORE=ON`、`MEGA_PROFILE_OUTPUT_DIR=<capture>/bladert`、`MEGA_PROFILE_HOST_OUTPUT_DIR=<capture>/bladert/host`、`MK_PROFILE_MAX_STEPS`（未设置时默认 `2`）、`PROFILE_FILTER_LEVEL`（`setdefault` 为 `0`）、`MK_PROFILE_WINDOW_ID=<pid>:<profile_id>`；关窗后恢复启动前的环境快照。

关窗时（`close_window`）依次：flush host buffer、拷入兼容旧工具的 `dag_nodes_target.txt` / `dag_nodes_draft.txt`、写出本进程 graph registry、调用 `blade.graph.profiling.convert_profile_dir` 转成 `bladert/bladert_trace_view[_<stage>].json.gz`，再写状态文件。

```text
A5-10_<pid>_<ts>_ascend_pt/
├── ASCEND_PROFILER_OUTPUT/ ...      # SGLang / torch_npu 原生输出
└── bladert/
    ├── device_*/.../raw/{aicore,aicpu}/
    ├── host/                        # runtime host 原始事件与 metadata
    ├── bladert_status.json          # running / succeeded / partial / failed
    ├── bladert_export_errors.jsonl  # 非 strict 模式下的 device 导出错误
    ├── dag_nodes_target.txt / dag_nodes_draft.txt
    ├── graph_registry_<pid>.jsonl   # + graph_ops_*.txt
    └── bladert_trace_view[_<stage>].json.gz
```

`bladert_status.json` 记录 `state`、`stage`、`pid`、`capture_dir`、`started_at` / `finished_at`、`trace_path`、`trace_size_bytes`、`error`、`counts{captures, aicore_raw_files, host_raw_files}` 与 `graph_ids`：trace 写出且无错误为 `succeeded`，trace 写出但 profile 来源有错误为 `partial`，没写出 trace 为 `failed`。默认导出/校验错误只记录、不影响已完成的推理；`MK_PROFILE_STRICT=1` 恢复 fail-fast（供 CI 使用）。host buffer 默认上限 1 GiB，`MK_HOST_PROFILE_MAX_MB` 可调（硬上限 16 GiB）。

开关：

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `MK_PROFILE_FOLLOW_SGLANG` | 开 | `1/on/true/yes` 开启，`0/off/false/no` 关闭；其他值报错且**不安装**钩子 |
| `SGLANG_PROFILE_V2` | 未设置 | 设置后 profile-follow 不安装（不支持 v2），只打印错误 |
| `MK_PROFILE_MAX_STEPS` | `2` | 单窗口内每个图 AICore 静态 launch 采集步数；显式 `0` 表示不限；非法值则本次不开 MK 窗口，SGLang 原生 profile 与推理继续 |
| `MK_PROFILE_DIR` | 未设置 | 旧 DAG dump 的来源目录；未设置时依次用 `MEGA_KERNEL_DIR/tools/profile`、`blade.graph.constants.operator_home()/tools/profile` |
| `MK_PROFILE_STRICT` | 关 | device profile 导出/校验失败向上返回 |
| `MK_HOST_PROFILE_MAX_MB` | `1024` | host buffer 上限（MiB），硬上限 `16384` |

trace 用 gzip level 3 无损压缩（最新一轮 TP0 原始 JSON 约 287 MiB → 约 22 MiB）；工具只接受普通 JSON 时 `gzip -dk bladert_trace_view.json.gz`，再用 Perfetto / Chrome / MindStudio 打开。可视化里 `7777/8888/9999` 显示为 `dispatch/wait/notify`，事件名 `<阶段> | <算子名>_<opId>`，kernel 阶段带 `tile=<编号>`。

### 离线重跑与独立 workload

转换器不在 wheel 旁边时 stop 只留原始文件，可在 megakernel 源码树里离线重跑：

```bash
bash /path/to/megakernel/tools/profile/mega_profile.sh \
  --platform A5 --dump-dir /path/to/bladert --run-id host_profile_001
```

独立 SDK workload 直接用运行期开关（打点始终编入产物，不需要单独构建）：

```bash
ENABLE_PROFILE=ON ENABLE_PROFILE_AICORE=ON PROFILE_FILTER_LEVEL=0 \
MEGA_PROFILE_OUTPUT_DIR=/path/to/mega_profile <workload command>
```

完整变量表、目录结构、合并 trace 的时钟对齐与校验清单见 [../megakernel/tools/profile/README.md](../megakernel/tools/profile/README.md) 与 [../megakernel/skills/SKILL.md](../megakernel/skills/SKILL.md)；本仓的 profile/DFX 设计见 [docs/dfx_profile_log_design.md](docs/dfx_profile_log_design.md)。

## Perf 采集

维护中的入口是 [benchmark/](benchmark/) 的 `bench` CLI（性能、投机接受长度与数据集质量）：

```bash
cd benchmark
./bench config show -c configs/runs/planD_mtp7_bs12.yml
./bench plan        -c configs/runs/planD_mtp7_bs12.yml
./bench run         -c configs/runs/planD_mtp7_bs12.yml --dry-run
./bench run         -c configs/runs/planD_mtp7_bs12.yml
./bench run         -c configs/runs/planD_mtp7_bs12.yml --suite perf      # 或 --suite quality
./bench run         -c configs/runs/planD_mtp7_bs12.yml --suite perf --loadgen aiperf
./bench run         -c configs/runs/planD_mtp7_bs12.yml --resume --only isl1024 --no-stop
./bench report      results/<run-dir>
```

- 服务生命周期：`./bench serve modes|start|status|stop -c <cfg>`、`./bench wait --check -c <cfg>`；`serve start` 复用 [scripts/launch.sh](scripts/launch.sh)，会先清理本 workspace 残留服务并等待空闲卡。
- run 目录形如 `results/20261207_101500_planD_mtp7_bs12_external/`。
- 现成配置：`configs/runs/{planD_mtp7_bs12,quality_full_mtp7,quick,smoke,smoke_external}.yml`，另有 `configs/{aisbench,defaults.yml,models,stacks,workloads}`。
- 文档：[benchmark/docs/design.md](benchmark/docs/design.md)、[benchmark/docs/runbook.md](benchmark/docs/runbook.md)、[benchmark/docs/artifacts.md](benchmark/docs/artifacts.md)、[benchmark/REFACTOR_DESIGN.md](benchmark/REFACTOR_DESIGN.md)；历史口径在 `benchmark/docs/legacy/`、`benchmark/reports/legacy-*`、`benchmark/reports/LEGACY.md`（不与新报告比较）。

megakernel 侧的 runtime 微基准（`tests/performance/run_bench_runtime.sh`、`run_bench_e2e.sh`）与遗留服务级流水线（`ci/perf.sh`）见 [../megakernel/README.md](../megakernel/README.md#perf-采集)。

口径提醒：端到端收益用**关闭 profiling** 的时间判断；dispatch 区间缩短不等于整图等量加速；性能比较使用空闲设备。

## 运行期环境变量

### 本仓读取

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `SGLANG_NPU_MK_DRAFT_DECODE` | 跟随 `FUSE` | `1` 表示 MK 执行 draft 模型；只能 `0`/`1`；`FUSE=1` 且本变量 `0` 会报错 |
| `SGLANG_NPU_FUSE_DRAFT_DECODE` | `0` | `1` 把递推 N−1 步融合成一次 MK 图；只能 `0`/`1` |
| `SGLANG_NPU_MK_PAGE_SLOTS` | 由 server args 推导 | 覆盖图内 page table 宽度，必须是正的 2 的幂 |
| `SGLANG_ASCEND_TP_VOTE` | `replicated` | `auto` / `always` / `replicated`；PD decode 强制 `always` 并忽略本变量 |
| `SGLANG_ASCEND_VOTE_TIMING` | 未设置 | `1` 打开投票计时 |
| `SGLANG_ASCEND_DISPATCH_LOG_EVERY` | `0` | 每 N 次 dispatch 打一条路由日志；必须是非负整数 |
| `SGLANG_ASCEND_AUDIT_DIR` | 未设置 | 非空则写路由元数据（含选中行）供离线审计 |
| `SGLANG_ASCEND_AUDIT_ROUNDS` | `4` | 每条路由最多写多少轮审计 |
| `MK_DUMP_MODE` | `semantic` | `semantic` / `ops` / `both`（dump 总开关 `MK_DUMP_ENABLE` 在 blade 侧） |
| `MK_DUMP_LAYERS` | 空 | 层过滤（范围表达式） |
| `MK_DUMP_NAME_REGEX` | 空 | 算子名正则 |
| `MK_DUMP_INPUTS` | `1` | `0/false/no/off` 不 dump 输入 |
| `MK_DUMP_WEIGHTS` | `0` | `1/true/yes/on` dump 权重 |
| `MK_MTP_GRAPH_CAPACITY` | 空 | MTP 图缓存容量（`>=1` 的整数，非法值忽略） |
| `MK_MTP_VALUE_HASH` | `0` | `1/true/yes/on` 把 paged/indexer 字段值折进 MTP 图哈希（诊断用） |
| `MK_MTP_VALUE_HASH_FIELDS` | 空 | 参与哈希的字段子集（逗号分隔） |
| `MK_MTP_DEBUG` | 空 | `1/true/yes/on` 打开 MTP 调试日志 |
| `GLM52_WEIGHT_DEBUG` | `0` | `1` 打印权重加载调试信息 |
| `MK_OPERATOR_HOME` / `MEGA_KERNEL_HOME` | 见上文解析顺序 | 指向含 `blockrt_ops.so` 的目录时覆盖 wheel 内载荷并告警 |
| `MK_PROFILE_FOLLOW_SGLANG` / `SGLANG_PROFILE_V2` / `MK_PROFILE_MAX_STEPS` / `MK_PROFILE_DIR` / `MK_PROFILE_STRICT` | 见 [Profile 采集](#profile-采集) | profile 跟随窗口 |

### 已废弃（出现即报错）

| 变量 | 原因 |
| --- | --- |
| `MK_FUSED_DRAFT` | retired；改用 `SGLANG_NPU_FUSE_DRAFT_DECODE=0/1` |
| `SGLANG_ASCEND_DRAFT_MODE` | retired；同上 |

### 已从代码中移除，不要再设置

以下变量在两个仓的代码里都已搜不到（旧 README 与部分 docs 仍列着）：`MK_GLM52_FUSED_ROPE_QUANT`、`MK_GLM52_FUSED_GATEUP_SWIGLU`、`MK_GLM52_FUSED_DOWN_FINALIZE`、`MK_GLM52_FUSED_GATEUP_UB`、`MK_GLM52_DOWN_N_SPLIT`、`MK_MATMUL_ROPE_CAST_IN_PREV`、`MK_ALLREDUCE_RSAG`、`MK_ALLREDUCE_ONEHOT`、`MK_ALL_GATHER_ONEHOT`、`MK_PREWARM_BATCH_SIZES`、`MK_PREWARM_MIN_FREE_MB`、`MK_PREWARM_KV_UPPER`、`MK_PREWARM_MTP`、`MK_TRITON_SUPPORT_ENABLE`、`MK_FUSED_DRAFT_STEP_OPT`、`SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE`。

### blade 侧变量

`SCHEDULING_MODE`、`MK_SOURCE_DIR`、`MK_CACHE_DIR`、`MK_KERNEL_MANIFEST`、`MK_CATLASS_ROOT`、`MK_DISABLE_MEMORY_REUSE`、`MK_LOG_PATH`、`ENABLE_PROFILE` / `ENABLE_PROFILE_AICORE` / `PROFILE_FILTER_LEVEL` / `MEGA_PROFILE_*` 等由 `blade` 读取，完整说明见 [../megakernel/README.md](../megakernel/README.md#运行期环境变量blade-读取)。部署只需 CANN 环境 + `eval "$(python -m blade.env)"`；`SCHEDULING_MODE` 默认 `static`，`MK_SOURCE_DIR` 自动解析，都不必 export。

## 已知遗留

- `docs/architecture.md`、`docs/packaging_and_wheel_build.md` 声称本分支是纯 Python wheel、不需要 CMake/SHMEM/Catlass；实际 `scripts/build.sh` 走 CMake + SHMEM，并把 `output/ascendc` 载荷打进 wheel。
- `docs/ci.md` 列出的 `scripts/build_tests.sh`、`scripts/ci/run_operator_tests.sh`、`tests/operators/operator_tests.py` 已不存在；`scripts/ci/ci.sh` 实际用 `unittest discover`。
- `sgl_npu_mega/operators/triton/` 为空；`tools/` 只剩 `__pycache__`。
- 两个 Catlass 子模块（`3rdparty/catlass`、`3rdparty/catlass_a5`）都已删除：现有算子都不 include catlass，CANN 自带 include 仍可用；将来新增 CUBE/MIX 手写算子若依赖 A5 fork 特有的头文件，需要重新引入子模块或改用 CANN 自带版本。
- `SHMEM_HOME_PATH` 仍是 `scripts/build.sh` / `CMakeLists.txt` 的硬门禁，但当前唯一的手写算子 `moe_init_routing` 不 include shmem；SHMEM 运行时模块（`blade.graph.compile.shmem`）仍被 GLM TP 路径使用。

## 文档索引

| 主题 | 文档 |
| --- | --- |
| A5 原生融合架构、仓库边界、回放与输出所有权 | [docs/architecture.md](docs/architecture.md) |
| SGLang 接入方案与双模式设计 | [docs/SGLang接入.md](docs/SGLang接入.md) |
| 插件分层设计 | [docs/megakernel-plugin-layered-design.md](docs/megakernel-plugin-layered-design.md) |
| BlockRT 后端改造与混图 | [docs/blockrt_backend_改造与混图.md](docs/blockrt_backend_改造与混图.md) |
| profile / DFX / 日志设计 | [docs/dfx_profile_log_design.md](docs/dfx_profile_log_design.md) |
| 双 whl 边界、出包与运行期环境变量 | [docs/packaging_and_wheel_build.md](docs/packaging_and_wheel_build.md)（部分内容已过时，见上文） |
| CI 编排 | [docs/ci.md](docs/ci.md)（部分路径已过时） |
| 已知问题 | [docs/known_issues.md](docs/known_issues.md) |
| 层边界与对齐 | [docs/layer_boundaries.md](docs/layer_boundaries.md)、[docs/README_layer0_post_attention_alignment.md](docs/README_layer0_post_attention_alignment.md)、[docs/README_moe_layer_alignment.md](docs/README_moe_layer_alignment.md) |
| GLM-5.2 模型侧记录 | [docs/models_glm52_design_drift.md](docs/models_glm52_design_drift.md)、[docs/models_glm52_layout_remediation.md](docs/models_glm52_layout_remediation.md)、[docs/models_glm52_pylint_refactor_plan.md](docs/models_glm52_pylint_refactor_plan.md) |
| MoE tiling | [docs/MOE_TILING.md](docs/MOE_TILING.md) |
| 审核遗留 / 接入实施计划 | [docs/审核遗留.md](docs/审核遗留.md)、[docs/接入实施计划.md](docs/接入实施计划.md) |
| 性能与质量基准 | [benchmark/README.md](benchmark/README.md)、[benchmark/docs/runbook.md](benchmark/docs/runbook.md) |
| 运行时、builder、算子开发指南 | [../megakernel/README.md](../megakernel/README.md)、[../megakernel/docs/blade算子开发指南.md](../megakernel/docs/blade算子开发指南.md) |
