# sgl-npu-mega 环境变量清单

本文按用途汇总 `sgl-npu-mega` 这一层读取、写入或依赖的环境变量。插件的运行时开关、profile/dump/调试变量、脚本与 CI 变量都在这里；跨仓变量标出实际读取方。

不包含 benchmark 的私有变量（见 `benchmark/docs/runbook.zh.md`）和 BladeRT 自己的开发变量（见 `megakernel/README.md`）；只列出插件行为实际依赖的部分。

## 1. 插件模式与路由

| 变量 | 默认 | 读取 / 写入 | 说明 |
| --- | --- | --- | --- |
| `SGLANG_NPU_MK_DRAFT_DECODE` | 未设时跟随 `SGLANG_NPU_FUSE_DRAFT_DECODE` | 读 `integration/policy.py`；写 `scripts/launch.sh` | MK 是否执行 draft；只接受 `0/1`，其他值报错；`FUSE=1` 时必须为 `1` |
| `SGLANG_NPU_FUSE_DRAFT_DECODE` | `0` | 读 `integration/policy.py`；写 `scripts/launch.sh` | `1` 走 `fused` 融合 draft，`0` 走 `stepwise` 分步 draft；其他值报错 |
| `SGLANG_NPU_MK_TP_VOTE` | `replicated` | 读 `integration/binding.py` | TP 逐 step 投票策略：`replicated` / `auto` / `always`；PD decode 强制 `always` 并忽略环境值；其他值报错 |
| `SGLANG_NPU_MK_STAGE_PREWARM` | `1` | `integration/graph_backend.py` | 预编译服务阶段的输入准备内核。`0`、`off`、`false`、`no` 表示关闭。 |
| `SGLANG_NPU_MK_SESSION_WARMUP` | `1` | `integration/graph_backend.py` | 发布 Session 前预热回放。`0`、`off`、`false`、`no` 表示关闭。 |
| `SGLANG_NPU_MK_SESSION_WARMUP_COUNT` | `1` | `integration/graph_backend.py` | 预热回放次数。负数取 0，非法输入取 1。 |

## 2. 宿主契约与准入

| 变量 | 默认 | 读取 / 写入 | 说明 |
| --- | --- | --- | --- |
| `SGLANG_PLUGINS` | 不限制 | 读 SGLang `srt/plugins` | 通用插件白名单；设置时必须包含 `npu_megakernel`，否则插件不加载 |
| `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` | `0` | 读 `integration/binding.py`；写 `scripts/launch.sh` | 非零时 MK binding 拒绝安装；服务启动脚本显式设为 `0` |
| `SGLANG_ENABLE_EMBED_REPLICATION` | `1`（launch 写入） | 写 `scripts/launch.sh`；读 sglang 宿主 `layers/vocab_parallel_embedding.py` | embedding 必须是 replicated；插件只在错误文案里引用该变量名 |
| `SCHEDULING_MODE` | `static` | 读 `bladert.graph.compile.scheduling`（import 时一次）；读 `integration/policy.py`；写 `scripts/set_env.sh`、`scripts/launch.sh`、`scripts/ci/env.sh` | Ascend950 上的原生录图支持 `static` 和 `dynamic`，修改后需重启进程。 |
| `MK_SOURCE_DIR` | 自动发现 | 读 `bladert.graph.paths` | BladeRT 包根覆盖；通常不需要 export，部署文档不建议预设 |
| `MK_CACHE_DIR` | `${XDG_CACHE_HOME:-~/.cache}/megakernel` | 读 BladeRT `graph/compile/cache_paths.py`（import 时一次） | L4 编译缓存根；指向已有缓存目录可复用编译产物 |
| `MK_DISABLE_MEMORY_REUSE` | 未设置 | 读 BladeRT builder `memory_planner.cpp` | 只有设为 `1` 才关闭显存复用（`0`/`true`/空串都不生效） |
| `SGLANG_ASCEND_MK_WORKSPACE_MAIN_MIB` | `0`（`launch.sh` 默认 `896`） | 读 `integration/graph_backend.py`；写 `scripts/launch.sh` | 主模型 MK 静态图共享 `WorkspaceArena` 容量（MiB）；`0` 表示沿用各图独立池 |
| `SGLANG_ASCEND_MK_WORKSPACE_DRAFT_MIB` | `0`（`launch.sh` 默认 `208`） | 读 `integration/graph_backend.py`；写 `scripts/launch.sh` | MTP 草稿 MK 静态图共享 `WorkspaceArena` 容量（MiB）；`0` 表示沿用各图独立池 |
| `SGLANG_ASCEND_MK_SHARE_WORKSPACE_ROLES` | `0` | 读 `integration/graph_backend.py` | 设为 `1` 时主模型和 MTP 共用一块共享区，容量取两项中的较大值 |
| `MK_SHARE_RECYCLABLE_INTERMEDIATES` | `0`（`launch.sh` 默认 `1`） | 读 BladeRT `graph/compile/runtime.py`；写 `scripts/launch.sh` | 设为 `1` 时，在已绑定 `WorkspaceArena` 的静态图中额外共享合格的回放局部普通中间张量 |
| `MK_SHARE_HOST_W_VC` | `0`（`launch.sh` 默认 `1`） | 读 `models/glm52/build.py`；写 `scripts/launch.sh` | 设为 `1` 时，经形状、连续性、NPU 格式与逐值校验一致后借用原生 BF16 V 投影权重，校验失败自动回退副本 |
| `MK_CCU_ALLGATHER_BUFFER_MIB` | `200`（`launch.sh` 默认 `32`） | 读 `operators/collectives/provider.py`；写 `scripts/launch.sh` | A5 SDK AllGather 的 HCCL 组缓冲大小（1–256 MiB），各 TP rank 需一致；偏离默认值且载荷超限时回退原生 |
| `MK_LOG_PATH` | 未设置 | 读 BladeRT runtime `logger.h` | `PK_ERR` 的 host 日志路径；按进程 PID 拆分，追加写入 |
| `MK_DUMP_ENABLE` | 未设置 | 读 BladeRT `graph/capture/dag.py` | 校验当前 `blade_rt` 是否具备 tensor-dump 能力；不是 `MK_DUMP_*` 的触发开关 |

`MK_SOURCE_DIR`、`MK_CACHE_DIR`、`MK_DISABLE_MEMORY_REUSE`、`MK_LOG_PATH` 的完整说明在 `megakernel/README.md`，插件只消费 BladeRT 的约定。

## 3. Profile 跟随窗口

### 3.1 跟随与窗口控制

| 变量 | 默认 | 读取 / 写入 | 说明 |
| --- | --- | --- | --- |
| `MK_PROFILE_FOLLOW_SGLANG` | 开 | 读 `integration/profile_follow.py` | `1/on/true/yes/y` 安装跟随；`0/off/false/no/n` 不安装；其他值报错且不安装 |
| `SGLANG_PROFILE_V2` | 未设置 | 读 `integration/profile_follow.py` | 为真时不安装跟随，打印错误；插件不支持 v2 的阶段状态机 |
| `MK_PROFILE_DIR` | `operator_home()/tools/profile`，再回退 `<cwd>/tools/profile` | 读 `integration/graph_registry.py` 的 `profile_dir()` | 旧 DAG dump 的来源/输出目录；建图 dump 与 stop 拷贝共用同一条回退链 |
| `MK_PROFILE_MAX_STEPS` | 跟随窗口未设时写 `2` | 读 `integration/profile_follow.py`；读 BladeRT `pk_launch.cpp` | 每图 AICore 静态 launch 采集上限；显式 `0` 不限；非法值只关闭本次 MK 窗口。C0 下 C++ 未设置时按不限 |
| `MK_PROFILE_WINDOW_ID` | 窗口自动生成 | 写 `integration/profile_follow.py`；读 BladeRT `pk_launch.cpp` | `/start_profile` 生成的窗口内部 ID，C++ 据此重置各图步数计数；不建议手工设置 |
| `MK_PROFILE_STRICT` | 关 | 读 BladeRT `runtime/src/inc/host/profile_export.h` | device profile 导出/校验失败时向上返回，供 CI fail-fast；默认只记录并继续服务 |
| `MK_HOST_PROFILE_MAX_MB` | `1024` | 读 BladeRT `runtime/src/inc/host/host_prof.h` | host profile buffer 上限（MiB），硬上限 `16384`；非法值回退默认 |

### 3.2 窗口内由插件写入、BladeRT 读取

这些变量在 `open_window()` 时按快照覆盖，`close_window()` 后恢复启动前值：

| 变量 | 窗口内值 | 说明 |
| --- | --- | --- |
| `ENABLE_PROFILE` | `ON` | host profiling 总开关 |
| `ENABLE_PROFILE_AICORE` | `ON` | AICore 采集；覆盖启动时的 `OFF` |
| `PROFILE_FILTER_LEVEL` | `setdefault 0` | 启动前已设置时保留原值；`0..5` 越界由 BladeRT 夹紧 |
| `MEGA_PROFILE_OUTPUT_DIR` | `<capture>/bladert` | 本次 SGLang capture 的输出根 |
| `MEGA_PROFILE_HOST_OUTPUT_DIR` | `<capture>/bladert/host` | host profile 文件目录 |
| `MK_PROFILE_MAX_STEPS` | 校验后的步数 | 默认 `2`；显式 `0` 不限 |
| `MK_PROFILE_WINDOW_ID` | `<pid>:<profile_id>` | 窗口内部标识 |

窗口内的输出目录、状态文件和 trace 转换见 [profile_usage.md](profile_usage.zh.md) 与 [profile_and_logging_design.md](profile_and_logging_design.zh.md)。

## 4. Dump、调试与审计

| 变量 | 默认 | 读取 / 写入 | 说明 |
| --- | --- | --- | --- |
| `MK_DUMP_MODE` | `semantic` | 读 `models/glm52/glm5_2_dump.py` | `semantic` / `ops` / `both`；只在显式调用 `dump_layer_outputs()` 时生效，服务进程不自动触发 |
| `MK_DUMP_LAYERS` | 空 | 读 `glm5_2_dump.py` | 层过滤，如 `0,2-4`；只作用于 `layerN` 阶段 |
| `MK_DUMP_NAME_REGEX` | 空 | 读 `glm5_2_dump.py` | 按 dump 名称正则过滤；非法正则抛 `re.error` |
| `MK_DUMP_INPUTS` | `1` | 读 `glm5_2_dump.py` | `0/false/no/n/off` 关闭；由 `env_flag()` 解析 |
| `MK_DUMP_WEIGHTS` | `0` | 读 `glm5_2_dump.py` | `1/true/yes/y/on` 打开；打开后才写参数张量 |
| `MK_GLM52_MTP_DEBUG` | 空 | 读 `models/glm52/glm5_2_mtp_graph.py` | MTP 合成 `ForwardBatchInfo` 时打印 shape 指纹 |
| `MK_GLM52_WEIGHT_DEBUG` | `0` | 读 `models/glm52/weight_loader.py` | 打印权重加载调试信息 |
| `MK_VOTE_TIMING` | 空 | 读 `integration/routing.py`（import 时一次） | 打印 TP 投票的 `all_reduce` 耗时；用于定位投票开销 |
| `MK_DISPATCH_LOG_EVERY` | `0` | 读 `integration/binding.py` | 每 N 次 dispatch 打一条路由计数日志；非负整数，`0` 关闭 |
| `MK_AUDIT_DIR` | 未设置 | 读 `integration/binding.py` | 构建 binding 时按 TP rank 和 role 写出权重与 KV 绑定布局的 JSON 文件。 |

dump 的构建能力校验见 `MK_DUMP_ENABLE`；完整操作说明见 [debug.md](debug.zh.md)。

## 5. 启动、构建与 CI 脚本

这一组主要供开发/构建/部署脚本使用，服务进程通常不读。

| 脚本 | 变量 | 说明 |
| --- | --- | --- |
| `scripts/launch.sh` | `MODEL`、`STEPS`、`MEM`、`CONTEXT_LENGTH`、`HOST`、`PORT`、`PYTHON`、`MAX_RUNNING_REQUESTS`、`CUDA_GRAPH_BS` | `MODEL` 必填；其余控制启动命令、batch 和端口；同时向子进程导出模式开关与 SGLang 的 embedding / overlap 设置 |
| `scripts/set_env.sh` | `CANN_DIR`、`ASCEND_TOOLKIT_HOME`、`SG`、`ARCH_PREFIX`、`PYTHONPATH`、`SCHEDULING_MODE` | CANN 根、BladeRT 导入、sglang 源码树、架构前缀、开发树 PYTHONPATH、调度模式 |
| `scripts/build.sh` | `PYTHON`、`JOBS`、`ENABLE_PRE_DISPATCH`、`ENABLE_PLATFORM_A5/A3`、`PIP_DISABLE_PIP_VERSION_CHECK` | 解释器、并行度、pre-dispatch、平台开关和 pip 版本检查 |
| `scripts/ci/env.sh` | `DEVICE_ID`、`CI_DEVICE_IDS`、`OP_TEST_MULTI_RANK`、`ALLGATHER_STRESS_ITERS`、`OP_TEST_STALL_SEC`、`OP_TEST_WALL_SEC`、`FORWARD_STALL_SEC`、`CI_DEVICE_POLL_SEC`、`MEGA_KERNEL_HOME`、`SGL_NPU_MEGA_ROOT`、`SCHEDULING_MODE`、`PYTHON` | CI 选卡、多卡/算子测试、超时与看门狗、仓库根和构建输出根 |
| `tests/models` | `MODEL`/`MODEL_PATH`、`ENABLE_PROFILE`、`RANK`/`WORLD_SIZE`/`TORCHELASTIC_*` | 测试模型路径、profile 开关和 torchrun 拓扑 |
| `tests/operators` | `DEVICE_ID` | 单卡算子测试选择 NPU 设备 |

`DEVICE_ID` 只在测试/CI 使用，不进入插件运行期清单。完整 CI 参数见 [ci.md](ci.zh.md)。

## 6. 解析规则

插件统一使用 `integration/env.py`：

- `env_flag(name, default, strict)`：true 为 `true/1/yes/y/on`，false 为 `false/0/no/n/off`；空值按未设置处理。`strict=True` 时非法值抛 `ValueError`，否则回退默认值。
- `env_int(name, default, minimum, maximum, strict)`：十进制整数；空值按未设置处理，支持上下界；非法值在 `strict=True` 时抛 `ValueError`，否则回退默认值。

保留的专用解析：

- `SGLANG_NPU_MK_DRAFT_DECODE` / `SGLANG_NPU_FUSE_DRAFT_DECODE`：只接受 `0/1`，非法值报错。
- `MK_PROFILE_MAX_STEPS`：只接受 uint64 十进制数字；非法值只关闭本次 MK 窗口。
- `MK_PROFILE_FOLLOW_SGLANG`：使用 `env_flag(strict=True)`，非法值打错误日志并拒绝安装跟随。

## 7. 归属速查

- sgl-npu-mega L2：模式、路由、准入、profile follow、dump/audit 控制。
- sgl-npu-mega L3（GLM52）：`MK_DUMP_*`、`MK_GLM52_MTP_DEBUG`、`MK_GLM52_WEIGHT_DEBUG`。
- sgl-npu-mega scripts/CI：启动、构建、测试变量。
- sglang：`SGLANG_PLUGINS`、`SGLANG_ENABLE_*`、`SGLANG_PROFILE_V2`。
- megakernel/BladeRT：`SCHEDULING_MODE`、`MK_SOURCE_DIR`、`MK_CACHE_DIR`、`MK_DISABLE_MEMORY_REUSE`、`MK_LOG_PATH`、`MK_DUMP_ENABLE`、`MK_PROFILE_STRICT`、`MK_HOST_PROFILE_MAX_MB`、profile 窗口读取变量。
- benchmark：`BENCH_*`、`BENCH__<dotted>`、`AIS_BENCH_DATASETS_CACHE`，只维护在 benchmark 文档。
