# DFX：profile 与日志

本文描述 sglang、sgl-npu-mega、megakernel 三仓当前的 profile 与日志实现。代码位置相对各仓根目录；对照基线为 sglang `sgl_mega_npu_dev`、megakernel `oss-sgl-npu-mega`、sgl-npu-mega `develop`。

## 1. 三仓边界

| 仓 | 负责 | 不负责 |
| --- | --- | --- |
| sglang | HTTP `/start_profile`、`/stop_profile`，`ProfileReq`，scheduler 内的 torch / torch_npu profiler，根 logger 的格式和级别 | megakernel 的环境变量名、tile 布局、`PK_*` 宏 |
| sgl-npu-mega | 插件注册、GLM spec、把 profile 窗口翻译成 BladeRT 的运行时配置、生成 trace 与状态文件 | 修改 `ProfileReq`、修改 `configure_logger`、在 C++ 里解析 SGLang 活动名 |
| megakernel | host / AICore / AICPU 采集、profile 文件导出、trace 转换工具、`PK_ERR` 与 `MK_LOG_PATH` | 解析 HTTP body、安装 Python logging handler |

依赖方向固定为 sglang → 插件 → BladeRT。megakernel 不 import sglang；sgl-npu-mega 不复制 sglang 的 profiler 管理器。

## 2. Profile 跟随窗口

### 2.1 触发点

profile 仍由 SGLang 的管理请求打开：

1. `POST /start_profile` 接收 `ProfileReq`。`activities` 的可用值是 `CPU`、`GPU`、`MEM`、`RPD`；插件跟随的是 SGLang v1 的 profiler。
2. tokenizer 补 `with_stack`、`record_shapes`、`profile_id`，经 `profile_communicator` 送到 scheduler。每个 scheduler 进程都会执行 `_start_profile` / `_stop_profile`。
3. `/start_profile`、`/stop_profile` 在 `sglang/srt/utils/auth_levels.json` 中是 `admin_force`。服务启动和 curl 都需要 `--admin-api-key` / `Authorization: Bearer <key>`。
4. 插件在 `SchedulerProfilerManager._start_profile` 和 `_stop_profile` 上注册 `HookType.AFTER` 钩子。钩子安装在执行 `Session.run` 的 scheduler 进程里；target 与 nextn 共用同一个进程。

`MK_PROFILE_FOLLOW_SGLANG` 控制是否安装钩子：

| 值 | 行为 |
| --- | --- |
| 未设置、`1/on/true/yes/y` | 安装 profile-follow |
| `0/off/false/no/n` | 不安装；行为退回启动前环境变量（C0） |
| 其他值 | 打错误日志，不安装 |

`SGLANG_PROFILE_V2` 非空且为真时不安装钩子，打印错误并继续启动。插件不支持 v2 的阶段状态机；此时 curl 只产生 torch / torch_npu trace，megakernel 保持启动时的环境变量。

`install_profile_follow()` 进程内幂等；重复调用不会重复注册。注册前解析 `_start_profile` / `_stop_profile` 属性，失败只记录日志，不阻断服务启动。

### 2.2 开窗

`open_window(result, manager)` 在 `_start_profile` 成功后执行。以下条件全部满足才开窗：

1. 返回结果的 `success` 为真。
2. `manager.profile_in_progress` 为真。`activities` 省略时 SGLang 补成 `["CPU", "GPU"]`；`GPU` 在 NPU 进程里映射为 torch_npu 的 NPU activity。请求体使用 `CPU` / `GPU`，不要写 `MK`；只含未识别活动时 SGLang 仍可能返回成功，但 `profile_in_progress` 为假，插件不开窗。
3. 本进程还没有打开的跟随窗口。重复 start 不改变输出目录。
4. `MK_PROFILE_MAX_STEPS` 合法。未设置时插件写入 `2`；只接受十进制非负整数（允许前导零和空白），显式 `0` 表示不限步数；空串、负数、带符号、尾随字符、非数字和 uint64 溢出都拒绝本次 MK 窗口，不写任何窗口变量，也不影响 SGLang 原生 profile 与推理。

开窗前抓取环境快照：`ENABLE_PROFILE`、`ENABLE_PROFILE_AICORE`、`PROFILE_FILTER_LEVEL`、`MEGA_PROFILE_OUTPUT_DIR`、`MEGA_PROFILE_HOST_OUTPUT_DIR`、`MK_PROFILE_MAX_STEPS`、`MK_PROFILE_WINDOW_ID`。关闭时按快照恢复；未设置过的变量在关闭时删除。

窗口写入 [profile_usage.md](profile_usage.zh.md) 列出的那七个变量。只有两点只在这里看得到：`PROFILE_FILTER_LEVEL` 是 `setdefault` 为 `0`，启动前已设置时保留原值；`MK_PROFILE_WINDOW_ID` 为 `<pid>:<profile_id>`，每次 start 唯一。

capture 目录优先取 `manager.torch_profiler.prof_if.prof_path`；缺失时取 `torch_profiler_output_dir` 下最新的 `*_<pid>_*_ascend_pt`；再缺失时用 `<root>/bladert_<pid>_<window_token>`，保证同 PID 的不同窗口不复用目录。

开窗后写 `bladert_status.json` 的 `running` 状态，并记录实际写入的环境变量与输出目录。

### 2.3 运行期采集

BladeRT 在每次 launch 时重新读取环境变量，包括已缓存静态图的回放。采集开关编入产物，不需要单独的 profile 构建。

| 变量 | 读取与作用 |
| --- | --- |
| `ENABLE_PROFILE` | host 时间线总开关，同时决定是否走 profile 导出 |
| `ENABLE_PROFILE_AICORE` | AICore tile 采集；要求总开关同时打开 |
| `PROFILE_FILTER_LEVEL` | `0..5`，越界夹紧；限制 host 事件深度，并在动态路径 `> 0` 时启用 AICPU 泳道 |
| `MEGA_PROFILE_OUTPUT_DIR` | device / host 导出根，默认 `mega_profile/` |
| `MEGA_PROFILE_HOST_OUTPUT_DIR` | host 文件目录，默认 `<根>/host/worker_<pid>` |
| `MK_PROFILE_MAX_STEPS` | 每图 AICore 静态 launch 采集上限；显式 `0` 为不限；非法值关闭该窗口的 device profiling 并打印一次错误 |
| `MK_PROFILE_WINDOW_ID` | 窗口标识；变化时清空各图的已用步数 |

`SCHEDULING_MODE` 在导入 `bladert.graph.compile.scheduling` 时读取一次，之后修改环境变量不生效。默认 `static`。

静态路径与动态路径的采集差异：

- 静态路径记录 host 事件和 AICore tile，不产生 AICPU 调度事件。`ENABLE_PROFILE` 与 `ENABLE_PROFILE_AICORE` 同时打开时才设置 `MEGA_PROFILE_AICORE`。
- 动态路径在总开关打开时设置 `MEGA_PROFILE_HOST_EXPORT`；`PROFILE_FILTER_LEVEL > 0` 时再设置 `MEGA_PROFILE_AICPU`；AICore 开关再控制 `MEGA_PROFILE_AICORE`。
- host 事件按 `PROFILE_FILTER_LEVEL` 过滤；默认 0 保留 level 0 区间，例如 `aclrtLaunchStatic`。旧 trace 里这个区间仍可能叫 `aclrtLaunchMegaStatic`；`host_to_json.py` 把两个名字都当作 level 0。

静态图的采集模式在准备阶段写入设备映像：`AicCtx.profileFlags`、`launchArgs.flags`、`launchArgs.profileGeometry`、`profileMetrics` 和 `profileSyncBlob` 都随采集开关变化。开关变化后，`prepareStaticLaunchState` 会让该 `graphId` 在下一次 `Session::run` 时释放并重建静态映像；不重新 capture DAG。开窗后的第一次 profiled forward 和关窗后的下一次 forward 会包含这份准备时间。`CaptureKernel` / `Counters` 相位遇到需要重建时返回 `ACL_ERROR_INVALID_PARAM`；服务回放使用 `Execute`，不在捕获期切换开关。

target、verify、short verify、nextn 各自有 `graphId`，共用进程环境变量和 host buffer，但各自维护静态状态。nextn 在最后一个 PP stage 的同一进程里执行，不需要额外的环境变量或 PID。

host buffer：

- 上限见 [profile_usage.md](profile_usage.zh.md) 里的 `MK_HOST_PROFILE_MAX_MB` 一行。
- 按 17 MiB 左右的 chunk 动态增长；达到上限后停止 host/device MK 采集，打印一次 warning，并写 `bladert_export_errors.jsonl`。
- 非法 MB、`0` 和解析溢出回退默认值；超过硬上限夹紧并告警。
- 正常情况下由 `atexit` flush；输出路径变化或从开到关的下一次 `host_prof_configure()` 也会 flush。

graph 元数据：

- target 和 draft 在每次建图后调用 `record_graph`，按 `(role, graph_id)` 只保留最近一次构建；每进程最多 64 个 graph。
- 记录包含 graph_id、role、device/rank、shape、建图时间、op_count 和算子名。
- graph registry 在建图路径不写文件；窗口关闭时 `flush_graph_registry` 把本进程记录写到本次 capture 的 `bladert/`，生成 `graph_registry_<pid>.jsonl` 与 `graph_ops_*.txt`。
- 兼容 DAG 仍由 rank 0 在捕获期写 `dag_nodes_target.txt` / `dag_nodes_draft.txt`；stop 时由 `graph_registry.profile_dir()` 解析来源（`MK_PROFILE_DIR` → `operator_home()/tools/profile` → `<cwd>/tools/profile`）并拷入 `bladert/`，供旧工具使用。

### 2.4 关窗

`close_window(result, manager, stage)` 在 `_stop_profile` 成功后执行。`profile_in_progress` 已为假时按顺序做：

依次 flush host buffer、拷贝兼容 DAG 文件、写出 graph registry、把本进程原始数据转成 `bladert/bladert_trace_view[_<stage>].json.gz`、写 `bladert_status.json`、恢复环境快照——顺序与 [profile_usage.md](profile_usage.zh.md) 一致。实际调用是 `_bladert.dump_host_profile()`（此时 `MEGA_PROFILE_HOST_OUTPUT_DIR` 仍指向窗口目录）和 `bladert.graph.profiling.convert_profile_dir`。

`stage` 来自 `_stop_profile` 的参数，用于区分 prefill / decode 的阶段边界；没有 stage 时文件名不带后缀。转换失败只记录日志并保留原始文件，不改变 HTTP stop 的成功返回。

`profile_by_stage=true` 时 SGLang 在每个阶段边界执行 stop/start；跟随窗口按同样边界关闭再打开，每个阶段各写一份带 stage 的 trace。`start_step` 只在 `_start_profile` 真正被调用时开窗；`num_steps` 到点调用 `_stop_profile`，同样被钩子覆盖。

### 2.5 输出与状态

目录结构与 `bladert_status.json` 的字段语义见 [profile_usage.md](profile_usage.zh.md)；trace 落在 `bladert/bladert_trace_view[_<stage>].json.gz`。只有两点只在这里：状态文件用临时文件加 `os.replace` 原子写出，失败只告警；它带一个 `schema_version` 字段，当前为 `1`。

### 2.6 trace 转换与时间对齐

`convert_profile_dir(dump_dir, trace_path)` 在 stop 钩子里同步执行：

- 从 `host/` 下读取 `raw_host_profile*.data`，从 device 侧读取每次采集 launch 输出的 AICore / AICPU 文件。
- 通过 `bladert` 同级的 `tools/profile` 加载 `to_json.py` 与 `host_to_json.py`；找不到时抛 `ImportError`，stop 只记日志并保留原始文件。
- device 事件按 metadata 文件名派生 `capture_id`，`host_to_json.py` 按 `graph_id + capture 出现次序` 配对 host 同步完成点与 device capture。
- 每个设备时钟取所有候选 `host_wait_end - device_capture_last_event_end` 的最小值作为固定偏移；host 唤醒延迟和未采集的设备尾部只会让候选偏大。
- 同一 graph 的 host wait 数与 device capture 数不一致时，该图不参与偏移估计，并输出 `NOT aligned`；没有任何可用配对时保留原时间，不回退到 latest-launch 算法。
- 中间 JSON 写出后删除，只保留 gzip trace 和原始 `.data` / metadata。gzip 使用 level 3，兼顾体积和转换时间。

算子名优先取本次 capture 的 `static_ops_*.txt`；缺失时再用 `dag_nodes_*.txt` 解析，target 与 draft 通过事件里的 `graph_id` 区分。转换只处理本进程目录，不合并各 rank。

## 3. 启动前环境变量（C0）

`MK_PROFILE_FOLLOW_SGLANG=0` 或 `SGLANG_PROFILE_V2` 为真时，插件不注册钩子。采集完全由进程启动前的环境变量决定：

这四个变量就是 [profile_usage.md](profile_usage.zh.md) 里独立 workload 导出的那组。

每个执行 `Session.run` 的 scheduler 进程自行读取环境变量，包括非 IO 的 TP/CP/PP rank。target 与 nextn 在最后一个 PP stage 共用同一进程。输出分两棵：

- AICore / AICPU：`$MEGA_PROFILE_OUTPUT_DIR/device_<id>/worker_<pid>/{metadata,raw/...}`
- host：`$MEGA_PROFILE_HOST_OUTPUT_DIR`，未设置时为 `<根>/host/worker_<pid>/raw_host_profile_<pid>.data`

多个 rank 可以共用根目录，host 文件名里已有 PID。停止采集需要重启进程或改用跟随模式。离线转换使用 megakernel 的 `mega_profile.sh --platform A5 --dump-dir <dir> --run-id <id>`；服务进程不调用该脚本。

## 4. 错误分层与严格模式

profile 自身错误和服务错误分开处理；默认的「只记录」行为、`MK_PROFILE_STRICT=1` 与 `bladert_export_errors.jsonl` 见 [profile_usage.md](profile_usage.zh.md)。只在这里的是：

- host dump 返回 `0` / `-1`。Python stop 读取 device 错误标记和 host 状态，据此写 `partial` 或 `failed`。
- 转换失败、host flush 失败、原始来源缺失都不会让 HTTP stop 失败；状态文件和日志记录原因，原始文件保留。

## 5. 生命周期与约束

- 环境变量的写入必须在 scheduler 控制线程、两次 launch 之间完成；服务在该线程上处理 `ProfileReq` 和 forward。其他线程同时 launch 时不属于支持范围。
- 静态图在开关变化后的下一次 `Execute` 上重建映像；捕获相位 `CaptureKernel` / `Counters` 不重建。
- host profile 不安装 `SIGINT` / `SIGTERM` 处理函数，只在正常 stop 和 `atexit` flush；异常信号终止可能丢失尚未写出的 host buffer。
- `SGLANG_PROFILE_V2` 不跟随。`ProfileReq` 不增加 `mk_filter_level` / `mk_aicore` 字段，也不使用 `activities: ["MK"]`；MK 的开关由插件根据 SGLang v1 窗口自动写入。
- trace 转换在 stop 内同步完成，不启动后台任务。多 rank 的 trace 不合并；每个 rank 只转换自己的目录。

## 6. Python 日志

- `sgl_npu_mega` 与 `bladert` 使用 `logging.getLogger(__name__)`，不调用 `basicConfig`，不加自己的 handler，不修改根级别。记录冒泡到 SGLang 的根 handler。
- `bladert.init_logging` 保持不被 import 调用。
- 本仓新增日志消息带 `[sgl_npu_mega]` 前缀；BladeRT 侧使用 `[blade]`。已有的 `Ascend MK dispatch=` 保持原文。
- `prepare_target` / `prepare_nextn` 在异常离开插件前调用 `logger.exception`，原始 traceback 留在 SGLang 日志里；宿主仍把异常收成 `类型: 消息`，不把 traceback 放进 gather 字符串。
- 需要按 logger 名过滤时，使用已有的 `SGLANG_LOGGING_CONFIG_PATH`，由操作员在 JSON 里提供 formatter，并自行保留 `DP/TP PID` 前缀。插件不新增 handler 注册接口，也不钩 `configure_logger` 改根 formatter。

## 7. C++ 日志

- 内层返回错误码；跨进 Python 的 pybind 抛 `std::runtime_error`。不在 runtime 里注册 Python 日志回调。
- `PK_ERR` 总是写 `G_LOGFP` 或 stderr。`PK_INFO` / `PK_DEBUG` 只在 Debug 构建存在，Release 为空宏；`--log-level` 和 `SGLANG_JIT_LOG_LEVEL` 不映射进 C++。
- `MK_LOG_PATH` 按进程 PID 拆文件：
  - 文件路径在扩展名前插入 `.<pid>`，例如 `/tmp/mega.log` → `/tmp/mega.<pid>.log`；
  - 已以 `.<pid>` 结尾时原样使用；
  - 目录路径写成 `<目录>/mega_pk_<pid>.log`。
- 打开模式为追加，只在 `G_LOGFP` 为空时打开一次；不再 `freopen(stdout)`，sglang 的标准输出留在原处。
- AICPU preload 不读 `MK_LOG_PATH`，继续写 `/var/log/npu/slog/debug/mega_pk_log.log`；多个 AICPU 进程仍共用该文件。
- `PK_ERR` 文本不写入 Prometheus、OpenTelemetry、forward-pass ZMQ、request JSON 或 profile 原始文件。
