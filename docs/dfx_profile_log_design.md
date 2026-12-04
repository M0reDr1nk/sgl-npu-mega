# DFX：profile 与日志对接

本文是 sglang、sgl-npu-mega、megakernel 三仓的 DFX 设计。它描述当前代码已经成立的路径，以及本期要做的改动。编号待定项都已拍板。异常分层仍以 `docs/architecture.md` 的「日志与异常」为准；预检失败本期只做到本文 D8-B，不把 traceback 放进 gather 字符串。`docs/megakernel_oss接入适配.md` 仍写 `blockrt` 在 import 时调用 `init_logging`，那份接入记录不随本文改写，以 `blade/__init__.py` 的现状为准。

代码位置相对各仓根目录。对照的代码是 sglang `sgl_mega_npu_dev`、megakernel `oss-sgl-npu-mega`、sgl-npu-mega `develop`。本文所在分支是 `docs/dfx-profile-log-design`。

## 结论

第一期不改 sglang。

- profile 仍由 megakernel 在每次 launch 读取的环境变量控制。本期用 C1：插件钩住现有 `/start_profile` 和 `/stop_profile`，在 scheduler 进程里写这些变量。sglang 源码不改。
- `MK_PROFILE_FOLLOW_SGLANG` 未设置时默认跟随。显式 `0` / `off` / `false` / `no` 关闭跟随，这时行为回到启动前环境变量，curl 只驱动 torch / torch_npu。
- Python 日志继续 `logging.getLogger(__name__)` 冒泡到 sglang 根 logger。不新增日志订阅 API，不把 C++ 日志回调进 Python。

## 三仓边界

| 仓 | 拥有 | 不拥有 |
| --- | --- | --- |
| sglang | HTTP `/start_profile`、`/stop_profile`，`ProfileReq`，scheduler 内的 torch / torch_npu profiler，根 logger 的格式和级别 | megakernel 的环境变量名、tile 文件布局、`PK_*` 宏 |
| sgl-npu-mega | 插件注册、GLM spec、把一次服务请求接到 blade runtime。DFX 第一期的 Python 侧行为：预检失败先记日志再抛、文档化的启动开关 | 改 `ProfileReq`，改 `configure_logger`，在 C++ 里解释 sglang 的活动名 |
| megakernel | `ENABLE_PROFILE` 的读取、host / AICore / AICPU 采集、文件导出、`mkDumpHostProfile`、`PK_ERR` 和 `MK_LOG_PATH` | 解析 HTTP body，安装 logging handler，知道 `ProfileReq` |

依赖方向保持现在的样子：sglang 调用插件，插件调用 blade。megakernel 不 import sglang，sgl-npu-mega 不把 sglang 的 profiler 管理器复制进来。

## 现状

### profile 是两条互不相连的路径

sglang 没有「启动即 profile」的服务参数。采集由管理请求打开。

1. `POST /start_profile` 的 body 是 `ProfileReq`（`sglang/python/sglang/srt/entrypoints/http_server.py` 的 `start_profile_async`）。字段 `activities` 的注释是 `CPU`、`GPU`、`MEM`、`RPD`。全库没有 `MK`、`mk_filter_level`、`mk_aicore`、`ENABLE_PROFILE`。
2. tokenizer 在 `TokenizerControlMixin.start_profile` 里补 `with_stack`、`record_shapes`、`profile_id`，再经 `profile_communicator` 送出。DataParallelController 对 `ProfileReq` 走 `send_to_all_workers`：每个 DP worker 的 ZMQ 套接字一份。套接字只绑在 scheduler IO rank 上，条件是 `pp_rank == 0` 且 `attn_tp_rank == 0` 且 `attn_cp_rank == 0`（`is_scheduler_io_rank`）。该 rank 再把控制请求广播到同组的 TP/CP rank，PP 继续转发。因此每个 scheduler 进程都会执行 `_profile`，但回复只来自 IO rank：非 IO rank 的 `SenderWrapper` 套接字是 `None`，`send_output` 直接返回。
3. scheduler 把 `ProfileReq` 交给 `SchedulerProfilerManager._profile`。立即采集时调用 `_start_profile`。NPU 上它启动 `torch.profiler`，活动 `GPU` 被 `NPUTraceHandler.apply_patches` 换成 `torch_npu` 的 NPU activity，并带 `ProfilerLevel.Level1` 的 experimental config。这条 trace 里 megakernel 是一次融合 launch。`activities` 省略时，`_init_profile` 把它补成 `["CPU", "GPU"]`。
4. `_execute_profile` 只检查回复列表的第一份 `success`。非 IO rank 的失败根本不在这个列表里，合并 `results` 也看不到它们。HTTP 200 只说明 `await start_profile` 没有抛；`_execute_profile` 在第一份 `success` 为假时抛 `RuntimeError`，路由函数里的 `Response(200)` 不会执行。

megakernel 的采集编进产物，不需要单独的 profile 构建。每次 `aclrtLaunchMega` / `aclrtLaunchStatic` 都走 `runtimeProfileOptions()`（`blade/runtime/src/host/pk_launch.cpp`），内部 `host_prof_configure()` 重新 `getenv`：

| 变量 | 作用 |
| --- | --- |
| `ENABLE_PROFILE` | `on` / `true` / `yes` / `1` 打开 host 时间线，也是总开关 |
| `ENABLE_PROFILE_AICORE` | AICore tile。依赖总开关 |
| `PROFILE_FILTER_LEVEL` | `0..5`，越界会被夹紧。同时限制 host 事件深度（`HOST_PROF_*_L` 要求 `LEVEL <= filter`）和动态路径是否置 `MEGA_PROFILE_AICPU`（仅 `filter > 0`）。未设置时按 0：保留 level 0 的 host 事件，不记 AICPU。静态路径在任何 filter 下都没有 AICPU 调度事件 |
| `MEGA_PROFILE_OUTPUT_DIR` | 导出根，默认 `mega_profile/` |
| `MEGA_PROFILE_HOST_OUTPUT_DIR` | host 文件目录，默认 `<根>/host/worker_<pid>` |

动态 launch 在总开关打开时置 `MEGA_PROFILE_HOST_EXPORT`；filter 大于 0 再加 `MEGA_PROFILE_AICPU`；AICore 开关再加 `MEGA_PROFILE_AICORE`。`SCHEDULING_MODE` 默认 `static`，且在 `blade/graph/compile/scheduling.py` 导入时读一次，之后改环境变量无效。静态路径只在总开关和 AICore 开关都打开时记录 AICore，没有 AICPU 调度事件。host 阶段跟着总开关，并且还要过 filter：默认 0 只留下 `PROF_LEVEL_0` 的区间，例如 `aclrtLaunchMegaStatic`。

导出在 host。动态 AICPU 把事件拷回 host，不写设备上的 `/var/log/npu/slog/debug/raw_profile_*.data`。那段设备文件只留在 `MEGA_PROFILE_HOST_EXPORT` 未置位的旧路径（`aicpu_scheduler.cpp` 的 `exportSchedulerProfile`）。host buffer 在正常进程退出（`atexit`）、输出路径变化，以及从开到关的下一次 `host_prof_configure()` 时写出。信号处理函数不写文件。`mkDumpHostProfile()` 是显式 flush，带默认可见性。`ascendmk_rt.dump_host_profile` 转调它。

`pk_launch.cpp` 的注释写明这些变量应由 sglang 的 start/stop 在图 warmup 之后修改。当前 sglang 没有这个写入者。仓库里唯一在运行中改这组变量的是 `sgl_npu_mega/models/glm52/vllm_debug.py` 的 `profile_target`，它包住一次 vLLM forward，不属于 sglang 的 HTTP 路径。

`glm5_2.py` 的 `MK_PROFILE_DIR` 在 capture 时仍写兼容用的 `dag_nodes_*.txt`。graph registry 不再在建图时落盘：`record_graph` 只在进程内保留每个 `(target|draft, graph_id)` 的最近一次构建，最多 64 个 graph；stop 时 `flush_graph_registry` 把记录一次性写到本次 capture 的 `bladert/`。失败不抛。它不打开 profiler。

`megakernel/skills/SKILL.md` 和 `megakernel/tools/profile/README.md` 描述的 `activities: ["MK"]`、`profile_<id>/mk/`、stop 时自动转 trace，要求 sglang profiling manager 与 SDK 一起改。本工作区的 sglang 没有这段实现。`SGLANG_PROFILE_V2` 不是「两个 manual 方法一调用就抛、HTTP 完全不可用」这么简单。`manual_start` / `manual_stop` 确实抛 `NotImplementedError`，但 HTTP start 先进入 `_init_profile` → `ProfileManager.configure`。`configure` 要求 `start_step is None`、`profile_by_stage` 为真、`merge_profiles` 为假。因此：

- 不带 `profile_by_stage` 的立即采集，以及带 `start_step` 的请求，在 scheduler 里 `AssertionError`。这个异常出在 `_start_profile` 之前。
- `profile_by_stage=true` 的 start 会从 `configure` 成功返回，之后由 `step()` 调用 `_do_start` / `_do_stop`，不经过 `_start_profile`。
- HTTP `/stop_profile` 会调用 `manual_stop` 并抛 `NotImplementedError`。scheduler 主循环把未接住的异常记日志后向父进程发 `SIGQUIT`。

静态开关变化会重建静态状态。`prepareStaticLaunchState` 在 `state.profileFlags != profileFlags` 时释放并重新 prepare。`releaseStaticState` 若 `launched` 会先 `aclrtSynchronizeEvent(state.done)`。捕获阶段（`Counters`、`CaptureKernel`）若发现状态需要重建，返回 `ACL_ERROR_INVALID_PARAM`。开关只能在 warmup 完成之后、两次 launch 之间改变。

draft 不是单独的进程。投机开启时，`EAGLEWorker` 在目标模型最后一个 PP stage 的 scheduler 里构造 `TpModelWorker(..., is_draft_worker=True)`，`install_megakernels` 再跑一次并选 `NEXTN`。target 与 nextn 共用该进程的环境变量、PID 和 host profile buffer，对应两份 `staticStates`。一次标志变化会在各自下一次 launch 上各重建一次。

host 单测在 `megakernel/tests/profiling/host/`，不依赖设备。`ci/run_profile.sh` 和 `tests/performance/README.md` 已改为 host 的 `MEGA_PROFILE_OUTPUT_DIR` 与 `mega_profile.sh --dump-dir`，不再走设备侧 `/tmp` 和 `msnpureport`。本文不把「设备上跑通」写成已验证事实。

`host_prof_init` 不接管 `SIGINT` / `SIGTERM`，只在正常进程退出时通过 `atexit` flush。服务关窗必须显式调用 `dump_host_profile`；异常信号退出可能丢失尚未 flush 的 host buffer，这是为避免信号上下文文件 IO 死锁而接受的边界。

### 日志没有订阅接口

sglang 用标准库 `logging`。`configure_logger`（`sglang/srt/utils/log_utils.py`）在设置了 `SGLANG_LOGGING_CONFIG_PATH` 时 `dictConfig` 后返回；否则 `logging.basicConfig(..., force=True)`。默认格式是 `[时间 前缀] message`，没有 logger 名和级别。`force=True` 清掉根 logger 上已有的 handler。

scheduler 进程里先 `load_plugins()`，再 `configure_logger`（`scheduler.py` 的 `run_scheduler_process` → `configure_scheduler_process`）。插件 `register()` 期间挂上的 root handler 会被 `basicConfig` 清掉。

`HookRegistry`（`sglang/srt/plugins/hook_registry.py`）可以在 `load_plugins()` 末尾包装任意函数。这是函数钩子，不是日志总线。`sgl_npu_mega.plugin.register` 今天只注册 GLM spec。`POST /configure_logging` 只改根级别和 request log 开关，不安装 handler，也不进入 C++。

`sgl_npu_mega` 与 `blade` 的 `logging.getLogger(__name__)` 默认 propagate。scheduler 进程里这些记录走 sglang 的根 handler。request log 和 scheduler status 把 `propagate` 设为 false，根 handler 收不到。

`blade.init_logging` 仍会 `basicConfig(level=DEBUG)`，但 `blade/__init__.py` 的 import 不调用它。保持这样。

C++ 与这套 logger 不相连：

- `PK_INFO` / `PK_DEBUG` 仅在 `DEBUG_ENABLE`（Debug 构建）下存在。Release 宏是空的。
- `PK_ERR` 总是写 `G_LOGFP` 或 `stderr`。
- `pk_logger_init()` 把 `MK_LOG_PATH` 拆成每个 PID 一个文件，以追加方式打开，不调用 `freopen`。sglang 的 stdout 留在原来的地方。AICPU preload 仍用 `pk_logger_init_with_path` 写固定的 `mega_pk_log.log`。
- AICPU preload 不读 `MK_LOG_PATH`，固定打开 `/var/log/npu/slog/debug/mega_pk_log.log`。
- pybind 把失败转成 `RuntimeError`。没有 log callback。`--log-level` 和 `SGLANG_JIT_LOG_LEVEL` 都不影响 `PK_*`。

预检失败的 traceback 在 sglang 侧被丢掉：`install_megakernels` 把异常收成 `类型: 消息`，再 `all_gather_object`。`prepare_target` / `prepare_nextn` 自身没有先写 `logger.exception`。

## 关闭跟随时的启动前环境变量

`MK_PROFILE_FOLLOW_SGLANG=0` 时不在请求路径上写 `os.environ`。采集只由进程启动前的环境变量决定。

操作约定：

```bash
export ENABLE_PROFILE=ON
export ENABLE_PROFILE_AICORE=ON
# 静态服务保持默认 0；只有动态调度确实需要 AICPU 泳道时才设更高级别
export PROFILE_FILTER_LEVEL=0
export MEGA_PROFILE_OUTPUT_DIR=/path/to/mega_profile
```

然后启动 sglang。每个会执行 `Session.run` 的 scheduler 进程自己 `getenv`，包括非 IO 的 TP/CP/PP rank。nextn 跑在最后一个 PP stage 的同一进程里，不需要再设一份环境变量。两棵输出树不要写成一个：

- AICore / AICPU：`$MEGA_PROFILE_OUTPUT_DIR/device_<id>/worker_<pid>/{metadata,raw/...}`
- host 时间线：`$MEGA_PROFILE_HOST_OUTPUT_DIR`，未设置时是 `<根>/host/worker_<pid>/raw_host_profile_<pid>.data`，没有 `device_<id>` 这一层

多 rank 可以共用一个根目录。host 文件名里已有 PID。不要把多个 rank 指到同一个文件。

采集结束后正常进程退出会走 `atexit` 的 host dump；跟随窗口在 stop 已显式 flush。信号处理函数不写 host 文件。设备侧 AICore / AICPU 原始数据在每次打开了 profile 的 launch 结束时写出。离线转换：

```bash
bash tools/profile/mega_profile.sh --platform A5 --dump-dir "$MEGA_PROFILE_OUTPUT_DIR" --run-id <id>
```

脚本属于 megakernel 仓，由人在服务外执行。服务进程不调用它。

跟随关闭时，sglang `/start_profile` 只产生 torch_npu trace。需要 megakernel 材料时，启动前打开环境变量。两份文件的时间范围不必对齐。跟随打开时，同一次 curl 同时打开 megakernel，规则见 C1。

`MK_PROFILE_DIR` 下的兼容 DAG 保持 capture 期写、失败不抛。graph registry 改为进程内存记录，`/stop_profile` 时由 `flush_graph_registry` 写入本次 capture 的 `bladert/`，不再从 `MK_PROFILE_DIR` 拷。这样 profile 关闭时建图路径没有文件 IO，窗口开始前已建的图也能被记录。

本期不改 `ENABLE_PROFILE*` 的判定语义。C1 在 sgl-npu-mega 里增加跟随模块，只在 curl 窗口内写这些变量。megakernel 同时改三处旁路：D1-C 取消信号处理里的文件 IO，D7-B 停止 `freopen(stdout)`，D2-B 增加 `dump_host_profile`。D5 已定：C1 的 stop 在进程内转出 trace。D9 已定：`ci/run_profile.sh` 使用 `--dump-dir`。

已知代价：

- 跟随关闭时，开关在进程启动时确定。要停采集需要重启，或把 `MK_PROFILE_FOLLOW_SGLANG` 留成默认跟随。
- `host_prof_init` 不安装信号处理函数，只有 `atexit` 仍在进程正常退出时 dump。stop 恢复环境变量之后没有遗留的信号 hook；信号终止可能丢失尚未显式 flush 的 host 数据。
- 静态图在进程内中途改变 `ENABLE_PROFILE` 会重建。C1 的 curl 会在开窗后的第一拍和关窗后的第一拍付这份准备。跟随关闭时不在进程内改变量，不发生这次重建。
- filter 默认 0。只设 `ENABLE_PROFILE` 时有 level 0 的 host 区间，没有 AICPU 事件，也没有更细的 host 阶段。静态服务在任何 filter 下都没有 AICPU 调度事件。动态路径要把 `PROFILE_FILTER_LEVEL` 设到大于 0 才有 AICPU。操作约定里的 `3` 是为动态路径准备的；静态服务设了它，只是让更深的 host 事件通过过滤。

## curl 可选项

需求是：继续用 sglang 现有的 curl 开关，让它同时控制 megakernel。本期实施 C1。C2 不实施。

### 本版 SGLang 的 admin 鉴权

这版 SGLang 的 `utils/auth_levels.json` 把 `/start_profile`、`/stop_profile` 标为
`admin_force`。服务未带 `--admin-api-key` 时，两接口直接返回 403；只配 `api_key`
也解不开，必须用 admin key。启动和 curl 都要带：

```bash
./serve.sh start mega_spec_fused_draft --admin-api-key "$KEY"
curl -sf -X POST http://127.0.0.1:18333/start_profile \
  -H 'Content-Type: application/json' -H "Authorization: Bearer $KEY" \
  -d '{"activities":["CPU","GPU"]}'
curl -sf -X POST http://127.0.0.1:18333/stop_profile \
  -H 'Content-Type: application/json' -H "Authorization: Bearer $KEY" -d '{}'
```

只设置 admin key 时，普通推理接口仍按 `normal` 级别放行，不需要额外鉴权。没带 key
的现象是 `curl` 退出码 22、服务日志出现 `POST /start_profile 403 Forbidden`，
这是鉴权失败，不是 MK 采集失败。

C0 不在进程内写这些变量。C1 与 C2 的写入必须发生在执行 `Session.run` 的 scheduler 线程上，并且落在上一次 launch 返回之后、下一次 launch 之前。tokenizer 进程或其他线程里改 `os.environ` 看不见，而且 POSIX `setenv` 与 `getenv` 不能并发：`HOST_PROF_INIT` 在 `g_mutex` 之外就 `getenv`，`staticProfileFlags` 在锁内再读一次。锁盖不住 Python 侧的写入。服务循环今天在同一线程上处理 `ProfileReq` 和 forward，这个间隔成立。有别的线程同时 launch 时，这次更新是未定义行为，不能写成「下一次 launch 一定读到」。

`runtimeProfileOptions()` 在每次 launch 重新读取。服务回放走 `Session::run` → `aclrtLaunchStatic`，相位是 `Execute`，每次 forward 都会进来。从开到关时，host buffer 要等下一次 `host_prof_configure()` 才 dump；stop 当次要拿到 host 文件，必须再调 `mkDumpHostProfile()`。target、verify、short verify、nextn 各自有 `graphId`，共用进程环境和 host buffer。标志变化不会在 curl 当时把它们一起重建，而是每份已准备的静态状态在自己下一次 `Execute` 上重建。

### 改开关为什么会重建静态状态

重建的不是 blade 的 Session 计划，也不是 Python 再 capture 一次 DAG。算子表、调度和 queue 还是原来的。倒掉再准备的是 `staticStates[context, graphId]` 里那份设备映像。

`prepareStaticLaunchState` 把 `state.profileFlags != profileFlags` 算进 `changed`。revision 已经是 1、图内容也没变，只要这个标志变了，仍然 `releaseStaticState` 再 `prepareStaticRevision`。`releaseStaticState` 先等该图上一次的 `done` 事件，再卸载 kernel、释放设备缓冲。

标志必须进这幅映像，是因为准备阶段就把采集模式写死了：

- `AicCtx.profileFlags` 随 context 上传到设备。
- `launchArgs.flags` 带上 `MEGA_PROFILE_AICORE`。`RunStaticKernel` 靠它选择 `RunStaticDiagnosticLoop` 或普通的 `SelectStaticTaskLoop`。
- `launchArgs.profileGeometry` 带上 metric 的 capacity 和 stride。关闭时这份几何是空的。
- `prepareMetrics` 只在 AICore 采集或 tile 采样时分配 `profileMetrics`，并把它填进 `ctx->profSts`。关闭时这个指针是空的。
- `profileSyncBlob` 只在 `MEGA_PROFILE_AICORE` 置位时保留。

Execute 回放直接用这份已经上传的参数。只改环境变量、不重新准备，kernel 要么仍走无采集循环，要么带着空的 metrics 指针进入采集循环。所以运行时用整份修订重建，而不是在回放路径上改一个比特。

这次重建发生在该 `graphId` 的下一次 `Session::run` 里面。curl 本身不 launch。同一个窗口里，第一次 profiled forward 含这份准备时间，不能当成稳态耗时。之后标志不变就命中修订缓存，不再准备。stop 之后，下一拍不采集的 forward 再付一次，把映像换回无采集版本。当前还没用到的 shape，要等那个 shape 下一次被跑到才重建。

`CaptureKernel` / `Counters` 相位在发现需要重建时返回 `ACL_ERROR_INVALID_PARAM`，因为已经录进 ACL 图的 kernel 拿着旧地址。服务回放用的是 `Execute`，不是这两个相位。C1 的普通 curl 走 `Execute`，会重建，不会因为「正在回放」直接返回这个错误。warmup 还在 `CaptureKernel` 里时不要切开关。

### C0 启动前环境变量

就是上一节的开关方式。sglang 改动 0。没有运行中的 curl 窗口。不改 `ENABLE_PROFILE*` 的判定。第一期若只走 C0，仍会改 megakernel 的 D1-C、D7-B。D5 的进程内转换属于 C1 的 stop，不在 C0 里。这几处都不是「megakernel 改动 0」。sgl-npu-mega 第一期还有 D8-B 和日志前缀，与开关无关。

### C1 插件钩住现有 `/start_profile`

不改 sglang 源码。`plugin.register` 在 `load_plugins()` 应用钩子之前执行，每个 scheduler 进程都会再走一遍，钩子打在真正 `Session.run` 的进程上。nextn 就在最后一个 PP stage 的这个进程里，不用再写一份环境变量。

默认跟随。`MK_PROFILE_FOLLOW_SGLANG` 未设置，或值为 `1` / `on` / `true` / `yes` 时注册钩子。`0` / `off` / `false` / `no` 不注册。其他值打错误日志并且不注册。

`SGLANG_PROFILE_V2` 暂时不跟随，已定。这个变量默认 `false`，默认 curl 走 `_start_profile` / `_stop_profile`。它为真时不注册这两个钩子，也不钩 `_do_start` / `_do_stop`，打一条错误后返回，进程照常启动。V2 的立即采集在 `_init_profile` → `configure` 里 `AssertionError`，`profile_by_stage=true` 则走 `_do_start`，都不会进入 `_start_profile`。AFTER 钩子在原函数抛异常时不会执行。这条路径的 curl 只产 torch trace，megakernel 保持启动时的环境变量。

钩子：

- `sglang.srt.managers.scheduler_components.profiler_manager.SchedulerProfilerManager._start_profile`，`AFTER`
- 同文件的 `_stop_profile`，`AFTER`

注册时解析这两个属性。解析失败打错误日志，不阻止进程启动。`apply_hooks` 自己失败也只打日志。启动日志里要有一行「跟随已装上」或「跟随没装上」，不能等到 curl 才知道。

进程里第一次注册时做快照，记录下面这些变量当时是未设置还是某个具体值。快照之后不要再把 `getenv` 的结果叫做启动值。

- `ENABLE_PROFILE`
- `ENABLE_PROFILE_AICORE`
- `PROFILE_FILTER_LEVEL`
- `MEGA_PROFILE_OUTPUT_DIR`
- `MEGA_PROFILE_HOST_OUTPUT_DIR`

`set_env.sh` 把前两个导出为 `OFF`。这是已设置。跟随窗口不沿用这个 `OFF`，否则静态调度只有 level 0 的 host 区间，没有 tile。`staticProfileFlags` 要两个开关同时为真才返回 `MEGA_PROFILE_AICORE`。

打开条件已定。全部满足才写：

1. `_start_profile` 返回的 `success` 为真。
2. 返回之后 `profile_in_progress` 为真。省略 `activities` 时 sglang 补成 `["CPU", "GPU"]`。NPU 进程在导入 `profiler_manager` 时已经把 `ProfilerActivity.CUDA` 换成 `torch_npu.profiler.ProfilerActivity.NPU`，`CPU` 也换成 torch_npu 的 CPU，所以这两个名字进入 `torch.profiler` 时就是 CPU+NPU，标志会置上，跟随打开。请求体里要写 `GPU`，不要写 `NPU`：in-tree 的活动表只有 `CPU` 和 `GPU`，单独的 `NPU` 认不出来，标志保持 false，跟随不开。只含 `MEM` 也会置上这个标志。活动列表里没有已识别项时函数仍返回成功，但标志保持 false，这时不打开。
3. 本进程还没有处于跟随窗口。重复的 start 不改目录。

写入：

| 变量 | 窗口内的值 |
| --- | --- |
| `ENABLE_PROFILE` | `ON` |
| `ENABLE_PROFILE_AICORE` | `ON`。覆盖启动时的 `OFF` |
| `PROFILE_FILTER_LEVEL` | 默认 `0`；显式启动值优先。静态服务不建议设 `3`，它只增加动态路径 AICPU / 更细 host 事件 |
| `MEGA_PROFILE_OUTPUT_DIR` | 本次 SGLang capture 目录 `A5-10_<pid>_<ts>_ascend_pt` 下的 `bladert`。每个 scheduler 每次开窗独占一个目录，不再有共享的 `mk/` 或 `worker_<pid>` |
| `MEGA_PROFILE_HOST_OUTPUT_DIR` | 同一 `bladert` 目录下的 `host` |
| `MK_PROFILE_MAX_STEPS` | 默认 `2`，按 `(window_id, graphId)` 分配额度，每个图各最多采 2 次 AICore 静态 launch；`0` 表示不限制 |
| `MK_PROFILE_WINDOW_ID` | 每次 start 生成唯一值，C++ 侧据此重置各图步数计数 |

上表已定。窗口内强制 `ENABLE_PROFILE=ON` 和 `ENABLE_PROFILE_AICORE=ON`；`PROFILE_FILTER_LEVEL` 默认 `0`，可被启动值覆盖。输出目录用 SGLang 每次 capture 的目录，天然按进程与窗口隔离；每个 rank 只转换自己目录下的 `device_*` 和 host 文件，避免重复转换和互相覆盖。

然后 `logger.info` 打出本进程实际写入的值。钩子内部吞掉自己的异常并记 `logger.exception`。异常若抛出去，会让这次 profile 请求失败。

关闭，`_stop_profile` 返回成功且 `profile_in_progress` 已是 false：

1. 先 `dump_host_profile()`。此时文件路径还是窗口内的路径。`host_prof_dump` 不看当前开关，缓冲区还在就会写。
2. 再把兼容 DAG 拷进 `bladert/`，调用 `flush_graph_registry` 把本进程内存中的 `graph_registry_<pid>.jsonl` 及其引用的算子表写入 `bladert/`，然后转换本进程这份原始数据，写出 `bladert/bladert_trace_view.json.gz`。`_stop_profile` 带了 `stage` 时，文件名加上这个阶段，例如 `bladert_trace_view_EXTEND.json.gz`，避免 prefill 和 decode 两次 stop 互相覆盖。转换完成后同步写 `bladert/bladert_status.json`；失败也写 `failed` 和错误原因，但不改变这次 stop 的成功返回。规则见 D5，已定。转换失败只记日志，不让这次 stop 失败，原始文件留在原地。
3. 再把本钩子写过的每个变量恢复成快照。未设置的恢复成删除。只恢复 `ENABLE_PROFILE` 会把窗口内强制打开的 AICore 留在 `ON`。
4. 再打一行已恢复，带上 trace 路径；没转出来就写明原因。

设备侧 AICore 文件在每次打开了采集的 `Execute` 结束时已经由 `exportStaticLaunchProfile` 写出，不依赖这次 flush。host 文件依赖它。stop 之后若不再有 forward，不能靠下一次 launch 的 `host_prof_configure` 来写。

`profile_by_stage` 的跟随按 D4-A，已定。prefill 和 decode 之间 sglang 会 `_stop_profile` 再 `_start_profile`，`profile_in_progress` 会掉到 false。钩子跟着关再开，跨过边界的 `graphId` 在下一次 `Execute` 上多付一轮映像重建。默认请求 `profile_by_stage` 为 false，普通 curl 只有一次打开和一次关闭。`start_step` 要等到 `_start_profile` 真正被调用才打开，不在 `_init_profile` 打开。`num_steps` 到点调用的是 `_stop_profile()`，钩子盖得住。

不在钩子里重写 sglang 的阶段状态机，也不把阶段边界上的 stop/start 合并成一次。

flush 按 D2-B，已定。不在 sgl-npu-mega 里按 soname `dlopen`。megakernel 在 `ascendmk_rt` 上增加 `dump_host_profile()`，转调已有的 `mkDumpHostProfile()`。符号在 `libpkruntime.so` 里，这个 pybind 模块已经链了它。大约十行。

D1 已定按 C：不在信号处理函数里写文件，只保留正常 stop / `atexit` flush。`kill_process_tree` 的 SIGKILL 本来也接不住；异常退出保留数据不作为本功能承诺。

修改量：

| 仓 | 范围 | 规模 |
| --- | --- | --- |
| sglang | 无 | 0 |
| sgl-npu-mega | `plugin.py` 注册；新模块做快照、开关、恢复；单测覆盖成功、失败、V2 不注册、`MEM`、重复 start、stop 恢复 AICore | 约 200 行 |
| megakernel | `rt_bind.cpp` 的 `dump_host_profile`；D1 移除信号 hook | pybind 约 10 行，信号相关代码删除 |

钩在私有方法上。sglang 重命名 `_start_profile`，或改掉「成功时 `profile_in_progress` 为真」，跟随会静默不生效。单测锁住路径字符串。curl body 不能带 `mk_filter_level`。窗口里的 AICore 固定打开，filter 固定用启动快照。HTTP 200 只说明 IO rank 那份回复成功；非 IO rank 没有回程套接字，靠每个进程自己的日志确认。

### C2 扩展 curl body

在 `ProfileReq` 增加可选字段，HTTP 层不用改：`start_profile_async` 的 body 类型已经是 `ProfileReq`。

建议字段：

- `activities` 允许 `"MK"`。现有活动保持原义。
- `mk_filter_level: Optional[int] = None`
- `mk_aicore: Optional[bool] = None`

sglang 里只做两件事：字段定义，以及在 `_start_profile` / `_stop_profile` 成功返回前调用一个默认空函数，例如 `sglang.srt.kernel_plugins.npu.profile_bridge.on_profile(req, output_dir, active)`。sgl-npu-mega 用 `HookRegistry` 的 `REPLACE` 或 `AFTER` 接这个函数，在插件里写环境变量并 flush。megakernel 环境变量名不出现在 sglang 里。

不要把 `os.environ["ENABLE_PROFILE"]` 写进 `profiler_manager.py`。那样 sglang 就拥有了 megakernel 的开关协议，边界被打破，上游合并时这段也会变成 NPU 专用逻辑。

修改量：

| 仓 | 范围 | 规模 |
| --- | --- | --- |
| sglang | `io_struct.py` 三个字段；`profiler_manager.py` 在 v1 的 `_start_profile` / `_stop_profile` 成功路径上调用空桥；`kernel_plugins/npu/profile_bridge.py` 空实现；对应单测 | 约 80 行 |
| sgl-npu-mega | 替换空桥，校验 filter `0..5`，设置目录和 flush | 约 150 行 |
| megakernel | 与 C1 相同的 `dump_host_profile` | 约 10 行 |

侵入性高于 C1 的原因不是行数，而是改了公开请求结构，并且在 sglang 的热控制路径上留了永久调用点。字段只能加、不能改变现有活动的含义。以后跟上游 sglang 合并要带上这个桥。好处是 JSON 能单独表达 MK，不必连带解释「任意 profile 都打开 tile」，也能按请求传 filter 和 AICore，而不是只继承进程环境。

C2 的空桥挂在 v1 的 `_start_profile` / `_stop_profile` 上，盖不住 V2。V2 的 `profile_by_stage` 走 `_do_start` / `_do_stop`；不带该标志的 HTTP start 在 `configure` 里 `AssertionError`。C2 不修 V2。合并 `profile_communicator` 的 `results` 也看不到非 IO rank：那些进程没有回程套接字。要让 HTTP 反映每个 TP rank，得先让非 IO rank 回复，那是另一块 sglang 改动，不计入上面的 80 行，本可选项也不做。

静态重建与 C1 相同：每个已准备的 `graphId` 在自己下一次 `Execute` 上重建映像，不是重 capture DAG。`profile_by_stage` 在每个阶段边界再来一轮。`CaptureKernel` 相位仍拒绝重建。写入线程的约束与本节开头相同。

### 可选项推荐

本期实现 C1。窗口内强制打开 AICore。接受私有方法耦合，接受 JSON 里不能单独描述 MK，接受每个 `graphId` 在下一次 `Execute` 上重建静态映像。`MK_PROFILE_FOLLOW_SGLANG=0` 时退回 C0，不注册钩子。

只有在必须用 JSON 区分 MK 和 torch profile，或必须按请求传 `mk_filter_level` / `mk_aicore` 时，才用 C2。C2 的 sglang 改动停在字段和空桥，环境变量写入留在 sgl-npu-mega。

C1 的 stop 使用 D2-B 的 `dump_host_profile`。D1 已定按 C：信号处理函数不做文件 IO，只保证正常 stop / `atexit`。C0 不需要这个 pybind。

## 日志第一期

不改 sglang。不新增 handler 注册 API。

### Python

- `sgl_npu_mega` 和 `blade` 继续 `logging.getLogger(__name__)`，不调用 `basicConfig`，不给自己的 logger 加 handler，不改根级别。
- `blade.init_logging` 保持不被 import 调用。
- 需要调用栈时用 `logger.exception`。记录会冒泡到 sglang 根 handler。
- 预检：在 `prepare_target` / `prepare_nextn` 外包一层，捕获后 `logger.exception` 再原样抛出。`install_megakernels` 仍会把异常收成字符串。日志里保留原始栈，sglang 的 `RuntimeError` 文本保持今天的样子。这是 sgl-npu-mega 的改动，大约 30 行加单测。
- 本仓日志消息带固定前缀 `[sgl_npu_mega]` 或 `[blade]`，因为 sglang 默认格式没有 `%(name)s`。不改 sglang 的格式字符串。
- 需要按 logger 名过滤时，操作员设置已有的 `SGLANG_LOGGING_CONFIG_PATH`，在 JSON 里自己写 formatter。这会替换 sglang 的默认格式和 `--log-level` 应用路径，由操作员的配置文件负责把 `DP/TP PID` 前缀加回去。代码不为此新增路径。

`configure_logger` 的 `AFTER` 钩子可以在 `basicConfig` 之后再挂 handler。第一期不用。它要么改所有 sglang 行的格式，要么再开一个文件，把 DFX 日志从服务日志里拆出去。两者都超出「进入 sglang 已经配置的日志」。

### C++

保持 `architecture.md` 的分层：内层返回错误码，`PK_ERR` 写文件或 stderr，跨进 Python 的 pybind 才抛 `std::runtime_error`。不在 runtime 里注册 Python 日志回调。

第一期对 `MK_LOG_PATH` 的修正见 D7，已定。一个 PID 一个文件，去掉 `freopen(stdout)`。AICPU 那条固定路径先不动，见 D10。

`PK_INFO` / `PK_DEBUG` 仍是编译期开关。第一期不把 `--log-level` 映射进 C++。Release 服务里能稳定看到的 C++ 文本只有 `PK_ERR`。

### 不接进日志的通道

Prometheus、OpenTelemetry、forward-pass ZMQ、request JSON、profile 原始文件各自有消费者。`PK_ERR` 文本不写入这些通道。

## 待定项

每项给出现状、候选和推荐。未推荐的候选不进入第一期。

### D1 host profile 的 SIGINT / SIGTERM

已定，按 C。`host_prof_init` 不安装信号处理函数，也不在信号上下文执行 `host_prof_dump()`。正常 `/stop_profile` 先显式 flush，正常进程退出由 `atexit` flush。异常信号终止可能丢失尚未写出的 host buffer，这是本方案接受的边界；device 数据仍在每次采集 launch 后落盘。

`host_prof.h` 不再保存或链接旧 handler，避免 `fopen/fprintf/fclose` 的 async-signal-safety 和重入死锁问题。`SIGKILL` 本来就无法接管。

| 候选 | 说明 |
| --- | --- |
| A. 保持替换 | 不做。init 之前的处理函数不再被调用，且信号中做 stdio 不安全 |
| B. 保存并调用原先的 handler | 已否决。只能修复 handler 链接，不能消除文件 IO 死锁 |
| C. profile 期间不改信号 | 已定。只保证正常 stop / atexit，接受异常退出可能丢 host buffer |

### D2 stop 时谁 flush host buffer

已定，按 B。`ascendmk_rt` 增加 `dump_host_profile()`，转调已有的 `mkDumpHostProfile()`。C1 的 stop 在恢复环境变量之前调用它，这样 curl 结束时 host 文件已经落盘，不必再等下一次 launch。

| 候选 | 说明 |
| --- | --- |
| A. 不增加 API | 不做。运行中 stop 没有当下的 host 文件 |
| B. pybind `dump_host_profile` | 已定。大约十行，模块已经链了 `libpkruntime.so` |
| C. sgl-npu-mega `ctypes` 打开 `libpkruntime.so` | 不做 |

### D3 curl 控制面

已定，按 C1。sglang 不改。JSON 字段的 C2 不实施。跟随可用 `MK_PROFILE_FOLLOW_SGLANG=0` 关掉，关掉后等价于 C0。

### D4 静态图在开关切换时重建

已定，按 A。钩子跟着 `_start_profile` / `_stop_profile` 的每一次调用。不在插件里把阶段边界合并成一次开关。

`profile_by_stage=false` 时，一次 curl 会话只有一次打开和一次关闭。`num_steps=20` 的 20 个 forward 期间标志不变，同一 `graphId` 从第二拍起命中修订缓存。多出来的准备落在开窗后该 `graphId` 的第一次 `Execute`，以及关窗后的下一次 `Execute`。

`profile_by_stage=true` 且 `num_steps=20` 时，sglang 自己做四次动作：prefill 开始打开，prefill 满 20 拍后关闭，decode 开始再打开，decode 满 20 拍后再关闭。跟随也是这两段。跨过中间边界的 `graphId` 再重建一次映像。每次关闭各转一份 trace，文件名带 `_stop_profile` 的 `stage`。捕获阶段仍然拒绝重建。

| 候选 | 说明 |
| --- | --- |
| A. 接受每个 `graphId` 在下一次 `Execute` 重建映像 | 已定。不重 capture DAG |
| B. 钩子里合并阶段，整个 HTTP 会话只开关一次 | 不做 |
| C. runtime 允许只改采集标志、不重建静态图 | 不做。超出 DFX 范围 |

### D5 trace 自动转换

已定：跟随窗口关闭时，在同一个 scheduler 进程里把本进程的原始 profile 转成 Chrome trace。SGLang NPU daemon rank 的 `NPUTraceHandler.stop_capture` 会把原生 analyse 提交到独立进程并写 `sglang_analysis.json`；非 daemon 路径仍可在进程内分析。megakernel 按 R2 决策保留同步转换，在这次 stop 里直接交出可视化文件，不等人工再跑一遍。

不调用 `mega_profile.sh`。那个脚本在没给 `--dump-dir` 时会走 `msnpureport`，还会把文件复制到 `tools/profile/data/` 并调用 `tests/performance/run_profile_parse.sh`。后者是性能用例的汇总，不是服务 stop 的转换。

转换函数是 `blade.graph.profiling.convert_profile_dir`。它复用 `tools/profile` 里的 `ToJSONConverter` 和 host 转换。源码树里这两个模块就在仓库的 `tools/profile`。打 wheel 时 `setup.py` 把 `to_json.py`、`host_to_json.py`、`get_opname.py`、`tile_events.py` 复制到与安装后的 `blade` 同级的 `tools/profile`。两边都找不到时抛 `ImportError`，stop 记一条日志并留下原始文件。

每个 scheduler 进程只转自己的 `MEGA_PROFILE_OUTPUT_DIR`（窗口内是本次 `A5-10_<pid>_<ts>_ascend_pt/bladert`）和对应的 host 目录。没有阶段时输出是 `bladert/bladert_trace_view.json.gz`。转换用的 `bladert_profile_device_<pid>.json` 与 `bladert_combined_profile_*.json` 在 gzip 写出后删除，只保留压缩 trace 和原始 `.data` / metadata，避免每个 rank 留下两份几百 MB 的未压缩 JSON。`_stop_profile(stage=...)` 的 AFTER 钩子拿得到这个 `stage`，输出改成 `bladert_trace_view_<stage>.json.gz`。算子名优先用本次 capture 的 `static_ops_*.txt`；没有该表时才用 `dag_nodes_*.txt` 解析（此时才会带 `T_` / `D_` 前缀），两者都没有就保留 opId，不因此失败。target 与 draft 始终靠事件的 `graph_id` 区分。不在 stop 里合并各 rank 的 trace。非 IO rank 没有回程套接字，合并也收不齐。

D4 已定按 A。`profile_by_stage` 在阶段边界关窗时，每个阶段各转一份，文件名用各自的 `stage`，后一次不覆盖前一次。

转换花的是 stop 这段的 host CPU。体积和 `tools/profile/README.md` 里那次约 287 MiB 原始 JSON 是同一类成本，gzip 放在转换之后。失败不抛进请求路径，和 profile 文件写入的约定一样。

| 候选 | 说明 |
| --- | --- |
| A. stop 时调用 `mega_profile.sh` | 会带上设备采集和性能用例脚本 |
| B. 只落原始文件，人在进程外转换 | 和 sglang stop 的行为不一致 |
| C. 删掉自动转换的承诺 | 与本次决定相反 |

采用的是 A 的时机、B 所担心的依赖则换成进程内库函数。C 不做。

### D6 Python 日志里的模块名

已定，按原推荐。

代码行为用 A：`sgl_npu_mega` 和 `blade` 新写的日志消息带 `[sgl_npu_mega]` 或 `[blade]`。不改 sglang 的格式字符串。已有的 `Ascend MK dispatch=` 保持原文。

操作说明写 B：要按 logger 名过滤时，用已有的 `SGLANG_LOGGING_CONFIG_PATH`，formatter 由操作员自己写，并自己保留 `DP/TP PID` 前缀。

不做 C。不给 `configure_logger` 挂 AFTER 去改根 formatter。

| 候选 | 说明 |
| --- | --- |
| A. 消息前缀 `[sgl_npu_mega]` / `[blade]` | 不改 sglang。已定 |
| B. `SGLANG_LOGGING_CONFIG_PATH` | 已有能力，写进操作说明。已定 |
| C. `configure_logger` 的 AFTER 钩子改根 formatter | 不做 |

### D7 `MK_LOG_PATH` 与 stdout

已定：不同 PID 各写各的文件。同一进程里的线程继续共用这一份，target 和 nextn 在最后一个 PP stage 里本来就是一个进程。

现状会刷乱。sglang 每个 TP/PP rank 是单独的进程，环境变量却是同一个 `MK_LOG_PATH`。`pk_logger_init()` 对这个路径先 `fopen(..., "w")`，再 `freopen` 到 `stdout`，模式仍是 `"w"`。后启动的 rank 会把先启动的 rank 已经写下的内容截成空。就算改成追加，多个进程的 `fprintf` 仍会把行交织在同一个文件里，分不出是哪个 rank。`freopen` 另外把该进程的 sglang 标准输出也卷进这个文件。

打开规则：

- 不调用 `freopen`。`PK_ERR` 只写 `G_LOGFP`。sglang 的 stdout 留在原来的地方。设备 `printf` 也不再被这条变量带走。
- `MK_LOG_PATH` 是文件时，在扩展名前面插入 PID：`/tmp/mega.log` 写成 `/tmp/mega.<pid>.log`。路径已经以 `.<pid>` 结尾则原样使用。
- `MK_LOG_PATH` 是目录时，写成 `<目录>/mega_pk_<pid>.log`。
- 打开模式用追加。每个进程只在 `G_LOGFP` 为空时打开一次，追加是为了同一次进程里再次进入初始化时不截断自己的文件。
- 同一个进程不按线程再拆。`G_LOGFP` 是进程内的一个 `FILE*`。

AICPU preload 不读 `MK_LOG_PATH`。它仍然写 `/var/log/npu/slog/debug/mega_pk_log.log`。多个 AICPU 进程共用这个文件会互截，但 D10 先不动，这次不改这条路径，也不把它接进 sglang。

| 候选 | 说明 |
| --- | --- |
| A. 保持 `freopen`，所有进程一个文件 | 后启动的进程截断前面的日志，行也会交织 |
| B. 一 PID 一文件，追加，不碰 stdout | 已定 |
| C. 再把 `PK_ERR` 同步进 Python logger | 不做。那是 C++ 回调 |

### D8 预检 traceback

已定，按 B。`prepare_target` / `prepare_nextn` 在异常离开插件前 `logger.exception`，然后原样抛出。栈留在 sglang 日志里。`install_megakernels` 的 gather 字符串仍是 `类型: 消息`，不改 sglang。

| 候选 | 说明 |
| --- | --- |
| A. 改 sglang，在 `except` 里 `logger.exception` 并把 `traceback.format_exc()` 放进 gather | 不做 |
| B. `prepare_target` / `prepare_nextn` 捕获、`logger.exception`、再抛 | 已定 |
| C. 两处都做 | 不做。同一份栈会写两遍 |

### D9 旧 profile 脚本

已定，按 A。`ci/run_profile.sh` 和 `tests/performance/README.md` 改为 host 导出：运行前设置 `MEGA_PROFILE_OUTPUT_DIR`，结束后用 `mega_profile.sh --platform A5 --dump-dir`。不再 ssh 到设备删除 `/tmp/raw_profile_*.data`，也不再无参数调用 `mega_profile.sh` 去走 `msnpureport`。

`tests/performance/run_profile_parse.sh` 仍然能解析目录里的 `raw_profile_*.data`。CI 把 `--aicpu-dir` 和 `--aicore-dir` 指到这次的 host 导出目录，不再默认拿 `/tmp`。

| 候选 | 说明 |
| --- | --- |
| A. 改脚本和 README 到 `--dump-dir` | 已定 |
| B. 保留旧脚本给定点设备采集 | 与当前 host 导出不一致 |

### D10 AICPU 日志路径

先不动。设备 preload 继续写 `/var/log/npu/slog/debug/mega_pk_log.log`，不按 PID 拆分，不读 `MK_LOG_PATH`，不接到 sglang。`PK_INFO` 在 Release 里仍是空宏。

## 第一期改动清单

按仓列出。未列出的文件不动。

sglang：无。

sgl-npu-mega：

- 本文。
- `docs/architecture.md` 的日志节改到与 `blade.init_logging` 的现状一致，并指向本文。
- `sgl_npu_mega/integration/profile_follow.py` 与 `plugin.py`：默认跟随现有 `/start_profile`（C1）。
- `prepare_target` / `prepare_nextn` 在异常离开插件前 `logger.exception`（D8-B）。
- 本仓新增或修改的日志消息带 `[sgl_npu_mega]` 前缀（D6-A）。现有 `Ascend MK dispatch=` 保持原文，避免打断已有日志检查；新消息才加前缀。

megakernel：

- `pk_logger_init()` 停止 `freopen(stdout)`。`MK_LOG_PATH` 按 PID 拆成独立文件并追加写入（D7）。AICPU 的 `mega_pk_log.log` 先不动（D10）。
- `ci/run_profile.sh` 与 `tests/performance/README.md` 改为 host 的 `MEGA_PROFILE_OUTPUT_DIR` 和 `mega_profile.sh --dump-dir`（D9）。
- `host_prof` 不安装 SIGINT/SIGTERM handler，仅保留正常 stop / `atexit` flush（D1-C）。异常信号退出不承诺保留未 flush 的 host buffer。
- D2 已定按 B：`ascendmk_rt` 增加 `dump_host_profile`，转调 `mkDumpHostProfile`。
- D5 已定：stop 时由 wheel 里的转换函数写出 `bladert/bladert_trace_view[_<stage>].json.gz`，不调用 `mega_profile.sh`。`tools/profile/README.md` 里「stop 自动转 trace」的承诺改为指向这条路径，而不是改成只支持进程外转换。

不做：`ProfileReq` 新字段、根 formatter 钩子、C++ 到 Python 的日志回调、在服务进程里执行 `mega_profile.sh`、跟随 `SGLANG_PROFILE_V2`。

## 验证

第一期不依赖设备即可验证的部分：

- `blade` import 不改变根 logger 的 handler。
- `prepare_*` 抛出的异常在被 sglang 收成字符串之前，本进程日志里已有 traceback。单测可以只调用 `prepare_target` 的包装，不启动服务。
- `MK_LOG_PATH` 设置后，stdout 的 fileno 内容不指向该文件；`PK_ERR` 追加到带 PID 的文件。用 host 侧小测试，不启动 NPU。
- `host_prof` 源码中不存在信号 handler 注册，保留 `atexit(host_prof_dump)`；正常 stop 的显式 flush 由跟随模块测试覆盖，不需要向测试进程发信号。

需要设备才知道的部分，本文不作为完成标准：一次真实 launch 是否写出 `raw/aicore`，静态重建耗时，以及 `mega_profile.sh --dump-dir` 对这份新数据的转换。这些留在 megakernel 现有的性能采集流程里做。

C1 在没有设备时要覆盖：默认跟随会注册钩子、`MK_PROFILE_FOLLOW_SGLANG=0` 不注册、V2 不注册、start 失败或 `profile_in_progress` 为假时不写环境变量、stop 后恢复窗口里写过的变量并带上阶段文件名。`dump_host_profile` 的 pybind 要在编出 `ascendmk_rt` 之后才能调用。


## Profile 复审与实施状态（2026-12-01）

本节记录实现审查后的修正和待对齐事项。R0、R1、R4、R5、R6、R8 和本轮 R9 清理已实施，R2 已决策保持同步转换，R3 的非法配置拒绝策略、R7 的低风险生命周期加固已实施；R3 其余配额边界仍作为后续候选。审查确认现有动态开窗、每 rank 独立 capture 目录、按 graph 限制静态 AICore 步数、per-capture 算子表和 gzip 交付可以保留。

### R0（P0，已实施）：用同步完成点对齐 host/device 时间线

旧转换器只识别 `aclrtLaunchMega`，静态服务实际记录的是 `aclrtLaunchMegaStatic`，因此合并不做时间偏移。旧算法还使用最后一次 host launch 对齐整个窗口最早的 device 事件，多图、多步以及首次静态状态重建时语义不成立。

本次采用最小修复，不增加 runtime session、capture ABI 或 sgl-npu-mega 控制逻辑：

- `pk_launch.cpp` 的静态 `static_profile_wait` 改为 level 0，使默认采集也记录 `aclrtSynchronizeEvent(state.done)` 的起止时间；动态路径在 `aclrtSynchronizeStream` 外记录同类 `dynamic_profile_wait`。这些事件只在 profiling 路径出现。
- `to_json.py` 从现有 `profile_<mode>_*.json` 文件名派生 `capture_id`，附加到 device 事件；不修改 C++ 原始记录和 metadata schema。
- `host_to_json.py` 按 `graph_id + capture 出现次序` 配对 host wait 和 device capture。每个配对计算 `host_wait_end - device_capture_last_event_end`，每个设备时钟取所有候选的最小值作为全窗口固定偏移。host 唤醒延迟和未采集的设备尾部只会让候选偏大，因此最小值最接近实际偏移，同时不破坏 capture 之间的原始时间间隔。
- AICore 普通事件和 native 子阶段的相邻 PID 归一为同一时钟，不分别估计偏移。
- 同一 graph 的 host wait 数与 device capture 数不一致时，不用该图做偏移估计，防止失败或缺失记录导致后续错配。没有任何可用配对的老数据保留原时间，并明确输出 `NOT aligned` 警告，不回退到 latest-launch 算法。

该方案用于合并视图中的近似时钟对齐，不把 host 同步完成时间伪装成设备最后一条打点的精确发生时间。覆盖多图多步、长重建、普通/native AICore 共时钟、缺失或数量不匹配锚点，以及原始 `.data` 到 `.json.gz` 的端到端转换测试。

### R1（P1，已实施）：采集错误与服务错误分层

分析：AICore 导出校验或文件错误会经 `aclrtLaunchStatic` 返回到 `Session::run`，可能影响已经完成的推理；host 文件打开失败则静默，转换也可能留下只有 host 或只有 device 的“成功”产物。

候选：A. 全部 fail-fast；B. 全部忽略；C. 区分设备/计算错误与 profile IO、校验、转换错误，并增加 strict 调试开关。

推荐：C。服务默认让 profile 自身错误只终止本次采集并落失败状态，设备/计算错误继续抛出；CI 可用 strict 模式 fail-fast。host flush 必须返回状态，缺少预期来源时不得报告完整成功。

已实施：`dumpProfile` 在默认模式下捕获 profile 导出/校验/文件错误，追加 `bladert_export_errors.jsonl` 并返回成功；`MK_PROFILE_STRICT=1` 时保留原错误并沿 launch 返回，供 CI fail-fast。host dump 返回 0/-1，Python stop 读取 device 错误标记和 host 状态：trace 仍写出但来源失败时状态为 `partial`，没有 trace 时为 `failed`；HTTP stop 和推理服务不被 profile 自身错误打断。

### R2（P1，已决策保持现状）：stop 同步转换与资源峰值

分析：stop 钩子同步构造全部 Python 事件、生成中间 JSON 再 gzip，多 rank 同时转换会放大 CPU、内存和磁盘峰值。SGLang daemon rank 已有后台分析及状态文件，MK 当前没有。

候选：A. 保持同步；B. 只改后台；C. 每 rank 后台转换、流式写 gzip、临时文件原子 rename，并提供状态文件。

已决策：保持同步转换，不做后台化。当前默认每图两步、单请求采集下，同步转换提供明确的交付边界，避免后台任务状态、轮询和退出残留。IO rank 的 stop 返回后本 rank trace 已可取；TP 多 rank 没有 MK 转换后的统一 barrier，HTTP 返回不严格保证所有非 IO rank 完成，取全部 rank 时仍须检查文件齐全，该问题由 R5 处理。后续只有实际出现 stop 超时或内存压力时才重新评估流式或后台改造。

### R3（P1，非法配置策略已实施，其余待对齐）：步数配额边界

分析：当前计数不区分 Execute 与准备/捕获相位，在成功导出前扣额度；非法或溢出配置可能退化为 unlimited；动态 AICore 和 host 事件不受同一静态步数约束。

候选：A. 仅补说明；B. 只修静态计数和解析；C. 统一 runtime budget，静态/动态共用并给 host 独立上限。

推荐：C。仅 Execute 预约，成功导出后确认，失败不占额度；严格拒绝负数、尾随字符和溢出，显式 `0` 才表示 unlimited；非法配置不得变成 unlimited。

已决策并实施的非法配置部分：`profile_follow.open_window` 在写任何环境变量前校验 `MK_PROFILE_MAX_STEPS`。未设置时使用 `2`；接受十进制非负整数、前导零和前后空白，显式 `0` 为不限步数；空字符串、负数、带符号、尾随字符、非数字和 uint64 溢出均拒绝。拒绝只表示本次 MK 跟随窗口不打开，不写 `_WRITTEN` 环境变量、不抛异常，SGLang 原生 profiler 的 success/profile_in_progress 和推理服务均不受影响。C++ 侧 `profileStepBudget` 已改为严格 bool 解析：静态和动态环境路径遇到空值、负数、尾随字符或溢出时都关闭 device profiling，并在每个窗口打印一次错误，不再退化为 unlimited。准备/捕获相位计数和失败扣额度仍未实施；当前默认按图两步，且 R4 已有总内存上限兜底，暂不继续扩大 runtime 改动。

### R4（P1，已实施）：host buffer 容量与上限

分析：buffer 满后直接丢弃且无 dropped 计数；默认一百万事件按当前结构体实际为 136 B/event，约 129.7 MiB/rank，高于旧注释的 88 MB，TP8 约需 1 GiB host 内存。

候选：A. 固定容量仅告警；B. 可配置容量并记录 written/dropped 和 incomplete；C. 循环覆盖或持续落盘。

推荐：B。保留有界 buffer，增加容量配置、溢出告警和状态记录；默认不循环覆盖，避免用户误以为拿到完整窗口。

已实施：host buffer 改为约 17 MiB 分块按需分配，默认上限 1 GiB，`MK_HOST_PROFILE_MAX_MB` 可配置，代码硬上限 16 GiB。初始化先分配调用方请求的初始容量（默认一百万事件、约 136 MiB），后续按 chunk 动态增长。达到配置上限后立即停止 host/device MK profiling，向 stderr 打印一次 warning，并追加 `bladert_export_errors.jsonl` 标记，使 stop 状态成为 `partial`；当前窗口后续 launch 不再采集，新输出路径重置额度。非法 MB、0 或解析溢出回退默认 1 GiB；超过硬上限夹紧并 warning。由于按完整 17 MiB chunk 分配，实际容量可能略低于配置值但不会超过。环境变量在 host profiler 首次初始化时读取，运行中修改不作为支持行为。

### R5（P1，最小状态已实施）：逐 rank 交付状态

分析：非 IO rank 的失败不会完整体现在 HTTP 返回中，当前只有日志和单 capture metadata，缺少窗口级完成状态和完整性清单。

候选：A. 只查日志；B. 离线扫描；C. 每 rank 原子写 `bladert_status.json`，再由脚本汇总，后续才考虑控制面聚合。

推荐：C。状态包含 window/stage/rank/pid/device、预期与实际 graph/capture、written/dropped、trace 路径和大小、错误及版本。状态汇总与 trace 合并不混为一谈。

最小化已实施部分：每个 rank 的 `bladert/bladert_status.json` 在 start 后写 `running`，stop 后同步写 `succeeded`、`partial` 或 `failed`，字段包含 stage、pid、capture 目录、起止时间、trace 路径/大小、错误、capture/raw 计数和 graph_id 集合。`partial` 表示 trace 已写出但 host flush 或 device 导出存在错误。状态使用同目录临时文件 + `os.replace`，写入失败只告警；失败状态不阻止 stop 返回或环境恢复。rank/device 字段补全、written/dropped 统计和外部多 rank 汇总脚本暂不实施：当前按 rank 目录逐份检查已满足手动导出，先避免新增跨进程汇总工具和额外依赖；后续若需要自动验收全部 TP rank，再单独增加汇总脚本或控制面聚合，不改变当前同步转换。

### R6（P1，已实施）：信号处理中的文件 IO

分析：SIGINT/SIGTERM handler 直接调用 `fopen/fprintf/fclose`，不是 async-signal-safe；与其他线程或同一段 dump 重入时可能死锁。调用旧 handler 不能消除该风险。

候选：A. 保持；B. 只保证正常 stop/atexit；C. handler 只写 pipe/eventfd 或设置安全标志，由正常上下文 flush。

已决策并实施 B。删除 SIGINT/SIGTERM hook 和旧 handler 链接，只保留显式 stop flush 与正常进程退出 `atexit`。异常信号退出可能丢失尚未 flush 的 host buffer，不在信号上下文做 stdio；后续确有异常退出保留需求时再单独评估 C。

### R7（P2，低风险加固已实施）：控制面和窗口生命周期

分析：私有 SGLang 方法钩子有版本耦合，V2 尚未跟随；环境变量读写依赖 scheduler 单线程间隔；固定 `bladert_<pid>` 回退目录可能跨窗口复用；close 的前置异常缺少统一 finally 保护。

候选：A. 仅补约束；B. 先修唯一回退目录、防重复注册、finally 恢复和契约测试；C. 长期提供显式 ProfileSession/SGLang 扩展桥并覆盖 V2。

推荐：短期 B，中长期 C。环境变量可继续作为 runtime 配置，但不作为通用并发控制协议。

已实施短期 B 的低风险部分：私有 hook 注册增加进程内幂等；无 SGLang `prof_path` 时 fallback 目录带窗口 ID，避免同 PID 跨窗口复用；close 从输出路径计算开始统一 `try/finally`，任何异常都恢复写过的环境变量和窗口标志。

环境变量处理结论：仍然只能在 scheduler 控制线程、两次 launch 之间写入。Python `os.environ` 与 C++ `getenv` 没有跨语言锁，增加 Python 锁并不能保护 C++ 读取；服务本身在同一线程处理 ProfileReq 和 forward，因此保留该单线程契约为前提。多线程同时 launch 时仍属未定义，不在当前支持范围。V2 明确暂不支持，继续在启动时拒绝跟随并记录错误。中长期若要支持其他控制线程或 V2，需要显式 ProfileSession/上游扩展桥，而不是继续增加环境变量同步技巧。

### R8（P2，已实施）：graph 元数据注册

分析：固定 `dag_nodes_target.txt` / `dag_nodes_draft.txt` 只由 rank0 写且只保留最新图，多 shape、多图时不能代表整个窗口。正常转换的 per-capture `static_ops_*.txt` 仍是正确主路径。

候选：A. 保留固定回退；B. 每进程按 graph 追加注册信息；C. 删除 DAG 回退。

已决策并实施 C（在 B 的语义上把落盘移到 stop）。target 和 draft 在所有 rank 建图后调用 best-effort `record_graph`，只在进程内按 `(role, graph_id)` 保留最近一次构建，最多 64 个 graph；记录包含 graph_id、role、device/rank、shape、build 时间、op_count 和算子名。`/stop_profile` 在转换前调用 `flush_graph_registry`，把本进程记录写到本次 capture 的 `bladert/`，生成 `graph_registry_<pid>.jsonl` 和独立 `graph_ops_<role>_<graph>_<pid>_<ns>.txt`。窗口开始前已建的图会一并写出；超过 64 个 graph 时淘汰最旧记录。兼容 DAG 仍保留给旧工具；per-capture 算子表继续作为权威来源。

选择 C 的原因：建图发生在 shape miss 和 prewarm，不是请求热路径，但正常服务即使从不打开 profile 也会持续触发。B 的 capture 期写盘让未开 profile 的进程产生无用的目录、小文件和同步 IO，shape 多时还会累积。C 保持“窗口开始前建图也能被记录”的语义，同时让 profile 关闭时建图路径零磁盘 IO；代价是内存中最多保留 64 个 graph 的算子名，超出后最旧记录被淘汰。

### R9（P1/P2，本轮文档与回归清理已实施）：测试和文档单一事实源

分析：原有转换测试只证明能生成 gzip，未覆盖时间对齐、非法步数、导出失败、host overflow、转换恢复和逐 rank 完整性。文档还残留旧 `mk/trace` 路径、旧 NPU 同步分析描述、旧 `HOST_PROF_INIT` 示例和 stdout 重定向描述。

候选：A. 只更新文档；B. 先为问题补回归测试，再修实现并统一现行文档，历史方案明确标记。

推荐：B。P1 项合入前必须有相应失败路径测试；操作说明只保留当前行为，设计记录中的未实施候选不得写成现状。

已实施本轮清理：新增静态时间对齐、非法步数拒绝（Python 跟随与 C++ 解析）、状态成功/失败/partial、device 错误标记、registry 重建历史和信号 hook 移除测试；清理旧 `mk/trace`、旧 `HOST_PROF_INIT` 示例、旧 NPU 同步分析描述、旧 stdout 重定向和 `mega_profile.sh` 无参数示例。R4 当前用容量解析和实现契约测试覆盖，完整 1 GiB 压力增长仍需真机长窗口验证；后续随 R4/R7 真机验证再补压力结果，避免把未跑过的路径写成已验证。
