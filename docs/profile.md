# Profile 采集

## SGLang 跟随窗口（推荐）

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
| `MK_PROFILE_FOLLOW_SGLANG` | 开 | `1/on/true/yes/y` 开启，`0/off/false/no/n` 关闭；其他值报错且**不安装**钩子 |
| `SGLANG_PROFILE_V2` | 未设置 | 设置后 profile-follow 不安装（不支持 v2），只打印错误 |
| `MK_PROFILE_MAX_STEPS` | `2` | 单窗口内每个图 AICore 静态 launch 采集步数；显式 `0` 表示不限；非法值则本次不开 MK 窗口，SGLang 原生 profile 与推理继续 |
| `MK_PROFILE_DIR` | 未设置 | 旧 DAG dump 的来源目录；未设置时依次用 `blade.graph.constants.operator_home()/tools/profile`、`<cwd>/tools/profile` |
| `MK_PROFILE_STRICT` | 关 | device profile 导出/校验失败向上返回 |
| `MK_HOST_PROFILE_MAX_MB` | `1024` | host buffer 上限（MiB），硬上限 `16384` |

trace 用 gzip level 3 无损压缩（最新一轮 TP0 原始 JSON 约 287 MiB → 约 22 MiB）；工具只接受普通 JSON 时 `gzip -dk bladert_trace_view.json.gz`，再用 Perfetto / Chrome / MindStudio 打开。可视化里 `7777/8888/9999` 显示为 `dispatch/wait/notify`，事件名 `<阶段> | <算子名>_<opId>`，kernel 阶段带 `tile=<编号>`。

## 离线重跑与独立 workload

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

完整变量表、目录结构、合并 trace 的时钟对齐与校验清单见 [../../megakernel/tools/profile/README.md](../../megakernel/tools/profile/README.md) 与 [../../megakernel/skills/SKILL.md](../../megakernel/skills/SKILL.md)；本仓的 profile/DFX 设计见 [dfx_profile_log_design.md](dfx_profile_log_design.md)。
