# DFX: profile and logging

This document describes the current profile and logging implementation across the sglang, sgl-npu-mega and megakernel repositories. Code locations are relative to each repository root; the comparison baselines are the sglang NPU contract branch ([sgl-project/sglang#51708](https://github.com/sgl-project/sglang/pull/51708)), the `bladert` 0.3.2 wheel, and sgl-npu-mega `main`.

## 1. Boundaries across the three repositories

| Repository | Owns | Does not own |
| --- | --- | --- |
| sglang | HTTP `/start_profile`, `/stop_profile`, `ProfileReq`, the torch / torch_npu profiler inside the scheduler, the root logger's format and level | megakernel's environment variable names, tile layout, `PK_*` macros |
| sgl-npu-mega | Plugin registration, GLM spec, translating the profile window into BladeRT's runtime configuration, generating the trace and status files | Modifying `ProfileReq`, modifying `configure_logger`, parsing SGLang activity names in C++ |
| megakernel | host / AICore / AICPU capture, profile file export, trace conversion tools, `PK_ERR` and `MK_LOG_PATH` | Parsing the HTTP body, installing a Python logging handler |

The dependency direction is fixed as sglang → plugin → BladeRT. megakernel does not import sglang; sgl-npu-mega does not copy sglang's profiler manager.

## 2. Profile follow window

### 2.1 Trigger point

The profile is still opened by SGLang's management request:

1. `POST /start_profile` receives a `ProfileReq`. The available values of `activities` are `CPU`, `GPU`, `MEM`, `RPD`; the plugin follows the SGLang v1 profiler.
2. The tokenizer fills in `with_stack`, `record_shapes`, `profile_id`, and sends them to the scheduler through `profile_communicator`. Every scheduler process executes `_start_profile` / `_stop_profile`.
3. `/start_profile` and `/stop_profile` are `admin_force` in `sglang/srt/utils/auth_levels.json`. Both service startup and curl need `--admin-api-key` / `Authorization: Bearer <key>`.
4. The plugin registers `HookType.AFTER` hooks on `SchedulerProfilerManager._start_profile` and `_stop_profile`. The hooks are installed in the scheduler process that executes `Session.run`; target and nextn share the same process.

`MK_PROFILE_FOLLOW_SGLANG` controls whether the hooks are installed:

| Value | Behavior |
| --- | --- |
| unset, `1/on/true/yes/y` | Install profile-follow |
| `0/off/false/no/n` | Do not install; behavior falls back to the pre-start environment variables (C0) |
| other values | Log an error, do not install |

When `SGLANG_PROFILE_V2` is non-empty and true, the hooks are not installed, an error is printed and startup continues. The plugin does not support v2's stage state machine; in that case curl only produces torch / torch_npu traces, and megakernel keeps the environment variables it had at startup.

`install_profile_follow()` is idempotent within a process; repeated calls do not register twice. It resolves the `_start_profile` / `_stop_profile` attributes before registering; a failure is only logged and does not block service startup.

### 2.2 Opening the window

`open_window(result, manager)` runs after `_start_profile` succeeds. The window is opened only when all of the following conditions hold:

1. `success` in the returned result is true.
2. `manager.profile_in_progress` is true. When `activities` is omitted, SGLang fills in `["CPU", "GPU"]`; in an NPU process `GPU` maps to the torch_npu NPU activity. The request body uses `CPU` / `GPU`; do not write `MK`; when it only contains unrecognized activities SGLang may still return success, but `profile_in_progress` is false and the plugin does not open a window.
3. This process has no follow window open yet. A repeated start does not change the output directory.
4. `MK_PROFILE_MAX_STEPS` is valid. When unset, the plugin writes `2`; only decimal non-negative integers are accepted (leading zeros and whitespace are allowed), and an explicit `0` means an unlimited number of steps; an empty string, a negative number, a sign, trailing characters, non-digits and uint64 overflow all reject this MK window, write no window variables, and do not affect the SGLang native profile or inference.

Before opening the window an environment snapshot is taken: `ENABLE_PROFILE`, `ENABLE_PROFILE_AICORE`, `PROFILE_FILTER_LEVEL`, `MEGA_PROFILE_OUTPUT_DIR`, `MEGA_PROFILE_HOST_OUTPUT_DIR`, `MK_PROFILE_MAX_STEPS`, `MK_PROFILE_WINDOW_ID`. On close they are restored from the snapshot; variables that had never been set are deleted on close.

The window writes the seven variables listed in [profile_usage.md](profile_usage.md). Two details are only visible here: `PROFILE_FILTER_LEVEL` uses `setdefault` to `0` and keeps a value that was already set before startup, and `MK_PROFILE_WINDOW_ID` is `<pid>:<profile_id>`, unique per start.

The capture directory prefers `manager.torch_profiler.prof_if.prof_path`; when missing, it takes the newest `*_<pid>_*_ascend_pt` under `torch_profiler_output_dir`; when that is also missing, it uses `<root>/bladert_<pid>_<window_token>`, so that different windows of the same PID never reuse a directory.

After opening the window it writes the `running` state to `bladert_status.json`, and records the environment variables actually written and the output directory.

### 2.3 Runtime capture

BladeRT re-reads the environment variables on every launch, including the replay of already-cached static graphs. The capture switches are compiled into the artifacts; no separate profile build is needed.

| Variable | Read and effect |
| --- | --- |
| `ENABLE_PROFILE` | Master switch for the host timeline; also decides whether profile export runs |
| `ENABLE_PROFILE_AICORE` | AICore tile capture; requires the master switch to be on as well |
| `PROFILE_FILTER_LEVEL` | `0..5`, clamped when out of range; limits host event depth and enables the AICPU lane on the dynamic path when `> 0` |
| `MEGA_PROFILE_OUTPUT_DIR` | device / host export root, default `mega_profile/` |
| `MEGA_PROFILE_HOST_OUTPUT_DIR` | host file directory, default `<root>/host/worker_<pid>` |
| `MK_PROFILE_MAX_STEPS` | Cap on AICore static launch capture steps per graph; an explicit `0` means unlimited; an invalid value turns off device profiling for that window and prints one error |
| `MK_PROFILE_WINDOW_ID` | Window identifier; when it changes, the used step counts of every graph are cleared |

`SCHEDULING_MODE` is read once when `bladert.graph.compile.scheduling` is imported; changing the environment variable afterwards has no effect. Default `static`.

Differences in capture between the static path and the dynamic path:

- The static path records host events and AICore tiles and produces no AICPU scheduling events. `MEGA_PROFILE_AICORE` is only set when `ENABLE_PROFILE` and `ENABLE_PROFILE_AICORE` are both on.
- The dynamic path sets `MEGA_PROFILE_HOST_EXPORT` when the master switch is on; it additionally sets `MEGA_PROFILE_AICPU` when `PROFILE_FILTER_LEVEL > 0`; the AICore switch then controls `MEGA_PROFILE_AICORE`.
- host events are filtered by `PROFILE_FILTER_LEVEL`; the default 0 keeps level 0 intervals, for example `aclrtLaunchStatic`. Older traces may still name that interval `aclrtLaunchMegaStatic`; `host_to_json.py` treats both names as level 0.

The capture mode of a static graph is written into the device image during the preparation phase: `AicCtx.profileFlags`, `launchArgs.flags`, `launchArgs.profileGeometry`, `profileMetrics` and `profileSyncBlob` all change with the capture switches. After a switch changes, `prepareStaticLaunchState` makes that `graphId` release and rebuild the static image on the next `Session::run`; the DAG is not captured again. The first profiled forward after opening the window and the next forward after closing the window include this preparation time. The `CaptureKernel` / `Counters` phases return `ACL_ERROR_INVALID_PARAM` when a rebuild is required; service replay uses `Execute` and never switches the switches during the capture phase.

target, verify, short verify and nextn each have their own `graphId`; they share the process environment variables and the host buffer, but each maintains its own static state. nextn runs in the same process as the last PP stage and needs no extra environment variable or PID.

host buffer:

- Limits: see the `MK_HOST_PROFILE_MAX_MB` row in [profile_usage.md](profile_usage.md).
- Grows dynamically in chunks of about 17 MiB; once the limit is reached, host/device MK capture stops, one warning is printed, and `bladert_export_errors.jsonl` is written.
- An invalid MB value, `0` and parse overflow fall back to the default; values above the hard limit are clamped with a warning.
- Normally flushed by `atexit`; a change of output path or the next `host_prof_configure()` on an on-to-off transition also flushes.

graph metadata:

- target and draft call `record_graph` after every graph build, keeping only the most recent build per `(role, graph_id)`; at most 64 graphs per process.
- The record contains graph_id, role, device/rank, shape, build time, op_count and operator names.
- The graph registry writes no file on the graph build path; when the window closes, `flush_graph_registry` writes this process's records to the `bladert/` of the current capture, producing `graph_registry_<pid>.jsonl` and `graph_ops_*.txt`.
- The compatibility DAG is still written by rank 0 during the capture phase as `dag_nodes_target.txt` / `dag_nodes_draft.txt`; on stop, `graph_registry.profile_dir()` resolves the source (`MK_PROFILE_DIR` → `operator_home()/tools/profile` → `<cwd>/tools/profile`) and copies them into `bladert/`, for use by old tools.

### 2.4 Closing the window

`close_window(result, manager, stage)` runs after `_stop_profile` succeeds. When `profile_in_progress` is already false, it does the following in order:

It flushes the host buffer, copies the compatibility DAG files, writes the graph registry, converts this process's raw data into `bladert/bladert_trace_view[_<stage>].json.gz`, writes `bladert_status.json` and restores the environment snapshot — the order [profile_usage.md](profile_usage.md) lists. The calls are `_bladert.dump_host_profile()` (while `MEGA_PROFILE_HOST_OUTPUT_DIR` still points at the window directory) and `bladert.graph.profiling.convert_profile_dir`.

`stage` comes from the argument of `_stop_profile` and is used to distinguish the prefill / decode stage boundary; when there is no stage, the file name carries no suffix. A conversion failure is only logged and the raw files are kept; it does not change the successful HTTP stop return.

When `profile_by_stage=true`, SGLang executes stop/start at every stage boundary; the follow window closes and reopens at the same boundaries, and each stage writes its own trace with a stage suffix. `start_step` only opens the window when `_start_profile` is actually called; `num_steps` calls `_stop_profile` when the step count is reached, which is likewise covered by the hooks.

### 2.5 Output and status

The directory layout and the `bladert_status.json` field semantics are documented in [profile_usage.md](profile_usage.md); the trace lands at `bladert/bladert_trace_view[_<stage>].json.gz`. Two details are only here: the status file is written atomically with a temporary file plus `os.replace` (a failure only warns), and it carries a `schema_version` field, currently `1`.

### 2.6 trace conversion and time alignment

`convert_profile_dir(dump_dir, trace_path)` runs synchronously inside the stop hook:

- It reads `raw_host_profile*.data` under `host/`, and reads from the device side the AICore / AICPU files output by each capture launch.
- It loads `to_json.py` and `host_to_json.py` through the `tools/profile` directory next to `bladert`; when they are not found it raises `ImportError`, and stop only logs and keeps the raw files.
- device events derive `capture_id` from the metadata file name; `host_to_json.py` pairs host synchronization completion points with device captures by `graph_id + capture order of appearance`.
- For each device clock it takes the minimum of all candidate `host_wait_end - device_capture_last_event_end` values as the fixed offset; host wake-up latency and an uncaptured device tail can only make a candidate larger.
- When the number of host waits and the number of device captures of the same graph disagree, that graph does not take part in offset estimation and `NOT aligned` is output; when there is no usable pairing at all, the original times are kept and it does not fall back to the latest-launch algorithm.
- Intermediate JSON files are deleted after being written; only the gzip trace and the raw `.data` / metadata are kept. gzip uses level 3, balancing size and conversion time.

Operator names are taken first from the `static_ops_*.txt` of the current capture; when missing, they are parsed from `dag_nodes_*.txt` instead, and target and draft are distinguished by the `graph_id` in the event. Conversion only processes this process's directory and does not merge ranks.

## 3. Pre-start environment variables (C0)

When `MK_PROFILE_FOLLOW_SGLANG=0` or `SGLANG_PROFILE_V2` is true, the plugin registers no hooks. Capture is determined entirely by the environment variables set before the process starts:

The four variables are the ones [profile_usage.md](profile_usage.md) exports for a standalone workload.

Every scheduler process that executes `Session.run` reads the environment variables on its own, including the non-IO TP/CP/PP ranks. target and nextn share the same process in the last PP stage. The output is split into two trees:

- AICore / AICPU: `$MEGA_PROFILE_OUTPUT_DIR/device_<id>/worker_<pid>/{metadata,raw/...}`
- host: `$MEGA_PROFILE_HOST_OUTPUT_DIR`, or `<root>/host/worker_<pid>/raw_host_profile_<pid>.data` when unset

Multiple ranks can share the root directory, since the host file name already contains the PID. Stopping capture requires restarting the process or switching to follow mode. Offline conversion uses megakernel's `mega_profile.sh --platform A5 --dump-dir <dir> --run-id <id>`; the service process does not call that script.

## 4. Error layering and strict mode

Profile's own errors and service errors are handled separately; the default record-only behaviour, `MK_PROFILE_STRICT=1` and `bladert_export_errors.jsonl` are described in [profile_usage.md](profile_usage.md). What is only here:

- host dump returns `0` / `-1`. The Python stop reads the device error flag and the host status, and writes `partial` or `failed` accordingly.
- A conversion failure, a host flush failure or a missing raw source never makes the HTTP stop fail; the status file and the log record the reason, and the raw files are kept.

## 5. Lifecycle and constraints

- Writing environment variables must happen on the scheduler control thread, between two launches; the service handles `ProfileReq` and forward on that thread. Launches from other threads at the same time are outside the supported scope.
- A static graph rebuilds its image on the next `Execute` after a switch change; the capture phases `CaptureKernel` / `Counters` do not rebuild.
- host profile installs no `SIGINT` / `SIGTERM` handler and only flushes on a normal stop and at `atexit`; an abnormal signal termination may lose the host buffer that has not been written yet.
- `SGLANG_PROFILE_V2` is not followed. `ProfileReq` gains no `mk_filter_level` / `mk_aicore` fields, and `activities: ["MK"]` is not used; MK's switches are written automatically by the plugin based on the SGLang v1 window.
- trace conversion completes synchronously inside stop and starts no background task. Traces of multiple ranks are not merged; each rank only converts its own directory.

## 6. Python logging

- `sgl_npu_mega` and `bladert` use `logging.getLogger(__name__)`, do not call `basicConfig`, add no handler of their own, and do not change the root level. Records bubble up to SGLang's root handler.
- `bladert.init_logging` stays unimported and uncalled.
- New log messages in this repository carry the `[sgl_npu_mega]` prefix; the BladeRT side uses `[blade]`. The existing `Ascend MK dispatch=` is kept as is.
- `prepare_target` / `prepare_nextn` call `logger.exception` before the exception leaves the plugin, so the original traceback stays in the SGLang log; the host still collapses the exception into `type: message` and does not put the traceback into the gather string.
- When filtering by logger name is needed, use the existing `SGLANG_LOGGING_CONFIG_PATH`, with the operator supplying the formatter in JSON and keeping the `DP/TP PID` prefix on their own. The plugin adds no handler registration interface and does not hook `configure_logger` to change the root formatter.

## 7. C++ logging

- The inner layer returns error codes; the pybind layer that crosses into Python raises `std::runtime_error`. No Python logging callback is registered in the runtime.
- `PK_ERR` always writes to `G_LOGFP` or stderr. `PK_INFO` / `PK_DEBUG` exist only in Debug builds and are empty macros in Release; `--log-level` and `SGLANG_JIT_LOG_LEVEL` are not mapped into C++.
- `MK_LOG_PATH` splits files by process PID:
  - For a file path, `.<pid>` is inserted before the extension, for example `/tmp/mega.log` → `/tmp/mega.<pid>.log`;
  - When it already ends with `.<pid>`, it is used as is;
  - A directory path is written as `<directory>/mega_pk_<pid>.log`.
- The open mode is append, and it is opened once only when `G_LOGFP` is empty; there is no more `freopen(stdout)`, so sglang's standard output stays where it is.
- AICPU preload does not read `MK_LOG_PATH` and keeps writing to `/var/log/npu/slog/debug/mega_pk_log.log`; multiple AICPU processes still share that file.
- `PK_ERR` text is not written to Prometheus, OpenTelemetry, forward-pass ZMQ, request JSON or profile raw files.
