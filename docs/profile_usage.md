# Profile collection

## SGLang follow window (recommended)

The plugin's profile-follow attaches `HookRegistry` AFTER hooks to `SchedulerProfilerManager._start_profile` / `_stop_profile`, following the same window as the SGLang v1 profiler:

```bash
# Keep them off before starting the server, so the HTTP request defines a clean window
export ENABLE_PROFILE=OFF ENABLE_PROFILE_AICORE=OFF
unset SGLANG_PROFILE_V2

# Open the window (the port depends on the actual launch arguments; launch.sh defaults to 18333)
curl -X POST http://127.0.0.1:18333/start_profile \
  -H 'Content-Type: application/json' \
  -d '{"activities": ["CPU", "GPU"]}'

# Close the window after sending a number of inference requests
curl -X POST http://127.0.0.1:18333/stop_profile
```

When opening the window (`integration/profile_follow.py:open_window`) it automatically writes: `ENABLE_PROFILE=ON`, `ENABLE_PROFILE_AICORE=ON`, `MEGA_PROFILE_OUTPUT_DIR=<capture>/bladert`, `MEGA_PROFILE_HOST_OUTPUT_DIR=<capture>/bladert/host`, `MK_PROFILE_MAX_STEPS` (defaults to `2` when unset), `PROFILE_FILTER_LEVEL` (`setdefault` to `0`), `MK_PROFILE_WINDOW_ID=<pid>:<profile_id>`; after the window is closed it restores the pre-start environment snapshot.

When closing the window (`close_window`), in order: flush the host buffer, copy in the `dag_nodes_target.txt` / `dag_nodes_draft.txt` compatible with old tools, write out this process's graph registry, call `bladert.graph.profiling.convert_profile_dir` to convert into `bladert/bladert_trace_view[_<stage>].json.gz`, and then write the status file.

```text
A5-10_<pid>_<ts>_ascend_pt/
├── ASCEND_PROFILER_OUTPUT/ ...      # SGLang / torch_npu native output
└── bladert/
    ├── device_*/.../raw/{aicore,aicpu}/
    ├── host/                        # runtime host raw events and metadata
    ├── bladert_status.json          # running / succeeded / partial / failed
    ├── bladert_export_errors.jsonl  # device export errors in non-strict mode
    ├── dag_nodes_target.txt / dag_nodes_draft.txt
    ├── graph_registry_<pid>.jsonl   # + graph_ops_*.txt
    └── bladert_trace_view[_<stage>].json.gz
```

`bladert_status.json` records `state`, `stage`, `pid`, `capture_dir`, `started_at` / `finished_at`, `trace_path`, `trace_size_bytes`, `error`, `counts{captures, aicore_raw_files, host_raw_files}` and `graph_ids`: `succeeded` when the trace is written and there are no errors, `partial` when the trace is written but the profile source had errors, `failed` when no trace was written. By default export/validation errors are only recorded and do not affect completed inference; `MK_PROFILE_STRICT=1` restores fail-fast (for CI). The host buffer defaults to a 1 GiB limit, adjustable via `MK_HOST_PROFILE_MAX_MB` (hard limit 16 GiB).

Switches:

| Variable | Default | Effect |
| --- | --- | --- |
| `MK_PROFILE_FOLLOW_SGLANG` | on | `1/on/true/yes/y` enables, `0/off/false/no/n` disables; other values raise an error and the hooks are **not installed** |
| `SGLANG_PROFILE_V2` | unset | When set, profile-follow is not installed (v2 is not supported) and only an error is printed |
| `MK_PROFILE_MAX_STEPS` | `2` | Number of AICore static launch capture steps per graph within a single window; an explicit `0` means unlimited; an invalid value means no MK window is opened this time, while the SGLang native profile and inference continue |
| `MK_PROFILE_DIR` | unset | Source directory of the old DAG dump; when unset, it uses `bladert.graph.constants.operator_home()/tools/profile` first, then `<cwd>/tools/profile` |
| `MK_PROFILE_STRICT` | off | device profile export/validation failures are returned upward |
| `MK_HOST_PROFILE_MAX_MB` | `1024` | host buffer limit (MiB), hard limit `16384` |

The trace is losslessly compressed with gzip level 3 (the latest TP0 raw JSON is about 287 MiB → about 22 MiB); when a tool only accepts plain JSON, run `gzip -dk bladert_trace_view.json.gz`, then open it with Perfetto / Chrome / MindStudio. In the visualization, `7777/8888/9999` are shown as `dispatch/wait/notify`, event names are `<stage> | <operator name>_<opId>`, and kernel stages carry `tile=<number>`.

## Offline rerun and standalone workload

When the converter is not next to the wheel, stop only keeps the raw files, and you can rerun offline in the megakernel source tree:

```bash
bash /path/to/megakernel/tools/profile/mega_profile.sh \
  --platform A5 --dump-dir /path/to/bladert --run-id host_profile_001
```

A standalone SDK workload uses the runtime switches directly (instrumentation is always compiled into the artifacts; no separate build is needed):

```bash
ENABLE_PROFILE=ON ENABLE_PROFILE_AICORE=ON PROFILE_FILTER_LEVEL=0 \
MEGA_PROFILE_OUTPUT_DIR=/path/to/mega_profile <workload command>
```

For the full variable table, directory structure, clock alignment of merged traces and the validation checklist, see [../../megakernel/tools/profile/README.md](../../megakernel/tools/profile/README.md) and [../../megakernel/skills/SKILL.md](../../megakernel/skills/SKILL.md); for this repo's profile/DFX design, see [profile_and_logging_design.md](profile_and_logging_design.md).
