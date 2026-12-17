# sgl-npu-mega environment variable list

This document summarizes, by purpose, the environment variables that the `sgl-npu-mega` layer reads, writes or depends on. The plugin's runtime switches, profile/dump/debug variables, and script and CI variables are all here; for cross-repository variables the actual reader is marked.

It does not include benchmark's private variables (see `benchmark/docs/runbook.md`) or BladeRT's own development variables (see [Blade-private `docs/api-reference.md`](../Blade-private/docs/api-reference.md)); it only lists the parts that plugin behavior actually depends on.

## 1. Plugin mode and routing

| Variable | Default | Read / written by | Description |
| --- | --- | --- | --- |
| `SGLANG_NPU_MK_DRAFT_DECODE` | Follows `SGLANG_NPU_FUSE_DRAFT_DECODE` when unset | Read by `integration/policy.py`; written by `scripts/launch.sh` | Whether MK executes the draft; only `0/1` are accepted, other values raise an error; must be `1` when `FUSE=1` |
| `SGLANG_NPU_FUSE_DRAFT_DECODE` | `0` | Read by `integration/policy.py`; written by `scripts/launch.sh` | `1` takes the `fused` mode, `0` takes the `stepwise` mode; other values raise an error |
| `SGLANG_NPU_MK_TP_VOTE` | `replicated` | Read by `integration/binding.py` | Per-step TP vote policy: `replicated` / `auto` / `always`; PD decode forces `always` and ignores the environment value; other values raise an error |
| `SGLANG_NPU_MK_STAGE_PREWARM` | `1` | `integration/graph_backend.py` | Precompile serving staging. Disable with `0`, `off`, `false` or `no`. |
| `SGLANG_NPU_MK_SESSION_WARMUP` | `1` | `integration/graph_backend.py` | Replay before publishing a Session. Disable with `0`, `off`, `false` or `no`. |
| `SGLANG_NPU_MK_SESSION_WARMUP_COUNT` | `1` | `integration/graph_backend.py` | Replay count. Negative values become zero, invalid input defaults to one. |

GLM-5.3-Flash uses `SGLANG_NPU_MK_STAGE_PREWARM` for Verify and fused Draft Triton staging. For eligible static Sessions, the first warmup launch runs Blade static tuning. Additional launches replay the same runtime. Disabling Session warmup or setting the count to zero skips tuning and replay. If static tuning is unavailable or disabled, these strategies skip the warmup sequence. TP ranks must agree on the count.

## 2. Host contract and admission

| Variable | Default | Read / written by | Description |
| --- | --- | --- | --- |
| `SGLANG_PLUGINS` | Unrestricted | Read by SGLang `srt/plugins` | General plugin allowlist; when set it must contain `npu_megakernel`, otherwise the plugin is not loaded |
| `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` | `0` | Read by `integration/binding.py`; written by `scripts/launch.sh` | When non-zero, the MK binding refuses to install; the service launch script sets it explicitly to `0` |
| `SGLANG_ENABLE_EMBED_REPLICATION` | `1` (written by launch) | Written by `scripts/launch.sh`; read by the sglang host `layers/vocab_parallel_embedding.py` | The embedding must be replicated; the plugin only references this variable name in its error message |
| `SCHEDULING_MODE` | `static` | Read by `bladert.graph.compile.scheduling` (once at import); read by `integration/policy.py`; written by `scripts/set_env.sh`, `scripts/launch.sh`, `scripts/ci/env.sh` | Native capture supports `static` and `dynamic` on Ascend950. Restart the process after changing this setting. |
| `MK_SOURCE_DIR` | Auto-discovered | Read by `bladert.graph.paths` | BladeRT package root override; usually no need to export it, and the deployment documentation does not recommend presetting it |
| `MK_CACHE_DIR` | `${XDG_CACHE_HOME:-~/.cache}/megakernel` | Read by BladeRT `graph/compile/cache_paths.py` (once at import) | L4 compile cache root; pointing it at an existing cache directory reuses compiled artifacts |
| `MK_DISABLE_MEMORY_REUSE` | Unset | Read by the BladeRT builder `memory_planner.cpp`, `buffer_manager.h`, and `runtime.py` | Only turns off memory reuse (intra-graph reuse and cross-graph workspace sharing) when set to `1` (`0`/`true`/empty string have no effect) |
| `MK_LOG_PATH` | Unset | Read by BladeRT runtime `logger.h` | host log path of `PK_ERR`; split by process PID, written in append mode |
| `MK_DUMP_ENABLE` | Unset | Read by BladeRT `graph/capture/dag.py` | Checks whether the current `_bladert` has tensor-dump capability; it is not the trigger switch of `MK_DUMP_*` |

The full descriptions of `MK_SOURCE_DIR`, `MK_CACHE_DIR`, `MK_DISABLE_MEMORY_REUSE` and `MK_LOG_PATH` are in [Blade-private `docs/api-reference.md`](../Blade-private/docs/api-reference.md); the plugin only consumes BladeRT's conventions.

## 3. Profile follow window

### 3.1 Follow and window control

| Variable | Default | Read / written by | Description |
| --- | --- | --- | --- |
| `MK_PROFILE_FOLLOW_SGLANG` | On | Read by `integration/profile_follow.py` | `1/on/true/yes/y` installs follow; `0/off/false/no/n` does not install; other values raise an error and nothing is installed |
| `SGLANG_PROFILE_V2` | Unset | Read by `integration/profile_follow.py` | When true, follow is not installed and an error is printed; the plugin does not support v2's stage state machine |
| `MK_PROFILE_DIR` | `operator_home()/tools/profile`, then falling back to `<cwd>/tools/profile` | Read by `profile_dir()` of `integration/graph_registry.py` | Source/output directory of the old DAG dump; the graph build dump and the stop-time copy share the same fallback chain |
| `MK_PROFILE_MAX_STEPS` | Written as `2` when the follow window has not set it | Read by `integration/profile_follow.py`; read by BladeRT `pk_launch.cpp` | Cap on AICore static launch capture steps per graph; an explicit `0` is unlimited; an invalid value only closes this MK window. Under C0, C++ treats an unset value as unlimited |
| `MK_PROFILE_WINDOW_ID` | Auto-generated per window | Written by `integration/profile_follow.py`; read by BladeRT `pk_launch.cpp` | Internal window ID generated by `/start_profile`; C++ resets the per-graph step counters based on it; manual setting is not recommended |
| `MK_PROFILE_STRICT` | Off | Read by BladeRT `runtime/src/inc/host/profile_export.h` | Returns upward when device profile export/validation fails, for CI fail-fast; by default it only records and the service continues |
| `MK_HOST_PROFILE_MAX_MB` | `1024` | Read by BladeRT `runtime/src/inc/host/host_prof.h` | host profile buffer limit (MiB), hard limit `16384`; invalid values fall back to the default |

### 3.2 Written by the plugin inside the window, read by BladeRT

These variables are overwritten from the snapshot by `open_window()`, and restored to their pre-start values after `close_window()`:

| Variable | Value inside the window | Description |
| --- | --- | --- |
| `ENABLE_PROFILE` | `ON` | Master switch for host profiling |
| `ENABLE_PROFILE_AICORE` | `ON` | AICore capture; overrides the `OFF` from startup |
| `PROFILE_FILTER_LEVEL` | `setdefault 0` | Keeps the original value when it was already set before startup; `0..5` is clamped by BladeRT when out of range |
| `MEGA_PROFILE_OUTPUT_DIR` | `<capture>/bladert` | Output root of this SGLang capture |
| `MEGA_PROFILE_HOST_OUTPUT_DIR` | `<capture>/bladert/host` | host profile file directory |
| `MK_PROFILE_MAX_STEPS` | The validated step count | Default `2`; an explicit `0` is unlimited |
| `MK_PROFILE_WINDOW_ID` | `<pid>:<profile_id>` | Internal window identifier |

For the output directory, status file and trace conversion inside the window, see [profile_usage.md](profile_usage.md) and [profile_and_logging_design.md](profile_and_logging_design.md).

## 4. Dump, debugging and audit

| Variable | Default | Read / written by | Description |
| --- | --- | --- | --- |
| `MK_DUMP_MODE` | `semantic` | Read by `models/glm52/glm5_2_dump.py` | `semantic` / `ops` / `both`; only takes effect when `dump_layer_outputs()` is called explicitly; the service process never triggers it automatically |
| `MK_DUMP_LAYERS` | Empty | Read by `glm5_2_dump.py` | Layer filter, for example `0,2-4`; only applies to the `layerN` stage |
| `MK_DUMP_NAME_REGEX` | Empty | Read by `glm5_2_dump.py` | Filters by dump name regex; an invalid regex raises `re.error` |
| `MK_DUMP_INPUTS` | `1` | Read by `glm5_2_dump.py` | `0/false/no/n/off` turns it off; parsed by `env_flag()` |
| `MK_DUMP_WEIGHTS` | `0` | Read by `glm5_2_dump.py` | `1/true/yes/y/on` turns it on; parameter tensors are only written after it is on |
| `MK_GLM52_MTP_DEBUG` | Empty | Read by `models/glm52/glm5_2_mtp_graph.py` | Prints shape fingerprints when MTP composes `ForwardBatchInfo` |
| `MK_GLM52_WEIGHT_DEBUG` | `0` | Read by `models/glm52/weight_loader.py` | Prints weight loading debug information |
| `MK_VOTE_TIMING` | Empty | Read by `integration/routing.py` (once at import) | Prints the `all_reduce` duration of the TP vote; used to locate vote overhead |
| `MK_DISPATCH_LOG_EVERY` | `0` | Read by `integration/binding.py` | Logs one routing count line every N dispatches; a non-negative integer, `0` turns it off |
| `MK_AUDIT_DIR` | Unset | Read by `integration/binding.py` | Writes weight and KV binding layouts to one JSON file per TP rank and role during binding build. |
| `SGLANG_GLM53_FLASH_MK_STATIC_TUNING` | `1` | Read by `models/glm53_flash/glm53_flash_bridge.py` | Strict boolean controlling startup static tuning on GLM-5.3-Flash Target and Draft graphs; invalid values fail across TP ranks. |
| `SGLANG_GLM53_FLASH_MK_FUSE_KDA` | `1` | Read by `models/glm53_flash/glm53_flash_target_graph.py` | Set to `1` (default) to enable fused Verify `kda_conv_recurrent_onorm` for `width in (4, 6, 8)`; set `0` before capture to use the native chain. |
| `SGLANG_GLM53_FLASH_MK_DRAFT_LOCAL_TOP1` | `1` | `models/glm53_flash/glm53_flash_compat.py` | Draft Suffix prepares and uses a packed BF16 AllGather of local winners at 1–16 rows with ordered, unpadded TP vocabulary shards. Set `0` to gather the full vocabulary. |
| `SGLANG_GLM53_FLASH_MK_DIRECT_ROUTE` | `0` | `models/glm53_flash/glm53_flash_compat.py` | Enable AscendC routing in Target and Draft MK captures for group-list type 1, quant mode 3, and at most 512 routes. Target Verify also requires batch size at most 8. Other shapes and missing payloads use SDK routing. |
| `SGLANG_GLM53_FLASH_MK_DSA_MASKED_SCATTER` | `0` | `models/glm53_flash/glm53_flash_compat.py` | Record aliased masked DSA KPool updates and protect physical KV slot zero in Verify. Missing payloads and unsupported shapes use the existing cache updates. |
| `SGLANG_GLM53_FLASH_MK_KDA_DIRECT_STATE` | `0` | `models/glm53_flash/glm53_flash_compat.py` | Let fused Target Verify KDA read committed recurrent state directly. Preseed is skipped when every KDA layer in the bucket uses the direct kernel. Requires `SGLANG_GLM53_FLASH_MK_FUSE_KDA=1` and the direct kernel payload. |
| `SGLANG_GLM53_FLASH_MK_SHARE_DRAFT_PAGES` | `0` | `models/glm53_flash/glm53_flash_compat.py` | Share the read-only page table in Draft Suffix when every captured step uses the same table. Replay validates the shared view when staging general metadata. |

Set the GLM-5.3-Flash performance switches before startup to rebuild the corresponding capture and staging plans. Use the same settings across TP ranks. These switches use strict boolean parsing.

For the build capability check of dump, see `MK_DUMP_ENABLE`; for the full operating instructions, see [debug.md](debug.md).

## 5. Launch, build and CI scripts

This group is mainly for development/build/deployment scripts; the service process usually does not read them.

| Script | Variables | Description |
| --- | --- | --- |
| `scripts/launch.sh` | `MODEL`, `STEPS`, `MEM`, `CONTEXT_LENGTH`, `HOST`, `PORT`, `PYTHON`, `MAX_RUNNING_REQUESTS`, `CUDA_GRAPH_BS`, `MODEL_PROFILE`, `TP_SIZE`, `CHUNKED_PREFILL_SIZE` | `MODEL` is required; `MODEL_PROFILE` (`auto`/`glm53`/`glm53_flash`) selects profile defaults (`glm53_flash` uses `MEM=0.65`, `CONTEXT_LENGTH=131072`, `TP_SIZE=8`, `CHUNKED_PREFILL_SIZE=8192` and requires `SGLANG_OPT_FUSE_MHC_POST_PRE=0`). |
| `scripts/set_env.sh` | `CANN_DIR`, `ASCEND_TOOLKIT_HOME`, `SG`, `ARCH_PREFIX`, `PYTHONPATH`, `SCHEDULING_MODE` | CANN root, BladeRT import, sglang source tree, architecture prefix, development tree PYTHONPATH, scheduling mode |
| `scripts/build.sh` | `PYTHON`, `JOBS`, `ENABLE_PRE_DISPATCH`, `ENABLE_PLATFORM_A5/A3`, `PIP_DISABLE_PIP_VERSION_CHECK` | Interpreter, parallelism, pre-dispatch, platform switches and pip version check |
| `scripts/ci/env.sh` | `DEVICE_ID`, `CI_DEVICE_IDS`, `OP_TEST_MULTI_RANK`, `ALLGATHER_STRESS_ITERS`, `OP_TEST_STALL_SEC`, `OP_TEST_WALL_SEC`, `FORWARD_STALL_SEC`, `CI_DEVICE_POLL_SEC`, `MEGA_KERNEL_HOME`, `SGL_NPU_MEGA_ROOT`, `SCHEDULING_MODE`, `PYTHON` | CI card selection, multi-card/operator tests, timeouts and watchdogs, repository root and build output root |
| `tests/models` | `MODEL`/`MODEL_PATH`, `ENABLE_PROFILE`, `RANK`/`WORLD_SIZE`/`TORCHELASTIC_*` | Test model path, profile switch and torchrun topology |
| `tests/operators` | `DEVICE_ID` | Single-card operator test selects the NPU device |

`DEVICE_ID` is only used in tests/CI and does not enter the plugin runtime list. For the full CI parameters, see [ci.md](ci.md).

## 6. Parsing rules

The plugin uniformly uses `integration/env.py`:

- `env_flag(name, default, strict)`: true is `true/1/yes/y/on`, false is `false/0/no/n/off`; an empty value is treated as unset. With `strict=True`, an invalid value raises `ValueError`, otherwise it falls back to the default.
- `env_int(name, default, minimum, maximum, strict)`: decimal integer; an empty value is treated as unset, and upper and lower bounds are supported; an invalid value raises `ValueError` when `strict=True`, otherwise it falls back to the default.

Reserved dedicated parsing:

- `SGLANG_NPU_MK_DRAFT_DECODE` / `SGLANG_NPU_FUSE_DRAFT_DECODE`: only `0/1` are accepted; invalid values raise an error.
- `MK_PROFILE_MAX_STEPS`: only uint64 decimal digits are accepted; an invalid value only closes this MK window.
- `MK_PROFILE_FOLLOW_SGLANG`: uses `env_flag(strict=True)`; an invalid value logs an error and refuses to install follow.

## 7. Ownership quick reference

- sgl-npu-mega L2: mode, routing, admission, profile follow, dump/audit control.
- sgl-npu-mega L3 (GLM52): `MK_DUMP_*`, `MK_GLM52_MTP_DEBUG`, `MK_GLM52_WEIGHT_DEBUG`.
- sgl-npu-mega scripts/CI: launch, build and test variables.
- sglang: `SGLANG_PLUGINS`, `SGLANG_ENABLE_*`, `SGLANG_OPT_*`, `SGLANG_PROFILE_V2`.
- megakernel/BladeRT: `SCHEDULING_MODE`, `MK_SOURCE_DIR`, `MK_CACHE_DIR`, `MK_DISABLE_MEMORY_REUSE`, `MK_LOG_PATH`, `MK_DUMP_ENABLE`, `MK_PROFILE_STRICT`, `MK_HOST_PROFILE_MAX_MB`, and the variables read by the profile window.
- benchmark: `BENCH_*`, `BENCH__<dotted>`, `AIS_BENCH_DATASETS_CACHE`, maintained only in the benchmark documentation.
