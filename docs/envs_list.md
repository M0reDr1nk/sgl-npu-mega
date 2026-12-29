# Environment Variables

Runtime and build environment variables read or enforced by `sgl-npu-mega`.

## 1. Plugin mode, routing, and warmup

| Variable | Default | Reader | Description |
| --- | --- | --- | --- |
| `SGLANG_NPU_MK_DRAFT_DECODE` | `1` | `integration/policy.py` | Enable MegaKernel execution for NextN draft (boolean via `env_flag(..., strict=True)`; must be enabled when fused draft is enabled). |
| `SGLANG_NPU_FUSE_DRAFT_DECODE` | `1` | `integration/policy.py` | Fused whole-round draft when true, stepwise single-step draft when false (boolean via `env_flag(..., strict=True)`). |
| `SGLANG_NPU_MK_EXPERT_POOL` | `0` | `integration/policy.py` | Opt-in expert pooling for GLM target verification. `PxEy` keeps the Top8 of the first x positions per request (1 to steps + 1, including the anchor); each remaining position contributes its top y (0–8) and selects eight from the batch pool. `0` disables it and `1` means `P2E2`. `scripts/launch.sh --speculative-expert-pool-config '{"protected_positions":2,"suffix_experts":2}'` overrides this variable. |
| `SGLANG_GLM52_MK_P2P_POLICY` | `1` | `models/glm52/glm5_2_collectives.py` | Apply the GLM-5.2 P2P OneShot ceiling of 384 KiB and TwoShot up to 2 MiB during capture when fixed Vector lanes are supported (boolean via `env_flag(..., strict=True)`; `0` keeps the default policy). |
| `SGLANG_NPU_MK_TP_VOTE` | `replicated` | `integration/binding.py` | Per-step TP vote policy (`replicated`, `auto`, or `always`; parsed via `env_choice`, PD decode forces `always`). |
| `SGLANG_NPU_MK_STAGE_PREWARM` | `1` | `integration/graph_backend.py` | Prewarm serving metadata staging after capture (boolean via `env_flag(..., default=True)`). |
| `SGLANG_NPU_MK_SESSION_WARMUP` | `1` | `integration/graph_backend.py` | Replay each Session once on temporary KV before publication (boolean via `env_flag(..., default=True)`). |
| `SGLANG_NPU_MK_SESSION_WARMUP_COUNT` | `1` | `integration/graph_backend.py` | Number of capture-time warmup replays (non-negative integer). |
| `MK_PROFILE_FOLLOW_SGLANG` | `1` | `integration/profile_follow.py` | Follow SGLang `/start_profile` / `/stop_profile` windows to capture BladeRT traces (boolean via `env_flag(..., strict=True)`). |
| `SGLANG_PROFILE_V2` | `0` | `integration/profile_follow.py` | Host SGLang v2 profiler switch; when enabled, `profile_follow` disables itself cleanly because only SGLang v1 profiling is supported. |
| `MK_PROFILE_MAX_STEPS` | `2` | `integration/profile_follow.py` | Max MK steps captured per profile-follow window (unsigned integer; `0` disables step limit). |
| `MK_PROFILE_DIR` | `<operator_home>/tools/profile` | `integration/graph_registry.py` | Directory for legacy `dag_nodes_*.txt` dumps. |
| `MK_FUSED_DRAFT`, `SGLANG_ASCEND_DRAFT_MODE` | Unset (retired) | `integration/policy.py` | Retired switches; setting either raises `ValueError` directing callers to `SGLANG_NPU_FUSE_DRAFT_DECODE`. |

## 2. Host and BladeRT contract

| Variable | Default | Reader | Description |
| --- | --- | --- | --- |
| `SGLANG_PLUGINS` | Unset | SGLang `srt/plugins` | Plugin allowlist; when set, must include `npu_megakernel`. |
| `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` | `0` | `integration/policy.py` | Must be `0` for MegaKernel admission (set to `0` by `scripts/launch.sh`). |
| `SGLANG_ENABLE_EMBED_REPLICATION` | `1` (launch) | SGLang embedding layer | Input embeddings must be replicated across TP ranks. |
| `SCHEDULING_MODE` | `static` | `bladert` / `integration/policy.py` | BladeRT scheduling mode on Ascend 950 (`static` or `dynamic`; read once at import). |
| `MK_CACHE_DIR` | `${XDG_CACHE_HOME:-~/.cache}/megakernel` | `bladert` | Persistent native sub-function compilation cache root. |
| `MK_DISABLE_MEMORY_REUSE` | Unset | `bladert` | Set to `1` to disable intra-graph/workspace memory reuse. |
| `MK_LOG_PATH` | Unset | `bladert` | Host C++ runtime `PK_ERR` log path (split per PID). |

## 3. Troubleshooting and audit (off by default)

Do not enable these switches during latency benchmarks or production serving:

| Variable | Default | Reader | Description |
| --- | --- | --- | --- |
| `MK_AUDIT_DIR` | Unset | `integration/binding.py` | Writes weight and KV binding layout snapshots to `<dir>/tp<rank>/bind-<role>.json` at build time. |
| `MK_DISPATCH_LOG_EVERY` | `0` | `integration/binding.py` | Logs cumulative route counts every N dispatches (`0` disables). |
| `MK_VOTE_TIMING` | Unset | `integration/routing.py` | Logs TP vote `all_reduce` duration (read once at import). |
| `MK_GLM52_MTP_DEBUG` | Unset | `models/glm52/glm5_2_mtp_graph.py` | Prints `ForwardBatchInfo` shape fingerprints during MTP graph capture. |

## 4. Build, launch, and test scripts

| Script | Variables |
| --- | --- |
| `scripts/build.sh` | `PYTHON`, `JOBS`, `ENABLE_PRE_DISPATCH`, `ENABLE_PLATFORM_A5` |
| `scripts/set_env.sh` | `CANN_DIR`, `ASCEND_TOOLKIT_HOME`, `SG`, `ARCH_PREFIX`, `PYTHONPATH`, `SCHEDULING_MODE` |
| `scripts/launch.sh` | `MODEL` (required), `STEPS`, `MEM`, `CONTEXT_LENGTH`, `HOST`, `PORT`, `PYTHON`, `MAX_RUNNING_REQUESTS`, `CUDA_GRAPH_BS` |
| `tests/operators` / `tests/e2e` | `DEVICE_ID`, `MODEL`, `SGLANG_NPU_MEGA_HOST_CONTRACT` |

Boolean switches in `sgl-npu-mega` are parsed uniformly via `sgl_npu_mega.integration.env.env_flag` (`1/true/yes/y/on` and `0/false/no/n/off`; empty values count as unset). Integer switches use `env_int`, and enum switches (`SGLANG_NPU_MK_TP_VOTE`) use `env_choice`.
