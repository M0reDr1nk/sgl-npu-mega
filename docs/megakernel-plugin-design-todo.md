# 统一设计：本分支待办与代码/设计差异对照

> 2026-12-08 建立并复核。来源：统一设计 §13 的 D-1…D-10 差异记录，以及 §9.2 / §10 / §11 的 M、I、B、N 条目。
>
> 本文只保留**尚未对齐**的项。已经回改文档或已有裁决的差异不再单列：D-4 / D-5 / D-6 / D-7 / D-8 已回改设计；D-1 的文档已按代码更新，去 hook 化本身（A2）已于 2026-12-08 落地；D-9 已决策（见 B3）。「实现与预期有落差、但不属设计冲突」的项（`SCHEDULING_MODE` 静默禁用、SHMEM 构建期门禁、旧文档基线过期）仍记录在设计 §9.2 / §12.7。
>
> 状态取值：`TODO` 未开始 / `WIP` 进行中 / `BLOCKED` 等跨仓或设备 / `DONE` 已完成。
>
> 2026-12-08 验证轮次：C1–C4 已做三仓 + 已安装 site-packages 的静态核对（未占卡），结论见 §4 与 §5；B2 单测已补（`7b149f7`）、B4 已补行（sglang 工作区）；A1 的「需跨仓」前提已被证伪（见 A1 行）。

## 0. 总览

| 分组 | TODO | BLOCKED | DONE | 合计 |
| --- | --- | --- | --- | --- |
| A. 设计更合适、代码未做 | 1（A5） | — | 3（A1、A2、A6） | 4 |
| B. review 遗留 | 1（B1） | — | 3（B2、B3、B4） | 4 |
| C. 需设备或实测 | 2（C2、C4） | — | 2（C1、C3） | 4（C5 见 known_issues） |

优先级：**P1 插件内收尾（B1、A5）→ P2 文档 → 设备量测（C2）**（A1、A2、A6 已 DONE；上游化不再作为诉求，fork 分支即部署基线）。

## 1. 差异结论速查（代码 vs 设计）

| 待办 | 关联记录 | 差异结论 | 以哪边为准 |
| --- | --- | --- | --- |
| A1 | §0.2.2 的 I1/I2 行 / M8 / I1–I2 | **已对齐**：门禁现在在 resolution 期（`handle_other_validations`）与 `prepare` 两处都跑；arg-time 只提前 **warning**（不 fail-fast），宿主回退原生 NPU，`prepare` 语义不变 | 设计（resolution 期校验）；实现挂在 `handle_other_validations` 而非 `handle_platform_defaults`（证据见 §2 A1 行） |
| A2 | §10.5.1 / M5 / D-1 | **已落地**：两个 AROUND hook 删除；宿主两个声明式槽（`owns_draft_round` / `run_draft_step`）+ `MegaGraphBackend` 托管单步 Session；`ModelCache` 一并删除 | 设计（候选 2 的最小形态：宿主给「返回 logits」的接缝）；候选 1（插件跑宿主采样尾段）判定不可行且未采用 |
| A5 | M7 | 代码保留 `sglang_fused_extend_abi = 2` / `forward_mtp_sequence`，无服务调用点 | 设计：删除或明确标为「未开放」 |
| A6 | §10.5.1 | **已裁决并落地**：A2 走的是宿主新增的 `owns_draft_round` / `run_draft_step` 两个槽，而不是 `run_draft_loop`（后者只在捕获期调用，无法承载 eager 单步） | 代码（`run_draft_loop` 仍未使用，见 §10.5.1） |
| B1 | D-3 | 两侧签名已对齐，插件多一个没人传的 `shape_key=None`（`a64b0c3` 为旧 worker 兼容引入） | 代码：删参数、key 恒由插件重建，补 key 等价单测 |
| B2 | D-2 | 代码用 capture hook 取真实 batch；契约已由单测锁定 | 代码：补单测锁签名 —— **已做**（`7b149f7`） |
| B3 | D-9 | 插件钉 `blade==0.3.2`，与 megakernel `code/ascendc-payload-name` 配套 | **已决策（2026-12-08）**：保持 0.3.2，一起合入 |
| B4 | D-10 / M13 | `plugin_kernels/npu/` 已存在，总表硬件行已补 | 文档：补一行 —— **已做**（sglang 工作区） |
| C1 | B8 / §11.1 | **原结论不成立**：captured-launch 生产者已随 native 执行层删除，`bindCapturedIo` 是死代码 | 代码：按「休眠能力」关闭，无需 dump |
| C2 | B19 | **原结论部分成立、因果说反**：生产路径上 `resize_(0)` 不执行；持有者不阻止释放，只会造成 use-after-free | 代码：需上机量的是 KV-B 重复占用，不是「是否释放」 |
| C3 | N5 | **描述与代码不符**：`capture_native()` 恰好一次且不可省；多出的是 MK 侧 1–2 次 `record()` forward | 代码：无多余宿主 forward；降级宿主捕获只是可选优化 |
| C4 | N7 | `_capture_inputs` 只有写和清，三仓 + site-packages 零读取点 | 代码：删除写与清（4 处改动），风险极低 |
| C5 | D-6 | 未解决项已收敛到 `known_issues.md` | 见该文档各条「下一步 / 待查」 |

## 2. A. 设计更合适、代码还没做

| # | 事项 | 代码证据（2026-12-08 核对） | 关联记录 | 归属 | 建议动作 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | arg-time 配置校验 | **已实现**：`sgl_npu_mega/integration/arg_gate.py` 的 `install_arg_gate()` 在 `register()` 里注册 `register_resolution_hook("handle_other_validations")`；wrapper 先 `previous(server_args)`，再对 `resolved_view(server_args)`（与 `prepare` 同一读法）跑 `linear_config_failures`，非空即 `logger.warning` 一次列全（同一原因集每进程一次），**不抛异常**——宿主继续用原生 NPU 路径服务，`prepare` 照旧 decline。**挂 `handle_other_validations`（`pipeline.py:389`）而不是 `handle_platform_defaults`（`:248`）**：门禁读的字段在 `:248` 之后仍会被改写——`page_size` 由 NPU 默认值（`:239`）、模型 override（`:259`，DSA + KPool 时声明 `128 * index_kpool`）与 `_page_size_default`（`:293`）声明，投机四参数由 `handle_speculative_decoding`（`:345`）声明；`:389` 之后的步骤（`:390`–`:417`）只声明 cuda-graph / chunked-prefill / 显存 / embedding 相关字段，不碰门禁读的 30 个字段。**只在 `device == "npu"` 且 `--enable-npu-megakernel`（宿主 `kernel_plugins/npu/__init__.py:5` 的 opt-in 开关）且架构属于插件已注册的两个时才检查**，其余一律放行（避免把「prepare 里温和 decline」变成「非本插件场景启动即失败」）。架构读不到（宿主没 memo `_model_config`）时只打 `logger.debug` 并放行。`prepare` / `open_role` / `linear_config_failures` 语义未改 | §0.2.2 的 I1/I2 行 / M8 / I1–I2 | 插件（无需跨仓） | 已按上述结论实现；单测 `tests/unit/test_arg_gate.py`（21 例，含 previous-first、一次列全、非 NPU/未开开关/其它架构不误拒、幂等、宿主缺机制降级、`register()` 不引入 torch/blade、warning 去重） | **DONE** |
| A2 | 分步 draft：patch 式 hook 换成声明式槽 | **已实现**：`integration/draft_step.py` 不再注册任何 hook，只留 `eligible` / `recorded_step` / `run_step`；`integration/draft.py` 的 `NpuEagleDraftRuntime` 实现宿主的 `owns_draft_round` / `run_draft_step`；`integration/binding.py` 的 `graph_backend()` 对 nextn + `native` 也返回 `MegaGraphBackend`；`graph_backend.py` 新增 `_step_sessions` / `_step_build` / `get_draft_step_graph` / `execute_draft_step`；`models/glm52/adapter.py` 新增 `capture_step_graph`；`ModelCache` 与 `forward_mtp_phase` 删除（§10.5.1 与 §0.2.1（ModelCache 行）） | §10.5 / §10.5.1 / M5 / D-1 | 插件 + 宿主（两个声明式槽） | 四元组约束的解法：接缝放在 `draft_forward` 的 per-step 循环内（宿主继续产出四元组），backend 只管 Session 生命周期；单测 `tests/unit/test_draft_step.py`（20 例）+ `tests/unit/test_graph_backend.py` 新增单步录放用例 + 宿主 `test_eagle_lifecycle.py` 新增 3 例 | **DONE** |
| A5 | draft extend 单步接入 / `fused_extend` 处置 | `models/glm52/glm5_2_mtp_runtime.py:369` 声明 `sglang_fused_extend_abi = 2`，`:371` 有 `forward_mtp_sequence`；sglang 与插件内均无调用点 | M7 | 插件 | 明确标为「未开放」或删除入口，避免死能力 | TODO |
| A6 | `run_draft_loop` 声明式槽 | 宿主 `eagle_draft_cuda_graph_runner.py:604` 仍在捕获期调用该槽；插件内无 `run_draft_loop` 引用 | §11.3 P2 | 跨仓 | **已裁决**：A2 采用宿主新增的 eager 单步槽，`run_draft_loop` 不启用（它只在捕获期被调用，无法承载 eager 单步）；本条关闭 | **DONE** |

## 3. B. 本次 review 产生、尚未处理

| # | 事项 | 代码证据（2026-12-08 核对） | 关联记录 | 归属 | 建议动作 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 插件残留 `shape_key=None` | `integration/draft.py:39-40` 的 `replay_draft_graph` 比宿主声明多一个 `shape_key=None`。来历：`f06961f` 最初就是必填 `shape_key`（旧宿主契约）；`a64b0c3`（2026-12-04）改为 `can_run_graph=False, shape_key=None`，docstring 写明「Older SGLang workers pass the completed shape_key directly」，并新增「`shape_key is None` 时插件重建 key」分支；宿主 `348a20381e` 之后只传 `can_run_graph`（`eagle_worker_v2.py:805`），该参数在受支持组合里恒为 `None`。设计形态：签名与宿主声明逐字一致、门禁只看 `can_run_graph`、key 恒由插件用 `_pad_to_bucket` / `_make_graph_key` / `_sampling_variant` / `_resolve_attention_variant` 重建 | D-3 | 插件 | 删参数；`:58` 门禁改为 `can_run_graph`；`:68` 的 `if shape_key is None:` 分支取消；同步改 `tests/unit/test_decode_loop.py:184` 的 `replay(shape_key=captured_key)`（唯一锁旧 worker 兼容路径的用例）；补单测断言「插件算出的 shape key 与宿主 `execute()` 选中的 key 相同」 | TODO |
| B2 | capture hook 契约无单测锁定 | `graph_backend.py:59-69` 向 `capture_head_hooks` 挂 `(runner, forward_batch)`、向 `capture_tail_hooks` 挂 `(runner, out, forward_batch, num_tokens)`；宿主 4 个调用点（`decode_cuda_graph_runner.py:1524`/`:1583`、`eagle_draft_cuda_graph_runner.py:439`、`eagle_draft_extend_cuda_graph_runner.py:423`）实测全部符合契约 | D-2 | 插件 | 补参数个数单测，宿主改签名时立刻失败 | **DONE**（`7b149f7`：`tests/unit/test_graph_backend.py` 新增两个用例，锁插件 hook 签名 + 宿主调用点 arity） |
| B3 | payload 改名与 blade pin 的耦合 | `pyproject.toml` 依赖 `blade==0.3.2`；本次出包验证 blade 0.3.2 + 插件 0.3.2 的 `ascendc_ops.so` / `artifacts.json: operator_so` / `moe_init_routing.o` 均正确解析 | D-9 | 决策 | **已定（2026-12-08）**：保持 `blade==0.3.2`，与 megakernel `code/ascendc-payload-name` 配套、一起合入；不改 pin | DONE（已决策） |
| B4 | sglang `plugin_kernels/README.md` 缺 NPU 行 | 总表已补 `| npu/ | --enable-npu-megakernel | sgl-npu-mega |`。顺带发现（未改）：同一 README 的「How a plugin runs」写 binding 在 argument resolution 期、权重加载前校验 spec，与 NPU 实际（权重/KV 就绪后 `prepare`）不符 | D-10 / M13 | 跨仓 | 补一行 `npu/` | **DONE**（已补，sglang 工作区未提交） |

## 4. C. 需要设备或实测才能定（2026-12-08 已做静态验证）

| # | 事项 | 验证结论与证据 | 关联记录 | 建议动作 | 状态 |
| --- | --- | --- | --- | --- | --- |
| C1 | `Session::bindCapturedIo` 未匹配的 8 字节槽语义 | **原结论不成立**：captured-launch 的唯一生产者 `record_captured_launch`（`megakernel/blade/graph/capture/dag.py:346-371`）在三仓 + site-packages **零调用点**；`ObserveLaunches` / `libmk_capture.so` 已随 native 执行层删除（`aux_mode.py:16-19`、`env.py:31`、`hccl_build.py:122`）。因此 `session.cpp:351` 的 `bindCapturedIo`、`session.cpp:445` 的 captured 分支、`runtime.py:418-421` 的 `prepare_captured` 全是死代码，**没有参数包可 dump**。槽表语义（供将来复活时用）：`placeholderOffsets` 精确等于 runtime 上报的 `rtPlaceHolderInfo_t` 全集，`addressSlotOffsets` 是**按值匹配**（捕获值恰等于某已注册张量地址）；未匹配槽必然存在 | B8 / §11.1 | 按「休眠能力」关闭，不再当技术债；可选最小加固：`Session::build()` 入口对 `provider == "captured"` 加断言/tripwire，或在 `session.h:39-51` 注释标注 dormant | **DONE**（已验证休眠） |
| C2 | KV-B 预处理是否真的释放原存储 | **部分成立、因果说反**：`host_owned` 由 `build.py:23-28` 从 `model.state_dict(keep_vars=True)` 的 `.detach()` 逐张量收集 storage 首地址，因此所有 live 权重必然在 `host_owned` 内 → `glm5_2_attention.py:398` 的 `source.data_ptr() not in kept` 为假 → **生产路径上 `resize_(0)` 不执行**（`build.py:31-57` 的重建分支当前不可达）。且 `UntypedStorage.resize_(0)` 不看引用计数（CPU 实测：持有者一起变 `data_ptr()==0`），所以「持有者阻止释放」是反的——`kept` / `host_owned_storages` 是**安全**护栏（防 use-after-free），不是活性护栏。真正待量的是重复占用：按 `model_args.py` 默认值估算 TP=8 时每 rank 约 **286 MB** HBM（`w_kc + w_vc` 与宿主 `kv_b` 并存） | B19 | 上机量一层 attention 的 `memory_allocated()` 前后差、`w_kc`/`w_vc`/`kv_b_proj.weight` 的 `data_ptr` 与 `nbytes`；把重复占用写进容量表 | TODO（上机量测） |
| C3 | 捕获前多跑一次宿主 forward | **描述与代码不符**：`capture_native()` 只在 `graph_backend.py:67`（`capture_inputs is None`）与 `:90`（`capture_inputs is not None`）两处调用且互斥，而 `MegaGraphBackend` 只由 `binding.py:203-219` 返回给 `DecodeCudaGraphRunner` / `EAGLEDraftCudaGraphRunner`，两者调用点都硬编码 `capture_inputs=None`（`decode_cuda_graph_runner.py:1620`、`eagle_draft_cuda_graph_runner.py:643`）→ **`:89-90` 对本 backend 不可达，宿主 forward 恰好 3 次（父类 2 warmup + 1 录图）**。多出来的是 MK 侧 `record()` forward（GENERIC 1 次、SHORT 2 次），属建 Session 的固有成本。`capture_native()` **不可省**：它是唯一产生 `_graphs[shape_key]` 的调用，被 fallback（`graph_backend.py:266`）、draft 主路径与 `can_run()` 硬依赖；hook 取 batch 也依赖它 | N5 | 无需删除；「把宿主捕获降级为一次 warmup」只是可选优化（可能释放 NPUGraph pool 显存，与 KI-007 相关），需同 shape 对比 `dag_nodes_target.txt` 逐行 diff，且必须全 TP rank 一起改 | **DONE**（结论已纠正） |
| C4 | `_capture_inputs` 只写不读 | **成立**：写 `glm5_2_kernel.py:402`，清 `graph_backend.py:136-140` + `glm5_2_kernel.py:419-421`；三仓 + site-packages 全量搜索零读取点（含反射式：`tensor_bind.py:116-124` 的字段扫描排除下划线名，megakernel `blade/graph` 无对应属性约定）；`reset_capture_inputs` 唯一调用方是 `graph_backend.py:136` | N7 | 删 4 处：`:402` 写、`:419-421` 整个 `reset_capture_inputs()`、`graph_backend.py:133-140` 整块（含 `:134-135` 注释与 `:139-140` 的死 `elif`）；`tests/` 无引用，无需改测试 | TODO（可执行） |
| C5 | `docs/known_issues.md` 的未解决条目 | KI-004（数值等价门禁定义待决）、KI-007（BS≥4 capture abort / OOM）、KI-009 A（首点被 `static_tune` 污染）、KI-012（短 ISL TTFT）、KI-013（类型注解，已在工作区修正为 `-> Tensor`） | D-6 | 见该文档各条「下一步 / 待查」 | 见文档 |

## 5. 2026-12-08 验证轮次的顺带发现（未处理）

| 发现 | 证据 | 影响 |
| --- | --- | --- |
| `note_opaque_launch()` 零调用 → `_opaque_count` 恒 0 → `log_skipped_launches()` 恒 no-op | `megakernel/blade/graph/capture/dag.py:330`、`:165` | 设计 §0.4.7「跳过的 launch 不进图」也没有实际生效路径 |
| `bindCapturedIo` 缺两张槽表的重叠检查（旧 `ArgumentImage.materialize` 有）、`writeCapturedU64` 不查 8 字节对齐 | `session.cpp:378-380`、`:341-347` | 仅在 C1 的死分支上可达；复活该路径前必须补。`resolveShmem*Ptr` 已随 Shmem 内存池整体删除 |
| `graph_backend.py:28` 的 `uses_capture_batch = True` 三仓无读取点 | `grep -rn uses_capture_batch` 只命中定义 | 死标志或给未来宿主契约预留 |
| `graph_backend.py:89-90` 对 `MegaGraphBackend` 不可达 | 见 C3 | 死分支 |
| `glm5_2_attention.py:486` 的无参懒调用若在 `mark_host_owned_storages` 之前触发，会把宿主活权重 `resize_(0)` 掉 | `:354-357`、`:486`；`tests/models/test_glm52_mtp.py:84` 就是无参调用 | 当前不可达（`build.py:114-121` 保证顺序），但是 use-after-free 形状的隐患 |
| 待办旧表述与代码不符 | `host_owned_storages` 唯一来源是 `build.py:23-28`（`weight_loader.py` 中没有）；`glm5_2_attention.py` 取 storage 在 `:383`、`resize_(0)` 在 `:398` | 已在本文 C2 行更正 |

## 6. 2026-12-08 上机验证记录

| 项 | 结果 |
| --- | --- |
| CI forward（4.9 容器，TP=2，真实权重 `GLM-5.3-W4A8C8-from-MXFP8`） | `ci.sh forward` exit 0；`test_glm52_forward.py` PASS（15 层 / 100 iters，`min=3.92 ms`、`steady_avg=3.95 ms`）；`test_glm52_mtp.py` PASS（两 rank 各 100 次 replay）。修复了离线 MTP 测试向 `unit.update` 多传 `num_spec_steps` 的问题（`32457a2`） |
| 分步 MK draft 服务路径（本机 8 卡，`mega_spec_no_fuse_draft`，MTP=5，ctx 16384） | `role=nextn mode=native` 8/8；`capture_draft_decode_step` 8/8；`replay_draft_decode_step` 8/8；`MK capture shape=… host=True generic=True short=True` 16 行；四类回退标记 0 命中 |
| 已知限制 | ① 准入硬要求 `tp_size == 8`，TP=2 时 MK 不装（arg_gate 会 warning + 回退原生）；391 GB 权重在 TP=2 下每 rank ~195 GB > 单卡 91.75 GiB，物理上也不可行 ② 只有 `padded bs == 原始 bs` 的 batch 用单步 Session，其余回宿主 eager ③ step Session 生命周期等于进程（宿主未对 EAGLE draft runner 调 `backend.cleanup()`） |
| 未完成 | GSM8K 100 题精度与 perf 数字：harness 用 subprocess 调 `aiperf` / `ais_bench`，需保证 `/usr/local/python3.12.15/bin` 在 `PATH`（见 `benchmark/docs/runbook.md` §6）；配置见 `benchmark/configs/runs/stage4_mk_stepwise_mtp5_tp8{,_bs2}.yml` |
