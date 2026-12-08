# Ascend MegaKernel 插件化接入 SGLang：统一设计

> 本文是 megakernel / sglang / sgl-npu-mega 三仓接入设计的**整合版**，整合对象见 §0.1。
>
> **设计点是否已被代码采用，见 §0.2 的采用状态总表**（✅ 已采用 / ⚠️ 部分采用 / ❌ 未采用 / 🗑 已否决）。读到任何旧文档的方案时，先查那张表。
>
> 事实基线：2026-12-07 的三个本地检出（§1.1）。本文的每条结论标注证据级别：
> **【码】** 已在代码里核对到文件与行；**【文】** 只有文档声明，未在代码里核对；**【推】** 由【码】/【文】推出，未经设备验证。
>
> **2026-12-07 修订**：已合入 sgl-npu-mega `develop` 的 `ba459b0`（README 重写 + 移除 Catlass 子模块）。受影响的结论已在 §1.1、§8.2、§9.2、§12 标注。
>
> **2026-12-08 修订（本次复核）**：基线推进到 `sgl-npu-mega` `develop@dcac073`，其中包含 `a1a9f62`（target 录图改走 capture-head hook、NextN 走 EAGLE tail hook、分步 draft 支持批量与 TP 投票）、`d420a6a`（dump 命名统一，`glm5_2_debug.py` → `glm5_2_dump.py`）、`50c8bc8`（注释英文化）与 benchmark 侧改动（`benchmark/agentx` 已移除）；本分支再叠加 ModelCache 下线、payload 改名与 0.3.2 版本对齐。宿主侧同步到 `sglang` `sgl_mega_npu_dev@0d4e51bd46`（声明式 draft 入口改为 `can_run_graph`、安装入口收口到 `install_npu_megakernel`、`npu/README.md` 写明两个 capture hook）。受影响的结论已在 §1.1、§1.2、§3.3、§3.4、§3.5、§4、§5.1、§5.4、§5.5、§5.6、§6.3、§8.1、§9.2、§0.2.1（I10 行）、§10.5、§10.6、§11.4 与附录更新。**本次复核发现的「设计与实现差异」逐条清单、分析与处理建议见 §13。**
>
> 出包与部署见 §12。
>
> 本文不替代上游 SGLang 的 `kernels/plugin_kernels/README.md` 与 `plugin_kernels/npu/README.md`——那两份是 L1 契约的权威说明，本文只做对照与补充。

---

## 0. 定位与文档地图

### 0.1 整合了哪些文档

原先关于「插件化接入」的设计散在 9 份文档里，且互相引用、互相覆盖。本文给出唯一现行口径，并给每份旧文档一个明确状态。**本文不删除任何旧文档**，只标注。

**`README.md`（`ba459b0` 重写）是当前最准确的单文件入口**：仓库边界、目录结构、环境要求、三仓安装顺序、`scripts/build.sh` 的六个步骤、部署自检、载荷解析顺序、launch 模式表、准入约束、CI、profile、运行期环境变量、已知遗留都在里面，；本文与 README 的分工：README 讲「怎么装、怎么跑、有哪些开关」，本文讲「为什么这么设计、哪层拥有什么、文档与代码哪里不一致」。

| 旧文档 | 状态 | 仍可引用的部分 | 处理建议 |
| --- | --- | --- | --- |
| `megakernel-plugin-layered-design.md`（3611 行） | **部分过时** | §0.4 现行方案 3；§2.2 的接口清单思路；§6 层间责任边界 | 保留 §0.4 与 §6，第 0–4 章、§3.8、§5.1 起、附录 B 标为历史（§10 逐条裁决）。长期应拆成「现行契约」+「历史方案存档」两份 |
| `SGLang接入.md`（2960 行） | **部分过时** | §1 对 sgl-nvidia-mega 的分析；§3.1 图 backend 方案对比；§3.2 投机方案对比 | §1 可作为 NV 对照资料保留；§2、§3.3、§4 的实施章节按 §10 裁决更新或标历史 |
| `接入实施计划.md` | **已过时** | §1 的三仓分工（需按 §10 修正挂载方式） | 标为历史。阶段 A–D 已被实际实现取代，§1 与 `layer_boundaries.md` §5 冲突 |
| `architecture.md` | **部分过时** | 仓库边界、双/三份图、编译与缓存、性能验证边界 | 算子层一节已按 §7 修正（2026-12-07）；Catlass/SHMEM 已整体移除的描述也已更新。README 已在「已知遗留」里点名它 |
| `layer_boundaries.md` | **现行** | 全文，尤其 §2.2 运行时对象、§2.4 三条执行缝、§5 明确不跨的东西 | 算子层（§3）与 `handoff` → `sglang_bridge` 命名均已修正（2026-12-07） |
| `megakernel_oss接入适配.md` | **已作废** | 无 | 文首已自标被取代（2026-11-26）。整篇标历史 |
| `megakernel_oss_python_refactor_sync.md`、`develop_merge_sync_plan.md` | **已完成记录** | 迁移过程与验证记录 | 标为迁移记录。`blockrt` → `blade` 已完成，操作步骤不再适用 |
| `models_glm52_design_drift.md`、`models_glm52_layout_remediation.md` | **整改已完成，文档未更新** | §1 所有权表；§2 过时文档清单；§6/§7 不改项 | 整改 P0–P4 已落地（§9.1），但文档仍写 `handoff.py`、`prewarm.py` 留在 glm52 等已变化的事实，需刷新 |
| `审核遗留.md` | **基线过时，未修项仍有效** | 「未修项」里仍成立的技术债（B8、B15、B19、N5、N7、N9、B21、B22、B23/B24、B27、B29、F10） | 基线表（sglang `codex/ascend-glm52-megakernel`、megakernel `codex/npu-graph-runtime`、子模块 pin）全部过时；F3 的结论已被代码推翻（§10） |
| `blockrt_backend_改造与混图.md`（1012 行） | **分析文档** | §0.1 方案 3 细化；§4 混图策略；§7 多引擎扩展 | 标为设计分析。`blockrt` 路径、`python/blockrt` 目录已不存在 |
| `packaging_and_wheel_build.md` | **现行（2026-12-07 重写，2026-12-08 更新）** | 全文 | 载荷名、目录树、变量表都已按实际代码更新；SHMEM 与 Catlass 已整体移除；运行期变量的权威清单移到 README，本文不再重复 |
| `ci.md` | **现行（2026-12-07 重写）** | 全文 | 按 `scripts/ci/` 与 `tests/` 的实际内容重写，参数分类、设备检查、超时变量都已对齐 |
| `known_issues.md` | **现行（2026-12-08 重写）** | 未解决条目全文 | 只保留 OPEN 项（KI-004 / 007 / 009 A / 012 / 013），已解决条目已删除；见 §11.2 |

megakernel 仓的 `docs/megakernel_oss_sync_adaptation.md` 是 L4 底座同步的权威文档，本文 §1.2 引用它，不重复其内容。

### 0.2 设计点采用状态总表（重点）

**读法**：本表把旧设计文档里的每个实质性设计点，与代码现状逐条对齐。**✅ 已采用** 表示代码按该设计实现，可直接作为现行口径；**⚠️ 部分采用** 表示只落地了一部分，括号里写清缺什么；**❌ 未采用** 表示代码走了另一条路，裁决见 §10；**🗑 已否决** 表示文档自身已否决或已被明确排除。

> 「出处」列写的是**旧文档**里的章节号（`megakernel-plugin-layered-design.md`、`SGLang接入.md` 等），不是本文的章节号；本文自己的章节引用一律写成「见 §x.y」。

#### 0.2.1 总体架构（`megakernel-plugin-layered-design.md`）

| 设计点 | 出处 | 状态 | 实际落点 / 说明 |
| --- | --- | --- | --- |
| 按「谁拥有什么」切四层（L1 宿主 / L2 对接 / L3 模型 / L4 runtime） | §0.0.2、§0.2 | ✅ 已采用 | 见 §2。`integration/` = L2，`models/glm52/` = L3，`blade` wheel = L4 |
| L2 + L3 合为一个 pip 包，L4 独立单包 | §0.2、§3.1 | ✅ 已采用 | `sgl-npu-mega` 单包 + `blade==0.3.2` wheel |
| L4 不认识 SGLang，可整体搬走 | §0.0.2 | ✅ 已采用 | 【码】`blade/` 无 sglang import |
| 三个设计原则：契约在前 / 能力下沉 / 能力逐项接入 | §0.0.3 | ✅ 已采用 | 契约见 §3；bucket 与 warmup 留在宿主 runner；target → draft 分阶段开放 |
| **方案 3：`MegaGraphBackend` 同一 shape 多份图** | §0.4、§5.0 | ✅ 已采用 | 【码】`integration/graph_backend.py`。**实际是三份**（`_graphs` + `_sessions` + `_short_verify_sessions`），文档写的「双份」少一份（§0.2.1（多份图行）） |
| 方案 1：关掉 SGLang 图 + MK 自持 `ModelCache` + `_Dispatch` 替换 `model.forward` | §0.4.1 | 🗑 已否决 | 代码未实施。target 与 MTP 两侧 `ModelCache` 均已删除（§10.5.1 与 §0.2.1（ModelCache 行）） |
| `sgl_npu_mega/plugins/` 十一文件包 | §0.1、§3.1.0 | ❌ 未采用 | 实际是 `integration/`（13 个文件），职责划分不同（§1.3） |
| `capture_backend.py` | §0.4.1、§5.0 | ❌ 未采用 | 实际是 `integration/graph_backend.py` |
| `region_primitives` / `_graphs` 改成 `list[GraphUnit]` | §0.4.1 | ❌ 未采用 | `_graphs` 仍是宿主的 NPU graph；Session 在插件私有表里 |
| L4 `GraphCache` / `PrewarmDriver` / `GraphKey` / W-TinyLFU | §5.0.3、§5.6 | 🗑 已否决 | 均未实现；`prewarm.py` 已从模型包删除 |
| `ModelCache` 留在模型源码、服务 replay 不查 | §5.0.4 | ✅ 已采用 | target 侧 2026-12-07 删除，MTP 侧 2026-12-08 随 §10.5.1 删除；服务 replay 现在确实不查缓存（§10.5.1 与 §0.2.1（ModelCache 行）） |
| 同一组 KV 不变量只在一处校验 | §0.4.4 | ✅ 已采用 | 【码】`sglang_bridge.accept` + `_validate_pool` |
| `§3.8` 的 `KvLayoutRegistry` / pool 薄子类 / resolver+adapter / RSA | §3.8 全节 | ❌ 未采用 | 实际是零拷贝视图 + 一次性校验，不换池、不子类化（§0.2.1（KV 行）） |
| 准入：捕获查结构、replay 再查 `greedy` | §0.4.5 | ✅ 已采用 | 【码】`Binding.target_route(capture=)` 分支 |
| TP 投票三模式 `replicated` / `auto` / `always`，PD 强制 `always` | §0.4.5 | ✅ 已采用 | 【码】`binding.py:128-141`、`routing.py` |
| 序列长度用 `window_fits`，上界 `page_slots() * page_size` | §0.4.5 | ✅ 已采用 | 【码】`policy.page_slots` / `window_fits` |
| 同一个 shape 再次捕获时先关旧 Session 再写 | §0.4.5 | ✅ 已采用 | 【码】`graph_backend._capture_session` 的 `previous` 处理 + `_close_unit` |
| 记录结束后 `rejected` 或多段则丢弃该 Session | §0.4.5 | ✅ 已采用 | 【码】`_session_or_none`（要求 `len(capture.segments()) <= 1`） |
| `unit.update` 地址对不上时 warning 并退回 NPU graph；`SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE=1` 时改为抛 | §0.4.5 | ❌ 未采用 | 【码】`_replay_target`（`graph_backend.py:277-278`）与 `execute_draft_graph`（`:353-354`）的 `unit.update` / `unit.replay` **都没有 try/except**，异常直接上抛；宿主 `plugin_kernels/npu/README.md` 也写明「Execution failures propagate to the caller」。文档设想的「逐 rank 静默退回 NPU graph」在 TP 下会造成路由分叉，反而更危险（§0.2.1（执行期失败行））。严格开关本身也是死变量 |
| 未匹配 8 字节槽保留捕获时的值（`note_opaque_launch`） | §0.4.7 | 🗑 路径休眠 | 2026-12-08 核实：captured-launch 生产者（`record_captured_launch` / `ObserveLaunches` / `libmk_capture.so`）已随 native 执行层删除，三仓 + site-packages 零调用点；`note_opaque_launch` 同样零调用 → `bindCapturedIo` 与「跳过的 launch 不进图」都没有生效路径（§11.1 B8） |
| PD 分页 draft KV（`draft_kv_ring`）只留扩展点 | §0.4.7、§7.6 | ✅ 已采用（按预留处理） | 【码】`pd_decode.py` 就绪条件要求 `draft_kv_ring is None` |
| `§0.0.4` 的三值 `--npu-mtp-mode`（`native`/`decode_loop`/`fused_extend`） | §0.0.4 | ❌ 未采用（§0.0.4 已按两个 env 改写） | 两个正交 env：`SGLANG_NPU_MK_DRAFT_DECODE` × `SGLANG_NPU_FUSE_DRAFT_DECODE`（§0.2.1（模式开关行））；`fused_extend` 有实现无调用点（§9.2 M7） |
| 兼容旧部署：旧 `MK_FUSED_DRAFT` 映射为整段 | §0.0.4 | ❌ 未采用（改为报错） | 【码】`policy.draft_mode()` 见到 `MK_FUSED_DRAFT` / `SGLANG_ASCEND_DRAFT_MODE` 即 `ValueError` |
| 附录 B 的「新增一个模型六步」 | 附录 B | ⚠️ 部分采用 | 实际是 `spec.py` + `sglang_bridge.py` + `build.py` + `adapter.py` + `register_spec`。附录 B 的 `kv_pool.py` / `metadata.py` / `test_contract.py` 步骤未采用 |

#### 0.2.2 宿主插桩点（`megakernel-plugin-layered-design.md` §1.3、`SGLang接入.md` §3.3）

| 插入点 | 设计 | 状态 | 实际落点 |
| --- | --- | --- | --- |
| **I1 / I2** | 参数解析期设默认值 + `config_disable_reasons` 一次列全后 fail-fast | ⚠️ 部分采用（2026-12-08） | 校验半边已实现：`arg_gate.py` 用 `register_resolution_hook("handle_other_validations")` 在参数解析期跑 `linear_config_failures`，**只 warning + 回退原生 NPU，不 fail-fast**；默认值半边（I1 的 `decode.backend=disabled`、`decode.bs` 快照）属已否决的方案 1，不采用（§0.2.2 的 I1/I2 行） |
| **I3** | `init_backend` 门控 | 🗑 判定不可达 | 未动 |
| **I4** | REPLACE `post_load_model` 构造 MK + 权重 handoff | ❌ 未采用 | 改为宿主 `install_npu_megakernel` → `install_megakernels`（`model_runner.py:1261`），插件不 patch 平台方法 |
| **I5** | `_Dispatch` 替换模型实例的 `forward` 属性 | ❌ 未采用 | decode/verify 走 graph backend；分步 draft 走宿主的 `owns_draft_round` / `run_draft_step` 两个声明式槽，不再 patch `ModelRunner.forward`（§10.5.1） |
| **I6** | REPLACE `KVCacheConfigurator._build_ascend_mla_kv_pool` 返回 packed FP8 子类 | ❌ 未采用 | 零拷贝视图，不换池（§0.2.1（KV 行）） |
| **I7 / I8 / I9 / I13 / I14 / I15 / I18** | 分页分配器 / KV dtype 登记 / 图 runner 类 / MoE executor / compile backend / attention backend / profile 默认值 | 🗑 判定不可达或不用 | 未动，与文档判定一致 |
| **I10** | 图 backend 工厂先问插件 | ✅ 已采用 | 【码】`runner_backend/utils.py:111` 宿主直接调 `npu_binding.graph_backend()`。**实现方式与文档不同**：文档写 AROUND 包 `resolve_decode_backend`，代码是宿主显式调用（§0.2.1（I10 行）） |
| **I11 / I12** | 投机 worker / 投机图 runner | ⚠️ 部分采用 | draft 走 `NpuEagleDraftRuntime`（宿主 `init_eagle_draft_runtime` 显式分支）；未替换 worker / runner 类。分步模式不再用 hook：宿主新增 `owns_draft_round` / `run_draft_step` 两个声明式槽，单步 Session 由 `MegaGraphBackend` 托管（§10.5.1） |
| **I16** | 自建 NPU spec registry（`register` / `spec_registered` / `find_spec`，三层键） | ⚠️ 部分采用 | registry **在宿主侧**（`plugin_kernels/npu/spec.py`），只有 `architecture` 一层键，没有 `model_type` 键，也没有 `spec_registered` 快速分流 |
| **I17** | 通用 `HookRegistry` | ✅ 已采用 | 【码】两处：profile 跟随（AFTER×2）、PD handoff（AFTER）；分步 draft 已改为宿主显式调用的声明式槽，不再用 AROUND（§10.5.1） |
| **I19** | worker warmup 通知 | 🗑 方案 3 不需要 | `capture_one` 已完成 warmup，未实现 |

#### 0.2.3 投机推理（`SGLang接入.md` §3.2）

| 设计点 | 状态 | 说明 |
| --- | --- | --- |
| 方案 5：decode loop 融合与不融合双模式，共用同一份单步 model | ✅ 已采用 | 融合 = `MegaGraphBackend.execute_draft_graph`；不融合 = `draft_step.py` 的单步 hook。开关是两个 env |
| 融合模式 sampler 在 loop 内，仅 top-1 | ✅ 已采用 | 【码】`SuffixProposer.identity_recurrent_sampling = True`；`can_decode` 要求 `greedy(batch)` |
| 不融合模式走 SGLang 全功能 sampler | ✅ 已采用 | 【码】`draft_step._eligible` 注释明确「不要求 greedy batch」 |
| extend 只换单步 model（路线 C） | ❌ 未采用 | draft extend 仍走宿主；`forward_mtp_sequence` / `sglang_fused_extend_abi` 有实现但无服务调用点（§9.2 M7） |
| 方案 4（extend loop 也融合） | 🗑 留作目标形态 | 未实施 |
| 多 rank 一致性由插件保证 | ✅ 已采用 | `all_admit` / `replicated_draft_decline` |

#### 0.2.4 图与缓存（`blockrt_backend_改造与混图.md`、`接入实施计划.md`）

| 设计点 | 状态 | 说明 |
| --- | --- | --- |
| blockrt 整图 backend 化（对齐 `BaseGraphBackend`） | ✅ 已采用 | `MegaGraphBackend(NPUCudaGraphBackend)` |
| 单张 `GraphUnit` + `capture_units`，插件捕获不自带缓存 | ✅ 已采用 | 接入实施计划阶段 A 已落地 |
| 混图：MK 算子与原生算子进同一张 Session | ✅ 已采用 | native `TiledOperator` 契约 + 单个按需手写的 AscendC 算子同图（§7） |
| 一个 shape 只留 `_graphs` 一份图（阶段 C 验收） | ❌ 未采用 | 实际三份；`capture_backend.py` 未建；两侧 `ModelCache` 已删（§10.5.1 与 §0.2.1（ModelCache 行）） |
| 方案 1 作为过渡阶段（阶段 B） | 🗑 未实施 | 直接走方案 3 |
| 多引擎扩展（vLLM 复用） | ❌ 未实施 | `blockrt_backend_改造与混图.md` §7 仍是设计 |

#### 0.2.5 执行与数据（`architecture.md`、`layer_boundaries.md`）

| 设计点 | 状态 | 说明 |
| --- | --- | --- |
| 权重零拷贝交给 runtime，宿主地址不变 | ✅ 已采用 | 【码】`build.py` 的 `host_owned` + `mark_host_owned_storages` + `Binding.build` 前后指针断言 |
| KV / request 表归宿主，插件只加视图 | ✅ 已采用 | 【码】`sglang_bridge._get_shared_cache` |
| 换池必须报错而不是静默回放 | ✅ 已采用 | 【码】`_shared_pool_id` 检查 + `tensor_bind` 持久地址校验 |
| Session 输出用预分配双缓冲交给宿主 | ✅ 已采用 | 【码】`graph_backend._copy_output` |
| 准入拒绝 `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` | ✅ 已采用 | 【码】`binding.open_role`；`launch.sh` 显式设 `=0` |
| 短上下文用逐 token `position + 1` 顺序前缀，范围受 `index_topk` 与 MTP 步数约束 | ✅ 已采用 | 【码】`sglang_bridge` 的 `short_verify` / `short_context_indices` |
| 长上下文 Draft 复用首步 QLI 时保持首步 KV 可见长度 | ✅ 已采用 | 【码】`NextNBridge.suffix` 的 `fixed_prefix` |
| 越过阈值切回通用图，不把短图用于长请求 | ✅ 已采用 | 【码】`target_route` 的 SHORT 条件含 `max(seq_lens) + steps + 1 <= index_topk` |
| `MK_CACHE_DIR` 指定进程统一缓存根 | ✅ 已采用 | 【码】`blade/graph/compile/cache_paths.py:8` |
| 每桶 capture 日志记录耗时与已分配显存增量 | ✅ 已采用 | 【码】`graph_backend.capture_one` 末尾 |
| 三仓分工：SGLang 持 bucket/warmup/`_graphs`，插件持 Session | ✅ 已采用 | `layer_boundaries.md` §1 |
| 插件不改 SGLang 源码、不 AROUND 包 `resolve_decode_backend` | ✅ 已遵守（2026-12-08） | decode/verify 遵守；分步 draft 的两个 AROUND hook 已删除，改为宿主显式调用的声明式槽（§10.5.1） |
| 服务回放不查 `Glm52MegaKernel.model_cache` | ✅ 已采用 | 见 §0.2.1 |
| 第二个模型新增 `models/<arch>/{spec,handoff,build}.py` + `register_spec` | ⚠️ 部分采用 | 目录与文件名不同（`sglang_bridge.py` 而非 `handoff.py`），`ModelConstraints` 参数化已就位 |

#### 0.2.6 尚未落地的设计点汇总（按优先级）

| 优先级 | 设计点 | 缺口 |
| --- | --- | --- |
| P2 | draft extend 单步接入（路线 C） | 未实现 |
| — | `fused_extend` | 有实现无调用点，应明确标为未开放（§9.2 M7） |

### 0.3 三条贯穿全文的判据

判断一段逻辑该放哪一层，用这三条（沿用分层设计 §6）：

1. **它是否依赖 SGLang 的类型或时点？** 是 → L1/L2；否 → L3/L4。
2. **它是否含某个模型的语义（层数、head 数、packed 布局、融合顺序）？** 是 → L3；否 → L2 或 `layers/`/`operators/`。
3. **它是否含设备执行原语（录图、Session、collective、编译缓存）？** 是 → L4；否 → 不进 L4。

---

## 1. 现状事实基线

### 1.1 三仓与依赖形态

| 仓 | 本地分支 | 关键事实 | 证据 |
| --- | --- | --- | --- |
| `sglang` | `sgl_mega_npu_dev`（`0d4e51bd46`，已推送 `origin`） | fork（`origin` = `M0reDr1nk/sglang`），领先 fork `main` **777 笔**，含 101 笔 NPU/Ascend/megakernel 相关提交；已 merge 过 upstream main。声明式 draft 入口、capture hook 契约与安装入口收口（§3.3、§3.5）都在这个分支上。旧的本地分支 `code/npu-contract-followups`（`025f3957d1`，`shape_key` 版签名）**已被 `348a20381e` 取代，不要再用** | `git rev-list --left-right --count origin/main...HEAD` |
| `megakernel` | `oss-sgl-npu-mega` | 顶层 Python 包是 `blade/`（不是 `python/blockrt`），`setup.py` version `0.3.2` | 【码】`megakernel/setup.py:239`、`megakernel/blade/graph/native.py` |
| `sgl-npu-mega` | `develop` | `version = "0.3.2"`，`dependencies = ["blade==0.3.2"]`，entry point `npu_megakernel = "sgl_npu_mega:register"` | 【码】`pyproject.toml:7-13` |

**L4 的消费方式已经换过两次**：`for-sgl-npu-mega` 子模块 → `megakernel_oss` → 现在的 **`blade` wheel**。`CMakeLists.txt:8-13` 写明算子编在 blade wheel 上。旧文档里所有「子模块 `3rdparty/megakernel`」「`blockrt==0.1.x`」「`python/blockrt/...`」的描述都已失效。

**本仓已无任何子模块**（2026-12-07 `ba459b0`）：`3rdparty/catlass` 与 `3rdparty/catlass_a5` 已删除，`3rdparty/` 目录整体不存在，`.gitmodules` 只剩一个 0 字节文件。**2026-12-08 起 Catlass 与 SHMEM 输入整体移除**：唯一的手写算子 `moe_init_routing` 既不 include `shmem.h` 也不 include 任何 Catlass 头，插件与 blade 都不再解析 `MK_CATLASS_ROOT` / `SHMEM_HOME_PATH`，`3rdparty/` 下也不再保留任何 vendored 树。将来新增 CUBE/MIX 手写算子若依赖 Catlass，需要重新引入头文件来源（子模块或 CANN 自带版本）并恢复 include 解析。

### 1.2 L1 契约在 fork 分支（部署基线）

【码】`sglang` 的 fork `main` 里：

- `python/sglang/kernels/plugin_kernels/` 有 `nvidia/`、`amd/`，**没有 `npu/`**；
- `python/sglang/srt/kernel_plugins/` 有 `amd/`、`nvidia/`，**没有 `npu/`**。

NPU 的两个契约文件（`plugin_kernels/npu/spec.py` 64 行、`srt/kernel_plugins/npu/binding.py` 76 行）、安装入口（`srt/kernel_plugins/npu/__init__.py:install_npu_megakernel`）与三个调用点（`model_runner.py:1261`、`runner_backend/utils.py:111`、`speculative/eagle_megakernel.py:165-170`）都只在 `sgl_mega_npu_dev` 上。

这是部署基线：NPU 契约只存在于 fork 分支，**不计划直接合入 SGLang 主线**；部署使用 `sgl_mega_npu_dev`，并定期 merge upstream main。

### 1.3 插件包实际结构

```text
sgl_npu_mega/
├── __init__.py            # register()：登记两条 spec 路径 + 装 profile / draft 钩子
├── _runtime_env.py
├── paths.py               # AscendC payload / MK_OPERATOR_HOME 解析
├── parallel.py            # ParallelTopology / ExpertPartition（零上层依赖）
├── integration/           # L2：跨模型公共接缝（严禁 import models/）
│   ├── binding.py         # Binding、open_role、replicated_target_decline
│   ├── policy.py          # ModelConstraints、部署门禁、greedy、page_slots、window_fits
│   ├── routing.py         # TargetRoute、agree_target_route、all_admit（无包内 import）
│   ├── graph_backend.py   # MegaGraphBackend（NPUCudaGraphBackend 子类）
│   ├── graph_registry.py  # record_graph / flush_graph_registry / dump_dag_nodes_to_file
│   ├── tensor_bind.py     # 地址快照、copy_into、三态 FieldBinder
│   ├── draft.py           # NpuEagleDraftRuntime（融合 draft 回放）
│   ├── draft_step.py      # 分步 draft 的两个宿主钩子
│   ├── pd_decode.py       # PD draft KV 就绪钩子
│   ├── profile_follow.py  # 跟随 SGLang profiler 开关 MK profiling
│   ├── audit.py           # 可选数值审计落盘
│   └── preflight_log.py
├── layers/                # communicator / layernorm / linear / moe / quant_linear
├── operators/
│   ├── native/            # 33 个 TiledOperator 契约（TORCH_CAPTURE）
│   ├── ascendc/           # moe_init_routing（BaseOp/@register）+ src/ + _payload.py
│   └── triton/            # 预留，随后加入 Triton 算子
└── models/glm52/          # L3：GLM-5.2 私有
    ├── spec.py            # TARGET / NEXTN + GLM52_CONSTRAINTS
    ├── sglang_bridge.py   # accept / target_shape_ok / Glm52PackedDecodeBridge / NextNBridge
    ├── build.py           # build_runtime（权重零拷贝 + host_owned 标记）
    ├── adapter.py         # Target = Glm52MegaKernel；NextN + SuffixProposer
    ├── model_args.py      # ModelArgsGLM5 / ForwardBatchInfo
    ├── target_metadata.py # NPU 侧 stage_target
    ├── glm5_2*.py         # 模型本体（kernel / layer / attention / mtp / mtp_graph / mtp_runtime / model / weights / state_dict / dump）
    └── weight_loader.py
```

**已不存在但旧文档仍在引用的**：`plugin.py`、`plugins/`、`handoff.py`、`dispatch.py`、`metadata.py`、`kv_pool.py`、`registry.py`、`capture_backend.py`、`prewarm.py`、`execute_only.py`、`profile_metadata.py`、`models/glm52/parallel.py`、`layers/activation.py`、`layers/elementwise.py`、`operators/python/`。

`glm5_2_debug.py` 已在 `d420a6a` 改名为 `glm5_2_dump.py`（dump 命名统一 + 删死代码），旧文档与旧脚本里的 `glm5_2_debug` 引用都已失效。`__pycache__` 与空壳 `tools/` 已在 2026-12-07 清理，`__pycache__/` 在 `.gitignore` 里，本地编译产生的字节码不属于仓库状态。

### 1.4 依赖方向与守卫

【码】`tests/unit/test_layer_boundaries.py` 用 AST 静态锁死三条：`integration/` 不得有 `models/` 子目录、不得 import `sgl_npu_mega.models`；`layers/` 不得 import `models`/`integration`；`operators/` 不得 import `models`/`integration`/`layers`。

【码】`integration/` 内部还有一条自持约束：`routing.py` 刻意不做任何包内 import，以免 `binding` / `draft` / `graph_backend` 之间成环（`routing.py:1-4`）。`binding.py` 对 `draft`、`graph_backend` 的 import 也都下沉到函数体内（`binding.py:196-197`、`216-217`）。

---

## 2. 四层架构与所有权（现行）

| 层 | 交付物 | 拥有 | 不拥有 | 实际代码位置 |
| --- | --- | --- | --- | --- |
| **L1** 宿主 | `sglang`（fork 分支） | bucket、warmup、`_graphs` 里的 NPU graph、`install_npu_megakernel` → `install_megakernels` 与 TP 预检、`NpuBinding` 契约、三个消费点、两个 capture hook 列表 | 任何 MK 逻辑、模型融合、Session 内部 | `kernels/plugin_kernels/npu/spec.py`、`srt/kernel_plugins/npu/{__init__,binding}.py`、`model_runner.py`、`runner_backend/utils.py`、`speculative/eagle_megakernel.py` |
| **L2** 对接 | `sgl_npu_mega/integration/` | 安装门控、热路径准入、`MegaGraphBackend`、跨 rank 投票、张量绑定原语、profile / draft 钩子 | `ForwardBatchInfo` 怎么填、kernel 实现、C++ Session、某个模型的布局 | `integration/*.py` |
| **L3** 模型 | `sgl_npu_mega/models/<arch>/` | 这个模型的融合、层、`accept`、从宿主 batch 与 KV pool 填 `ForwardBatchInfo`、单张图怎么录 | 跨模型的图登记、预热骨架、并行坐标、通用张量绑定 | `models/glm52/*.py` |
| **L3** 通用 | `layers/`、`operators/` | 跨模型的层；按实现分开的算子契约 | 某一个 decoder / attention、SGLang 类型 | `layers/*.py`、`operators/{native,ascendc}/*` |
| **L4** runtime | `blade` wheel（`megakernel` 仓） | `MegaCapture`、`GraphUnit`、Session、依赖图、原生子函数编译、设备静态调度、SDK 通信、`ModelCache` | 任何模型语义、任何宿主语义 | `blade/graph/{capture,compile,ops,cache,native}` |

**换框架时能搬走的是 L4。** L3 的 `models/` 与模型绑定，`layers/`/`operators/` 可外挂；L1/L2 与 SGLang 绑定，不追求复用。

**L4 已不再依赖 `ModelCache`。** 【码】target 侧 `model_cache` 已删除（2026-12-07）；MTP 侧 `self.graph_cache` 与 `forward_mtp_phase` 也已删除（2026-12-08，§10.5.1 / §10.5.1 与 §0.2.1（ModelCache 行））。target 录图走 `runtime.capture_target_graph`（`capture_units`）、融合 draft 走 `adapter.capture_suffix_graph` → `record_suffix`、分步 draft 走 `adapter.capture_step_graph` → `record_suffix`（Session 由 `MegaGraphBackend` 托管）。

---

## 3. L1 ↔ L2 契约（精确到代码）

### 3.1 注册与发现

【码】`sgl-npu-mega/pyproject.toml` 在 **`sglang.srt.plugins`** 组登记 `npu_megakernel = "sgl_npu_mega:register"`。这是 SGLang 的**通用插件组**（`srt/plugins/__init__.py:29` `GENERAL_PLUGINS_GROUP`），用 `SGLANG_PLUGINS` 环境变量做白名单。

【码】`register()` 只做三件事，不加载模型、不碰 NPU（`sgl_npu_mega/__init__.py:12-25`）：

1. `register_spec(architecture="GlmMoeDsaForCausalLM", path="sgl_npu_mega.models.glm52.spec:TARGET")`
2. `register_spec(architecture="GlmMoeDsaForCausalLMNextN", path="sgl_npu_mega.models.glm52.spec:NEXTN")`
3. `install_profile_follow()` + `install_arg_gate()`（分步 draft 的两个声明式槽不需要安装，宿主直接在 `EagleDraftRuntime` 上调用，见 §10.5.1）

【码】`find_spec(architecture)`（`plugin_kernels/npu/spec.py:46-64`）：注册表为空 → `RuntimeError`（提示装 provider 并检查 `SGLANG_PLUGINS`）；同一 architecture 多条路径 → `RuntimeError`（冲突由 TP 预检报出）；路径指向的对象不是 `MegakernelSpec` → `TypeError`。

> **旧文档与 README 的偏差**：`sgl-npu-mega/README.md` 写的是「entry points in `sglang.srt.npu_megakernels`」——这个专用组已经不存在了，sglang 侧全仓 grep 不到。sglang 侧的 `plugin_kernels/README.md` 硬件表已补上 NPU 一行（§13 D-10 / B4）。

### 3.2 契约类型（实际成员）

【码】`sglang/python/sglang/kernels/plugin_kernels/npu/spec.py`：

| 类型 | 成员 | 语义 |
| --- | --- | --- |
| `PreparationView`（frozen dataclass） | `model`、`token_to_kv_pool`、`physical_slots: bool` | `prepare` 的第一个参数。`physical_slots = not runner.runner_ids.is_translating and not allocator.hands_out_virtual_ids` |
| `Decline`（frozen dataclass） | `reason: str`、`expected: bool = False` | `prepare` 的拒绝。`expected=True` 表示主动关闭，宿主记 info；其余记 warning |
| `NpuBinding`（Protocol） | `role: str`、`mode: str`、`build(model) -> None`、`graph_backend(runner, enable_memory_saver) -> Any`、`draft_runtime(worker) -> Any` | `prepare` 成功时返回的对象 |
| `MegakernelSpec`（frozen dataclass） | `role: Literal["target","nextn"]`、`prepare: Callable[[PreparationView, Any], Union[NpuBinding, Decline, None]]` | 注册表里只存 `module:attr` 字符串，查找时才 import |

**`prepare` 的第二个参数是 `resolved_view(runner.server_args)`**，即已解析的配置视图，不是 `ServerArgs` 本体（`srt/kernel_plugins/npu/binding.py:29`）。

**插件侧 `Binding` 比 Protocol 多出的成员**（宿主不读，属于插件内部）：`steps`、`bridge`、`pd_decode`、`constraints`、`vote_mode`、`shape_ok`、`runtime`、`hits`、`audit`、`counters`、`dispatch_counts`、`target_route()`、`record()`、`hit()`。

> 分层设计 §0.4.3 把 `NpuBinding` 写成 `role / mode / pd_decode / hit / build / graph_backend / supports_decode`。实际 Protocol **没有** `pd_decode`、`hit`、`supports_decode`（`supports_decode` 全仓不存在），**多了** `draft_runtime`。`审核遗留.md` F3「Protocol 有 `mode`/`hit`/`graph_backend`」也已被代码推翻。

### 3.3 安装与 TP 预检

【码】入口是 `srt/kernel_plugins/npu/__init__.py:install_npu_megakernel`（gate：`runner.device == "npu"` 且 `get_exec().kernel.enable_npu_megakernel`），它再调 `binding.install_megakernels`（`srt/kernel_plugins/npu/binding.py:14-76`）；调用点 `model_runner.py:1261`（在 `init_attention_backends` 里，**attention backend 建好之后、图捕获之前**）：

```
architecture = type(runner.model).__name__
group = get_parallel().tp_group.cpu_group          # 在 try 之外（审核遗留 N9）
try:
    spec = find_spec(architecture)                 # 无 spec → decline
    (spec.role == "nextn") != runner.is_draft_worker → decline
    cfg = resolved_view(runner.server_args)
    outcome = spec.prepare(PreparationView(...), cfg)
    Decline → decline；否则 npu_binding = outcome
    signature = (architecture, role, mode, speculative_num_steps, speculative_num_draft_tokens)
except Exception as exc:
    error = f"{type(exc).__name__}: {exc}"

ranks = all_gather_object((signature, error, decline))
任一 rank 有 error          → RuntimeError（启动失败）
有 rank 的 signature 为 None → 全部返回 None（记 info/warning）
signature 不一致            → RuntimeError
否则                        → npu_binding.build(runner.model)
```

**四个不变量**：

1. `prepare` 阶段**不能有 TP collective**——投票由宿主的 `all_gather_object` 统一做。
2. 拒绝必须走 `Decline` 返回值，不能靠抛异常或文案子串（宿主靠 `isinstance` 判定 `expected`）。
3. 裸 `None` 被当作「意外拒绝」，记 warning。
4. 签名不一致（各 rank 选了不同 role/mode/步数）直接启动失败，不静默。

### 3.4 三个消费点

| 消费点 | 宿主代码 | 插件实现 | 语义 |
| --- | --- | --- | --- |
| decode 图 backend | `runner_backend/utils.py:111` | `Binding.graph_backend(runner, enable_memory_saver)` | 返回 `None` 则宿主用 `NPUCudaGraphBackend` |
| draft runtime | `speculative/eagle_megakernel.py:165-170`（`init_eagle_draft_runtime`） | `Binding.draft_runtime(worker)` | 仅当 `npu_binding.role == "nextn"` |
| 构建 | `srt/kernel_plugins/npu/binding.py:74` | `Binding.build(model)` | 权重零拷贝交接 + 前后指针断言 |

**宿主不调用 `hit` / `record` / `target_route`**，这些是插件自己的打点与路由。

### 3.5 draft 回放入口：声明式（2026-12-08 与插件对齐）

`replay_draft_graph` 声明在 `EagleDraftRuntime` 基类上（`eagle_megakernel.py:70-79`），默认返回 `None`（与 stock 行为一致）；`EagleDraftWorker` 直接调用，不再 `getattr`：

```python
# sglang/python/sglang/srt/speculative/eagle_megakernel.py:70
class EagleDraftRuntime:
    def replay_draft_graph(
        self, *, runner: EAGLEDraftCudaGraphRunner, batch: ScheduleBatch,
        forward_batch: ForwardBatch, can_run_graph: bool,
    ) -> Optional[torch.Tensor]:
        """Return the fused draft token chain, or None to use native draft."""
        return None

# eagle_worker_v2.py:805（_is_npu and isinstance(runner, EAGLEDraftCudaGraphRunner)）
chain = self.draft_runtime.replay_draft_graph(
    runner=runner, batch=batch, forward_batch=forward_batch,
    can_run_graph=can_run_decode_cuda_graph,
)
```

要点（【码】`sgl_mega_npu_dev@0d4e51bd46`，并见 `plugin_kernels/npu/README.md`）：

- **宿主不再传 `shape_key`**，只给 `can_run_graph`（该 rank 能否跑 decode 图）；`can_run_graph=False` 时也会调用，让 provider 参与 TP 准入投票。
- **shape key 由插件自己算**：`NpuEagleDraftRuntime.replay_draft_graph`（`integration/draft.py:39-101`）用 `runner._pad_to_bucket(bs, runner.capture_bs)` → `runner._make_graph_key(bs, variant_label=runner._sampling_variant(forward_batch), attention_variant=runner._resolve_attention_variant(forward_batch, bs))` 重建，与宿主 `EAGLEDraftCudaGraphRunner.execute()` 自己的选 key 路径一致（`eagle_draft_cuda_graph_runner.py:831-834`）。这四个成员都在 `EAGLEDraftCudaGraphRunner(DecodeCudaGraphRunner)` 上：`_make_graph_key:357`、`_sampling_variant:363`、`capture_bs:171`、`_resolve_attention_variant` 继承自 `decode_cuda_graph_runner.py:848`、`_pad_to_bucket` 继承自 `base_cuda_graph_runner.py:189`。
- **插件多留一个可选参数**：签名是 `(*, runner, batch, forward_batch, can_run_graph=False, shape_key=None)`，`shape_key` 宿主已不再传，属兼容残留（§13 D-3）。

收益不变：方法名或签名漂移会在声明处暴露；未 override 的 provider 自动退化为原生 draft。裁决见 §10.6。

---

## 4. 生命周期时序

| 时点 | 触发者 | 插件做什么 | 失败语义 |
| --- | --- | --- | --- |
| **T0 进程启动** | SGLang `load_plugins()` → entry point | `register()`：登记两条字符串路径；装 profile 跟随钩子；按开关装分步 draft 钩子 | 钩子安装失败只记日志，不影响启动 |
| **T1 attention 就绪后** | `ModelRunner.init_attention_backends` → `install_npu_megakernel` → `install_megakernels` | `spec.prepare`：`open_role` 跑公共门控 + 模型 `accept`（校验权重与 KV pool 布局） | `Decline` → 全体回原生；异常 → 启动失败 |
| **T2 构建** | `install_megakernels` 末尾 | `Binding.build(model)`：快照权重 storage → `build_runtime` → 断言宿主权重未被移动/释放 | 断言失败 → `RuntimeError` |
| **T3 录图** | decode / draft graph runner 的 bucket 循环 → `MegaGraphBackend.capture_one` | 先拿到 capture batch：`capture_inputs` 非空则直接用；否则临时挂宿主 `ModelRunner.capture_head_hooks`（target）或 `capture_tail_hooks`（nextn）记住真实 batch（2026-12-08）。全 rank 对 route 做一次 MIN 投票；**始终**录宿主 NPU graph；route 非 HOST 时再录 MK Session；短上下文 verify 再录第三份 | `UnsupportedNativeCapture` / `rejected` / 多段 → 丢掉这张 Session，NPU graph 仍可用 |
| **T4 回放** | graph runner → `MegaGraphBackend.replay` | `target_route()` 选 Session；`unit.update(info, ids, positions)` → `unit.replay()`；输出拷进插件双缓冲 | 路由为 HOST → `super().replay()` |
| **T5 draft 回放** | `eagle_worker_v2:805` → `replay_draft_graph(..., can_run_graph=)` | 插件按 `can_run_graph` 与 batch 自行选 shape key → 全 rank 准入 → `execute_draft_graph` → 返回 token ids | 返回 `None` → 宿主走原生 draft（`can_run_graph` 为真时重放宿主 draft 图） |

**没有 arg-time 校验。** 分层设计 §1.4、§2.2(a) 与 NV 的做法都设想在参数解析期（权重加载前）把纯配置项的拒绝原因一次列全；NPU 侧现在只在 T1 做，`linear_config_failures` 的 20 余项检查全部要等权重加载完才生效。§0.2.2 的 I1/I2 行 给出裁决。

---

## 5. 执行路径与路由

### 5.1 Target：一张 shape 上最多三份图

【码】`MegaGraphBackend`（`integration/graph_backend.py`）：

| 产物 | 存哪 | 覆盖 |
| --- | --- | --- |
| 宿主 NPU graph | 父类 `_graphs[shape_key]` | 采样非 greedy、超窗、布局不符、未准入的 batch；**始终录制** |
| 通用 MK Session | `self._sessions[shape_key]` | 准入的 decode / verify |
| 短上下文 Session | `self._short_verify_sessions[shape_key]` | verify 且 `rows == bs * (steps+1)` 且 `max(seq_lens) + steps + 1 <= bridge.index_topk` |

`uses_capture_batch = True` 仍保留（宿主据此决定是否把 capture batch 传给 backend）。2026-12-08 起 `capture_one` 在 `capture_inputs is None` 时不再依赖它，而是临时向 `runner.model_runner.capture_head_hooks`（target）或 `capture_tail_hooks`（nextn）挂一个「记住 batch」的钩子，跑完宿主捕获后摘掉，用这份真实 batch 做准入判断。

宿主调用签名（插件钩子必须匹配）：head 是 `hook(runner, forward_batch)`（`decode_cuda_graph_runner.py:1523`），tail 是 `hook(runner, out, forward_batch, num_tokens)`（`decode_cuda_graph_runner.py:1582`、`eagle_draft_cuda_graph_runner.py:422-427`）。`plugin_kernels/npu/README.md` 已把这两个 hook 列表写成契约（§13 D-2）。

**同一次 forward 只重放一种。** 旧文档统一说「双份图」，漏了 short 一份；`architecture.md` 的「三类图」是对的。

### 5.2 Target 路由

【码】`Binding.target_route(batch, *, generic_ready, short_ready, capture=False)`（`binding.py:221-269`）：

```
forward_mode 不是 decode / target_verify           → HOST
generic_ready 且 input_embeds is None
  且 (capture 或 greedy(batch))
  且 batch_size > 0
  且 out_cache_loc.numel() == rows
  且 shape_ok(batch, steps)
  且 window_fits(batch, rows // bs)                → GENERIC
      再满足 short 条件                            → SHORT
否则                                                → HOST
```

`shape_ok` 由模型交进来（GLM-5.2 是 `target_shape_ok`：decode 一行、verify 为 `steps+1` 行）。**捕获期不查 `greedy`**（capture batch 没有 `sampling_info`），回放期才查。

### 5.3 跨 rank 投票

【码】`routing.py` 用 `tp_group.cpu_group` 上的 **MIN `all_reduce`**：`agree_target_route(local)` 取全体最小路由，`all_admit(local)` 取全体是否都非零。

`vote_mode` 由 `SGLANG_ASCEND_TP_VOTE` 决定（`binding.py:128-141`）：

| 模式 | 行为 | 默认 |
| --- | --- | --- |
| `replicated` | **不逐步投票**。前提：scheduler 的 batch 与已捕获图的可用性在 TP rank 间是复制的，各 rank 本地即可得出同一结论 | 非 PD 部署的默认值 |
| `auto` | 只在「HOST 结论仅由 replicated 输入（forward mode、batch 大小、`greedy`、`window_fits`）得出」时跳过集合通信；可能由 rank 本地条件（shape、handoff、PD readiness）产生分歧时才投票 | 需显式设置 |
| `always` | 每步投票 | **PD decode 强制**，并忽略环境变量（记 warning） |

**跳过投票的安全条件**由 `replicated_target_decline`（`binding.py:41-66`）与 `replicated_draft_decline`（`draft.py:11-29`）保证：每个返回 `True` 的分支都同时让 GENERIC 路由的某个条件失败，因此「True 蕴含所有 rank 的 route 都是 HOST」，全体可以一起跳过 collective 而不死锁。这条不变量是 replicated 模式能成立的全部依据，**必须写进契约**：任何新增的准入条件如果可能只在部分 rank 成立，就必须归入 `auto`/`always` 的投票路径。

### 5.4 融合 draft（`decode_loop`）

【码】开关：`SGLANG_NPU_MK_DRAFT_DECODE=1` 且 `SGLANG_NPU_FUSE_DRAFT_DECODE=1`（后者默认 `0`）。

- 录图：`MegaGraphBackend._capture_session` 用 `bridge.suffix(...)` 一次性准备 `steps-1` 步的输入，`runtime.capture_suffix_graph(...)` 录成一张 Session。
- 回放：`NpuEagleDraftRuntime.replay_draft_graph`（`draft.py:39-101`）做 replicated 拒绝判断 → `can_decode`（greedy、`hot_token_id is None`、`topk_index.shape == (bs,1)`、hidden bf16 且形状匹配、`window_fits`、`out_cache_loc.numel() == bs*steps`）→ 全 rank 准入 → `backend.execute_draft_graph` → 返回 `(bs, steps)` 的 token ids。
- 选图前有一道 `(can_run_graph or shape_key is not None)` 门：宿主只传 `can_run_graph`（不再传 `shape_key`），所以插件用 `runner._pad_to_bucket` / `_make_graph_key` / `_sampling_variant` / `_resolve_attention_variant` 自行重建 shape key，与宿主 `execute()` 的选 key 路径一致（§3.5）；`can_run_graph=False` 的 rank 仍参与 TP 投票后返回 `None`。插件签名里保留的 `shape_key=None` 是兼容残留（§13 D-3）。
- **采样在 MK 内**（`SuffixProposer.identity_recurrent_sampling = True`），因此要求 greedy batch；宿主拿到 `chain` 后走标准 EAGLE proposal 与 verify。

### 5.5 分步 draft（`native`）——历史：hook 式过渡实现（已由 §10.5.1 取代）

【码】开关：`SGLANG_NPU_MK_DRAFT_DECODE=1` 且 `SGLANG_NPU_FUSE_DRAFT_DECODE=0`（`policy.stepwise_mk_draft()`）。此时 `Binding.graph_backend()` 对 nextn 返回 `None`（`binding.py:212-215`），改由 `integration/draft_step.py` 装两个宿主钩子：

| 钩子 | 目标 | 类型 | 作用 |
| --- | --- | --- | --- |
| `_around_can_run_graph` | `EAGLEDraftCudaGraphRunner.can_run_graph` | `HookType.AROUND` | 这一轮 MK 能自己跑（`_eligible(..., whole_round=True)`）时返回 `False`，让 SGLang 逐步驱动 `draft_forward`；否则**交给宿主原函数**，保留宿主原生 draft 图回放 |
| `_around_model_forward` | `ModelRunner.forward` | `HookType.AROUND` | 单步满足 `_eligible` 时跑一个 MK draft step 并返回 logits，否则调原函数 |

**2026-12-08 的三处变化（`a1a9f62`）**：

1. `can_run_graph` 从 `HookType.REPLACE`（恒 `False`）改成 `AROUND`——宿主不再被无条件剥夺原生 draft 图；MK 不能跑这一轮时才回落到宿主。
2. **不再限制 `batch_size == 1`**：`_eligible` 现在接受任意 `size >= 1`，按 `size` 校验 `input_ids` / `topk_index` / `out_cache_loc` / `positions` / `hidden` 的形状，并用 `window_fits(forward_batch, binding.steps - 1, positive=True, max_window=binding.constraints.max_window)` 卡窗口。
3. **接入 TP 投票**：`vote_mode == "replicated"` 时用本地结论，其余模式走 `all_admit`；旧的「所有 eligible 输入都是 replicated，直接跳过 collective」被替换成显式投票。

`_eligible` 的条件（`draft_step.py:44-88`）：

- `binding.role == "nextn"`，且是 `Binding` 实例且 `binding.mode == "native"`；
- `forward_mode.is_decode()` 且 `batch_size >= 1`；
- 不在捕获期：`get_is_capture_mode()` 为假且 `torch.npu.is_current_stream_capturing()` 为假（宿主 warmup 也在保护范围内）；
- 单步：`(size,)` 的 `input_ids`、`(size,)` 的写槽、positions `(size,)`；整轮（`whole_round=True`）：`spec_info.topk_index` 形状 `(size, 1)`、写槽 `(size * steps,)`；
- `spec_info.hidden_states` 为 bf16 且形状 `(size, model.config.hidden_size)`；
- `window_fits(..., steps - 1, positive=True, max_window=constraints.max_window)`；
- 投票：`replicated` 直接返回本地结论，否则 `all_admit(admitted)`。

`_run_step`（`draft_step.py:91-118`）：`binding.bridge.suffix(forward_batch, input_ids, positions, hidden, out_cache_loc.unsqueeze(0))` → `binding.runtime.forward_mtp_phase("mtp_decode", ...)` → 宿主 `model.logits_processor(...)` 算 logits → `binding.hit("replay_draft_decode_step")` → 返回 `ModelRunnerOutput(logits_output=logits, can_run_graph=False)`。

**本节的 hook 描述已过期（历史记录，勿据此施工）**：两个 AROUND hook 已删除，`Binding.graph_backend()` 对 nextn + `native` 也返回 `MegaGraphBackend`，单步 Session 由 backend 托管，宿主通过 `owns_draft_round` / `run_draft_step` 两个声明式槽调用插件。现行契约与四元组硬约束的解法见 §10.5.1。

**这条路径保留 SGLang 的全功能 sampler**（不要求 greedy），已支持 batch>1 与 TP 投票，但仍直接 patch 宿主内部函数。§10.5 给出裁决。

### 5.6 回退矩阵

| 情形 | 回退到 | 可见性 |
| --- | --- | --- |
| `find_spec` 无匹配 architecture | 原生全路径 | 宿主记 decline |
| 门控不通过（配置 / pool 布局 / 开关） | 原生全路径 | `Decline`，`expected` 决定 info 或 warning |
| 任一 rank prepare 抛异常 | 启动失败 | `RuntimeError`（列出全部 rank） |
| 各 rank 签名不一致 | 启动失败 | `RuntimeError` |
| 某 rank 拒绝录图 | 全体丢弃该 shape 的 Session | NPU graph 仍可用 |
| Session `rejected` 或多段 | 丢弃该 Session | warning |
| replay 时非 greedy / 超窗 / shape 不符 | 该 shape 的 NPU graph | `hit("host_*")` 计数 |
| `execute_draft_graph` 无 Session | 宿主逐步 NPU graph | 返回 `None` |
| `unit.update` / `unit.replay` 抛异常（地址漂移等） | **无回退，异常上抛给宿主** | 不做逐 rank 静默回退（§0.2.1（执行期失败行）） |
| 分步 draft 单步不满足 `_eligible` | 原 `ModelRunner.forward` | 无日志 |
| 分步 draft 整轮不满足 `_eligible` | 宿主 `can_run_graph` 原实现（原生 EAGLE draft 图回放） | 无日志 |

---

## 6. 数据所有权：权重与 KV 零拷贝

### 6.1 权重

【码】`build.py:13-58` `_rank_local_weights(model)` 返回 `(weights, host_owned)`：`weights` 是 `state_dict(keep_vars=True)` 的 `detach()` 视图；`host_owned` 是这些 storage 的 `data_ptr` 集合。runtime 侧 `mark_host_owned_storages(host_owned)` 标记「这些地址仍属宿主，预处理不得释放或 resize」。

【码】`Binding.build`（`binding.py:184-192`）在 `build_runtime` 前后各做一次 `_weight_storages` 快照，地址或字节数变化即 `RuntimeError`。理由：宿主模型继续用这些地址跑 eager prefill 与自己的 NPU graph，storage 被释放会变成被回收的设备内存，原生路径静默读脏数据。

【码】`build.py:105-110` 额外断言 BlockRT 没有复制共享 embedding（`runtime` 与宿主 `embed_tokens.weight` 的 `data_ptr` 必须相同）。

【码】KV-B 吸收权重：若 loader 已把 `kv_b_proj.weight` 释放，`build.py:32-57` 从宿主的 `w_kc`/`w_vc` 重建一份属于 BlockRT 的存储（可被 `preprocess_weights` 释放）。

### 6.2 KV

**SGLang 分配并拥有 pool，插件不子类化、不换池、不自管显存。** 【码】`sglang_bridge.accept()` 校验后，`Glm52PackedDecodeBridge._get_shared_cache(pool)`（`sglang_bridge.py:304-367`）对每层取 `pool.get_key_buffer(layer_id)`、`pool.get_index_k_buffer(owner)`、`pool.get_index_k_scale_buffer(owner)`，`detach()` + `view(-1, width)` 建立**零拷贝**逐层视图，并断言 `view.data_ptr() == tensor.data_ptr()`。

`accept` 校验的内容（`sglang_bridge.py:40-105`、`_validate_pool` 204-257）：

- `model_type == "glm_moe_dsa"`、量化 `modelslim`、pool 是 `NPUMLATokenToKVPool`；
- `page_size == 128`、`index_page_size == page_size`、`index_size == size`、`index_kpool == 1`、`use_fia_nz` 为假；
- `dsa_kv_cache_store_fp8` 为真、`dtype == float8_e4m3fn`、`store_dtype` 一致、`kv_cache_dim == 512 + 4*4 + 64*2 == 656`、`kr_cache_dim == 0`；
- 维度 `(kv_lora_rank, qk_rope_head_dim, index_head_dim) == (512, 64, 128)`；`rope_interleave` 为真；
- embedding 必须 replicated（否则要求 `SGLANG_ENABLE_EMBED_REPLICATION=1`）；draft 要求 `num_nextn_predict_layers == 1`；
- pool 必须包含完整 decoder（`layer_num == num_hidden_layers`）。

**换池保护**：`_shared_cache` 记住 `id(pool)`，pool 变化即报错（`sglang_bridge.py:308-311`）。捕获期缓冲由插件持有，宿主每步给新张量；地址漂移由 `tensor_bind.verify_persistent_addrs` / `verify_bound_tensor` 报错，而不是静默回放。

### 6.3 输出

【码】`MegaGraphBackend._copy_output`（`graph_backend.py:289-307`）用**双缓冲**把 Session 输出拷出来再交给宿主：每个 key 两个 buffer 交替使用，返回的张量能撑过下一次回放、被再下一次回放覆盖；形状/dtype/device 变化即报错要求重建图。安装期已拒绝 `SGLANG_ENABLE_OVERLAP_PLAN_STREAM`，因此不存在「回放输出与 overlap plan 抢同一块缓冲」的组合。原文写的「只能持有到下一次回放消费完成」比代码保守，见 §13 D-5。

---

## 7. 算子层（当前形态与方向反转）

### 7.1 三种实现方式并存

| 目录 | 形态 | 服务路径 | 证据 |
| --- | --- | --- | --- |
| `operators/native/` | 33 个 `TiledOperator` 契约，键是 `aten::` / `npu::` 重载；由 `TORCH_CAPTURE` 挂进 `MegaCapture(native_ops=...)` | **主路径** | 【码】`operators/native/__init__.py:35+`、`policy.open_native_capture` |
| `operators/ascendc/` | `moe_init_routing` 一个算子，用 `blade.graph.ops` 的 `AscendCOp` + `@register`；C++ 源在 `ascendc/src/`；`_payload.py` import 时加载 `ascendc_ops.so` | **已回到服务路径** | 【码】`models/glm52/glm5_2_layer.py:489-491` `from ...ascendc.moe_init_routing import try_direct_route` |
| `operators/triton/` | 预留，随后加入 Triton 算子（当前只有 `__pycache__`） | 无 | 【码】目录列表 |

`open_native_capture()`（`policy.py:21-30`）是 native 录图的唯一构造点：要求 `SCHEDULING_MODE == "static"` 且设备名以 `Ascend950` 开头，否则抛 `UnsupportedNativeCapture`，`MegaGraphBackend._capture_unit` 丢掉这张 Session，已录好的 NPU graph 继续可用。`open_glm_capture` 是保留一个发布周期的别名。

### 7.2 与文档的冲突

`architecture.md` 与 `layer_boundaries.md` 曾写「手写 `operators/ascendc/` 与 `operators/triton/` 暂未随本分支加入；服务路径不依赖 `blockrt_ops.so`，也不需要 CMake、Catlass 或 SHMEM」。**这与代码不符**，三份文档都已在 2026-12-07 改正（`architecture.md` 文首「已修正」与「算子和录图」一节、`layer_boundaries.md` 文首「已修正」与 §3、`README.md` 的 `ba459b0`）：

- `glm5_2_layer.py:489-491` 在服务路径上调用手写 AscendC 算子；
- `operators/ascendc/_payload.py` import 时就 `ensure_operator_home()` + 加载 `ascendc_ops.so`（旧名 `blockrt_ops.so` 仍兼容）；
- `paths.py`、`setup.py`、`CMakeLists.txt` 仍围绕 payload 构建与打包；
- `_payload.py` 加载失败只记 warning 并返回 `None`；`try_direct_route` 命中窗口却没有 payload 时打**一次** warning 后回退（`moe_init_routing.py` 的 `_warn_missing_payload`），服务继续运行。

`try_direct_route` 的语义是「收窄到 direct ranking 优于通用 SDK routing 的小批量窗口，否则回退」（`moe_init_routing.py` docstring，`DIRECT_ROUTE_MAX_ROUTES = 128`）；缺 payload 的命中只打一次 warning，不阻断服务。所以这是一个**按算子、按窗口的定向优化**，不是算子层整体回退到手写路线。

现行口径（`operators/native` 为默认 + 按需手写 AscendC / Triton）：`operators/native/` 是服务路径的算子契约；`operators/ascendc/` 是手写 AscendC 源码（当前仅 `moe_init_routing`）加打包后的 runtime 载荷；`operators/triton/` 预留，随后加入按需手写的 Triton 算子。

§0.2.1（算子层行） 给出裁决与文档修改建议。

---

## 8. 部署门禁与开关清单

### 8.1 服务端参数

| 参数 | 要求 | 检查位置 |
| --- | --- | --- |
| `--enable-npu-megakernel` | 必须为真（默认 `False`） | `srt/kernel_plugins/npu/__init__.py:5`（读 `get_exec().kernel.enable_npu_megakernel`）；字段定义 `arg_groups/fields/exec_.py:279` |
| `device` | `npu` | `policy.linear_config_failures` |
| `page_size` | `128`（GLM-5.2 的 `ModelConstraints`） | 同上 |
| `kv_cache_dtype` | `fp8_e4m3` | 同上 |
| `tp_size` | `8` | 同上 |
| `disaggregation_mode` | `null` 或 `decode` | 同上 |
| `disable_overlap_schedule` | 必须为假 | 同上 |
| `attn_dp_size` / `dwdp_size` / `pp_size` / `dp_size` / `ep_size` / `attn_cp_size` / `moe_dp_size` / `dcp_size` | 全部为 1 | 同上 |
| `cuda_graph_config.decode.backend` | `full`（配置缺失时按 `full` 处理） | `binding.open_role` |
| `enable_return_hidden_states` / `enable_return_routed_experts` / `enable_return_indexer_topk` / `enable_hisparse` / `enable_hierarchical_cache` / `enable_watermark` / `enable_lora` / `enable_two_batch_overlap` / `speculative_adaptive` / `enable_multi_layer_eagle` / `speculative_use_rejection_sampling` | 全部为假 | `policy.linear_config_failures` |
| `return_hidden_states_mode` | 必须为 `None` | 同上 |
| `speculative_algorithm` | `None`，或 `NEXTN`/`EAGLE` 且 `topk == 1`、`num_steps > 1`、`num_draft_tokens == num_steps + 1` | 同上 |
| `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` | 必须为假 | `binding.open_role` |
| request id | 必须是物理槽（`physical_slots`） | `binding.open_role` |
| embedding | 必须 replicated（否则 `SGLANG_ENABLE_EMBED_REPLICATION=1`） | `sglang_bridge.accept` |

**门禁的模型相关常量已参数化**：`ModelConstraints(page_size, kv_cache_dtype, tp_size, max_window)` 由 `models/glm52/spec.py` 的 `GLM52_CONSTRAINTS` 传入 `open_role`，比较逻辑留在 `integration/policy.py`。第二个模型不会再被 GLM 常量拦截。

### 8.2 环境变量

| 变量 | 作用 | 默认 |
| --- | --- | --- |
| `SGLANG_NPU_MK_DRAFT_DECODE` | MK 是否执行 draft 模型 | 未设时跟随 `SGLANG_NPU_FUSE_DRAFT_DECODE` |
| `SGLANG_NPU_FUSE_DRAFT_DECODE` | 递推步是否融合（`1` → `decode_loop`，`0` → `native`） | `0` |
| `SGLANG_ASCEND_TP_VOTE` | `replicated` / `auto` / `always` | `replicated`；PD decode 强制 `always` |
| `SGLANG_NPU_MK_PAGE_SLOTS` | 覆盖页表宽度（必须 2 的幂） | 按 `context_length` 向上取 2 的幂，下限 128 |
| `SGLANG_ASCEND_AUDIT_DIR` / `SGLANG_ASCEND_AUDIT_ROUNDS` | 数值审计落盘 | 关 / 4 |
| `SGLANG_ASCEND_DISPATCH_LOG_EVERY` | 每 N 次 dispatch 打一次计数 | `0`（关） |
| `SGLANG_ASCEND_VOTE_TIMING` | 打印投票耗时 | 关 |
| `MK_PROFILE_FOLLOW_SGLANG` | profile 跟随 SGLang profiler | 开 |
| `SGLANG_PROFILE_V2` | profile-follow 不支持 v2 | — |
| `MK_PROFILE_DIR` / `MEGA_KERNEL_DIR` | DAG dump 目录 | **两条不同的回退链**（见下） |
| `MK_OPERATOR_HOME` / `MEGA_KERNEL_HOME` | AscendC payload 根 | 依次回退 |
| `SGLANG_PLUGINS` | SGLang 通用插件白名单（需含 `npu_megakernel`） | 不限制 |
| `MK_CACHE_DIR` | L4 编译缓存根 | `${XDG_CACHE_HOME:-~/.cache}/megakernel` |

**`MK_PROFILE_DIR` 的两条回退链不一样**（【码】实测）：

| 调用点 | 回退链 |
| --- | --- |
| `graph_registry.dump_dag_nodes_to_file` | `MK_PROFILE_DIR` → `$MEGA_KERNEL_DIR/tools/profile` → `./tools/profile` |
| `profile_follow._copy_dag_nodes`（关窗时把旧 DAG dump 拷进 capture 目录） | `MK_PROFILE_DIR` → `$MEGA_KERNEL_DIR/tools/profile` → `blade.graph.constants.operator_home()/tools/profile` → 异常则直接返回 |

README 只写了后者。两边最终落点不同，排查「DAG dump 写到哪里」时要分清是哪一条。

**已退役的变量**：`MK_FUSED_DRAFT`、`SGLANG_ASCEND_DRAFT_MODE`——出现即 `ValueError`（`policy.py:40-44`）。

**已从两个仓的代码里移除、不要设置**（README 有完整清单；`packaging_and_wheel_build.md` §4.4 现已按同一口径改写，只列仍然有效的变量）：`MK_GLM52_FUSED_ROPE_QUANT`、`MK_GLM52_FUSED_GATEUP_SWIGLU`、`MK_GLM52_FUSED_DOWN_FINALIZE`、`MK_GLM52_FUSED_GATEUP_UB`、`MK_GLM52_DOWN_N_SPLIT`、`MK_MATMUL_ROPE_CAST_IN_PREV`、`MK_ALLREDUCE_RSAG`、`MK_ALLREDUCE_ONEHOT`、`MK_ALL_GATHER_ONEHOT`、`MK_PREWARM_BATCH_SIZES`、`MK_PREWARM_MIN_FREE_MB`、`MK_PREWARM_KV_UPPER`、`MK_PREWARM_MTP`、`MK_TRITON_SUPPORT_ENABLE`、`MK_FUSED_DRAFT_STEP_OPT`、`SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE`。

**开关一致性**：`SGLANG_NPU_FUSE_DRAFT_DECODE=1` 而 `SGLANG_NPU_MK_DRAFT_DECODE=0` → `ValueError`（MK 不能融合一个它不执行的模型的 draft 步）。

---

## 9. 中间态清单

「中间态」指代码或文档停在迁移途中、两侧不一致、或能力已写但没有服务调用点。

### 9.1 已完成但文档未更新的整改

`models_glm52_layout_remediation.md` 的 P0–P4 实际已落地：

| 项 | 计划落点 | 现状 |
| --- | --- | --- |
| P0 图登记 + DAG dump | `integration/graph_registry.py` | 【码】已存在；`profile_follow.py` 已不再 import `models.glm52` |
| P0 捕获门改名 | `open_native_capture` | 【码】已改名，旧名 `open_glm_capture` 保留为别名 |
| P0 边界守卫 | `tests/unit/test_layer_boundaries.py` | 【码】已存在 |
| P1 层原语合入 `layers/` | `MXFP8Linear` / `RMSNormDynamicMxFp8` / `LayerNorm` | 【码】`layers/quant_linear.py:37`、`layers/layernorm.py:56,85`；`glm5_2_attention.py:14-16` 已改为 import |
| P2 并行坐标 | `sgl_npu_mega/parallel.py` | 【码】已存在 |
| P3 地址绑定 + `record_suffix` | `integration/tensor_bind.py` + `record_suffix` | 【码】两者都在；`adapter.capture_suffix_graph` 已改调 `record_suffix` |
| P4 约束参数化 | `ModelConstraints` | 【码】`policy.py:9-19`、`spec.py:11-15` |

**但这两份文档本身已过时**：仍写 `handoff.py`（现为 `sglang_bridge.py`）、仍写「`prewarm.py` 的字段表留在 glm52」（`prewarm.py` 已删）、仍写「`execute_only.py` 留一个周期」（已删）、目标目录树仍含 `prewarm.py` / `execute_only.py`。

### 9.2 真正的中间态

| # | 项 | 证据 | 影响 | 建议 |
| --- | --- | --- | --- | --- |
| M7 | **`fused_extend` 有实现无调用点** | 【码】`glm5_2_mtp_runtime.py:369-371` 有 `sglang_fused_extend_abi = 2` 与 `forward_mtp_sequence`；全仓无服务调用点 | 死能力；`clear_graph_cache` 还在清理 `_fused_extend_graph_runner` | 明确标注「未开放」，或删掉入口。分层设计 §0.0.4 已不再提 `fused_extend` 开关（§0.2.1（模式开关行）） |
| M11 | **文档基线全部过期** | 分层设计文首写 `sglang main@b947a615` / `megakernel mega_rebuild@b2f757682` / `sgl-nvidia-mega cff001c`；审核遗留写 `codex/ascend-glm52-megakernel` + `codex/npu-graph-runtime` + 子模块 pin `754171010` | 按基线找不到代码 | 各旧文档文首加一行「基线已过期，现行基线见统一设计 §1.1」 |
| M16 | **`SCHEDULING_MODE` 配错会静默禁用 MK** | 【码】`open_native_capture` 要求 `static`；不满足时 `_capture_unit` 只记 warning 并返回 `None` | `dynamic` 下所有 MK Session 都不录，服务全量退回宿主 NPU graph，无异常 | 见 §12.7 D1 |
| M19 | **`SHMEM_HOME_PATH` 是硬门禁但当前算子不需要** | 【已解决 2026-12-08】SHMEM 与 Catlass 输入整体移除：`scripts/build.sh` / `CMakeLists.txt` / `set_env.sh` 不再解析 `SHMEM_HOME_PATH`，`build.py:_init_shmem` 删除（`ep_size > 1` 本就被 arg-time 门禁与 `glm5_2_layer.py` 拒绝），blade 侧 `blade.graph.compile.shmem`、`MK_CATLASS_ROOT` 与 Shmem 内存池一并移除 | 构建只需 CANN 与已安装的 `blade`；运行期不再需要 `shmem` Python 模块 | 门禁已删除，无需再区分「构建期头文件」与「运行期 Python 模块」 |

---

## 10. 文档 vs 代码：逐项裁决

**状态汇总（2026-12-08）**。已解决的条目（原 10.2 / 10.3 / 10.4 / 10.7–10.14）已从本文删除，结论归入 §0.2，历史见 git；下表只留仍在跟踪的项。

| 小节 | 主题 | 状态 | 剩余动作 |
| --- | --- | --- | --- |
| 10.5 | 执行路径 | ✅ 已解决（2026-12-08） | 分步 draft 改为宿主两个声明式槽 + backend 托管单步 Session，不再 patch 宿主（§10.5.1） |
| 10.6 | draft 契约面 | ⏳ 部分解决 | 已在 fork 分支实现并推送（`348a20381e`）；fork 即部署基线，不单独合入上游。插件残留一个没人传的 `shape_key`（§13 D-3） |


对每处偏差，判断哪一侧更合适。**不默认「代码即正确」**。

### 10.5 执行路径：`_Dispatch` 替换 `model.forward` vs graph backend ✅ 已解决（2026-12-08）

- **文档**：分层设计 §1.3 I5、§3.6 设想 `_Dispatch` 装在模型实例的 `forward` 属性上，`plan()` 返回 `Step` 或 `None`；并自己列了三个坑（`_dummy_run` 无标记、捕获期 `patch_model` 读被替换的属性、`functools.wraps` 不能省）。
- **代码**：decode / verify 走 `MegaGraphBackend`；只有分步 draft 用 AROUND `ModelRunner.forward`。
- **裁决**：**graph backend 更合适，`_Dispatch` 应作废。** 理由：① MK 的产物是 Session（一次 launch 的整图），不是 eager forward；SGLang 的 graph runner 已经提供 bucket / capture / replay / cleanup 生命周期，插件在 backend 切面插入即可拿到全部生命周期；② `_Dispatch` 要额外处理 dummy run、签名探测、torch.compile 的 `patch_model` 等宿主细节，文档 §1.3 自己列的三个坑都是这个方案的固有成本；③ graph backend 天然保证「宿主 forward 在 `MegaCapture` 之外执行」，而 `_Dispatch` 要靠时序门控。
- **但分步 draft 是例外，且是过渡实现**：它用两个 AROUND hook 直接改宿主行为（2026-12-08 起已支持 batch>1 与 TP 投票，见 §5.5）。**方向改为由 graph backend 承载**（见下）。

#### 10.5.1 分步 draft：patch 式 hook 换成声明式槽 + backend 托管单步 Session（已实现）

**为什么不能只靠 `backend.replay`**（四元组硬约束）：`EAGLEDraftCudaGraphRunner._replay_graph` 直接返回 `backend.replay(shape_key, forward_batch)`（`eagle_draft_cuda_graph_runner.py:347-349`），`execute()`（`:837`）原样返回，`eagle_worker_v2.py:816/835` 把它解包成 `parent_list, top_scores_index, draft_tokens, draft_probs`。而这四元组由 `draft_forward`（`eagle_worker_v2.py:867-1063`）在 per-step 循环里与 `select_top_k_tokens` / `draft_step_fold` / `organize_draft_results` 交织产出，**一次 `replay` 对应一整轮、而 MK 只替换轮内的一步**，插件侧拼不出来。因此接缝必须落在循环**内部**：宿主加两个声明式槽（候选 2 的最小形态），backend 只负责 Session 生命周期。

**槽 A（判定槽）** `EagleDraftRuntime.owns_draft_round(*, runner, forward_batch) -> bool`，基类默认 `return False`；宿主在 `EAGLEDraftCudaGraphRunner.can_run_graph` 开头调用，为真则 `return False`（把这一轮推回 eager）。每轮只调一次（唯一调用点 `eagle_worker_common.py:567` 的 `prepare_for_draft`），捕获期不调（`capture_one_shape` 不经过它）。

**槽 B（执行槽）** `EagleDraftRuntime.run_draft_step(*, runner, forward_batch, stock) -> Any`，基类默认 `return stock()`；宿主在 `draft_forward` 里把 `self.draft_runner.forward(forward_batch).logits_output`（`eagle_worker_v2.py:983-985`）换成 `self.draft_runtime.run_draft_step(runner=self.draft_runner, forward_batch=forward_batch, stock=lambda: ...)`。返回 `LogitsProcessorOutput`，宿主继续 `maybe_detect_nan/inf`、采样、`fold`、`organize_draft_results`。**eager 期与捕获期都会调**（捕获期走 `run_stock` → `draft_forward`），所以插件侧必须继续拒绝在捕获期跑 MK。

**backend 侧（a-2）**：`Binding.graph_backend()` 在 nextn + `mode != "decode_loop"` 时也返回 `MegaGraphBackend`；`MegaGraphBackend.capture_one` 先 `capture_native()` 录宿主 draft 图（保留为回退），再在宿主捕获**之外**用 `runtime.capture_step_graph(...)` 录一张**单步** Session 存进 `_step_sessions[shape_key]`；`replay` 行为不变（仍是宿主 NPU 图，四元组由宿主 `draft_forward` 产出）；`cleanup()` 一并关闭 `_step_sessions`。单步 Session 的 `shape_key` 复用宿主 `execute()` 的算法（`eagle_draft_cuda_graph_runner.py:831-835`）：`_pad_to_bucket` → `_make_graph_key(bs, variant_label=_sampling_variant(fb), attention_variant=_resolve_attention_variant(fb, bs))`。**要求 padded bs == 原始 bs**：Session 按捕获形状录，`copy_into` 对 shape 不一致直接抛（`tensor_bind.py:69-76`），不满足就整轮回宿主 eager。**TP**：`capture_one` 里 `all_admit(unit is not None)`（`graph_backend.py:182`）保证各 rank 的 `_step_sessions` 完全一致；槽 A/B 的准入继续用 `_eligible` + `replicated` 直返 / `all_admit`。

**最终形态只有一条路径**：槽 B 只用 backend 的单步 Session；没有 Session 就 `stock()`。原先「`forward_mtp_phase` 懒录 + `ModelCache` 复用」那条路径整体删除（§10.5.1 与 §0.2.1（ModelCache 行））。

**上机验证（2026-12-08，本机 8 卡，`mega_spec_no_fuse_draft` / MTP=5 / ctx 16384）**：8 个 rank 全部打出 `NPU megakernel architecture=GlmMoeDsaForCausalLMNextN role=nextn mode=native`（`mode` 是内部 `draft_mode()` 的取值，与启动模式名是两套东西，见 README「Dispatch」），`Ascend MK dispatch=capture_draft_decode_step N=5` 与 `Ascend MK dispatch=replay_draft_decode_step N=5` 各 8/8 rank 命中，`MK capture shape=…: host=True generic=True short=True` 16 行；`capture discarded the session` / `uses the original graph` / `NPU megakernel declined` / arg_gate warning / `TypeError` 全部 0 命中。分步模式下 `can_run_graph=False` 是预期（槽 A 主动让出宿主 draft 图），不是回退。三条已知限制：① 插件准入硬要求 `tp_size == 8`（`policy.py:15`、`models/glm52/spec.py:11-15`），TP≠8 时 MK 不装；② 只有 `padded bs == 原始 bs` 的 batch 才用单步 Session，其余整轮回宿主 eager（`draft_step.recorded_step`）；③ 宿主只对 decode runner 调 `backend.cleanup()`（`cuda_graph_setup.py:398`），EAGLE draft runner 无调用点，step Session 生命周期等于进程。

### 10.6 draft 契约面：鸭子类型 vs 声明式 ⏳ 部分解决

- **文档**：`plugin_kernels/npu/README.md` 只说「A `nextn` binding supplies an EAGLE draft runtime for draft decode」，没写方法名。
- **代码**：`getattr(draft_runtime, "replay_draft_graph", None)`。
- **裁决**：**代码不合适，应补声明。** 契约面靠 `getattr` 意味着方法名/签名漂移不会在任何检查点暴露，后果是融合 draft 静默失效——这是最坏的一类失败（性能无声下降、无异常、无告警）。
- **已实施并在 fork 分支落地**（`sgl_mega_npu_dev@348a20381e`，已推送 `origin`）：`replay_draft_graph(*, runner, batch, forward_batch, can_run_graph)` 声明在 `EagleDraftRuntime` 基类上，默认返回 `None`；`EagleDraftWorker` 删掉 `getattr`，直接调用并传 `can_run_graph=can_run_decode_cuda_graph`；`plugin_kernels/npu/README.md` 写明该入口，以及「`can_run_graph` 为假时也要调用，好让 provider 参与 TP 准入」。
- **与插件的对齐**：插件签名 `(*, runner, batch, forward_batch, can_run_graph=False, shape_key=None)` 覆盖宿主声明，shape key 由插件按 §3.5 的方式重建；唯一残留是宿主不再传的 `shape_key=None`（§13 D-3）。
- **状态**：已在 fork 分支实现并推送（`348a20381e`），fork 即部署基线，不计划单独合入上游。旧的本地分支 `code/npu-contract-followups`（`shape_key` 版签名）已被 `348a20381e` 取代，不要再基于它施工。

## 11. 未决问题

### 11.1 需要设备才能定的技术债（来自 `审核遗留.md`，仍成立）

> 2026-12-08 复核：B8 已关闭（路径休眠）、N5 描述已纠正、N7 已核实零读取点；仍真正需要设备的只有 B19 的 KV-B 重复占用量测。逐条证据见 [megakernel-plugin-design-todo.md](megakernel-plugin-design-todo.md) §4 / §5。

| 编号 | 内容 | 现状 |
| --- | --- | --- |
| B8 | `Session::bindCapturedIo` 只改写 placeholder 与已匹配地址槽，其余 8 字节保留捕获时的值；可能是长度/标志，也可能是未识别的张量地址 | **已关闭（2026-12-08）**：生产者已删除，路径休眠，无参数包可 dump；将来复活前需补两张槽表的重叠检查与 8 字节对齐检查（见 [megakernel-plugin-design-todo.md](megakernel-plugin-design-todo.md) C1 / §5） |
| B19 | KV-B 预处理是否真的释放了原存储（`w_kc`/`w_vc` 拷贝 + 条件 `resize_(0)`） | **静态已判定（2026-12-08）**：生产路径上 `resize_(0)` 不执行（`host_owned` 覆盖所有 live 权重）；且 `resize_(0)` 不看引用计数，持有者不阻止释放、只会造成 use-after-free。仍需上机量的是每 rank 约 286 MB 的 KV-B 重复占用（todo C2） |
| N5 | 捕获前多跑一次宿主 forward（父类已跑过一次） | **描述已纠正（2026-12-08）**：`capture_native()` 恰好一次且不可省（唯一产生 `_graphs[shape_key]` 的调用，fallback / draft 主路径 / `can_run()` 都依赖）；多出的是 MK 侧 1–2 次 `record()` forward。「降级为一次 warmup」仅作可选优化（todo C3） |
| N7 | `_capture_inputs` 只写不读，`graph_backend` 每个 shape 前清成 `None` | **已核实零读取点（2026-12-08）**：三仓 + site-packages 无读者（含反射式），可删 4 处写与清（todo C4） |
| B15 | `draft_kv_ring` 分页 draft KV 只留扩展点，当前不实现 | 就绪条件仍要求 `draft_kv_ring is None` |
| F10 | `Req.npu_draft_kv_generation` 是动态属性 | 确认 `Req` 不是序列化字段表后补默认 `None` |
| N3 | `Glm52MegaKernel.forward`、`ModelCache`、`prewarm` | **已关闭**：target 侧 `ModelCache` 与离线 `forward`（2026-12-07）、MTP 侧 `graph_cache`（2026-12-08，§10.5.1 与 §0.2.1（ModelCache 行））均已删除 |
| N9 | `get_parallel()` 在安装的 `try` 之外 | 保持不动（并行状态坏了就让该 rank 抛） |
| B21 / B22 / B23 / B24 / B27 / B29 | 捕获契约与既有行为 | 明确不改 |

### 11.2 已知问题（来自 `known_issues.md`）

| 编号 | 状态 | 内容 |
| --- | --- | --- |
| MK-KI-004 | **OPEN** | L2 数值等价门禁失败：25 条 prompt 的 greedy 回放 exact match 1/25，共同前缀 `|Δlogprob|` 均值 0.078。文档建议把门禁从「逐 token 相同」改成「共同前缀 `|Δlogprob|` ≤ 1e-2 + 模型质量同分」——**门禁定义本身待决** |
| MK-KI-007 | **OPEN** | BS≥4 的图捕获/显存边界：capture abort 与运行期 OOM |
| MK-KI-009 A | **OPEN** | 首点被 blade `static_tune` 污染，需同 shape 预热 + 16384 对照后复测（`warmup_requests` 已支持，结论未出） |
| MK-KI-012 | **OPEN** | 短 ISL 下 MK TTFT 高于同口径基线 |
| MK-KI-013 | **OPEN** | `_Glm52ModelCore.forward` 类型注解与实际返回不一致 |

### 11.4 暂停的跨仓改动（2026-12-07 决定先不做）

以下改动需要同时动 `megakernel` 或 `sglang`，本轮**暂停**，只登记事实与边界，等跨仓协同窗口再实施。

#### 11.4.1 payload 改名：`blockrt_ops.so` → `ascendc_ops.so`（已实施）

**2026-12-07 已实施**（`sgl-npu-mega` 的 `code/ascendc-payload-rename` + `megakernel` 的 `code/ascendc-payload-name`）。新名 `ascendc_ops.so`，模块名 `ascendc_ops`（`PyInit_ascendc_ops`）；旧名 `blockrt_ops.so` 在插件探测链里继续被接受，旧 wheel 与旧 `MK_OPERATOR_HOME` 覆盖目录不受影响。

**插件侧改了什么**：

| 位置 | 改动 |
| --- | --- |
| `operators/ascendc/src/CMakeLists.txt` | target `blockrt_ops` → `ascendc_ops`；`OUTPUT_NAME "ascendc_ops"`；4 处 `TORCH_EXTENSION_NAME=ascendc_ops`；`BUILD_BLOCKRT` 选项名保留（注明为兼容调用方） |
| `paths.py` | 新增 `PAYLOAD_SO_NAME` / `LEGACY_PAYLOAD_SO_NAME` 与 `_payload_so(home)`；探测新名优先、旧名兜底；`blockrt_ops_so()` → `ascendc_payload_so()`，保留同名别名 |
| `setup.py` | 定位兼容新旧名；打进 wheel 时统一命名 `ascendc_ops.so`；`artifacts.json` 增加 `"operator_so": "ascendc_ops"` |
| `operators/ascendc/_payload.py` | `ExtensionFileLoader("ascendc_ops", path)`；导出 `BLOCKRT_OPS` → `ASCENDC_OPS` |
| `operators/ascendc/__init__.py`、`moe_init_routing.py` | 跟随 `ASCENDC_OPS` |
| `scripts/build.sh` | 产物断言改新名，并校验 `artifacts.json: operator_so` |
| `tests/unit/test_paths.py`、`tests/unit/test_moe_init_routing_dispatch.py`、`tests/operators/test_native_swiglu_mx_quant.py` | 新名用例 + 旧名兜底用例 + 别名断言 |

**megakernel 侧已经完成，不需要再改**：`megakernel` 的 `code/ascendc-payload-name`（已推送 `origin`，未合入 `oss-sgl-npu-mega`）包含 `78eb2ff7f`（`refactor(payload): recognise ascendc_ops.so as the consumer payload library`）与 `e1d839e96`（bump 0.3.2）。分工是：

- `artifacts.json: operator_so` 自 `433335cf7`（2026-11-28）起就存在，**blade 0.3.1 已支持**；`DEFAULT_OPERATOR_SO_NAME` 仍保持 `blockrt_ops` 作为旧载荷兜底，新载荷靠 `operator_so` 自描述。
- `ascendc_ops.so` 的**布局标记**（`constants._LAYOUT_MARKERS`）只在 `78eb2ff7f`（0.3.2）加入；0.3.1 的标记只有 `blockrt_ops.so` / `lib/blockrt_ops.so` / `kernels` / `examples/operators`。因此 0.3.1 下「只有 `.so`、没有 `kernels/`」的载荷目录识别不到；本仓 wheel 载荷带 `kernels/*.o`，仍能通过 `kernels` 标记识别。
- `78eb2ff7f` 的其余改动是 docstring/注释与 device 测试按名定位，不改变运行行为。

**配套关系（2026-12-08 决定）**：本分支与 megakernel `code/ascendc-payload-name` 配套，两边一起合入；`pyproject` 的 `blade==0.3.2` 保持不变，本分支的代码部分不单独合并。

**验证边界（2026-12-08 更新）**：本机已有 CANN（`/usr/local/Ascend/cann-9.2.0`）与 torch / torch_npu，三仓已出包并安装（sglang `0.5.24.dev0+g0d4e51bd4698`、blade `0.3.2`、sgl-npu-mega `0.3.2`，wheel 在各仓 `dist/`）。`scripts/build.sh -c` 出包与装 wheel 后的干净环境校验已通过：wheel 内 `sgl_npu_mega/operators/runtime` 有 `ascendc_ops.so`，`artifacts.json` 的 `operator_so` 是 `ascendc_ops`、`kernels` 含 `moe_init_routing`（见 [megakernel-plugin-design-todo.md](megakernel-plugin-design-todo.md) B3）。**本次只做到出包与安装，没有跑 forward/MTP**，也没有在设备上确认 `moe_init_routing` 的 direct-route 是否仍命中。

#### 11.4.2 跨仓协同（已不再是阻塞项）

NPU 契约与 `replay_draft_graph` 声明只存在于 fork 分支 `sgl_mega_npu_dev`。**fork 就是部署基线，不计划直接合入 SGLang 主线**；三仓按同一 fork 分支、同一解释器、同一 CANN 出包部署即可，不再把「上游化」当作待办。

---

## 12. 出包与部署

### 12.1 三仓出包顺序

**sglang → blade（megakernel）→ sgl-npu-mega**，三者必须用同一个 Python 解释器、同一套 CANN。

顺序不能换的原因：

1. 先装 sglang：插件通过通用 entry point `sglang.srt.plugins` 被发现，宿主侧要有 NPU 契约（§1.2）；并且本仓 `scripts/build.sh` 的干净环境校验会 import SGLang 插件路径（装了 sglang 时才校验 `MegaGraphBackend`）。
2. 再装 `blade`：`sgl-npu-mega/pyproject.toml` 依赖 `blade==0.3.2`；插件的 CMake 用已安装 blade 里的 `blade/cmake/megakernelConfig.cmake` 做 `find_package(megakernel)`。**源码树里没有这份 cmake，不能拿源码树当构建用的 blade**。
3. 最后装插件。

【码】`sgl-npu-mega/README.md` 的「三仓顺序」一节写的正是这个顺序，并指向 `../megakernel/README.md` 的完整步骤（含 sglang 出包、blade 出包与 AICPU 注册）。

公共环境（README 给出，部署前建议照做）：

```bash
export ROOT=/path/to/mega_oss
export PY=/path/to/python3
export CANN_DIR=/usr/local/Ascend/cann-9.2.0
source "$CANN_DIR/set_env.sh"
export PATH="$(dirname "$PY"):$PATH"
unset PYTHONPATH MEGA_KERNEL_HOME MEGA_KERNEL_DIR MK_OPERATOR_HOME MK_SOURCE_DIR MK_WHEEL_ARTIFACTS
```

### 12.2 包边界（双 whl）

| | `blade`（PyPI 名，仓库 `megakernel`） | `sgl-npu-mega`（导入名 `sgl_npu_mega`） |
| --- | --- | --- |
| 版本 | `0.3.2` | `0.3.2` |
| 拥有 | 图构建、`libmega.so`、`libmk_system_builder.so`、`blade_rt` / `blade_schema`、callback、AICPU tar、公开头、`megakernelConfig.cmake` | 插件入口、模型、Native 算子契约；带 payload 的包另含手写 AscendC 源码、`ascendc_ops.so`、`kernels/*.o`、`artifacts.json`（含 `operator_so`） |
| 不拥有 | 算子 `.o`、`ascendc_ops.so`、SGLang 模型 | Blade 运行库、CANN、SHMEM 源码 |
| 构建依赖 | CANN（`ASCEND_TOOLKIT_HOME`）、torch、torch_npu、pybind11 | 纯 Python 包只需 Python / setuptools；带 payload 的包另需 `blade`、CANN、SHMEM 源码 |
| 运行依赖 | CANN 的 `libascendcl.so` 等在进程启动前可找到 | `blade==0.3.2`；进程启动前能找到 `blade/lib` |

**Catlass 已不在任何一个 whl 里**（§1.1）：`setup.py` 不再打包 `3rdparty/catlass_a5/include`，本仓与 megakernel 都不再 vendored；需要 catlass 头的算子用 CANN 自带 include，blade 侧可用 `MK_CATLASS_ROOT` 覆盖。

**交叉点只有三处**：

- 插件 CMake import 已安装的 `blade` 取 cmake 配置；
- 手写算子路径把算子目录写进 `MK_OPERATOR_HOME`、源码目录写进 `MK_OPERATOR_SOURCE_DIR`，并把每个 `.o` 的绝对路径交给 `blade.graph.artifacts.declare()`（写 `MK_KERNEL_MANIFEST`）；
- `ascendc_ops.so` 的 `DT_NEEDED` 含 `libmk_system_builder.so`，后者在 `blade/lib` 而不在算子目录，所以进程启动前必须把 `blade/lib` 放进 `LD_LIBRARY_PATH`（`python -m blade.env` 负责这一段）。

### 12.3 两条构建路径

【码】`scripts/build.sh` 与 `README.md` 描述的是**两条不同的路径**，选择取决于是否需要按需手写的 AscendC 算子（当前只有 `moe_init_routing`）。

#### 路径 A：纯 Python wheel（不含 payload，仅用于开发构建）

```bash
cd sgl-npu-mega
python -m pip wheel --no-deps .
```

- 只含插件入口、模型、`operators/native/` 契约。
- **不含** `ascendc_ops.so` 与 `kernels/*.o`。
- 这条路径只用于不启用手写算子的开发构建，**不作为部署形态**。后果：`operators/ascendc/_payload.py` 在 import 时加载失败，只记 warning 并返回 `None`；`try_direct_route` 见到 `ASCENDC_OPS is None` 就返回 `None`，**静默回退到通用 SDK routing**（`moe_init_routing.py:155-157`）。功能正确，但 direct-route 的小批量收益拿不到；命中窗口时日志里会有一次 `_warn_missing_payload` 的 warning，服务继续运行。

#### 路径 B：带 payload 的平台 wheel（`scripts/build.sh`）

```bash
cd sgl-npu-mega
export SHMEM_HOME_PATH=/path/to/shmem      # 目录里要有 include/shmem.h
PYTHON="$PY" JOBS=32 bash scripts/build.sh -c   # -c 清 build/ output/ dist/
```

【码】它做的事，按顺序（`ba459b0` 之后）：

1. `source scripts/set_env.sh`，要求 `ASCEND_TOOLKIT_HOME`；要求 `SHMEM_HOME_PATH` 且含 `include/shmem.h`（否则退出）。
2. 固定 `ENABLE_PLATFORM_A5=ON`、`ENABLE_PLATFORM_A3=OFF`、`ENABLE_PRE_DISPATCH=ON`。**不再初始化 Catlass 子模块**（已删除）。
3. `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAICORE_ARCH=c310 -DBUILD_OPERATOR_EXAMPLES=OFF` → `cmake --build` → `cmake --install` 到 `output/ascendc/`。
4. **断言产物存在**：`output/ascendc/ascendc_ops.so` 与 `output/ascendc/kernels/moe_init_routing.o`，缺一个就退出。
5. `pip wheel --no-build-isolation --no-deps`（清掉 `MK_OPERATOR_HOME` / `MEGA_KERNEL_HOME`）→ `pip install --force-reinstall --no-deps`。
6. **从 wheel 目录做干净环境校验**（不用开发树 `PYTHONPATH`、不用 `MK_OPERATOR_HOME`）：`load_native()` → `packaged_ascendc_root()` 非空 → `ensure_operator_home()` 写出的 `MK_OPERATOR_HOME` 与解析一致 → `ascendc_payload_so()` 是 `ascendc_ops.so` 且属于该目录 → `artifacts.json` 的 `operator_so` 是 `ascendc_ops`、`kernels` 含 `moe_init_routing` → import `sgl_npu_mega.operators` / `MegaGraphBackend`（若装了 sglang）/ `glm52.adapter` 的 `Target` 与 `NextN`。
7. whl 拷到 `dist/`。

`libmega.so` 与 `libaicpu_manager` 来自 blade wheel，**不由这次构建产出**。

wheel 里的 AscendC 载荷位于 `sgl_npu_mega/operators/runtime`；`packaged_ascendc_root()` 依次探测 `operators/runtime`、`operators/ascendc`、`ascendc`。

**SHMEM 的两副面孔**：`SHMEM_HOME_PATH` 是构建期硬门禁（`build.sh` 与 `CMakeLists.txt` 都要求），但当前唯一的手写算子 `moe_init_routing` 并不 include shmem；运行期真正需要的是 `shmem` Python 模块（`blade.graph.compile.shmem`），`build.py:_init_shmem` 在 `ep_size > 1` 时调用它。

### 12.4 部署机

```bash
source "$CANN_DIR/set_env.sh"                       # LD_LIBRARY_PATH / ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME
pip install --force-reinstall --no-deps sglang-*.whl blade-*.whl sgl_npu_mega-*.whl
eval "$(python -m blade.env)"                       # 把 blade/lib 前插进 LD_LIBRARY_PATH（必须）
# 然后启动服务
```

**必须保留 `mk-env`**：`ascendc_ops.so` 的 `$ORIGIN` RPATH 找不到另一个 whl 里的 `libmk_system_builder.so`（`packaging_and_wheel_build.md` P5，已验证）。

**不要 source** `megakernel/set_env.sh` 或 `sgl-npu-mega/scripts/set_env.sh`；**不要预设** `MK_OPERATOR_HOME` / `MEGA_KERNEL_HOME` / `MK_SOURCE_DIR` / `SCHEDULING_MODE` / `MK_WHEEL_ARTIFACTS`。

**部署自检**（README 给出，能一次确认三仓版本与插件发现）：

```bash
cd /tmp
python - <<'PY'
import importlib.metadata as m
import sglang, blade, sgl_npu_mega
from sgl_npu_mega import operators
from sgl_npu_mega.integration.graph_backend import MegaGraphBackend
print(m.version("sglang"), m.version("blade"), m.version("sgl-npu-mega"))
print([e.name for e in m.entry_points(group="sglang.srt.plugins")])
PY
```

`SGLANG_PLUGINS` 若设了白名单，必须含 `npu_megakernel`，否则插件不会被加载。

import 期由代码写入的变量：

| 变量 | 谁写 | 值 |
| --- | --- | --- |
| `MK_SOURCE_DIR` | `blade/__init__.py` | `setdefault` 为包根；显式 export 优先，路径不同时 `RuntimeWarning` |
| `MK_OPERATOR_HOME` | `paths.ensure_operator_home()` | 解析顺序：目录或 `lib/` 里已有 `ascendc_ops.so`（或旧名 `blockrt_ops.so`）的 `MK_OPERATOR_HOME` → 同样条件的 `MEGA_KERNEL_HOME` → whl 内 `operators/runtime` → 开发树 `output/ascendc` |
| `MK_OPERATOR_SOURCE_DIR` | 同上 | `setdefault` 为包内 `operators/ascendc` |
| `MK_KERNEL_MANIFEST` | `blade.graph.artifacts.declare()` | 临时文件，`名字<TAB>绝对路径`；**C++ 第一次解析算子对象时只读一次**，所以 `import sgl_npu_mega` 必须发生在第一次构图之前（当前 import 顺序满足） |

### 12.5 启动模式（`scripts/launch.sh`）

【码】一个 MODE 同时表达两个**独立**维度：谁执行 target/draft 计算（`sglang` | `mega`），以及递推 draft 步是否融合成一张图。

| MODE | plugin | spec | `MK_DRAFT_DECODE` | `FUSE_DRAFT_DECODE` | target | draft | 融合 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sglang_nospec` | 0 | 0 | 0 | 0 | sglang | none | 0 |
| `sglang_spec` | 0 | 1 | 0 | 0 | sglang | sglang | 0 |
| `mega_nospec` | 1 | 0 | 0 | 0 | mega | none | 0 |
| `mega_spec_sglang_draft` | 1 | 1 | 0 | 0 | mega | sglang | 0 |
| **`mega_spec_fused_draft`**（默认） | 1 | 1 | 1 | 1 | mega | mega | 1 |
| `mega_spec_no_fuse_draft` | 1 | 1 | 1 | 0 | mega | mega | 0 |

别名（带 warning 映射）：`mega_spec` / `mega_spec_fuse_draft` / `decode_loop` → `mega_spec_fused_draft`；`native` → `mega_spec_sglang_draft`；`off` → `sglang_spec`；`off_target` → `sglang_nospec`；`target` → `mega_nospec`。

`--print-config` 只打印解析后的标志（`target_impl` / `draft_impl` / `draft_fused` / `supported`）并退出，不启动服务。

【码】`launch.sh` 导出的环境与参数：

```bash
export SCHEDULING_MODE="${SCHEDULING_MODE:-static}"
export SGLANG_NPU_MK_DRAFT_DECODE=$mk_draft
export SGLANG_NPU_FUSE_DRAFT_DECODE=$fuse_draft
export SGLANG_ENABLE_EMBED_REPLICATION=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
# 插件模式下再 eval 出 MK_OPERATOR_HOME（由 ensure_operator_home 解析）

python -m sglang.launch_server --model-path "$MODEL" --trust-remote-code \
  --device npu --tp-size 8 --pp-size 1 --attention-backend ascend --quantization modelslim \
  --kv-cache-dtype fp8_e4m3 --page-size 128 --context-length "${CONTEXT_LENGTH:-16384}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS:-1}" \
  --chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static "${MEM:-0.67}" \
  --cuda-graph-config '{"decode":{"backend":"full","bs":['"${CUDA_GRAPH_BS:-1}"']}}' \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-18333}" \
  [--enable-npu-megakernel] \
  [--speculative-algorithm NEXTN --speculative-eagle-topk 1 \
   --speculative-num-steps "${STEPS:-7}" --speculative-num-draft-tokens "$((STEPS+1))" \
   --speculative-draft-model-quantization modelslim --speculative-draft-kv-cache-dtype fp8_e4m3]
```

**这些参数与 §8.1 的门禁逐条对应**：`--page-size 128`、`--kv-cache-dtype fp8_e4m3`、`--tp-size 8`、`decode.backend=full`、投机 `topk=1` 且 `draft_tokens == steps+1`。`--enable-npu-megakernel` 只在 `use_plugin=1` 时加。

**并发与捕获必须一起调**：`launch.sh` 的注释写明「a batch size that is served but never captured runs eager, which is an order of magnitude slower and not comparable to the captured lane」。所以 `MAX_RUNNING_REQUESTS` 与 `CUDA_GRAPH_BS` 要一起改。这与 `known_issues.md` 的 MK-KI-007（BS≥4 capture abort / 运行期 OOM）直接相关。

### 12.6 CI 与验证

【码】`scripts/ci/ci.sh` 是统一入口，三段可单独跑：

```bash
bash scripts/ci/ci.sh                                   # build + ops + forward
bash scripts/ci/ci.sh -c                                # 清 build/output/dist 后重建
bash scripts/ci/ci.sh build                             # 只跑 scripts/build.sh
bash scripts/ci/ci.sh ops                               # 只跑单算子测试
bash scripts/ci/ci.sh forward weights=synthetic         # 进程内构造权重，无需 checkpoint
bash scripts/ci/ci.sh forward model=/path/to/GLM 0 1    # 真实权重整网 forward + MTP
bash scripts/ci/ci.sh --devices 3,4 ops forward         # 指定卡，跳过空闲等待
```

不带 stage 名时三段都跑；`scripts/build.sh` 会先安装 wheel 再返回。

【码】`ops` 段实际是 `python3 -m unittest discover -s tests/unit -p "test_*.py" -v`，再 `discover -s tests/operators -p "test_native_*.py" -v`；`forward` 段由 `scripts/ci/run_glm52.sh` 每 rank 一进程跑 `tests/models/test_glm52_forward.py`，再由 `run_glm52_mtp.sh` 跑 `tests/models/test_glm52_mtp.py`，可用 `NUM_LAYERS`（15）、`ITERATIONS`（100）、`BATCH_SIZE`（8）、`MTP_TEST_ARGS`、`FORWARD_TIMEOUT`（300）、`FORWARD_STALL_SEC`（180）、`CI_DEVICE_POLL_SEC`（8）、`OUTPUT_DIR`（默认 `<repo>/report`）等环境变量。

`docs/ci.md` 已按同一口径重写，参数分类、设备检查与超时变量都与 `scripts/ci/` 一致；细节以文档与 `ci.sh -h` 为准。

### 12.7 出包 / 部署的陷阱与文档冲突

| # | 项 | 证据 | 影响 | 建议 |
| --- | --- | --- | --- | --- |
| D1 | **`SCHEDULING_MODE` 必须是 `static`** | 【码】`policy.open_native_capture` 要求 `SCHEDULING_MODE == "static"` 且设备名以 `Ascend950` 开头，否则抛 `UnsupportedNativeCapture`；`graph_backend._capture_unit` 捕获后只记 warning 并返回 `None` | `SCHEDULING_MODE=dynamic` 会让**所有 MK Session 都不录**，服务静默全量退回宿主 NPU graph——没有异常，只有 capture 日志里的 warning | 部署文档把「static」写成硬要求；`launch.sh` 已 `:-static` 兜底，但外部预设会覆盖它 |
| D2 | **缺 payload 只打一次 warning** | 【码】`_payload.py` 加载失败只 warning；命中窗口且 `ASCENDC_OPS is None` 时 `_warn_missing_payload` 打一次 warning 后回退 | 走路径 A 出包时 direct-route 收益会消失，但日志里有一次性提示，服务不中断 | 已按「不阻断服务」定稿；排查时搜这条 warning |
| D7 | **退役变量会让启动失败** | 【码】`policy.draft_mode()` 见到 `MK_FUSED_DRAFT` 或 `SGLANG_ASCEND_DRAFT_MODE` 即 `ValueError`；连带 `MK_FUSED_DRAFT_STEP_OPT` 永远到不了 | 旧部署脚本带着旧变量会直接报错 | 部署前确认这两个变量不在环境里 |
| D8 | **不要设 `MEGA_KERNEL_HOME` / `MEGA_KERNEL_DIR`** | `packaging_and_wheel_build.md` §4.5 | 前者只在目录里已有 `ascendc_ops.so`（或旧名）时被当作覆盖并告警；后者已弃用 | 保持不设 |
| D13 | **SHMEM 的构建期门禁与运行期需求不是一回事** | 【码】`build.sh` / `CMakeLists.txt` 要求 `SHMEM_HOME_PATH`，但 `moe_init_routing` 不 include shmem；运行期需要的是 `shmem` Python 模块（`blade.graph.compile.shmem`） | 构建机要准备 SHMEM 源码仓，运行期要装 Python 模块，容易被当成一件 | 文档里分开写（§9.2 M19） |

---

## 13. 设计与实现差异复核（2026-12-08）

本节只记录**本次 rebase + review 中新发现或发生变化**的差异；2026-12-07 已裁决的条目仍在 §10。每条给出：设计/旧文档怎么说、当前代码怎么做、证据、哪一侧更合适、处理建议。**尚未处理的条目按 A/B/C 三组单独记录在 [megakernel-plugin-design-todo.md](megakernel-plugin-design-todo.md)。**

| # | 差异点 | 设计 / 旧文档 | 当前代码 | 判断 | 处理建议 |
| --- | --- | --- | --- | --- | --- |
| D-1 | 分步 draft 的 `can_run_graph` 钩子与批量 | §10.5.1 写 `REPLACE` 恒置 `False`，并把「只支持 `batch_size == 1`」列为代价 | 最终形态（2026-12-08）：两个 AROUND hook 删除，宿主新增 `owns_draft_round` / `run_draft_step` 两个声明式槽；`_eligible` 支持任意 batch、`window_fits` 与 TP 投票保留；单步 Session 由 `MegaGraphBackend._step_sessions` 托管 | **代码更合适**：宿主原生 draft 图不再被无条件剥夺，MK 与宿主回退共存；且不再 patch 宿主私有方法 | §5.5 标为历史；现行契约与上机验证见 §10.5.1 |
| D-2 | 录图时如何拿到 capture batch | §5.1 写「`uses_capture_batch = True`，所以 `capture_one` 能拿到 runner 的 capture batch」 | `capture_one` 在 `capture_inputs is None` 时临时挂 `ModelRunner.capture_head_hooks`（target）或 `capture_tail_hooks`（nextn）记住真实 batch，跑完摘掉（`graph_backend.py:47-69`）；宿主调用签名是 head `hook(runner, forward_batch)`、tail `hook(runner, out, forward_batch, num_tokens)` | **代码更合适**，且宿主 `plugin_kernels/npu/README.md` 已把这两个 hook 写成契约 | §4 / §5.1 已更新；建议补一条单测锁住两个钩子的参数个数（宿主改签名时能立刻发现） |
| D-3 | `replay_draft_graph` 签名 | 2026-12-07 记的是 `shape_key` 版声明；本文 2026-12-08 早先版本据旧本地分支判为「插件多 `can_run_graph`、分支不可达」 | 宿主 `sgl_mega_npu_dev@348a20381e` 已改成 `(*, runner, batch, forward_batch, can_run_graph)`，worker 传 `can_run_graph=can_run_decode_cuda_graph`（`eagle_worker_v2.py:805`）；插件 `(*, runner, batch, forward_batch, can_run_graph=False, shape_key=None)` 与之对齐，shape key 由插件重建（§3.5） | **两侧已对齐，结论反转**；残留的 `shape_key=None` 没人传，属兼容垃圾。插件依赖 `_pad_to_bucket` / `_make_graph_key` / `_sampling_variant` / `_resolve_attention_variant` / `capture_bs` 五个宿主成员，但宿主自己 `execute()` 也用同一套，可接受 | 删掉插件的 `shape_key` 参数；补一条单测断言「插件算出的 shape key 与宿主 `execute()` 选中的 key 相同」；把这五个成员写进 L1 契约的风险清单 |
| D-4 | dump 模块名 | §1.3 写 `glm5_2*.py … debug` | `d420a6a` 改名 `glm5_2_dump.py` | 代码更合适（dump 命名统一 + 删死代码） | 文档已更新；旧脚本与旧文档里的 `glm5_2_debug` 引用需一并替换 |
| D-5 | 回放输出双缓冲的持有期 | §6.3 写「只能持有到下一次回放消费完成」，并归因于 `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` 门禁 | `_copy_output` 每个 key 两个 buffer 交替，返回张量能撑过下一次回放、被再下一次覆盖（`tests/unit/test_graph_backend.py` 的 `test_output_copies_reuse_two_generations_without_aliasing_session`） | **代码更准确**：原文比代码保守，且 overlap-plan 门禁只影响调度，不决定缓冲代数 | §6.3 已按代码改写；调用方契约写成「同一 key 的连续两次回放之间有效」 |
| D-6 | `benchmark/agentx` 引用 | `docs/known_issues.md` 10 余处引用 `benchmark/agentx/{reports,results,prompts}` | `5d997c5` 已整目录移除 | 文档过时 | **已处理（2026-12-08）**：`known_issues.md` 重写为只保留未解决条目、不再引用 agentx 路径；未解决条目的后续动作见 [megakernel-plugin-design-todo.md](megakernel-plugin-design-todo.md) C5 |
| D-7 | `__pycache__` 描述自相矛盾 | §1.3 说「还留着已删模块字节码，建议清理」，而分支实际已清理 | 分支已清理；`__pycache__/` 在 `.gitignore` | 文档过时 | §1.3 已改为与现状一致 |
| D-8 | target 侧 `ModelCache` 与离线 `forward` | §10.5.1 与 §0.2.1（ModelCache 行） 记录「本轮删除」 | 本分支已落地：`build_graph_for` 只返回 `list[GraphUnit]`、新增 `replay_unit`、`clear_graph_cache` → `reset_outputs`，`tests/unit/test_graph_ownership.py` 去掉 ModelCache 用例 | 与 §10.5.1 与 §0.2.1（ModelCache 行） 裁决一致 | 已完成；MTP 侧 `graph_cache` 保留（§10.5.1 与 §0.2.1（ModelCache 行）），本次未动 |
| D-9 | payload 改名与 blade 版本 | §11.4.1 记录改名但未绑定发布顺序 | 本分支落地 `ascendc_ops.so` + `artifacts.json: operator_so`，并把 `pyproject` 依赖钉到 `blade==0.3.2`；`operator_so` 字段 blade 0.3.1 已有（`433335cf7`），但 `ascendc_ops.so` 的布局标记只在 0.3.2（`78eb2ff7f`）加入 | 改名在 0.3.1 上「可用但有条件」（载荷目录必须带 `kernels/`）；0.3.2 才是完整配套 | **已定（2026-12-08）**：保持 `blade==0.3.2`，本分支与 megakernel `code/ascendc-payload-name` 配套、一起合入；不改 pin，不单独合并本分支的代码部分 |

| D-10 | `plugin_kernels/README.md` 硬件表缺 NPU | 旧记录写「已补」，但只存在于已被取代的本地分支 | 已在 fork 分支补上 `npu/` 一行（`25b140080b`）；`plugin_kernels/npu/README.md` 完整 | 文档已对齐 | 保持该行即可 |

### 13.1 插件内收尾

- **D-3**：删掉 `shape_key` 参数并补「插件 key == 宿主 `execute()` key」单测。
- **D-2**：补两个 capture hook 参数个数的单测（已完成，`7b149f7`）。

### 13.2 本次 review 中改掉的代码问题

- `paths.py` 的覆盖告警在目录里只有旧名 payload 时会打印新文件名；已改为打印实际探测到的文件名（`resolve_operator_home`）。

---

## 附录 A：关键文件索引

| 主题 | 文件 |
| --- | --- |
| L1 契约（provider 侧） | `sglang/python/sglang/kernels/plugin_kernels/npu/spec.py`、`.../npu/README.md` |
| L1 集成 | `sglang/python/sglang/srt/kernel_plugins/npu/{__init__,binding}.py` |
| L1 消费点 | `sglang/.../model_executor/model_runner.py:1261`（`install_npu_megakernel`）、`.../runner_backend/utils.py:111`（`graph_backend`）、`.../speculative/eagle_megakernel.py:165-170`（`draft_runtime`）、`.../speculative/eagle_worker_v2.py:805`（`replay_draft_graph`） |
| L1 capture hooks | `ModelRunner.capture_head_hooks`（target，`hook(runner, forward_batch)`）、`capture_tail_hooks`（nextn，`hook(runner, out, forward_batch, num_tokens)`）——2026-12-08 起插件用它们取真实 capture batch |
| L1 契约文档 | `sglang/python/sglang/kernels/plugin_kernels/npu/README.md`（声明式 draft 入口 + 两个 hook）；总表 `plugin_kernels/README.md` 仍缺 NPU（§13 D-10） |
| L1 server arg | `sglang/python/sglang/srt/arg_groups/fields/exec_.py:279` |
| L2 安装与绑定 | `sgl_npu_mega/integration/binding.py`、`policy.py`、`routing.py`、`preflight_log.py` |
| L2 图与回放 | `sgl_npu_mega/integration/graph_backend.py` |
| L2 draft | `sgl_npu_mega/integration/draft.py`（融合）、`draft_step.py`（分步）、`pd_decode.py` |
| L2 公共设施 | `sgl_npu_mega/integration/tensor_bind.py`、`graph_registry.py`、`profile_follow.py`、`audit.py` |
| L3 GLM-5.2 | `sgl_npu_mega/models/glm52/{spec,sglang_bridge,build,adapter,model_args,target_metadata}.py` + `glm5_2*.py` |
| L3 通用 | `sgl_npu_mega/layers/*.py`、`sgl_npu_mega/operators/{native,ascendc}/*`、`sgl_npu_mega/parallel.py` |
| L4 runtime | `megakernel/blade/graph/{capture,compile,ops,cache,native}` |
| L4 同步文档 | `megakernel/docs/megakernel_oss_sync_adaptation.md` |
| 边界守卫 | `sgl-npu-mega/tests/unit/test_layer_boundaries.py` |

## 附录 B：核对方法

本文的【码】结论可用下列命令复核（在各仓根目录执行）：

```bash
# L1 契约是否已上游

# 插件包结构与已删模块
ls sgl-npu-mega/sgl_npu_mega/{integration,layers,operators,models/glm52}
grep -rn "blockrt\|MEGA_KERNEL" --include="*.py" sgl-npu-mega/sgl_npu_mega

# target 侧 ModelCache 是否已删干净（期望：空）
grep -rn "model_cache\|compute_graph_cache_key" --include="*.py" sgl-npu-mega/sgl_npu_mega sgl-npu-mega/tests
# MTP 侧缓存也已删除（期望：只剩 clear_graph_cache 的融合 extend 分支）
grep -rn "graph_cache\|ModelCache" --include="*.py" sgl-npu-mega/sgl_npu_mega sgl-npu-mega/tests | head

# 手写 AscendC 是否在服务路径
grep -rn "operators.ascendc" --include="*.py" sgl-npu-mega/sgl_npu_mega

# 文档里已消失的标识符
for k in target_supported supports_decode SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE \
         note_opaque_launch capture_backend PrewarmDriver fused_extend npu-mtp-mode \
         glm5_2_debug test_capture_backend _no_draft_graph; do
  printf "%-40s %s\n" "$k" "$(grep -rl --include='*.py' -- "$k" sgl-npu-mega/sgl_npu_mega | wc -l)"
done

# replay_draft_graph 的宿主声明与插件实现是否一致（§13 D-3）
grep -n -A6 "def replay_draft_graph" sglang/python/sglang/srt/speculative/eagle_megakernel.py
grep -n -A3 "def replay_draft_graph" sgl-npu-mega/sgl_npu_mega/integration/draft.py
```
