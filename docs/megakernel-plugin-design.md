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
> **2026-12-08 修订（本次复核）**：基线推进到 `sgl-npu-mega` `develop@dcac073`，其中包含 `a1a9f62`（target 录图改走 capture-head hook、NextN 走 EAGLE tail hook、分步 draft 支持批量与 TP 投票）、`d420a6a`（dump 命名统一，`glm5_2_debug.py` → `glm5_2_dump.py`）、`50c8bc8`（注释英文化）与 benchmark 侧改动（`benchmark/agentx` 已移除）；本分支再叠加 ModelCache 下线、payload 改名与 0.3.2 版本对齐。宿主侧同步到 `sglang` `sgl_mega_npu_dev@0d4e51bd46`（声明式 draft 入口改为 `can_run_graph`、安装入口收口到 `install_npu_megakernel`、`npu/README.md` 写明两个 capture hook）。受影响的结论已在 §1.1、§1.2、§3.3、§3.4、§3.5、§4、§5.1、§5.4、§5.5、§5.6、§6.3、§8.1、§9.2、§0.2.1（I10 行）、§10.5、§10.6 与附录更新。**本次复核发现的「设计与实现差异」逐条清单、分析与处理建议历史差异见 git。**
>
> 出包与部署见 §12。
>
> 本文不替代上游 SGLang 的 `kernels/plugin_kernels/README.md` 与 `plugin_kernels/npu/README.md`——那两份是 L1 契约的权威说明，本文只做对照与补充。

---

## 0. 定位与文档地图

### 0.1 整合了哪些文档

原先关于「插件化接入」的设计散在 9 份文档里，且互相引用、互相覆盖。本文给出唯一现行口径，并给每份旧文档一个明确状态；已清理的历史记录以 git 历史为准。

**`README.md`（`ba459b0` 重写）是当前最准确的单文件入口**：仓库边界、目录结构、环境要求、三仓安装顺序、`scripts/build.sh` 的六个步骤、部署自检、载荷解析顺序、launch 模式表、准入约束、CI、profile、运行期环境变量、已知遗留都在里面，；本文与 README 的分工：README 讲「怎么装、怎么跑、有哪些开关」，本文讲「为什么这么设计、哪层拥有什么、文档与代码哪里不一致」。

| 旧文档 | 状态 | 仍可引用的部分 | 处理建议 |
| --- | --- | --- | --- |
| `SGLang接入.md`（2964 行） | **部分过时** | §1 对 sgl-nvidia-mega 的分析；§3.1 图 backend 方案对比；§3.2 投机方案对比 | §1 可作为 NV 对照资料保留；§2、§3.3、§4 的实施章节按 §10 裁决更新或标历史 |
| `architecture.md` | **现行（已合并层边界文档）** | 全文，尤其 §2.2 运行时对象、§2.4 三条执行缝、§5 编译与缓存、§6 性能验证边界、§7 明确不跨的东西 | 已合并 `layer_boundaries.md` 并刷新图数量、分步 draft 与 ModelCache 口径；旧状态标记已删除 |
| 早期接入适配记录 | **已删除（本轮清理）** | 无 | 原文自标被取代（2026-11-26），历史见 git；内容与 `blade` 现状不符 |
| 两份迁移 / 同步记录 | **已删除（本轮清理）** | 迁移过程与验证记录见 git 历史 | `blockrt` → `blade` 已完成，操作步骤不再适用 |
| `models_glm52_design_drift.md` | **现行（2026-12-09 刷新）** | 仍不一致的文档事实与失效引用，见文内 §2 | 已对齐的条目已删除；后续新增偏离先补这里 |
| `backend_plugin.md`（960 行） | **现行设计** | §1 决策与现状；§3 混图策略；§6 backend 接入；§7.1 多引擎扩展 | 正文是现行口径，历史设计变更在附录 B |
| `packaging_and_wheel_build.md` | **现行（2026-12-07 重写，2026-12-08 更新）** | 全文 | 载荷名、目录树、变量表都已按实际代码更新；SHMEM 与 Catlass 已整体移除；运行期变量的权威清单在 `envs_list.md`，本文不再重复 |
| `ci.md` | **现行（2026-12-07 重写）** | 全文 | 按 `scripts/ci/` 与 `tests/` 的实际内容重写，参数分类、设备检查、超时变量都已对齐 |
| `known_issues.md` | **现行（2026-12-08 重写）** | 未解决条目全文 | 只保留 OPEN 项；见 §11.2 |

megakernel 仓的 `docs/megakernel_oss_sync_adaptation.md` 是 L4 底座同步的权威文档，本文 §1.2 引用它，不重复其内容。

### 0.2 设计点采用状态总表（重点）

**读法**：本表把旧设计文档里的每个实质性设计点，与代码现状逐条对齐。**✅ 已采用** 表示代码按该设计实现，可直接作为现行口径；**⚠️ 部分采用** 表示只落地了一部分，括号里写清缺什么；**❌ 未采用** 表示代码走了另一条路，裁决见 §10；**🗑 已否决** 表示文档自身已否决或已被明确排除。

> 「出处」列写的是**旧文档**里的章节号（已删除的历史分层设计、`SGLang接入.md` 等），不是本文的章节号；本文自己的章节引用一律写成「见 §x.y」。

#### 0.2.1 总体架构（历史分层设计）

| 设计点 | 出处 | 状态 | 实际落点 / 说明 |
| --- | --- | --- | --- |
| 按「谁拥有什么」切四层（L1 宿主 / L2 对接 / L3 模型 / L4 runtime） | §0.0.2、§0.2 | ✅ 已采用 | 见 §2。`integration/` = L2，`models/glm52/` = L3，`blade` wheel = L4 |
| L2 + L3 合为一个 pip 包，L4 独立单包 | §0.2、§3.1 | ✅ 已采用 | `sgl-npu-mega` 单包 + `blade==0.3.2` wheel |
| L4 不认识 SGLang，可整体搬走 | §0.0.2 | ✅ 已采用 | 【码】`blade/` 无 sglang import |
| 三个设计原则：契约在前 / 能力下沉 / 能力逐项接入 | §0.0.3 | ✅ 已采用 | 契约见 §3；bucket 与 warmup 留在宿主 runner；target → draft 分阶段开放 |
| **方案 3：`MegaGraphBackend` 同一 shape 多份图** | §0.4、§5.0 | ✅ 已采用 | 【码】`integration/graph_backend.py`。**实际是三份**（`_graphs` + `_sessions` + `_short_verify_sessions`），文档写的「双份」少一份（§0.2.1（多份图行）） |
| 方案 1：关掉 SGLang 图 + MK 自持 `ModelCache` + `_Dispatch` 替换 `model.forward` | §0.4.1 | 🗑 已否决 | 代码未实施。target 与 MTP 两侧 `ModelCache` 均已删除（§10.5.1 与 §0.2.1（ModelCache 行）） |
| `sgl_npu_mega/plugins/` 十一文件包 | §0.1、§3.1.0 | ❌ 未采用 | 实际是 `integration/`（15 个文件），职责划分不同（§1.3） |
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
| `unit.update` 地址对不上时 warning 并退回 NPU graph；`SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE=1` 时改为抛 | §0.4.5 | ❌ 未采用 | 【码】`_replay_target`（`graph_backend.py:324-342`，`unit.update` :332、`unit.replay` :333）与 `execute_draft_graph`（`:410-421`，update :418、replay :419）的 `unit.update` / `unit.replay` **都没有 try/except**，异常直接上抛；宿主 `plugin_kernels/npu/README.md` 也写明「Execution failures propagate to the caller」。文档设想的「逐 rank 静默退回 NPU graph」在 TP 下会造成路由分叉，反而更危险（§0.2.1（执行期失败行））。严格开关本身也是死变量 |
| 未匹配 8 字节槽保留捕获时的值（`note_opaque_launch`） | §0.4.7 | 🔒 保留扩展点（2026-12-09） | 2026-12-08 核实：captured-launch 生产者（`record_captured_launch` / `ObserveLaunches` / `libmk_capture.so`）已随 native 执行层删除，三仓 + site-packages 零调用点；`note_opaque_launch` 同样零调用 → `bindCapturedIo` 与「跳过的 launch 不进图」当前都没有生效路径。2026-12-09 定案：代码保留，等生产者回来复用，不删 |
| PD 分页 draft KV（`draft_kv_ring`）只留扩展点 | §0.4.7、§7.6 | ✅ 已采用（按预留处理） | 【码】`pd_decode.py` 就绪条件要求 `draft_kv_ring is None` |
| `§0.0.4` 的三值 `--npu-mtp-mode`（`native`/`decode_loop`/`fused_extend`） | §0.0.4 | ❌ 未采用（§0.0.4 已按两个 env 改写） | 两个正交 env：`SGLANG_NPU_MK_DRAFT_DECODE` × `SGLANG_NPU_FUSE_DRAFT_DECODE`（§0.2.1（模式开关行））；`fused_extend` 是未来扩展项，当前不开放（§9.2 M7） |
| 兼容旧部署：旧 `MK_FUSED_DRAFT` 映射为整段 | §0.0.4 | ❌ 未采用（改为报错） | 【码】`policy.draft_mode()` 见到 `MK_FUSED_DRAFT` / `SGLANG_ASCEND_DRAFT_MODE` 即 `ValueError` |
| 附录 B 的「新增一个模型六步」 | 附录 B | ⚠️ 部分采用 | 实际是 `spec.py` + `sglang_bridge.py` + `build.py` + `adapter.py` + `register_spec`。附录 B 的 `kv_pool.py` / `metadata.py` / `test_contract.py` 步骤未采用 |

#### 0.2.2 宿主插桩点（历史分层设计 §1.3、`SGLang接入.md` §3.3）

| 插入点 | 设计 | 状态 | 实际落点 |
| --- | --- | --- | --- |
| **I1 / I2** | 参数解析期设默认值 + `config_disable_reasons` 一次列全后 fail-fast | ✅ 按 NPU 契约改写（2026-12-09） | 校验半边按“**参数解析期告警 + `prepare` 的 `Decline` 回退原生 NPU**”实现：`arg_gate.py` 用 `register_resolution_hook("handle_other_validations")` 跑 `linear_config_failures`，只 warning 不拦启动；可预期的不支持由 `prepare` 返回 `Decline`，宿主记 info/warning 后保留 `NPUCudaGraphBackend`。fail-fast 只保留给非预期状态（`prepare` 抛异常、各 rank 签名不一致）。I1 的默认值半边（`decode.backend=disabled`、`decode.bs` 快照）属已否决的方案 1，不采用 |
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
| 方案 5：decode loop 融合与不融合双模式，共用同一份单步 model | ✅ 已采用 | 融合 = `MegaGraphBackend.execute_draft_graph`；不融合 = 宿主的 `owns_draft_round` / `run_draft_step` 两个声明式槽，单步执行在 `draft_step.run_step`。开关是两个 env |
| 融合模式 sampler 在 loop 内，仅 top-1 | ✅ 已采用 | 【码】`SuffixProposer.identity_recurrent_sampling = True`；`can_decode` 要求 `greedy(batch)` |
| 不融合模式走 SGLang 全功能 sampler | ✅ 已采用 | 【码】`draft_step.eligible()` 不检查 greedy，单步路径保留宿主的全功能 sampler |
| extend 只换单步 model（路线 C） | ❌ 未采用 | draft extend 仍走宿主；`forward_mtp_sequence` / `sglang_fused_extend_abi` 是未来扩展项，当前不开放（§9.2 M7） |
| 方案 4（extend loop 也融合） | 🗑 留作目标形态 | 未实施 |
| 多 rank 一致性由插件保证 | ✅ 已采用 | `all_admit` / `replicated_draft_decline` |

#### 0.2.4 图与缓存（`backend_plugin.md`、`接入实施计划.md`）

| 设计点 | 状态 | 说明 |
| --- | --- | --- |
| blockrt 整图 backend 化（对齐 `BaseGraphBackend`） | ✅ 已采用 | `MegaGraphBackend(NPUCudaGraphBackend)` |
| 单张 `GraphUnit` + `capture_units`，插件捕获不自带缓存 | ✅ 已采用 | 接入实施计划阶段 A 已落地 |
| 混图：MK 算子与原生算子进同一张 Session | ✅ 已采用 | native `TiledOperator` 契约 + 单个按需手写的 AscendC 算子同图（§7） |
| 一个 shape 只留 `_graphs` 一份图（阶段 C 验收） | ❌ 未采用 | 实际为宿主 `_graphs` + 三类 MK Session；`capture_backend.py` 未建；两侧 `ModelCache` 已删（§10.5.1 与 §0.2.1（ModelCache 行）） |
| 方案 1 作为过渡阶段（阶段 B） | 🗑 未实施 | 直接走方案 3 |
| 多引擎扩展（vLLM 复用） | ❌ 未实施 | `backend_plugin.md` §7.1 仍是设计 |

#### 0.2.5 执行与数据（`architecture.md`）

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
| 三仓分工：SGLang 持 bucket/warmup/`_graphs`，插件持 Session | ✅ 已采用 | `architecture.md` §1 |
| 插件不改 SGLang 源码、不 AROUND 包 `resolve_decode_backend` | ✅ 已遵守（2026-12-08） | decode/verify 遵守；分步 draft 的两个 AROUND hook 已删除，改为宿主显式调用的声明式槽（§10.5.1） |
| 服务回放不查 `Glm52MegaKernel.model_cache` | ✅ 已采用 | 见 §0.2.1 |
| 第二个模型新增 `models/<arch>/{spec,handoff,build}.py` + `register_spec` | ⚠️ 部分采用 | 目录与文件名不同（`sglang_bridge.py` 而非 `handoff.py`），`ModelConstraints` 参数化已就位 |

#### 0.2.6 尚未落地的设计点汇总（按优先级）

| 优先级 | 设计点 | 缺口 |
| --- | --- | --- |
| P2 | draft extend 单步接入（路线 C） | 未实现 |
| P3 | `SCHEDULING_MODE=dynamic` 下的 MK 录图 | 后续要支持的模式，尚未实现；当前不拦启动，MK 不录图、告警后回退宿主 NPU graph（§12.7 D1） |
| — | `fused_extend`（未来扩展） | 代码保留，当前不开放；服务路径无调用点（§9.2 M7） |

### 0.3 三条贯穿全文的判据

判断一段逻辑该放哪一层，用这三条（四层边界）：

1. **它是否依赖 SGLang 的类型或时点？** 是 → L1/L2；否 → L3/L4。
2. **它是否含某个模型的语义（层数、head 数、packed 布局、融合顺序）？** 是 → L3；否 → L2 或 `layers/`/`operators/`。
3. **它是否含设备执行原语（录图、Session、collective、编译缓存）？** 是 → L4；否 → 不进 L4。

---

## 1. 现状事实基线

### 1.1 三仓与依赖形态

| 仓 | 本地分支 | 关键事实 | 证据 |
| --- | --- | --- | --- |
| `sglang` | `sgl_mega_npu_dev`（`origin` = `0d4e51bd46`；本地 HEAD `25b140080b`，未推送） | fork（`origin` = `M0reDr1nk/sglang`），领先 fork `main` **777 笔**，含 101 笔 NPU/Ascend/megakernel 相关提交；已 merge 过 upstream main。capture hook 契约、安装入口收口（§3.3）与 `replay_draft_graph` 在 `origin@0d4e51` 上；**声明式 draft 槽（`owns_draft_round` / `run_draft_step`）由本地未推送的 `9f95e1bb` 引入**（`eagle_megakernel.py:70,84`），按 `origin@0d4e51` 部署时分步槽不会被调用。旧的本地分支 `code/npu-contract-followups`（`025f3957d1`，`shape_key` 版签名）已被 `348a20381e` 取代，不要再用 | `git rev-list --left-right --count origin/main...HEAD` |
| `megakernel` | `oss-sgl-npu-mega` | 顶层 Python 包是 `blade/`（不是 `python/blockrt`），`setup.py` version `0.3.2` | 【码】`megakernel/setup.py:249`、`megakernel/blade/graph/native.py` |
| `sgl-npu-mega` | `develop` | `version = "0.3.2"`，`dependencies = ["blade==0.3.2"]`，entry point `npu_megakernel = "sgl_npu_mega:register"` | 【码】`pyproject.toml:7-13` |

**L4 的消费方式已经换过两次**：`for-sgl-npu-mega` 子模块 → `megakernel_oss` → 现在的 **`blade` wheel**。`CMakeLists.txt:8-13` 写明算子编在 blade wheel 上。旧文档里所有「子模块 `3rdparty/megakernel`」「`blockrt==0.1.x`」「`python/blockrt/...`」的描述都已失效。

**本仓已无任何子模块**（2026-12-07 `ba459b0`）：`3rdparty/catlass` 与 `3rdparty/catlass_a5` 已删除，`3rdparty/` 目录整体不存在，`.gitmodules` 只剩一个 0 字节文件。**2026-12-08 起 Catlass 与 SHMEM 输入整体移除**：唯一的手写算子 `moe_init_routing` 既不 include `shmem.h` 也不 include 任何 Catlass 头，插件与 blade 都不再解析 `MK_CATLASS_ROOT` / `SHMEM_HOME_PATH`，`3rdparty/` 下也不再保留任何 vendored 树。将来新增 CUBE/MIX 手写算子若依赖 Catlass，需要重新引入头文件来源（子模块或 CANN 自带版本）并恢复 include 解析。

### 1.2 L1 契约在 fork 分支（部署基线）

【码】`sglang` 的 fork `main` 里：

- `python/sglang/kernels/plugin_kernels/` 有 `nvidia/`、`amd/`，**没有 `npu/`**；
- `python/sglang/srt/kernel_plugins/` 有 `amd/`、`nvidia/`，**没有 `npu/`**。

NPU 的两个契约文件（`plugin_kernels/npu/spec.py` 64 行、`srt/kernel_plugins/npu/binding.py` 76 行）、安装入口（`srt/kernel_plugins/npu/__init__.py:install_npu_megakernel`）与三个调用点（`model_runner.py:1261`、`runner_backend/utils.py:111`、`speculative/eagle_megakernel.py:194-199`）都只在 `sgl_mega_npu_dev` 上。

这是部署基线：NPU 契约只存在于 fork 分支，**不计划直接合入 SGLang 主线**；部署使用 `sgl_mega_npu_dev`，并定期 merge upstream main。

### 1.3 插件包实际结构

```text
sgl_npu_mega/
├── __init__.py            # register()：登记两条 spec 路径 + 装 profile_follow / arg_gate
├── _runtime_env.py
├── paths.py               # AscendC payload 解析与 blade 配置注入
├── parallel.py            # ParallelTopology / ExpertPartition（零上层依赖）
├── integration/           # L2：跨模型公共接缝（严禁 import models/）
│   ├── binding.py         # Binding、open_role、replicated_target_decline
│   ├── policy.py          # ModelConstraints、部署门禁、greedy、page_slots、window_fits
│   ├── routing.py         # TargetRoute、agree_target_route、all_admit（无包内 import）
│   ├── graph_backend.py   # MegaGraphBackend（NPUCudaGraphBackend 子类）
│   ├── graph_registry.py  # record_graph / flush_graph_registry / dump_dag_nodes_to_file
│   ├── tensor_bind.py     # 地址快照、copy_into、三态 FieldBinder
│   ├── draft.py           # NpuEagleDraftRuntime（融合 draft 回放 + 两个声明式槽）
│   ├── draft_step.py      # 分步 draft 的 eligible / run_step（声明式槽的实现体）
│   ├── arg_gate.py        # 参数解析期告警门（只 warning，不拦启动）
│   ├── supported_models.py # 支持模型表：arch → ModelConstraints（arg-time 门查它，spec 引用同一条目）
│   ├── env.py             # 插件层环境变量解析（env_flag / env_int）
│   ├── pd_decode.py       # PD draft KV 就绪钩子
│   ├── profile_follow.py  # 跟随 SGLang profiler 开关 MK profiling
│   ├── audit.py           # 可选数值审计落盘
│   └── preflight_log.py
├── layers/                # communicator / layernorm / linear / moe / quant_linear
├── operators/
│   ├── native/            # 32 个模块、46 处 register() 的 TiledOperator 契约（TORCH_CAPTURE）
│   └── ascendc/           # moe_init_routing（BaseOp/@register）+ src/ + _payload.py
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

### 2.1 四层所有权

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

### 2.2 关键设计决策

**插件化路线。**

采用“宿主显式调用 + `MegaGraphBackend` 同时持有 NPU graph 与 Session”。宿主在 NPU 分支直接调 `npu_binding.graph_backend()`，插件不 patch `resolve_decode_backend`。未采用方案 1（关 SGLang 图、`_Dispatch` 替换 `model.forward`、MK 自持 `ModelCache`、REPLACE 平台方法）：它会改变宿主行为、影响其它 NPU 模型，且 `ModelCache` / `PrewarmDriver` 已从代码删除。

**图的所有权。**

同一个 `shape_key` 保留三份产物：父类 `_graphs` 的 NPU graph（回退用）、`_sessions` 的 target Session、`_short_verify_sessions` 的短上下文 verify Session；分步 draft 另用 `_step_sessions`。同一次 forward 只重放一种，route 为 HOST 时走父类。

**KV 与权重。**

KV pool 由 SGLang 分配，插件只建零拷贝逐层视图，不子类化、不换池；维度、dtype、页大小、层数在 `accept` 一次校验，换池即报错。权重走零拷贝 handoff，构建前后各做一次 storage 快照断言；只有 MLA 吸收拆分需要显式复制（`w_kc` / `w_vc` 重建）。

**draft。**

两个正交开关：`SGLANG_NPU_MK_DRAFT_DECODE` 决定 MK 是否执行 draft，`SGLANG_NPU_FUSE_DRAFT_DECODE` 决定递推步是否融合。融合走 `execute_draft_graph`（要求 greedy、top-1）；分步走宿主的 `owns_draft_round` / `run_draft_step` 两个声明式槽，保留 SGLang 全功能 sampler。未采用 AROUND hook 方案（已删除），也不再提供 `fused_extend`（保留为未来扩展）。

**失败语义。**

可预期的不支持：参数解析期 warning、`prepare` 返回 `Decline`、宿主保留原生 NPU 路径。只有异常参数（退役变量、非法开关组合）与非预期状态（`prepare` 抛异常、各 rank 签名不一致、`unit.update` / `replay` 异常）才快速失败，不做逐 rank 静默降级。

**调度模式。**

当前要求 `SCHEDULING_MODE=static`；`dynamic` 是后续要支持的模式，设计与代码都不拦截。非 `static` 时 `open_native_capture()` 抛 `UnsupportedNativeCapture`，`_capture_unit` 记 warning 后丢弃该 Session，服务回退宿主 NPU graph。

**包边界。**

两个 wheel：`blade`（L4，图构建、Session、编译缓存、AICPU tar）与 `sgl-npu-mega`（插件入口、模型、算子契约；带 payload 的包另含 `ascendc_ops.so` 与 `kernels/*.o`）。交叉点只有三处：CMake 取 blade 配置、`set_operator_home()` 注入算子目录、`ascendc_ops.so` 的 `DT_NEEDED` 依赖 `blade/lib`。

**并行与通信。**

首版只支持 TP；跨 rank 的路由与投票用 `tp_group.cpu_group` 的 MIN `all_reduce` / `all_gather_object`。PD 分离沿用宿主已有的传输与后缀协议，插件不自建通信层。

**契约守卫。**

`tests/unit/test_layer_boundaries.py` 用 AST 锁死依赖方向；`tests/unit/test_arg_gate.py` 锁住“支持模型表 = spec 的 constraints + 注册架构”这一事实；`scripts/build.sh` 在干净环境里 import 插件入口与模型适配层，防止 wheel 里缺件。

## 3. L1 ↔ L2 契约（精确到代码）

### 3.1 注册与发现

【码】`sgl-npu-mega/pyproject.toml` 在 **`sglang.srt.plugins`** 组登记 `npu_megakernel = "sgl_npu_mega:register"`。这是 SGLang 的**通用插件组**（`srt/plugins/__init__.py:29` `GENERAL_PLUGINS_GROUP`），用 `SGLANG_PLUGINS` 环境变量做白名单。

【码】`register()` 只做三件事，不加载模型、不碰 NPU（`sgl_npu_mega/__init__.py:5-26`）：

1. `register_spec(architecture="GlmMoeDsaForCausalLM", path="sgl_npu_mega.models.glm52.spec:TARGET")`
2. `register_spec(architecture="GlmMoeDsaForCausalLMNextN", path="sgl_npu_mega.models.glm52.spec:NEXTN")`
3. `install_profile_follow()` + `install_arg_gate()`（分步 draft 的两个声明式槽不需要安装，宿主直接在 `EagleDraftRuntime` 上调用，见 §10.5.1）

【码】`find_spec(architecture)`（`plugin_kernels/npu/spec.py:46-64`）：注册表为空 → `RuntimeError`（提示装 provider 并检查 `SGLANG_PLUGINS`）；同一 architecture 多条路径 → `RuntimeError`（冲突由 TP 预检报出）；路径指向的对象不是 `MegakernelSpec` → `TypeError`。

> **旧文档与 README 的偏差**：`sgl-npu-mega/README.md` 写的是「entry points in `sglang.srt.npu_megakernels`」——这个专用组已经不存在了，sglang 侧全仓 grep 不到。sglang 侧的 `plugin_kernels/README.md` 硬件表已补上 NPU 一行（历史差异 B4）。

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

> 早期分层设计稿曾把 `NpuBinding` 写成 `role / mode / pd_decode / hit / build / graph_backend / supports_decode`（该稿已删除，历史见 git）。实际 Protocol **没有** `pd_decode`、`hit`、`supports_decode`（`supports_decode` 全仓不存在），**多了** `draft_runtime`。

### 3.3 安装与 TP 预检

【码】入口是 `srt/kernel_plugins/npu/__init__.py:install_npu_megakernel`（gate：`runner.device == "npu"` 且 `get_exec().kernel.enable_npu_megakernel`），它再调 `binding.install_megakernels`（`srt/kernel_plugins/npu/binding.py:14-76`）；调用点 `model_runner.py:1261`（在 `init_attention_backends` 里，**attention backend 建好之后、图捕获之前**）：

```
architecture = type(runner.model).__name__
group = get_parallel().tp_group.cpu_group          # 在 try 之外（N9）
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
| draft runtime | `speculative/eagle_megakernel.py:194-199`（`init_eagle_draft_runtime`） | `Binding.draft_runtime(worker)` | 仅当 `npu_binding.role == "nextn"` |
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
- **插件签名与宿主声明一致**：`(*, runner, batch, forward_batch, can_run_graph=False)`；旧 worker 的 `shape_key` 兼容参数已删（历史差异 B1）。

收益不变：方法名或签名漂移会在声明处暴露；未 override 的 provider 自动退化为原生 draft。裁决见 §10.6。

---

## 4. 生命周期与宿主接入时序

| 时点 | 触发者 | 插件做什么 | 失败语义 |
| --- | --- | --- | --- |
| **T0 进程启动** | SGLang `load_plugins()` → entry point | `register()`：登记两条字符串路径；装 profile 跟随钩子；装参数解析期告警门（`arg_gate`）。分步 draft 的槽由宿主在 runtime 上调用，不需要安装 | 钩子安装失败只记日志，不影响启动 |
| **T1 attention 就绪后** | `ModelRunner.init_attention_backends` → `install_npu_megakernel` → `install_megakernels` | `spec.prepare`：`open_role` 跑公共门控 + 模型 `accept`（校验权重与 KV pool 布局） | `Decline` → 全体回原生；异常 → 启动失败 |
| **T2 构建** | `install_megakernels` 末尾 | `Binding.build(model)`：快照权重 storage → `build_runtime` → 断言宿主权重未被移动/释放 | 断言失败 → `RuntimeError` |
| **T3 录图** | decode / draft graph runner 的 bucket 循环 → `MegaGraphBackend.capture_one` | 先拿到 capture batch：`capture_inputs` 非空则直接用；否则临时挂宿主 `ModelRunner.capture_head_hooks`（target）或 `capture_tail_hooks`（nextn）记住真实 batch（2026-12-08）。全 rank 对 route 做一次 MIN 投票；**始终**录宿主 NPU graph；route 非 HOST 时再录 MK Session；短上下文 verify 再录第三份 | `UnsupportedNativeCapture` / `rejected` / 多段 → 丢掉这张 Session，NPU graph 仍可用 |
| **T4 回放** | graph runner → `MegaGraphBackend.replay` | `target_route()` 选 Session；`unit.update(info, ids, positions)` → `unit.replay()`；输出拷进插件双缓冲 | 路由为 HOST → `super().replay()` |
| **T5 draft 回放** | `eagle_worker_v2:805` → `replay_draft_graph(..., can_run_graph=)` | 插件按 `can_run_graph` 与 batch 自行选 shape key → 全 rank 准入 → `execute_draft_graph` → 返回 token ids | 返回 `None` → 宿主走原生 draft（`can_run_graph` 为真时重放宿主 draft 图） |


---

### 4.1 注册与发现

宿主 `load_plugins()` 扫描 entry point group `sglang.srt.plugins`，按 `SGLANG_PLUGINS` 白名单过滤后加载 `npu_megakernel = "sgl_npu_mega:register"`。`register()` 只做三件事：登记两条 `module:attr` 路径（`models/glm52/spec.py` 的 `TARGET` / `NEXTN`）、安装 `profile_follow`（`_start_profile` / `_stop_profile` 的 AFTER 钩子）、安装 `arg_gate`（参数解析 hook）。它不 import 模型、不初始化 NPU；模型导入推迟到宿主按 architecture 查找 spec 时。

宿主侧契约只有两个文件：`python/sglang/kernels/plugin_kernels/npu/spec.py`（`PreparationView` / `Decline` / `NpuBinding` / `MegakernelSpec` / `register` / `find_spec`）与 `python/sglang/srt/kernel_plugins/npu/{__init__,binding}.py`（安装与 TP 预检）。

### 4.2 参数解析期

`arg_gate` 在宿主解析 `ServerArgs` 时运行：

1. `resolved_view(server_args)` 得到与 `prepare` 相同的已解析视图；
2. 从宿主 memo 的 `hf_config.architectures` 取架构名；
3. 在 `integration/supported_models.py` 的 `SUPPORTED_MODELS` 里查该架构的 `ModelConstraints`，查不到就静默返回（不是本插件的模型）；
4. 用 `linear_config_failures` 做纯配置检查，命中只记 warning（同一组原因每进程一次），**不拦启动**。

只有“异常参数”才立即失败：退役变量（`MK_FUSED_DRAFT` / `SGLANG_ASCEND_DRAFT_MODE`）在 `policy.draft_mode()` 里直接 `ValueError`；`FUSE=1` 而 `DRAFT=0` 同样报错。

可预期的“不支持”不拦启动：真正的准入在 §4.3 的 `prepare`，返回 `Decline` 时宿主记 info/warning 并保留原生 NPU graph；非预期状态（`prepare` 抛异常、各 rank 签名不一致）才 `RuntimeError`。“把禁用原因一次列全、在启动时拦下”的 NV 式语义不采用——这是有意的契约。

### 4.3 安装、构建与准入

`ModelRunner.init_attention_backends` 建好 attention backend 后调用 `install_npu_megakernel`（`model_runner.py:1261`），它再进 `install_megakernels`。流程固定为：

| 步骤 | 内容 | 失败语义 |
| --- | --- | --- |
| 门控 | `runner.device == "npu"` 且 `enable_npu_megakernel` | 不满足直接返回，宿主保持原生路径 |
| 查找 | `find_spec(architecture)`；registry 为空或路径冲突抛错 | `RuntimeError` / 静默 decline |
| 角色 | `(spec.role == "nextn") != runner.is_draft_worker` 时 decline | 记 info/warning |
| 准入 | `spec.prepare(PreparationView(...), resolved_view(...))`：公共门控 + 模型 `accept`（权重与 KV pool 布局） | 返回 `Decline` → 回退原生；异常 → 启动失败 |
| 汇总 | 各 rank `all_gather_object` 签名与错误 | 任一 rank 异常或签名不一致 → `RuntimeError` |
| 构建 | `Binding.build(model)`：快照宿主 storage → `build_runtime` → 断言地址/字节数未变 | 断言失败 → `RuntimeError` |

构建阶段同时完成三件事：权重零拷贝（`state_dict(keep_vars=True).detach()`）、`host_owned` 标记（预处理不得释放这些 storage）、共享 embedding 的同一性断言。KV-B 吸收权重若被 loader 拆成 `w_kc` / `w_vc`，`build.py` 会用它们重建一份属于 runtime 的存储，供 `preprocess_weights` 释放。

### 4.4 捕获的宿主数据面

`MegaGraphBackend.capture_one(shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None)` 的 batch 来源有两个：

- `capture_inputs` 非空时直接使用（宿主契约扩展点，当前两个 runner 都传 `None`）；
- 否则临时向宿主挂一个“记住 batch”的钩子：target 用 `ModelRunner.capture_head_hooks`（`hook(runner, forward_batch)`），nextn 用 `capture_tail_hooks`（`hook(runner, out, forward_batch, num_tokens)`），跑完宿主捕获后摘掉。

路由与录图：`target_route` 先按 replicated 输入给本地结论（`forward_mode`、batch 大小、`greedy`、`window_fits`、shape），`agree_target_route` 用 TP 的 MIN `all_reduce` 收口；**始终**录宿主 NPU graph（`capture_native()`），route 非 HOST 时再录 MK Session，短上下文 verify 再录第三张。`UnsupportedNativeCapture`、`rejected` 或多段图都丢弃该 Session，保留 NPU graph。

### 4.5 回放与 draft 入口

- target：`MegaGraphBackend.replay(shape_key, batch)` 调 `target_route` 选 Session 或回父类；`unit.update(...)` / `unit.replay()` 的异常直接上抛（不做逐 rank 静默回退），输出经双缓冲拷给宿主。
- 融合 draft（`decode_loop`）：宿主 `EAGLEDraftCudaGraphRunner` 在 `can_run_graph` 里调 `draft_runtime.owns_draft_round`，为真就让出宿主 draft 图；随后 `replay_draft_graph` 重建 shape key → 全 rank 准入 → `backend.execute_draft_graph`。
- 分步 draft（`native`）：宿主在 `draft_forward` 里调 `run_draft_step`，插件走 `draft_step.eligible` / `recorded_step` / `run_step`；只有 batch size 本身等于某个 graph bucket（`_pad_to_bucket(size) == size`）时命中 `_step_sessions`，需要 padding 的 batch 回宿主 eager。

### 4.6 宿主插入点清单

| 编号 | 时点 | 现行机制 | 状态 |
| --- | --- | --- | --- |
| I1 / I2 | 参数解析 | `arg_gate` 告警；准入在 `prepare` 的 `Decline` | 采用（改语义，不 fail-fast） |
| I3 | `init_backend` 门控 | 无 | 不可达 |
| I4 | `post_load_model` | 改为 `init_attention_backends` 显式安装 | 未采用 |
| I5 | `_Dispatch` 替换 forward | backend / 声明式槽 | 未采用 |
| I6 / I7 / I8 | KV pool 构造、pool 类、dtype 钩子 | 零拷贝视图 + 一次性校验，不换池 | 未采用 |
| I9 | 图捕获钩子 | 无 | 未采用 |
| I10 | 图 backend 工厂 | 宿主显式调 `npu_binding.graph_backend()` | 采用 |
| I11 / I12 | 投机 worker / runner 类 | `draft_runtime` + 两个声明式槽 | 部分采用 |
| I13–I15 / I18 | — | 无 | 不可达 / 不用 |
| I16 | spec registry | 宿主侧单层 `architecture` 键 | 采用 |
| I17 | `HookRegistry` | profile AFTER ×2、PD handoff AFTER | 采用 |
| I19 | worker warmup 通知 | `capture_one` 已 warmup | 不需要 |

### 4.7 不在宿主侧 patch 平台方法

NPU 的 `NPUSRTPlatform` 只有设备属性方法，没有 `post_load_model` / `get_kv_pool_cls` / `get_graph_runner_cls` 这类工厂钩子。早期方案 1 曾计划用 REPLACE 补这些空方法，现行方案改为“entry point + 宿主显式调用 + AFTER 钩子 + 声明式槽”：

- 入口只有 `register()` 登记字符串，不做任何 patch；
- 安装点收敛在 `init_attention_backends`，一次完成准入与构建；
- 观测类能力（profile、PD handoff）用 `HookRegistry` 的 AFTER 钩子；
- draft 用宿主的两个声明式槽，不再 AROUND `can_run_graph` / `ModelRunner.forward`。

这样不会影响其它 NPU 模型，也不依赖 `_propagate_patch` 修陈旧绑定；代价是插件必须跟随宿主的显式调用点，升级时以 §1.4 的边界测试与 `§3.4` 的三个消费点为准。

## 5. 执行路径与路由

### 5.1 Target：一张 shape 上最多三份图

【码】`MegaGraphBackend`（`integration/graph_backend.py`）：

| 产物 | 存哪 | 覆盖 |
| --- | --- | --- |
| 宿主 NPU graph | 父类 `_graphs[shape_key]` | 采样非 greedy、超窗、布局不符、未准入的 batch；**始终录制** |
| 通用 MK Session | `self._sessions[shape_key]` | 准入的 decode / verify |
| 短上下文 Session | `self._short_verify_sessions[shape_key]` | verify 且 `rows == bs * (steps+1)` 且 `max(seq_lens) + steps + 1 <= bridge.index_topk` |

`uses_capture_batch = True` 保留为宿主契约扩展点（2026-12-09 定案）：宿主当前不读这个标志，两个 runner 都传 `capture_inputs=None`；`capture_one` 在 `capture_inputs is None` 时临时向 `runner.model_runner.capture_head_hooks`（target）或 `capture_tail_hooks`（nextn）挂一个「记住 batch」的钩子，跑完宿主捕获后摘掉，用这份真实 batch 做准入判断。

宿主调用签名（插件钩子必须匹配）：head 是 `hook(runner, forward_batch)`（`decode_cuda_graph_runner.py:1523`），tail 是 `hook(runner, out, forward_batch, num_tokens)`（`decode_cuda_graph_runner.py:1582`、`eagle_draft_cuda_graph_runner.py:422-427`）。`plugin_kernels/npu/README.md` 已把这两个 hook 列表写成契约（历史差异）。

**同一次 forward 只重放一种。** 旧文档统一说「双份图」，漏了 short 与分步单步 Session；`architecture.md` §2.3 的宿主图 + 三类 MK Session 是当前口径。

### 5.2 Target 路由

【码】`Binding.target_route(batch, *, generic_ready, short_ready, capture=False)`（`binding.py:218-266`）：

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

`vote_mode` 由 `SGLANG_NPU_MK_TP_VOTE` 决定（`binding.py:128-141`）：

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
- 选图前有一道 `can_run_graph` 门：插件用 `runner._pad_to_bucket` / `_make_graph_key` / `_sampling_variant` / `_resolve_attention_variant` 自行重建 shape key，与宿主 `execute()` 的选 key 路径一致（§3.5）；`can_run_graph=False` 的 rank 仍参与 TP 投票后返回 `None`。签名与宿主声明一致（历史差异）。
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

`_eligible` 的条件（历史位置 `draft_step.py:44-88`；该实现已删除，现行 API 见 §10.5.1 的 `draft_step.eligible()`）：

- `binding.role == "nextn"`，且是 `Binding` 实例且 `binding.mode == "native"`；
- `forward_mode.is_decode()` 且 `batch_size >= 1`；
- 不在捕获期：`get_is_capture_mode()` 为假且 `torch.npu.is_current_stream_capturing()` 为假（宿主 warmup 也在保护范围内）；
- 单步：`(size,)` 的 `input_ids`、`(size,)` 的写槽、positions `(size,)`；整轮（`whole_round=True`）：`spec_info.topk_index` 形状 `(size, 1)`、写槽 `(size * steps,)`；
- `spec_info.hidden_states` 为 bf16 且形状 `(size, model.config.hidden_size)`；
- `window_fits(..., steps - 1, positive=True, max_window=constraints.max_window)`；
- 投票：`replicated` 直接返回本地结论，否则 `all_admit(admitted)`。

`_run_step`（历史位置 `draft_step.py:91-118`；该实现已删除，现行入口是 `run_step(model_runner, forward_batch, backend, unit)`）：`binding.bridge.suffix(forward_batch, input_ids, positions, hidden, out_cache_loc.unsqueeze(0))` → `binding.runtime.forward_mtp_phase("mtp_decode", ...)` → 宿主 `model.logits_processor(...)` 算 logits → `binding.hit("replay_draft_decode_step")` → 返回 `ModelRunnerOutput(logits_output=logits, can_run_graph=False)`。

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
| 分步 draft 单步不满足 `eligible` | 原 `ModelRunner.forward` | 无日志 |
| 分步 draft 整轮不满足 `eligible` | 宿主 `can_run_graph` 原实现（原生 EAGLE draft 图回放） | 无日志 |

---

## 6. 数据所有权：权重与 KV 零拷贝

### 6.1 权重

【码】`build.py:4-49` `_rank_local_weights(model)` 返回 `(weights, host_owned)`：`weights` 是 `state_dict(keep_vars=True)` 的 `detach()` 视图；`host_owned` 是这些 storage 的 `data_ptr` 集合。runtime 侧 `mark_host_owned_storages(host_owned)` 标记「这些地址仍属宿主，预处理不得释放或 resize」。

【码】`Binding.build`（`binding.py:184-192`）在 `build_runtime` 前后各做一次 `_weight_storages` 快照，地址或字节数变化即 `RuntimeError`。理由：宿主模型继续用这些地址跑 eager prefill 与自己的 NPU graph，storage 被释放会变成被回收的设备内存，原生路径静默读脏数据。

【码】`build.py:92-99` 额外断言 BlockRT 没有复制共享 embedding（`runtime` 与宿主 `embed_tokens.weight` 的 `data_ptr` 必须相同）。

【码】KV-B 吸收权重：若 loader 已把 `kv_b_proj.weight` 释放，`build.py:22-48` 从宿主的 `w_kc`/`w_vc` 重建一份属于 BlockRT 的存储（可被 `preprocess_weights` 释放）。

### 6.2 KV

**SGLang 分配并拥有 pool，插件不子类化、不换池、不自管显存。** 【码】`sglang_bridge.accept()` 校验后，`Glm52PackedDecodeBridge._get_shared_cache(pool)`（`sglang_bridge.py:302-364`）对每层取 `pool.get_key_buffer(layer_id)`、`pool.get_index_k_buffer(owner)`、`pool.get_index_k_scale_buffer(owner)`，`detach()` + `view(-1, width)` 建立**零拷贝**逐层视图，并断言 `view.data_ptr() == tensor.data_ptr()`。

`accept` 校验的内容（`sglang_bridge.py:76-139`、`_validate_pool` 203-257）：

- `model_type == "glm_moe_dsa"`、量化 `modelslim`、pool 是 `NPUMLATokenToKVPool`；
- `page_size == 128`、`index_page_size == page_size`、`index_size == size`、`index_kpool == 1`、`use_fia_nz` 为假；
- `dsa_kv_cache_store_fp8` 为真、`dtype == float8_e4m3fn`、`store_dtype` 一致、`kv_cache_dim == 512 + 4*4 + 64*2 == 656`、`kr_cache_dim == 0`；
- 维度 `(kv_lora_rank, qk_rope_head_dim, index_head_dim) == (512, 64, 128)`；`rope_interleave` 为真；
- embedding 必须 replicated（否则要求 `SGLANG_ENABLE_EMBED_REPLICATION=1`）；draft 要求 `num_nextn_predict_layers == 1`；
- pool 必须包含完整 decoder（`layer_num == num_hidden_layers`）。

**换池保护**：`_shared_cache` 记住 `id(pool)`，pool 变化即报错（`sglang_bridge.py:305-310`）。捕获期缓冲由插件持有，宿主每步给新张量；地址漂移由 `tensor_bind.verify_persistent_addrs` / `verify_bound_tensor` 报错，而不是静默回放。

### 6.3 输出

【码】`MegaGraphBackend._copy_output`（`graph_backend.py:344-362`）用**双缓冲**把 Session 输出拷出来再交给宿主：每个 key 两个 buffer 交替使用，返回的张量能撑过下一次回放、被再下一次回放覆盖；形状/dtype/device 变化即报错要求重建图。安装期已拒绝 `SGLANG_ENABLE_OVERLAP_PLAN_STREAM`，因此不存在「回放输出与 overlap plan 抢同一块缓冲」的组合。原文写的「只能持有到下一次回放消费完成」比代码保守，见历史差异。

---

## 7. 算子层（当前形态与方向反转）

### 7.1 三种实现方式并存

| 目录 | 形态 | 服务路径 | 证据 |
| --- | --- | --- | --- |
| `operators/native/` | 32 个模块、46 处 `register()` 的 `TiledOperator` 契约，键是 `aten::` / `npu::` 重载；由 `TORCH_CAPTURE` 挂进 `MegaCapture(native_ops=...)` | **主路径** | 【码】`operators/native/__init__.py:35+`、`policy.open_native_capture` |
| `operators/ascendc/` | `moe_init_routing` 一个算子，用 `blade.graph.ops` 的 `AscendCOp` + `@register`；C++ 源在 `ascendc/src/`；`_payload.py` import 时加载 `ascendc_ops.so` | **已回到服务路径** | 【码】`models/glm52/glm5_2_layer.py:489-491` `from ...ascendc.moe_init_routing import try_direct_route` |
| `operators/triton/` | 尚未建目录与算子；需要时按 `ascendc/` 的形态加入（这是受支持的方向，不是现状） | 无 | 【码】`sgl_npu_mega/operators/` 目前只有 `native/` 与 `ascendc/` |

`open_native_capture()`（`policy.py:24-33`）是 native 录图的唯一构造点：要求 `SCHEDULING_MODE == "static"` 且设备名以 `Ascend950` 开头，否则抛 `UnsupportedNativeCapture`，`MegaGraphBackend._capture_unit` 丢掉这张 Session，已录好的 NPU graph 继续可用。`SCHEDULING_MODE=dynamic` 是后续要支持的模式，当前不拦截：MK 不录图，记 warning 后回退宿主 NPU graph（§0.2.6、§12.7 D1）。`open_glm_capture` 是保留一个发布周期的别名。

### 7.2 与文档的冲突

`architecture.md` 与其合并进来的层边界文档曾写「手写 `operators/ascendc/` 与 `operators/triton/` 暂未随本分支加入；服务路径不依赖 `blockrt_ops.so`，也不需要 CMake、Catlass 或 SHMEM」。**这与代码不符**，相关文档已在 2026-12-07 改正（`architecture.md` 的「算子和录图」一节与 `README.md` 的 `ba459b0`）：

- `glm5_2_layer.py:489-491` 在服务路径上调用手写 AscendC 算子；
- `operators/ascendc/_payload.py` import 时就 `ensure_operator_home()` + 加载 `ascendc_ops.so`（旧名 `blockrt_ops.so` 仍兼容）；
- `paths.py`、`setup.py`、`CMakeLists.txt` 仍围绕 payload 构建与打包；
- `_payload.py` 加载失败只记 warning 并返回 `None`；`try_direct_route` 命中窗口却没有 payload 时打**一次** warning 后回退（`moe_init_routing.py` 的 `_warn_missing_payload`），服务继续运行。

`try_direct_route` 的语义是「收窄到 direct ranking 优于通用 SDK routing 的小批量窗口，否则回退」（`moe_init_routing.py` docstring，`DIRECT_ROUTE_MAX_ROUTES = 128`）；缺 payload 的命中只打一次 warning，不阻断服务。所以这是一个**按算子、按窗口的定向优化**，不是算子层整体回退到手写路线。

现行口径（`operators/native` 为默认 + 按需手写 AscendC / Triton）：`operators/native/` 是服务路径的算子契约；`operators/ascendc/` 是手写 AscendC 源码（当前仅 `moe_init_routing`）加打包后的 runtime 载荷；`operators/triton/` 目前没有目录，需要时再按同样形态加入按需手写的 Triton 算子。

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
| `SGLANG_NPU_MK_TP_VOTE` | `replicated` / `auto` / `always` | `replicated`；PD decode 强制 `always` |
| `MK_PROFILE_FOLLOW_SGLANG` | profile 跟随 SGLang profiler | 开 |
| `SGLANG_PROFILE_V2` | profile-follow 不支持 v2 | — |
| `MK_PROFILE_DIR` | DAG dump 目录 | `operator_home()/tools/profile`，再回退 `<cwd>/tools/profile` |
| `MK_PROFILE_MAX_STEPS` | 跟随窗口每图 AICore 采集步数；非法值只关闭本次 MK 窗口 | `2`；显式 `0` 不限 |
| `MK_PROFILE_WINDOW_ID` | 跟随窗口内部 ID，C++ 据此重置各图步数计数 | 窗口自动生成，不建议手工设置 |
| `MK_PROFILE_STRICT` | device profile 导出/校验失败时向上返回 | 关 |
| `MK_HOST_PROFILE_MAX_MB` | host profile buffer 上限（MiB） | `1024`；硬上限 `16384` |
| `SGLANG_PLUGINS` | SGLang 通用插件白名单（需含 `npu_megakernel`） | 不限制 |
| `MK_CACHE_DIR` | L4 编译缓存根 | `${XDG_CACHE_HOME:-~/.cache}/megakernel` |

算子载荷根不通过环境变量传递：`paths.ensure_operator_home()` 调用 `blade.graph.constants.set_operator_home()`，C++ 侧从 `SessionDesc.megaKernelHome` 读取。不提供 `MK_OPERATOR_HOME` 覆盖。

图内 page table 宽度由 `page_slots()` 自动推导：`context_length/page_size` 向上取 2 的幂，下限 128；不提供环境变量覆盖。dump、调试与审计变量（`MK_DUMP_*`、`MK_GLM52_MTP_DEBUG`、`MK_GLM52_WEIGHT_DEBUG`、`MK_DISPATCH_LOG_EVERY`、`MK_VOTE_TIMING`、`MK_AUDIT_*`）见 [debug](debug.md)。

**`MK_PROFILE_DIR` 由 `graph_registry.profile_dir()` 统一解析**：`MK_PROFILE_DIR` → `blade.graph.constants.operator_home()/tools/profile` → `<cwd>/tools/profile`。建图时的 DAG dump 和关窗时把旧 DAG dump 拷进 capture 目录共用这一条链。

`MEGA_KERNEL_DIR` 已弃用，插件不再读取；排查「DAG dump 写到哪里」时只需看 `MK_PROFILE_DIR` 与 `profile_dir()`。

**已退役的变量**：`MK_FUSED_DRAFT`、`SGLANG_ASCEND_DRAFT_MODE`——出现即 `ValueError`（`policy.py:41-47`）。

**已从两个仓的代码里移除、不要设置**（README 有完整清单；`packaging_and_wheel_build.md` §4.4 现已按同一口径改写，只列仍然有效的变量）：`MK_GLM52_FUSED_ROPE_QUANT`、`MK_GLM52_FUSED_GATEUP_SWIGLU`、`MK_GLM52_FUSED_DOWN_FINALIZE`、`MK_GLM52_FUSED_GATEUP_UB`、`MK_GLM52_DOWN_N_SPLIT`、`MK_MATMUL_ROPE_CAST_IN_PREV`、`MK_ALLREDUCE_RSAG`、`MK_ALLREDUCE_ONEHOT`、`MK_ALL_GATHER_ONEHOT`、`MK_PREWARM_BATCH_SIZES`、`MK_PREWARM_MIN_FREE_MB`、`MK_PREWARM_KV_UPPER`、`MK_PREWARM_MTP`、`MK_TRITON_SUPPORT_ENABLE`、`MK_FUSED_DRAFT_STEP_OPT`、`SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE`。

**开关一致性**：`SGLANG_NPU_FUSE_DRAFT_DECODE=1` 而 `SGLANG_NPU_MK_DRAFT_DECODE=0` → `ValueError`（MK 不能融合一个它不执行的模型的 draft 步）。

---

## 9. 中间态清单

「中间态」指代码或文档停在迁移途中、两侧不一致、或能力已写但没有服务调用点。

### 9.2 真正的中间态

| # | 项 | 证据 | 影响 | 建议 |
| --- | --- | --- | --- | --- |
| M7 | **`fused_extend` 是未来扩展项，当前不开放** | 【码】`glm5_2_mtp_runtime.py:358` 有 `sglang_fused_extend_abi = 2`，`:360` 有 `forward_mtp_sequence`；sglang、megakernel 与插件内均无服务调用点 | 代码保留，不删；`clear_graph_cache` 仍清 `_fused_extend_graph_runner`，服务不经过该分支 | 2026-12-09 定案：留作未来扩展，只把「当前不开放」写进文档（本文 §0.2.1 / §0.2.2 / §0.2.6） |
> 原 M11（旧文档基线）已由各文档文首的「基线已过期」声明覆盖，不再列为中间态；原 M16（`SCHEDULING_MODE=dynamic` 下不录 MK）不是中间态：`dynamic` 是后续要支持的模式，设计与代码都先不拦截，2026-12-09 起转到 §0.2.6 记录。

---

## 10. 文档 vs 代码：逐项裁决

已解决的裁决条目已删除，历史见 git；以下保留现行实现的设计说明。

### 10.5 执行路径：graph backend（现行）

decode / verify 走 `MegaGraphBackend`；分步 draft 由宿主的 `owns_draft_round` / `run_draft_step` 两个声明式槽驱动，单步 Session 由 backend 托管。现行契约见 §10.5.1。

#### 10.5.1 分步 draft：声明式槽 + backend 托管单步 Session（现行）

**为什么不能只靠 `backend.replay`**（四元组硬约束）：`EAGLEDraftCudaGraphRunner._replay_graph` 直接返回 `backend.replay(shape_key, forward_batch)`（`eagle_draft_cuda_graph_runner.py:347-349`），`execute()`（`:837`）原样返回，`eagle_worker_v2.py:816/835` 把它解包成 `parent_list, top_scores_index, draft_tokens, draft_probs`。而这四元组由 `draft_forward`（`eagle_worker_v2.py:867-1063`）在 per-step 循环里与 `select_top_k_tokens` / `draft_step_fold` / `organize_draft_results` 交织产出，**一次 `replay` 对应一整轮、而 MK 只替换轮内的一步**，插件侧拼不出来。因此接缝必须落在循环**内部**：宿主加两个声明式槽（候选 2 的最小形态），backend 只负责 Session 生命周期。

**槽 A（判定槽）** `EagleDraftRuntime.owns_draft_round(*, runner, forward_batch) -> bool`，基类默认 `return False`；宿主在 `EAGLEDraftCudaGraphRunner.can_run_graph` 开头调用，为真则 `return False`（把这一轮推回 eager）。宿主在 `EAGLEDraftCudaGraphRunner.can_run_graph` 开头调用（`eagle_draft_cuda_graph_runner.py:380`）；`eagle_worker_common.py:439` 的 `prepare_for_draft` 调的是 `can_run_graph`。捕获期不调（`capture_one_shape` 不经过它）。

**槽 B（执行槽）** `EagleDraftRuntime.run_draft_step(*, runner, forward_batch, stock) -> Any`，基类默认 `return stock()`；宿主在 `draft_forward` 里把 `self.draft_runner.forward(forward_batch).logits_output`（`eagle_worker_v2.py:983-985`）换成 `self.draft_runtime.run_draft_step(runner=self.draft_runner, forward_batch=forward_batch, stock=lambda: ...)`。返回 `LogitsProcessorOutput`，宿主继续 `maybe_detect_nan/inf`、采样、`fold`、`organize_draft_results`。**eager 期与捕获期都会调**（捕获期走 `run_stock` → `draft_forward`），所以插件侧必须继续拒绝在捕获期跑 MK。

**backend 侧（a-2）**：`Binding.graph_backend()` 在 nextn + `mode != "decode_loop"` 时也返回 `MegaGraphBackend`；`MegaGraphBackend.capture_one` 先 `capture_native()` 录宿主 draft 图（保留为回退），再在宿主捕获**之外**用 `runtime.capture_step_graph(...)` 录一张**单步** Session 存进 `_step_sessions[shape_key]`；`replay` 行为不变（仍是宿主 NPU 图，四元组由宿主 `draft_forward` 产出）；`cleanup()` 一并关闭 `_step_sessions`。单步 Session 的 `shape_key` 复用宿主 `execute()` 的算法（`eagle_draft_cuda_graph_runner.py:838-841`）：`_pad_to_bucket` → `_make_graph_key(bs, variant_label=_sampling_variant(fb), attention_variant=_resolve_attention_variant(fb, bs))`。**要求 padded bs == 原始 bs**：Session 按捕获形状录，`copy_into` 对 shape 不一致直接抛（`tensor_bind.py:69-76`），不满足就整轮回宿主 eager。**TP**：`capture_one` 里 `all_admit(unit is not None)`（`graph_backend.py:183`）保证各 rank 的 `_step_sessions` 完全一致；槽 A/B 的准入继续用 `eligible` + `replicated` 直返 / `all_admit`。

**最终形态只有一条路径**：槽 B 只用 backend 的单步 Session；没有 Session 就 `stock()`。原先「`forward_mtp_phase` 懒录 + `ModelCache` 复用」那条路径整体删除（§10.5.1 与 §0.2.1（ModelCache 行））。

**上机验证（2026-12-08，本机 8 卡，`mega_spec_no_fuse_draft` / MTP=5 / ctx 16384）**：8 个 rank 全部打出 `NPU megakernel architecture=GlmMoeDsaForCausalLMNextN role=nextn mode=native`（`mode` 是内部 `draft_mode()` 的取值，与启动模式名是两套东西，见 README「Dispatch」），`Ascend MK dispatch=capture_draft_decode_step N=5` 与 `Ascend MK dispatch=replay_draft_decode_step N=5` 各 8/8 rank 命中，`MK capture shape=…: host=True generic=True short=True` 16 行；`capture discarded the session` / `uses the original graph` / `NPU megakernel declined` / arg_gate warning / `TypeError` 全部 0 命中。分步模式下 `can_run_graph=False` 是预期（槽 A 主动让出宿主 draft 图），不是回退。三条已知限制：① 插件准入硬要求 `tp_size == 8`（`policy.py:15`、`models/glm52/spec.py:11-15`），TP≠8 时 MK 不装；② 只有 `padded bs == 原始 bs` 的 batch 才用单步 Session，其余整轮回宿主 eager（`draft_step.recorded_step`）；③ 宿主只对 decode runner 调 `backend.cleanup()`（`cuda_graph_setup.py:398`），EAGLE draft runner 无调用点，step Session 生命周期等于进程。

### 10.6 draft 契约面：声明式入口（现行）

`replay_draft_graph(*, runner, batch, forward_batch, can_run_graph)` 声明在 `EagleDraftRuntime` 基类上，默认返回 `None`；`EagleDraftWorker` 直接调用，不再用 `getattr`。插件签名与宿主声明一致，shape key 由插件按 §3.5 的方式重建；`can_run_graph=False` 时也调用，以便参与 TP 准入。

## 11. 未决问题

### 11.1 技术债

> 2026-12-09 复核：N5 描述已纠正、N7 已核实零读取点、B19 已完成实测（单层等价路径）；本表不再有需要设备才能定的条目。N7、C4 与 `note_opaque_launch` / `uses_capture_batch` 定为扩展点保留，不删。设备侧未验证项只在 [known_issues.md](known_issues.md) 跟踪。

| 编号 | 内容 | 现状 |
| --- | --- | --- |
| B19 | KV-B 预处理是否真的释放了原存储（`w_kc`/`w_vc` 拷贝 + 条件 `resize_(0)`） | **已实测（2026-12-09，单层等价路径）**：生产路径上 `resize_(0)` 不执行（`host_owned` 覆盖所有 live 权重，host storage 前后 `nbytes`/`data_ptr` 不变）。TP=8 每层每 rank 重复 `3,670,016 B`（宿主 `kv_b_proj.weight` `(3584,512)` bf16；= `w_kc` 1,572,864 + `w_vc` 2,097,152），78 层合计 **286.26 MB**；allocator delta 285.86 MB（偏差 0.14%）。MTP 层再加 3.67 MB，target+draft 约 **289.93 MB/rank**。未做全量权重端到端量测 |
| N5 | 捕获前多跑一次宿主 forward（父类已跑过一次） | **描述已纠正（2026-12-08）**：`capture_native()` 恰好一次且不可省（唯一产生 `_graphs[shape_key]` 的调用，fallback / draft 主路径 / `can_run()` 都依赖）；多出的是 MK 侧 1–2 次 `record()` forward。「降级为一次 warmup」只是可选优化，未单独立项 |
| N7 | `_capture_inputs` 只写不读，`graph_backend` 每个 shape 前清成 `None` | **已核实零读取点（2026-12-08）**：三仓 + site-packages 无读者（含反射式）。2026-12-09 定案：保留为扩展点，不删（性能调优阶段可能重新启用），只在文档标注 |
| B15 | `draft_kv_ring` 分页 draft KV 只留扩展点，当前不实现 | 就绪条件仍要求 `draft_kv_ring is None` |
| F10 | `Req.npu_draft_kv_generation` 是动态属性 | `Req` 是普通类（`schedule_batch.py:443`，非 dataclass/slots），动态属性可正常随对象传递；不为它改宿主，保持 `getattr` 读法 |
| N9 | `get_parallel()` 在安装的 `try` 之外 | 保持不动（并行状态坏了就让该 rank 抛） |
| B21 / B23 / B24 / B27 / B29 | 捕获契约与既有行为 | 明确不改 |

### 11.2 已知问题

设备侧未验证的条目（MK-KI-007 / MK-KI-009 A）只在 [known_issues.md](known_issues.md) 跟踪，本文不重复登记；KV-B 重复占用的实测数据见 §11.1 的 B19。

### 11.3 保留的扩展点与隐患

以下能力当前没有生产使用者，但按 2026-12-09 的定案**保留代码、不删**，只在文档标注：

- **captured-launch 路径**（`note_opaque_launch` / `bindCapturedIo`）：入口已由
  `Session::build()` 显式拒绝（`cbe6145dc`）。复活前必须补两张槽表的重叠检查与
  `writeCapturedU64` 的 8 字节对齐检查；`note_opaque_launch` 零调用，等生产者回来复用。
- **`uses_capture_batch` 与 `capture_inputs is not None` 分支**：宿主契约扩展点。宿主当前
  不读该标志，两个 runner 都传 `capture_inputs=None`；`capture_one` 用 capture hook 取真实 batch。
- **`_capture_inputs`**（write-only）：扩展点，每个 shape 前清空，性能调优阶段可能重新启用。
- **`glm5_2_attention.py` 的懒 `preprocess_weights()`**：当前不可达（`build.py:87-103` 保证
  `mark_host_owned_storages` 在前），但若顺序被打破会把宿主活权重 `resize_(0)`，属
  use-after-free 形状的隐患；改动初始化顺序时必须保留该约束。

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
unset PYTHONPATH MEGA_KERNEL_HOME MK_SOURCE_DIR
```

### 12.2 包边界（双 whl）

| | `blade`（PyPI 名，仓库 `megakernel`） | `sgl-npu-mega`（导入名 `sgl_npu_mega`） |
| --- | --- | --- |
| 版本 | `0.3.2` | `0.3.2` |
| 拥有 | 图构建、`libpkruntime.so`、`libbuildGraph.so`、`libmk_system_builder.so`、`blade_rt` / `blade_schema`、callback、AICPU tar、公开头、`megakernelConfig.cmake` | 插件入口、模型、Native 算子契约；带 payload 的包另含手写 AscendC 源码、`ascendc_ops.so`、`kernels/*.o`、`artifacts.json`（含 `operator_so`） |
| 不拥有 | 算子 `.o`、`ascendc_ops.so`、SGLang 模型 | Blade 运行库、CANN |
| 构建依赖 | CANN（`ASCEND_TOOLKIT_HOME`）、torch、torch_npu、pybind11 | 纯 Python 包只需 Python / setuptools；带 payload 的包另需 `blade`、CANN |
| 运行依赖 | CANN 的 `libascendcl.so` 等在进程启动前可找到 | `blade==0.3.2`；进程启动前能找到 `blade/lib` |

**Catlass 已不在任何一个 whl 里**（§1.1）：`setup.py` 不再打包 `3rdparty/catlass_a5/include`，本仓与 megakernel 都不再 vendored；需要 catlass 头的算子用 CANN 自带 include（两个仓都不再解析 `MK_CATLASS_ROOT`，要恢复覆盖能力需重新引入解析）。

**交叉点只有三处**：

- 插件 CMake import 已安装的 `blade` 取 cmake 配置；
- 手写算子路径把算子目录通过 `blade.graph.constants.set_operator_home()` 交给 blade，并把每个 `.o` 的绝对路径交给 `blade.graph.artifacts.declare()`；
- `ascendc_ops.so` 的 `DT_NEEDED` 含 `libmk_system_builder.so`，后者在 `blade/lib` 而不在算子目录，所以进程启动前必须把 `blade/lib` 放进 `LD_LIBRARY_PATH`（`python -m blade.env` 负责这一段）。

L4 的对外接口清单以 megakernel 仓的 `docs/blade算子开发指南.md` 与 `blade/graph` 为准，本文不复制。插件只依赖四类入口：`blade.graph.constants.set_operator_home()`（注入算子载荷根）、`blade.graph.artifacts.declare()`（登记 `.o`）、`blade.graph.native.load_native()`（加载原生执行层）与 `blade.graph.capture.MegaCapture`（native 算子录图）。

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
PYTHON="$PY" JOBS=32 bash scripts/build.sh -c   # -c 清 build/ output/ dist/
```

【码】它做的事，按顺序（`ba459b0` 之后）：

1. `source scripts/set_env.sh`，要求 `ASCEND_TOOLKIT_HOME`（不需要 `SHMEM_HOME_PATH` / Catlass）。
2. 固定 `ENABLE_PLATFORM_A5=ON`、`ENABLE_PLATFORM_A3=OFF`、`ENABLE_PRE_DISPATCH=ON`。**不再初始化 Catlass 子模块**（已删除）。
3. `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAICORE_ARCH=c310 -DBUILD_OPERATOR_EXAMPLES=OFF` → `cmake --build` → `cmake --install` 到 `output/ascendc/`。
4. **断言产物存在**：`output/ascendc/ascendc_ops.so` 与 `output/ascendc/kernels/moe_init_routing.o`，缺一个就退出。
5. `pip wheel --no-build-isolation --no-deps`（清掉 `MEGA_KERNEL_HOME`）→ `pip install --force-reinstall --no-deps`。
6. **从 wheel 目录做干净环境校验**（不用开发树 `PYTHONPATH`、不设载荷覆盖环境变量）：`load_native()` → `packaged_ascendc_root()` 非空 → `ensure_operator_home()` 通过 `set_operator_home()` 注入的值与解析一致 → `ascendc_payload_so()` 是 `ascendc_ops.so` 且属于该目录 → `artifacts.json` 的 `operator_so` 是 `ascendc_ops`、`kernels` 含 `moe_init_routing` → import `sgl_npu_mega.operators` / `MegaGraphBackend`（若装了 sglang）/ `glm52.adapter` 的 `Target` 与 `NextN`。
7. whl 拷到 `dist/`。

`libpkruntime.so`、`libbuildGraph.so` 与 AICPU tar 来自 blade wheel，**不由这次构建产出**。

wheel 里的 AscendC 载荷位于 `sgl_npu_mega/operators/runtime`；`packaged_ascendc_root()` 依次探测 `operators/runtime`、`operators/ascendc`、`ascendc`。

**SHMEM / Catlass 已整体移除（2026-12-08）**：`scripts/build.sh`、`CMakeLists.txt`、`set_env.sh` 都不再解析 `SHMEM_HOME_PATH` / `MK_CATLASS_ROOT`，`blade.graph.compile.shmem` 与 `build.py:_init_shmem` 已删除。构建只需 CANN 与已安装的 `blade`；运行期也不再需要 `shmem` Python 模块。

### 12.4 部署机

```bash
source "$CANN_DIR/set_env.sh"                       # LD_LIBRARY_PATH / ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME
pip install --force-reinstall --no-deps sglang-*.whl blade-*.whl sgl_npu_mega-*.whl
eval "$(python -m blade.env)"                       # 把 blade/lib 前插进 LD_LIBRARY_PATH（必须）
# 然后启动服务
```

**必须保留 `mk-env`**：`ascendc_ops.so` 的 `$ORIGIN` RPATH 找不到另一个 whl 里的 `libmk_system_builder.so`（`packaging_and_wheel_build.md` P5，已验证）。

**不要 source** `megakernel/set_env.sh` 或 `sgl-npu-mega/scripts/set_env.sh`；**不要预设** `MEGA_KERNEL_HOME` / `MK_SOURCE_DIR` / `SCHEDULING_MODE`。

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

只接受上表中的 canonical 名称；其他值直接报 `Unknown launch mode`，不提供旧名映射。

`--print-config` 只打印解析后的标志（`target_impl` / `draft_impl` / `draft_fused` / `supported`）并退出，不启动服务。

【码】`launch.sh` 导出的环境与参数：

```bash
export SCHEDULING_MODE="${SCHEDULING_MODE:-static}"
export SGLANG_NPU_MK_DRAFT_DECODE=$mk_draft
export SGLANG_NPU_FUSE_DRAFT_DECODE=$fuse_draft
export SGLANG_ENABLE_EMBED_REPLICATION=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
# 插件运行时由 ensure_operator_home() 通过 set_operator_home() 注入载荷根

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
| D1 | **`SCHEDULING_MODE` 当前只支持 `static`** | 【码】`policy.open_native_capture` 要求 `SCHEDULING_MODE == "static"` 且设备名以 `Ascend950` 开头，否则抛 `UnsupportedNativeCapture`；`graph_backend._capture_unit` 捕获后只记 warning 并返回 `None` | `SCHEDULING_MODE=dynamic` 下所有 MK Session 都不录，服务回退宿主 NPU graph。`dynamic` 是后续要支持的模式，设计上不拦截、不报错，按「告警 + 回退」处理 | 启动脚本用 `:-static` 兜底即可；等 `dynamic` 模式落地后再评估是否需要新的门禁 |
| D2 | **缺 payload 只打一次 warning** | 【码】`_payload.py` 加载失败只 warning；命中窗口且 `ASCENDC_OPS is None` 时 `_warn_missing_payload` 打一次 warning 后回退 | 走路径 A 出包时 direct-route 收益会消失，但日志里有一次性提示，服务不中断 | 已按「不阻断服务」定稿；排查时搜这条 warning |
| D7 | **退役变量会让启动失败** | 【码】`policy.draft_mode()` 见到 `MK_FUSED_DRAFT` 或 `SGLANG_ASCEND_DRAFT_MODE` 即 `ValueError`；连带 `MK_FUSED_DRAFT_STEP_OPT` 永远到不了 | 旧部署脚本带着旧变量会直接报错 | 部署前确认这两个变量不在环境里 |
| D8 | **不要预设 `MEGA_KERNEL_HOME`** | `packaging_and_wheel_build.md` §4.5 | 它只作为构建输出根，插件不再把它当载荷候选；`MEGA_KERNEL_DIR` 已弃用且插件不再读取 | 保持不设 |

---

## 13. 设计与实现差异复核

2026-12-08 复核发现并已收尾的差异已删除，历史见 git；设备侧未解决项见 [known_issues.md](known_issues.md)，保留的扩展点见 §11.3。

## 附录 A：关键文件索引

| 主题 | 文件 |
| --- | --- |
| L1 契约（provider 侧） | `sglang/python/sglang/kernels/plugin_kernels/npu/spec.py`、`.../npu/README.md` |
| L1 集成 | `sglang/python/sglang/srt/kernel_plugins/npu/{__init__,binding}.py` |
| L1 消费点 | `sglang/.../model_executor/model_runner.py:1261`（`install_npu_megakernel`）、`.../runner_backend/utils.py:111`（`graph_backend`）、`.../speculative/eagle_megakernel.py:194-199`（`draft_runtime`）、`.../speculative/eagle_worker_v2.py:805`（`replay_draft_graph`） |
| L1 capture hooks | `ModelRunner.capture_head_hooks`（target，`hook(runner, forward_batch)`）、`capture_tail_hooks`（nextn，`hook(runner, out, forward_batch, num_tokens)`）——2026-12-08 起插件用它们取真实 capture batch |
| L1 契约文档 | `sglang/python/sglang/kernels/plugin_kernels/npu/README.md`（声明式 draft 入口 + 两个 hook）；总表 `plugin_kernels/README.md` 的硬件表已列 `npu/` 行，但「How a plugin runs」主句仍只描述 stop-the-server 形态（本 fork 不改，见 `models_glm52_design_drift.md` §2） |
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

# replay_draft_graph 的宿主声明与插件实现是否一致（历史差异）
grep -n -A6 "def replay_draft_graph" sglang/python/sglang/srt/speculative/eagle_megakernel.py
grep -n -A3 "def replay_draft_graph" sgl-npu-mega/sgl_npu_mega/integration/draft.py
```

## 附录 C：接入一个新模型

### C.1 支持列表与约束

在 `integration/supported_models.py` 增加该模型的 architecture 键（target 与 nextn 各一条）和一份 `ModelConstraints`；模型 `spec.py` 直接引用表里的条目，不再另写一份值。`arg_gate` 只认表里的架构，表外的模型静默跳过。

### C.2 文件与职责

| 文件 | 职责 |
| --- | --- |
| `models/<arch>/spec.py` | `MegakernelSpec(role, prepare)`；`prepare` 调 `open_role(...)` 交入 `accept` / `shape_ok` / `build_runtime` / `constraints` |
| `models/<arch>/sglang_bridge.py` | `accept(model, pool, *, draft)` 校验模型与 KV pool 布局；`target_shape_ok`；融合/分步 draft 的 bridge（decode 视图、suffix 输入、step 输入） |
| `models/<arch>/build.py` | `_rank_local_weights`（零拷贝 + `host_owned` + 必要的吸收权重重建）与 `build_runtime` |
| `models/<arch>/adapter.py` | `Target` / `NextN` 适配层：`capture_target_graph` / `capture_suffix_graph` / `capture_step_graph`，以及 sampler 边界 |
| `models/<arch>/model_args.py` | HF 配置 → MK 超参 + `ForwardBatchInfo` 字段映射 |

### C.3 注册

在 `__init__.py` 的 `register()` 里为 target / nextn 各加一条 `register_spec(architecture=..., path="models.<arch>.spec:...")`。`find_spec` 只做字符串 import，不预加载模型。

### C.4 插件读取的宿主面

接入前先列清插件会读哪些宿主对象，这些名字变化就是契约断裂：

- `ModelRunner` / graph runner：`device`、`is_draft_worker`、`server_args`、`model`、`token_to_kv_pool`、`runner_ids`；
- draft runner 的选 key 辅助：`_pad_to_bucket`、`_make_graph_key`、`_sampling_variant`、`_resolve_attention_variant`、`capture_bs`；
- 捕获钩子：`capture_head_hooks`（target）与 `capture_tail_hooks`（nextn）；
- `EagleDraftRuntime` 的声明式槽：`owns_draft_round`、`run_draft_step`；
- KV pool：`get_key_buffer`、`get_index_k_buffer`、`get_index_k_scale_buffer` 与层数/页大小；
- batch：`forward_mode`、`seq_lens_cpu`、`out_cache_loc`、`spec_info`（`topk_index` / `hidden_states`）、`req_pool_indices`、`input_ids`、`positions`。

### C.5 测试与门禁

- `tests/unit/test_layer_boundaries.py`：AST 锁死 `integration/` 不 import `models/`、`layers/` 与 `operators/` 不反向依赖；
- `tests/unit/test_arg_gate.py`：`SUPPORTED_MODELS` 与 spec 的 constraints 是同一对象、注册的架构集合与表一致；
- 模型侧补 shape / 投票 / bridge 布局测试（参考 `test_draft_step.py`、`test_glm52_bridge.py`）；
- `scripts/build.sh` 的干净环境校验会 import `Target` / `NextN`，新模型必须能在这步通过。

### C.6 常见约束

- TP 约束由 `ModelConstraints.tp_size` 决定；GLM-5.3 为 8（权重规模决定，TP<8 单卡放不下）；
- KV 布局的维度、scale 与页大小只在 `accept` 一处校验，换模型时先改这一处；
- embedding 必须是 replicated（不满足时桥接层直接报错）；
- 分步 draft 只有 bucket 精确命中的 batch 走 Session，其余回宿主 eager；
- 捕获期不能有 TP collective，投票统一由宿主 `all_gather_object` 完成。

