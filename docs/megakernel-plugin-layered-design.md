# Ascend MegaKernel 插件化接入：四层设计与 GLM-5.2 NextN 实施

> 本文是 `megakernel-plugin-integration-master-plan.md` 的**分层重写版**，并对照 `sglang-plugin-vs-megakernel-gap-analysis.md`（GAP/Q&A）、`mega-draft-fusion-analysis.md`（draft 融合）做了内容补齐与正确性校验。
>
> 代码基线：`sglang` `main`@`b947a615`、`megakernel` `mega_rebuild`@`b2f757682`、`sgl-nvidia-mega` `main`@`cff001c`。

本文区分三种证据：原稿基线上的宿主插桩分析、本地迁移树已有的模型入口，以及本版拟新增的接口。下文同时核对了 NVIDIA 插件 `1195222` 和官方宿主快照 `f534dba`；后者缺少这版 GLM 所需的部分 DSA binding 成员。接口名、可达时点及设备验证结论按所引版本阅读。统一模式开关、PD 后缀和随机采样扩展属于设计与联调项。[本地迁移基线](../migration_worktrees/MIGRATION_PLAN.md)

**先看一轮推理。** SGLang 给一条请求分配 KV 槽，target 验证上一轮候选；worker 取得接受边界后才知道下一次 draft 从哪一行开始。P/D 分离部署保留独立 extend，在 D 端把后续 decode 合成一次 MK 调用；同机可将 extend 也放进这次调用。宿主继续持有请求、KV 和验收状态，MK 持有模型图。这条因果顺序贯穿第 1 章的时序、第 3 章的状态交接和第 7 章的逐 token 示例。

> **方案选取（2026-11-24，按现行实现）。** 主路径是方案 3，以 `MegaGraphBackend` 为准。`plugin.register` 用 `HookRegistry.AROUND` 换掉 `resolve_decode_backend` 的返回值。类在 `sgl_npu_mega/integration/graph_backend.py`，继承 `NPUCudaGraphBackend`。`decode.backend` 保持 `full`。同一个 `shape_key` 上，父类 `_graphs` 留整张 NPU graph，Session 在 `_sessions`。同一次 forward 只重放一种。安装点是 `ModelRunner.init_attention_backends` 里的 `install_megakernels`。方案 1（关图、MK 自持 `ModelCache`、用 `_Dispatch` 替换 `model.forward`）不是主路径。早先草稿里的 `capture_backend.py`、`region_primitives`、以及把 `_graphs` 改成 `list[GraphUnit]`，都没有采用。读第 1–4 章时，凡与本节或 §5.0 冲突的，以本节和 §5.0 为准。

---

## 目录

| 先回答的问题 | 阅读章节 |
|---|---|
| 我们接入什么，官方 GPU 参考怎么工作？ | [四层总览与部署范围](#overview) · [官方 GLM 的注册、build 和在线分派](#gpu-example) |
| 从加载权重到运行模型，谁在什么时点调用谁？ | [L1 · SGLang 插桩与注册](#host) · [启动与服务的四层时序](#timeline) · [L1 ↔ L2 · 契约与数据流](#interface) |
| KV 和每轮数据放在哪里，pool 变化怎么处理？ | [L2 · 插件、binding 与 dispatch](#plugin) · [KV 工厂、adapter 与换池](#pool) · [数据位置、寿命与所有权](#ownership) |
| NextN 如何复用模型入口，MK 怎样预热并重放图？ | [L3 · 模型与扩展方式](#model) · [NextN 接口及文件落点](#nextn-api) · [L4 · runtime、图与预热](#runtime) · [图地址绑定和 worker warmup](#warmup) |
| 分离式、整段式和不同采样策略各自怎样闭环？ | [层间责任边界](#boundaries) · [GAP 清单、覆盖范围与验证](#gaps) · [NextN 一轮执行、PD 和 sampling](#nextn-round) |
| 需要哪些宿主改动，如何验收与扩展？ | [决策对照与上游诉求](#decisions) · [设备验收与放行条件](#validation) · [附录 A · 与 master plan 的对应](#mapping) · [附录 B · Qwen 扩模型完整示例](#qwen) |

---

<a id="overview"></a>

## 0. 四层总览

先确定部署用哪些并行组，哪些请求阶段允许进入 MK，以及每轮由谁接收输出。再看 §0.1 的四层图，可以沿请求、KV 和模型图分别定位其所属对象。

### 0.0 整体设计说明

#### 0.0.1 要解决什么问题

Ascend NPU 上要跑 MegaKernel（MK）——一个把整个 decode step 融合成单个 DAG、由 C++ runtime 一次 launch 的执行栈。当前它是**深度 fork** 的形态：SGLang 主干里散落着 NPU 专属分支，MK 的实现与 SGLang 的模型代码互相纠缠。

本文要回答的是：**如何在不 fork SGLang 的前提下，把 MK 接进去**，并且让这套接入在未来能复用到其他模型、其他框架。

#### 0.0.2 基本思路：按「谁拥有什么」切四层

不是按代码目录切，也不是按调用顺序切，而是按**所有权**切：

| 问题 | 归属 |
|---|---|
| 「什么时候调用」——生命周期、固定时点 | **L1**（SGLang 宿主） |
| 「SGLang 的数据怎么翻译成 MK 的数据」 | **L2**（适配层） |
| 「这个模型的融合语义长什么样」 | **L3**（模型层） |
| 「图怎么捕获、Session 怎么建、collective 怎么发」 | **L4**（runtime 层） |

这条切法的直接后果：**L4 与 L3 都不认识 SGLang**，所以换框架时它们可以整体搬走；而 L1/L2 因为必然绑定 SGLang，就不去追求复用。

#### 0.0.3 三个贯穿全文的设计原则

| 原则 | 含义 | 体现 |
|---|---|---|
| **① 契约在前，实现在后** | 先定死 L1↔L2、L2↔L3、L3↔L4 的接口形状，再填实现 | §2 接口契约、§3.3 `NpuMegakernelSpec`、§5.4 L4 对外接口 |
| **② 能力下沉，策略留在上层** | 捕获 / Session / collective 沉到 L4。bucket 和 warmup 归 SGLang runner。L4 只提供单张 `GraphUnit` | 方案 3（已选取）：同一个 `shape_key` 上 `_graphs` 是 NPU graph，`_sessions` 是 Session。方案 1 的自持图，以及 L4 `PrewarmDriver` / TinyLFU，不进入主路径（§5.0） |
| **③ 能力逐项接入** | 先建 target，再将后缀和整段能力分别发布给 worker，以数值对照决定开放的采样策略 | §4.6 的接口与 §7.6 的拓扑、采样契约 |

#### 0.0.4 本次部署范围与模式选择

**模型并行只支持 TP。** P、D 分别指 prefill 服务和 decode 服务；PD 是部署角色拆分，两侧各自在自己的 TP 组执行模型 collective。首版使用两端相同且已验证的 TP 分片布局。PP、EP、DP attention、CP 等额外并行维度取 1 或关闭。保留 SGLang 的 overlap 调度及既有事件依赖。GLM 首轮设备验收沿用本地整段入口的 batch size 1、线性 topk=1、固定步数与 packed FP8 KV。

下文的 N 是每请求的候选 token 数，M=N+1 是每请求的 verify 输入行数，含一个已知起点。完整算例见 §7.6。

建议用**单个三值参数** `--npu-mtp-mode` 表达融合边界。下表是拟实现的配置契约。

| 值 | draft extend | recurrent draft decode | 适用场景 |
|---|---|---|---|
| `native` | 宿主原有独立入口 | 宿主逐步执行；显式选择时也应绕过旧的自动后缀融合 | 精度对照与按请求回退 |
| `decode_loop` | 独立执行，生成首候选及其 hidden | 一次 MK 调用生成余下候选 | PD 推荐；同机也可选择 |
| `fused_extend` | MK 执行 extend | 在同一次 MK 调用继续递推 | 同机；首版 PD 启动时拒绝此组合并提示 `decode_loop` |

**兼容旧部署。** 未提供新参数时沿用原配置解析，旧 `MK_FUSED_DRAFT=1` 表示整段；旧值 0 可能仍命中历史的 decode 后缀融合，不能当作强制逐步基线。显式指定新参数时集中解析到 target/draft runner 的不可变配置；若同时提供不兼容的旧开关，启动时报出两者。现有 MK 整段入口还会自行读取旧环境变量，实施时要统一这一处，否则会出现宿主选中整段、MK 又判关闭的情况。

#### 0.0.5 怎么读这份文档

| 你想知道 | 看 |
|---|---|
| 现行方案 3 的边界、契约和已废止项 | §0.4。第 1–4 章与之冲突时以 §0.4 为准 |
| 四层各是什么、边界在哪 | §0.1–§0.3 是方案 1 的历史图；现行边界在 §0.4 |
| SGLang 侧要改什么、什么时候调 | §1 |
| L1 与 L2 之间传什么数据 | §2 |
| 插件包怎么写、每个文件干什么 | §3 |
| 模型层要改哪几处 | §4 |
| runtime 层怎么复用、预热怎么下沉 | §5 |
| 一段逻辑该放哪层 | §6 的三条判据 |
| 对照原 GAP / 决策是否都覆盖了 | §7 / §8 |

### 0.4 现行方案 3

这一节是实施依据。第 1–4 章、§0.1 的图和附录 B 按已否决的方案 1 写成，只作历史。下面九条对应审查里的 D1–D9。

#### 0.4.1 文档地位（D1、D9）

主路径是方案 3。方案 1（REPLACE `post_load_model`、`_Dispatch` 替换 `model.forward`、MK 自持 `ModelCache`、强制关掉 SGLang 图）不实施。下面这些写法也不实施：`sgl_npu_mega/plugins/` 十一文件包、`capture_backend.py`、`region_primitives`、`_graphs` 改成 `list[GraphUnit]`、L4 `GraphCache` / `PrewarmDriver` / TinyLFU。

| 主题 | 现行做法 |
|---|---|
| 挂载 | `plugin.register` 对 `resolve_decode_backend` 做 `HookRegistry.AROUND`。不改 `utils.py` 的提前返回 |
| 安装 | `ModelRunner.init_attention_backends` 调用 `install_megakernels`。`cuda_graph_config` 缺失时与宿主一样视为 `full` |
| 图 | 同一个 `shape_key`：`_graphs` 是 NPU graph，`_sessions` 是 Session。同一次 forward 只重放一种 |
| 准入 | 捕获查结构；replay 再查 `greedy`。两边都做一次 TP `all_reduce` |
| KV | SGLang 分配 pool。L2 在 `prepare()` 里校验一次，不换池子类 |
| 模式 | 两个独立开关：`SGLANG_NPU_MK_DRAFT_DECODE` 决定 MK 是否执行 draft 模型，`SGLANG_NPU_FUSE_DRAFT_DECODE` 决定递推步是否融合（`0`/`1` → `native` / `decode_loop`）。融合要求 MK 先接管 draft。旧变量直接报错。没有 `fused_extend` |

#### 0.4.2 包和层（D2、D4、D5）

L2 目录是 `sgl_npu_mega/integration/`，不是 `plugins/`。入口是 `sgl_npu_mega/plugin.py`，entry point 名是 `npu_megakernel`。

| 层 | 拥有 | 不拥有 |
|---|---|---|
| L1 宿主 | bucket、warmup、`_graphs` 里的 NPU graph、`NpuBinding` 的安装与 TP 投票 | 模型融合、Session 内部 |
| L2 `integration/` | 安装门控、热路径准入、`MegaGraphBackend`、调用模型交出的 `build` / `suffix` | `ForwardBatchInfo` 怎么填、kernel 实现、C++ Session |
| L3 `models/<arch>/` | 这个模型的融合、层、`accept`、从宿主 batch 和 KV pool 填 `ForwardBatchInfo`、单张图怎么记 | 服务路径的 shape→Session 表。`ModelCache` 仍在模型源码里，replay 不查它 |
| L3 `layers/` `operators/` | 跨模型的层；按实现分开的算子（`python/`、`triton/`、`ascendc/`） | 某一个模型的 decoder / attention、SGLang 类型 |
| L4 `blockrt/runtime`、`opnode`、`megakernel` 捕获 | `DAGCapture`、`Session`、单张 `GraphUnit`、一次 launch 一个 OpNode | 服务用的模型实现和算子实现、多图缓存、宿主类型 |

换框架时搬走的是 L4 的 runtime 子树。服务路径的模型在插件 `models/<arch>/`，算子在插件 `operators/`。插件不 import `blockrt.models` 或 `blockrt.ops`。`blockrt` 里留下的模型和算子副本不进入这条路径，也不再作为要同时改的第二份实现。

#### 0.4.3 契约（D3）

三面分开，不把 backend 的方法写进 `NpuBinding`。

| 面 | 代码 | 成员 |
|---|---|---|
| 宿主 Protocol | `sglang/.../kernels/plugin_kernels/npu/spec.py` 的 `NpuBinding` | `role`、`mode`、`pd_decode`、`hit`、`build`、`graph_backend`、`supports_decode` |
| 插件 Binding | `integration/binding.py` 的 `Binding` | 上面那些，再加上 `steps`、`bridge`、`runtime`、`target_supported`、`record`。模型用 `shape_ok` 和 `build_runtime` 交进来 |
| 图 backend | `integration/graph_backend.py` 的 `MegaGraphBackend` | `uses_capture_batch`、`capture_one`、`replay(..., pp_proxy_tensors=)`、`has_draft_graph`、`execute_draft_graph(io, shape_key)`、`cleanup` |

`MegakernelSpec` 只有 `role` 和 `prepare`。`prepare` 成功返回 Binding，不满足则返回 `Decline(reason, expected)`。`expected` 为真表示主动关闭，宿主记 info；其余拒绝记 warning。原因在这个返回值上，不写在函数对象上，也不靠文案子串。rank 之间签名不一致或有人抛异常，启动失败。本地不支持是拒绝安装，不是把进程打崩。

draft 的 `execute_draft_graph` 由 runner 在 `propose_chain` 里调用。没有这个 `shape_key` 的 Session 时返回 `None`，宿主重放逐步 NPU graph。

#### 0.4.4 KV（D6）

SGLang 分配 `NPUMLATokenToKVPool`。L2 不子类化，也不做 `KvLayoutRegistry`。`prepare()` 的公共门控通过后，`models/glm52/handoff.py` 的 `accept` 再核对 packed FP8 的维度、scale 和层数。对不上就拒绝安装。同一组不变量只在这一处校验。

#### 0.4.5 准入和双份图（D7、D8）

捕获和 replay 都调用 `target_supported`，并且都经过 `all_admit`（TP 组上的 MIN `all_reduce`）。任一 rank 不满足，全体退回这张 key 的 NPU graph。捕获时的 batch 没有 `sampling_info`，所以捕获不查 `greedy`。replay 再查 `greedy`、embedding 和 proxy。序列长度用 `window_fits`，上界由 `page_slots() * page_size` 决定（默认按 `context_length` 向上取 2 的幂，下限 128 页，对齐 SGLang 页表宽度）。

这份集合通信是现行设计，不是方案 1 里「plan 不做 collective」那条约束。每个走进 `propose_chain` 的 rank 都要投票，idle 的票是拒绝。投票用本进程 target 的 TP 组。逐步投票在非 PD 下默认 `replicated`：scheduler 的 batch 与已捕获图的可用性在 TP rank 间是 replicated 的，每个 rank 本地即能得出同一结论，直接跳过每步的 host gloo all-reduce。需要更保守时设 `SGLANG_ASCEND_TP_VOTE=auto`：仅当 HOST/拒绝的结论只由 replicated 输入（forward mode、batch 大小、`greedy`、`window_fits`）得出时才跳过集合通信，可能由 rank 本地条件（shape、handoff、PD readiness）产生分歧时才投票。`always` 恢复旧行为（每步投票），PD decode 强制 `always`。draft 侧的 `replicated_draft_decline` 同理。插件接受的 NEXTN 和 EAGLE 使用 TARGET_LAYOUT，draft 不另建组。独立组只出现在模型声明 SINGLE_GROUP，并且开了 attention-DP 或 CP 折叠的时候；部署门控要求 `attn_dp_size` 和 `attn_cp_size` 都是 1。`ep_join_mode` 为 `scale` 时 `attn_dp_enabled` 仍可能为真，但 TARGET_LAYOUT 不会因此换组。

同一个 `shape_key` 留两份产物：父类 `_graphs` 的 NPU graph 负责退回，`_sessions` 的 Session 负责命中。`cleanup` 先 `runtime.close()`，再调用父类。同一 key 再次捕获时，先关掉旧 Session 再写入。这不是 L4 的第二套 `GraphCache`。宿主 forward 在 `MegaCapture` 之外执行；Session 只记录模型自己的 `build`。记录结束后若 `rejected` 或多段，关掉该图的全部 runtime，不写入 `_sessions`。

`unit.update` 发现持久地址对不上时，默认打 warning 并退回这张 key 的 NPU graph。draft 的退回是 `execute_draft_graph` 返回 `None`，由宿主重放逐步 NPU graph。`SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE=1` 时改为把这个 `RuntimeError` 抛出去。

#### 0.4.7 参数包里的地址，以及尚未实现的扩展

无张量返回值的 launch：若 CANN 声明的指针槽（placeholder）里有值不是本次输入张量的地址，这次 launch 不进图（`note_opaque_launch`）。没有这种槽时，把输入当作原地写的输出。这样原地算子仍能进图，写到别处却不返回张量的算子不会把权重或 KV 钉成输出。

其余没有对上输入或 placeholder 的 8 字节槽，仍按捕获时的原值留在参数包里。这些字节里有长度和标志，也有可能是没被认出来的张量地址。怎么把二者分开，留到后面再定，这次不把「像指针就拒绝」写进实现。重定位仍然只改写 placeholder 和已经匹配到张量的 address slot。

PD 的分页 draft KV（`draft_kv_ring`）是预留的兼容点，当前不实现。就绪条件仍要求 `draft_kv_ring is None` 才写下 `npu_draft_kv_generation`，所以 ring 模式不会打开融合 draft。以后若要接，只扩展这一处就绪判断和对应的 KV 视图，不改 `MegaGraphBackend` 的重放契约。

#### 0.4.6 模型私有与 integration 公共

`models/glm52/` 只放这个模型自己的能力和实现。`integration/` 放各模型共用的接缝。不把 `Binding`、挂载或 `MegaGraphBackend` 搬进模型包。

| 现在的代码 | 归模型私有 | 留在 integration |
|---|---|---|
| `models/glm52/spec.py` 的 `prepare()` | 调用本模型的 `accept`、`target_shape_ok`、`build_runtime` | 无。公共门控在 `integration/binding.py` 的 `open_role` |
| `integration/binding.py` 的 `Binding` | 无。它是宿主协议对象 | `hit` / `record`、`build` 调用模型交来的 builder、`graph_backend()`、捕获与 replay 都走同一条投票 |
| `target_supported` | 本模型认的模式和宽度：decode 一行、verify 为 `steps+1` | `all_admit`、捕获不查 `greedy`、replay 再查、命中日志 |
| `models/glm52/handoff.py` | pool 布局、共享 KV 视图、RoPE 表怎么展开、`ForwardBatchInfo` 怎么填、MTP 后缀用哪些缓冲 | 无。逐步交接是这个模型的实现 |
| `plugin.py` / `graph_backend.py` / `policy.py` | 无 | 注册、AROUND、同一 `shape_key` 的两份图、TP/page/图 backend 这些部署限制 |

模型侧因此是一块，放在 `sgl_npu_mega/models/glm52/handoff.py`（校验和填缓冲可以仍是同一个对象的两个方法）：

- `accept(model, pool) -> reasons`：只回答「这个权重和这块 KV 是不是本模型能跑的」。
- `build` / `build_target_verify` / `suffix`：产出 `StepInputs(info, ids, positions, hidden)` 和后续 info。不再返回 `phase`、`None`、`numel`。

`integration/binding.py` 的 `open_role()` 先跑公共门控，再调用模型交来的 `accept`。通过之后用公共的 `Binding` 包住模型交出来的 handoff、宽度判断和 runtime builder。`MegaGraphBackend` 只调用 `bridge.build` / `bridge.suffix`，不知道 packed 维度。注册入口是 `models/glm52/spec.py` 的 `TARGET` / `NEXTN`。

这条 handoff 读 SGLang 的 KV pool，是因为它在实现本模型怎么用这块 KV，所以这部分 import 留在 `models/glm52/`。不放进 `blockrt/models/`。

---

### 0.1 层级关系图

```mermaid
flowchart TB
    subgraph L1["L1 · SGLang 主干<br/>（仅适配修改）"]
        L1a["srt/plugins<br/>entry point 发现<br/>+ HookRegistry"]
        L1b["srt/platforms<br/>NPUSRTPlatform<br/>（工厂钩子全空）"]
        L1c["srt/arg_groups<br/>91 个可覆盖<br/>resolution 步骤"]
        L1d["通用 runner<br/>model_runner<br/>base_runner<br/>kv_cache_configurator"]
    end

    subgraph PKG["sgl-npu-mega 单包<br/>（L2 + L3）"]
        subgraph L2["L2 · plugins/<br/>SGLang 对接层"]
            L2a["plugin.py<br/>SPECS<br/>PLATFORM_HOOKS<br/>register()"]
            L2b["registry.py<br/>三层键<br/>find_spec"]
            L2c["spec.py<br/>NpuMegakernelSpec"]
            L2d["binding.py<br/>install / prepare<br/>三次校验"]
            L2e["dispatch.py<br/>_Dispatch<br/>plan → Step 或 None"]
            L2f["metadata.py<br/>ForwardBatch<br/>→ ForwardBatchInfo"]
            L2g["kv_pool.py<br/>packed FP8<br/>pool 子类"]
            L2h["dist.py / debug.py<br/>SHMEM<br/>TensorDumper"]
        end
        subgraph L3["L3 · models/ layers/ operators/<br/>模型实现层（零 sglang import）"]
            L3a["models/glm5_2/model.py<br/>GLM target 与 NextN<br/>后缀 / 整段执行入口"]
            L3b["models/glm5_2/model_args.py<br/>ModelArgsGLM5<br/>ForwardBatchInfo"]
            L3c["models/glm5_2/prewarm.py<br/>Glm52PrewarmSpec<br/>（4 回调）"]
            L3d["layers/<br/>attention / moe / linear<br/>（可外挂）"]
            L3e["operators/<br/>GLM 专用算子<br/>（可外挂）"]
        end
    end

    subgraph L4["L4 · mega-runtime<br/>独立单包（跨框架复用）"]
        L4a["capture/<br/>DAGCapture"]
        L4b["session/<br/>MegakernelRuntime<br/>→ Session"]
        L4c["compiler/<br/>GlobalKernelCache"]
        L4d["capture/opnode<br/>OpNode / KernelBundle"]
        L4e["dist/<br/>init_shmem<br/>collective_clear"]
        L4f["cache/（仅方案 1 兜底）<br/>GraphCache + GraphCacheEngine<br/>PrewarmDriver（方案 3 不用）"]
        L4g["kv/<br/>KV 视图抽象"]
        L4h["_C/ + C++<br/>ascendmk_rt / Session<br/>launch plan"]
    end

    L1a -->|"① entry point"| L2a
    L1c -->|"② resolution hook"| L2a
    L1b -->|"③ HookRegistry<br/>REPLACE"| L2d
    L2a --> L2b --> L2c --> L2d --> L2e
    L2d --> L2f
    L2d --> L2g
    L2d --> L2h
    L2e -->|"④ build/forward"| L3a
    L2f -->|"⑤ ForwardBatchInfo"| L3b
    L3a -->|"⑥ 调层/算子"| L3d
    L3a --> L3e
    L3a -->|"⑦ DAGCapture<br/>Session / Cache"| L4a
    L3a --> L4b
    L3c -->|"⑧ PrewarmSpec<br/>回调"| L4f
    L4a --> L4b --> L4h
    L4d --> L4b
    L4e --> L4h
```

**三个交付物**：`sglang` 主干（L1，仅适配修改）+ `sgl-npu-mega` 单包（L2+L3）+ `mega-runtime` 独立单包（L4）。

### 0.2 四层定位与「拥有 / 不拥有」

| 层 | 交付物 | 定位 | 拥有 | 不拥有 | 换框架是否可复用 |
|---|---|---|---|---|---|
| **L1** | `sglang` 主干（**仅适配修改**） | SGLang 宿主 | 生命周期、固定时点、运行时状态出口 | 任何 MK 逻辑 | ❌ 与 SGLang 绑定 |
| **L2** | `sgl-npu-mega` 的 `plugins/` | 适配层（SGLang ↔ MK 的翻译） | 契约实现、状态翻译、路由决策 | 图构建、kernel 实现 | ❌ 与 SGLang 绑定 |
| **L3** | `sgl-npu-mega` 的 `models/` `layers/` `operators/` | 模型实现层 | 模型融合语义、forward、图构建策略、**预热的发起权与 4 个适配回调**；层与算子的具体实现 | SGLang 的任何符号；预热的机械逻辑（staging / 校验 / 缓存淘汰，在 L4） | ⚠️ 部分：`models/` 与模型绑定；**`layers/` `operators/` 可外挂**（§3.1.1） |
| **L4** | `mega-runtime` 独立包 | mega runtime 层 | Session / DAGCapture / launch-plan build / collective / C++ 封装；**GraphCache/Prewarm 仅方案 1 兜底**（§5.0）；`CaptureCompiler`/`capture_fixed`（旧 `megakernel-native` 被动捕获原语）方案 1/3 均不使用 | 任何模型语义、任何宿主语义 | ✅ **完全可复用** |

**关键变化（相对上一版）**：
1. **L2 与 L3 合为一个 pip 包**（`sgl-npu-mega`），靠 `plugins/` vs `models|layers|operators/` 的目录边界与 import 检查守住分层，而不是靠两个仓。
2. **L4 独立成包**（`mega-runtime`），从「仅 C++」扩展为「**mega runtime 层**」，把 `DAGCapture` / `MegakernelRuntime` / `opnode` / `dist` / `megakernel` 核心划入；`GraphCache`/`PrewarmDriver` **仅方案 1 兜底**（§5.0）。
3. **方案 3 不把缓存和 warmup 再做进 L4**：runner 持有 bucket 和 `_graphs` 里的 NPU graph，Session 在 `MegaGraphBackend._sessions`。§5.6 的 `PrewarmDriver` 不在这条路径上。

### 0.3 层间数据流（一次 decode step，按层展开）

上一版只画了数据结构，看不出**哪一层在做转换**。下面按「层 → 该层的模块 → 该层产出的数据」展开。

```mermaid
flowchart TB
    subgraph L1["L1 · SGLang 宿主<br/>（决定时机 + 提供状态）"]
        L1a["Scheduler / eager runner<br/>调用 model.forward(...)"]
        L1b["ForwardBatch<br/>input_ids / positions<br/>seq_lens / out_cache_loc<br/>forward_mode"]
        L1c["attn_backend<br/>forward_metadata<br/>block_tables / seq_lens_k"]
        L1d["token_to_kv_pool<br/>k_cache / index buffers<br/>rope tables"]
    end

    subgraph L2["L2 · plugins/<br/>（翻译 + 路由）"]
        L2a["dispatch._Dispatch<br/>① 调 built.plan()<br/>决策"]
        L2b["metadata<br/>build_forward_batch_info<br/>② 逐字段转换"]
        L2c["binding.prepare<br/>已绑的 _kv_view<br/>③ 提供 KV 视图"]
    end

    subgraph L3["L3 · models/<br/>（模型语义）"]
        L3a["Glm52MegaKernel.forward<br/>④ 逐层调<br/>layers/ operators/"]
        L3b["build_graph_for<br/>⑤ miss 时构建图"]
        L3c["_maybe_lazy_prewarm<br/>⑥ worker-ready 或<br/>首轮惰性预热"]
    end

    subgraph L4["L4 · mega-runtime<br/>（执行 + 缓存）"]
        L4a["DAGCapture.record<br/>(OpNode)<br/>⑦ 捕获算子序列"]
        L4b["MegakernelRuntime.build<br/>⑧ DAG → SessionDesc"]
        L4c["GraphCache + Engine<br/>⑨ key → CacheEntry<br/>（仅方案 1；方案 3 用 SGLang _graphs）"]
        L4d["C++ Session.run<br/>(stream)<br/>⑩ 一次 launch"]
    end

    L1a -->|"forward(input_ids<br/>positions<br/>forward_batch)"| L2a
    L1b --> L2b
    L1c --> L2b
    L1d --> L2c
    L2a -->|"plan() →<br/>Step 或 None"| L3a
    L2b -->|"ForwardBatchInfo<br/>（D1–D11）"| L3a
    L2c -->|"k_cache /<br/>index_k_buffer 引用"| L3a
    L3a -->|"miss"| L3b
    L3b -->|"DAGCapture<br/>上下文"| L4a
    L4a --> L4b
    L4b -->|"insert(key, graph)"| L4c
    L4c -->|"hit 时直接复用"| L4d
    L3a -->|"通知就绪或惰性触发"| L3c
    L3c -->|"PrewarmDriver<br/>.prewarm(buckets)"| L4b
    L4d -->|"(logits<br/>hidden_states)"| L3a
    L3a -->|"返回"| L2a
    L2a -->|"返回给 SGLang"| L1a
```

> 上图是**方案 1** 的数据流，不是已选取的路径。方案 3 不经过 `_Dispatch`，也不把图交给 L4 `GraphCache` 或 `capture_fixed`。捕获和重放在 `MegaGraphBackend`：`_graphs` 留 NPU graph，`_sessions` 留 Session（§5.0）。

**按层读这张图**：

| 层 | 它在这一步里做什么 | 它产出什么 |
|---|---|---|
| **L1** | 决定「什么时候调 forward」；提供 `ForwardBatch` / `attn_backend` / `token_to_kv_pool` 三个状态源 | 原始运行时状态（未翻译） |
| **L2** | ① `_Dispatch` 决定走 MK 还是原生；② 把 L1 的状态翻译成 `ForwardBatchInfo`；③ 提供 T9 已绑好的 KV 视图 | `Step` 或 `None`；`ForwardBatchInfo`（D1–D11） |
| **L3** | ④ 执行模型语义（逐层调 `layers/` `operators/`）；⑤ miss 时触发建图；⑥ 在 worker-ready 通知或惰性入口发起预热 | 图（交给 L4 缓存）；`(logits, hidden_states)` |
| **L4** | ⑦ 捕获算子序列；⑧ 建 Session；⑨ 方案 1 管图缓存 / 方案 3 由 SGLang `_graphs` 管；⑩ 执行 | 已缓存的图 / 执行结果 |

**关键分界**：
- **L2 只翻译，不执行**——它不知道 MLA 怎么算，只知道字段怎么摆。
- **L3 只描述，不执行原语**——它 `record(OpNode)`，不碰 `Session`。
- **L4 只执行，不懂模型**——它拿到的是 `OpNode` 序列，不知道那是 attention 还是 MoE。

---

<a id="gpu-example"></a>

### 0.4 用官方 GPU 调用链理解四层接口

**NV 参考调用链**如下。左侧箭头表示一次真实的函数调用或对象取得，不代表每个请求都重新执行 build。

```text
load_plugins → plugin.register → registry[architecture] = "module:SPEC"
ModelRunner → install_megakernel → find_spec → 创建 binding 和 BuildContext
            → built = spec.build(model, hf_config, context)
            → model.__dict__["_megakernel"] = installed
            → model.forward = dispatch.wrapped()       # 有通用执行宽度时
捕获时的 model.forward → built.plan(...) → Step 或 None
  Step → binding.forward_view(...) → built.forward(step_with_view, original, ...)
  None → original(...)
线上命中已录制 CUDA 图 → 宿主 graph runner 重放该图
```

1. **spec** 声明模型架构、设备与配置要求、数值约定、可执行宽度上限和工厂。注册时保存架构与 spec 路径。宿主安装器在权重加载、后处理完成且 KV 容量测算之前调用 `spec.build`。GLM target 的 `SPEC.build` 指向 `_build`，再进入 `runtime.build(model, ctx)`。target 与 NextN 按各自的架构与实例分别构建。[官方 GLM spec](https://github.com/sgl-project/sgl-nvidia-mega/blob/1195222727316dfbb5f331c0acfbdeb7d9969a3a/sgl_nvidia_mega/glm5_3/spec.py#L476-L502) · [宿主安装器](sgl_nvidia_mega_glm52/sources/sglang/python/sglang/srt/kernel_plugins/nvidia/binding.py)
2. **build** 使用本 rank 的模型权重、`ctx.widths`（宿主请求的整批 token 行数集合）、`tokens_per_request`、通信等待时限及 binding，派生权重、构造部件、编译或加载 kernel，返回 `built`。例如 NV TP8 每请求有 3 个候选，verify 加已知起点共 4 行；两请求输入 8 行。宿主可提出 4、8、…、48 行，这个 TP8 profile 仅覆盖 4、8、12、16 行。构建阶段的 `glm5_3/plan.py` 将每种行数映射到具体计算部件。[GLM 构建](../sgl-nvidia-mega/sgl_nvidia_mega/glm5_3/runtime/__init__.py) · [宽度与部件组合](../sgl-nvidia-mega/sgl_nvidia_mega/glm5_3/plan.py)
3. **每次调用的 plan** 是已构建对象的匹配方法。它回答“这个角色在本次 forward mode、行数和执行环境下能接吗”。NV GLM target 会检查 `is_target_verify()`、实际宽度、MLA 条件和 full graph 捕获状态，命中返回如 `Step(mode="target_verify", rows=8)`；其余返回 `None`。NPU 建议先用同类轻量信息判断，再组织页表、长度、写槽等设备输入。计划应在任何 tentative KV 写入之前定下来。[NV 每步 plan](../sgl-nvidia-mega/sgl_nvidia_mega/glm5_3/runtime/executor.py)
4. **dispatch** 是保存 `original`、`binding` 和 `built` 的包装器，按 plan 的结果执行分支。宿主 scheduler 仍在外层组织请求。NV 生产路径在 capture 时经过该 Python 分派，命中已捕获图的线上请求可直接 replay。NPU 的图由 MK 管理，宿主 eager 入口每轮先分派，再进入 MK session。参考宿主快照缺少该版 GLM 检查的部分 DSA binding 成员，以上描述区分通用安装流程与兼容宿主上的 GLM 执行条件。[宿主 binding](sgl_nvidia_mega_glm52/sources/sglang/python/sglang/srt/kernel_plugins/nvidia/binding.py) · [GPU 教学与源码导读](sgl_nvidia_mega_glm52/ascend_nextn_plugin_design.html#nv)

同一个 GLM verify 在两个阶段经过不同的代码。捕获 8 行时，模型实例上的包装器得到 `Step(mode="target_verify", rows=8)`，binding 暴露当前 backend 的 KV 与 DSA metadata，执行器选择 `providers[8]`，依次调用各层的 pre-attention、attention、post-attention 与 MLP，最后用 logits processor 产生宿主需要的结果。后续若真实请求匹配这个 CUDA Graph bucket，宿主填入新的输入和物理写槽，直接重放录下的 GPU 操作。构建日志证明执行对象存在；捕获覆盖日志和该轮 trace 才能说明线上使用了哪条路径。

NV 的 `get_key_buffer(layer_id)` 交付 SGLang 该层 pool 的张量；`out_cache_loc` 决定本轮写到哪个物理槽，sparse 页表与有效长度决定读哪些历史位置。token ID、逻辑 position、物理写槽即便都表示为整数，属于三种不同坐标。NPU 在 §2.3 中使用自己的 packed 布局表达同一组责任。完整的 NV 类关系、逐层执行和 parity 示例见[官方接入教学](sgl_nvidia_mega_glm52/ascend_nextn_plugin_design.html#nv)。

<a id="host"></a>

## 1. L1：SGLang 侧插桩 / 注册接入层

本章按宿主时间顺序展开。T1–T13 是生命周期时点，I1–I19 是插入位置；同一个 T4 回调可以完成多个 I 的任务。先读 §1.2 的成功和回退路径，再用插入点清单定位代码。

### 1.1 时序总表（T1–T13）

「触发位置」用**函数名 + 所在模块**描述，行号仅作辅助（跨版本会变）。「插入点」列对应 §1.3 的 I 编号；「这个时点要做的事」是 L1 与 L2 在该时点的**完整动作概述**，机制细节见 §1.3。

| # | 插入点 | 时点 | 触发位置（函数 · 模块） | 这个时点要做的事（L1 → L2） | 失败语义 |
|---|---|---|---|---|---|
| **T1** | **I16** | 进程启动 | `load_plugins()` · `srt/plugins/__init__.py`；调用点：`launch_server` 主入口、`engine` 引擎构造、`scheduler` 子进程、`data_parallel_controller`、`detokenizer_manager` | **L1**：扫描 entry point group `sglang.srt.plugins`，按 `SGLANG_PLUGINS` 白名单过滤，`ep.load()` 后调 `register()`。<br/>**L2**：`register()` 里只做三件登记——① 遍历 `SPECS` 调 `registry.register()`（**只存 `"module:attr"` 字符串，不 import**）；② 登记 `PLATFORM_HOOKS` 待 T2 应用；③ 登记 `handle_platform_defaults` 的 resolution wrapper 待 T3 执行 | 加载失败记日志跳过，不阻断启动 |
| **T2** | — | hook 应用 | `load_plugins()` 尾部 → `HookRegistry.apply_hooks()` · `srt/plugins/hook_registry.py` | **L1**：按 tier 排序应用 hook（类 REPLACE 先，方法级后），`_propagate_patch` 修 `from X import Y` 陈旧绑定。<br/>**L2**：无动作（T1 已登记），此处只是 L1 把 REPLACE 真正 `setattr` 到 `NPUSRTPlatform` 与 `KVCacheConfigurator` 上 | hook 冲突 raise |
| **T3** | **I1 / I2** | 参数解析 | `run_hook(handle_platform_defaults)` · `srt/arg_groups/pipeline.py`（resolution 链，91 个可覆盖步骤） | **L1**：遍历 resolution hook 链，把 builtin 步骤交给 wrapper。<br/>**L2**：`wrapper(server_args, previous)` 里 ① 先 `previous(server_args)` 跑 NPU 原有默认值（`attention_backend="ascend"` 等）；② **I1** 设 `model_execution_backend` 默认、强制 `cuda_graph_config.decode.backend="disabled"`、把 `decode.bs` 快照给后续预热；③ **I2** 调 `spec.config_disable_reasons(cfg, hf)` 校验 device / KV dtype / tp_size / Feature 白名单 / 与 AMD-NV 互斥 | **fail-fast**：一次列全原因后 raise |
| **T4** | **I4 / I5 / I16** | 模型加载后 | `ModelRunner.load_model()` → `current_platform.post_load_model(model)` · `srt/model_executor/model_runner.py` | **L1**：无条件调平台钩子（无 OOT 门控）。<br/>**L2**：① 先 `_ORIGINAL_POST_LOAD(self, model)`；② **I16** 用 `spec_registered(archs)` 快速分流（未注册直接返回），再 `find_spec(archs, soc)` 取 spec；③ 跑 `_requirement_reasons` / `_model_disable_reasons` 二次校验；④ `spec.build()` 构造 `Glm52MegaKernel`、初始化 SHMEM、零拷贝绑权重、`_agree` 跨 rank 自检；⑤ **I5** 装 `_Dispatch`（`model.forward = _Dispatch(built, original).wrapped()`）；⑥ 记录 `built` 供 T9 的 prepare 用（**不挂 `prepare_before_cuda_graph_capture`**，该钩子在 NPU 不可达，见 T9） | raise（各 rank 都报） |
| **T5** | — | 权重观察 | AMD 用 `monokernel_weights_iterator`；NV 在 `spec.build` 里取 | **L1**：NPU 无此行。<br/>**L2**：在 T4 的 `spec.build` 内部完成——用 `load_tensor` 钩子逐张量接管，或 `model.state_dict(keep_vars=True)` 返回的各张量按需 `detach()` 零拷贝 | — |
| **T6** | **I5** | forward 安装 | NV: `install_megakernel(...)` · `model_runner.py`；AMD: `install_monokernel_forward`（KV sizing 前） | **L1**：NPU 无此行（SGLang 不主动装 forward）。<br/>**L2**：在 T4 内完成 `model.forward = _Dispatch(...)`，与 NV 的「L1 主动装」形态不同 | raise |
| **T7** | **I8** | KV dtype | `configure_kv_cache_dtype()` · `model_runner.py` | **L1**：解析 `--kv-cache-dtype`，走 `register_kv_cache_dtype` / `supports_kv_cache_dtype` 钩子（**被 OOT 门控，in-tree NPU 一律拒绝**）。<br/>**L2**：主路线不挂此钩子，直接用 `--kv-cache-dtype=fp8_e4m3` 直传，由 T8 的 pool 子类承接 | 拒绝则回落 |
| **T8** | **I6 / I7** | KV pool 分配 | `KVCacheConfigurator._build_token_to_kv_pool()` · `srt/mem_cache/kv_cache_configurator.py`：`_resolve_kv_pool_class()` → `current_platform.get_kv_pool_cls(kind)`；但 `attention_backend=="ascend"` 分支改走 `_build_ascend_mla_kv_pool()`（MLA）/ `_build_ascend_mha_kv_pool()`（GQA） | **L1**：按 `kind` 选 pool 类并实例化；ascend 分支硬编码 `NPUMLATokenToKVPool` / `NPUMHATokenToKVPool`。<br/>**L2**：**I6** 用 REPLACE 对应构造方法返回 **in-tree pool 的子类**（显存仍由 SGLang 分配，L2 不自管，见 §3.8.0；MLA 侧保留 `indexer_layer_ids` / `kv_cache_dim` / `index_size` 三项推导）；**I7** 不可达，沿用 in-tree `NPUPagedTokenToKVPoolAllocator` | raise |
| **T9** | **I5'**（prepare 部分） | Pool 就绪后 | **⚠️ 原设计不可达（本轮实测）**：`BaseRunner._warmup()` 开头就是 `if mr.device != "cuda": return`（`runner/base_runner.py`），NPU 的 `mr.device` 是 `"npu"`，**整个 `_warmup()` 直接返回**，里面的 `prepare_before_cuda_graph_capture` 与 `prepare_megakernel(mr)` 都不会执行。<br/>**替代时点**：REPLACE `ModelRunner.alloc_memory_pool()`（`srt/model_executor/model_runner.py`，返回前已建好 pool）或 `_init_post_memory_pool_components()`；fork 的实际做法是**首个 forward 内惰性 `init_megakernel()`**（`glm4_moe.py` 的 `forward_megakernel`） | **L1**：`alloc_memory_pool()` 无条件调用，NPU 可达。<br/>**L2**：REPLACE 后在 pool 就绪时调 `binding.prepare(built, PreparationView(mr))`——绑 KV 视图（`_get_shared_cache` 等价物）+ 惰性初始化 SHMEM。**这是分配完成后可绑定完整 pool 的时点** | raise |
| **T10** | **I9 / I10** | 图捕获 | `DecodeCudaGraphRunner.__init__` → `model_capture_mode()` → `capture()` · `srt/model_executor/runner/decode_cuda_graph_runner.py` | **L1**：NV 路径录图；**NPU 主路线已在 I1 强制 `decode.backend="disabled"`，不进此路径**。<br/>**L2**：无动作（MK 自持图，见 T11） | — |
| **T11** | **I19**（复用现有 warmup；**仅方案 1**） | warmup 通知 / 预热 | **方案 3 不需要 I19**：SGLang `capture_one` 已 warmup。方案 1 才复用 `BaseRunner.warmup()` 调用链（`base_runner.py:252`）：`EagerRunner.__init__` 末尾 `self.warmup()`（`eager_runner.py:142-143`）对 target / draft **各自独立触发**。注意 `_warmup()` 在 NPU 早退（`:263`），钩子必须挂在**公开 `warmup()` 外壳**（`_warmup()` 调用之后），不能挂在 `_warmup()` 内部 | L1 在 `warmup()` 外壳提供可选通知；L2 定位本 runner；L3 直接复用 SGLang 已选的 bs/capture 集合，**不再单独设计预热 bucket**；L4 build / 可选试跑；旧版本可在首个有效输入惰性捕获（§5.6） | 各 rank 同序；target/draft 可分开 warmup |
| **T12** | **I5 / I17** | 在线 step | NPU eager runner → 实例 dispatch，或 EAGLE worker → draft 专用入口 | 先匹配角色与形状，再准备 metadata；L3 查图，L4 执行 session | 写入前回退；写入后按宿主异常路径清理 |
| **T13** | **I5**（回退分支） | 回退 | 同上 | **L1**：无。<br/>**L2**：`plan()` 返回 `None` → 调 `original(...)` = 未替换前的 `model.forward`，走原生路径 | — |

T5/T6 的包装与构建在同一安装回调中完成。T10 绕过宿主外层图；T11 由宿主提供生命周期时点，MK 决定预热内容并建图。

普通 target decode 的插桩清单见下表。NextN 复用其模型与建池设施，另需验收后的 worker 入口和逐轮候选状态。

<a id="timeline"></a>

### 1.2 四层时序：启动、服务与原生回退

L1 是 SGLang 的 scheduler、worker、ModelRunner 和 pool allocator。L2 是插件的注册、binding、数据转换与入口分派。L3 是 GLM target/NextN 模型实现，拥有融合语义、图形状及预热策略。L4 是 BlockRT 的 DAG 捕获、session 构建与执行。目标打包沿用原稿的 L2+L3 模型插件包和独立 L4 runtime 包。

**启动阶段**

```mermaid
sequenceDiagram
    participant H as L1 SGLang
    participant B as L2 插件 binding
    participant M as L3 GLM target 或 NextN
    participant R as L4 BlockRT
    H->>B: T1 加载 entry point，登记架构与 spec 路径
    H->>H: T2 应用已登记的生命周期 hook
    H->>B: T3 解析 TP、P/D 角色、draft 模式与采样能力
    H->>B: T4 权重后处理完成，按架构和模型角色查 spec
    B->>M: T5 build，传本 rank 的权重与构建上下文
    M-->>B: 返回执行对象和能力清单
    B->>H: T6 保存 original，安装模型入口和 worker 能力
    H->>H: T7 解析 KV dtype；T8 分配 pool 与 allocator
    H->>B: T9 prepare，传本 runner 的实际 pool 与映射
    B->>M: 绑定已校验的 KV 视图和固定缓冲
    H->>H: T10 受接管入口选择 MK 持图，绕过外层图捕获
    opt 通信和相关 runner 就绪，启用预热
        H->>B: T11 warmup 通知，传 role 与形状集合
        B->>M: 请求按模型策略预热
        M->>R: 捕获、构建 session，可选隔离试跑
        R-->>M: 返回该形状和绑定代次的 session
    end
```

沿用原稿 T1–T13 的职责编号。T4–T6 可以在同一安装回调完成；T7 的 dtype 解析也可能更早。硬依赖是**权重最终布局先于 build，实际分配先于 prepare，通信和可写安全槽先于试跑**。原稿选用 `post_load_model`；对本地 NPU 分支，应核对它相对量化、转置和 TP 权重处理的顺序。若宿主该钩子过早或不可达，应选最终后处理之后的等价位置。[NPU ModelRunner](../migration_worktrees/sglang/python/sglang/srt/model_executor/model_runner.py)

**服务阶段**

```mermaid
sequenceDiagram
    participant H as L1 worker 与 allocator
    participant B as L2 dispatch 与 metadata
    participant M as L3 GLM 模型
    participant R as L4 MK session
    H->>B: T12 传本轮 ForwardBatch、token 与位置
    B->>B: 按角色、mode、形状、ready、采样能力做 plan
    alt 未覆盖且尚无本轮写入
        B-->>H: T13 调保存的 original 或原 worker 路径
    else 接管 target verify
        B->>M: 转换本轮 metadata，交付 KV 视图
        opt 此绑定首次使用该形状
            M->>R: capture、retain outputs、build
        end
        M->>R: run，返回 logits 与相应 hidden
        R-->>M: 返回图输出，完成事件衔接调用流
        M-->>B: target 结果
        B-->>H: 交回 worker 采样验收
        H->>H: 确定接受边界、bonus、可用写槽
        alt decode_loop
            H->>H: 独立 extend，发布首候选及其 hidden
            H->>B: 在 draft decode 入口传 seed 与已分配写槽
            B->>M: 运行后缀
            M->>R: 一次 run 生成 N-1 个候选
        else fused_extend
            H->>B: 在验收后的 extend 入口传有效行与未来写槽
            B->>M: 运行整段
            M->>R: 一次 run 生成 N 个候选
        end
        R-->>M: 返回输出
        M-->>B: 本次入口的候选及约定状态
        B-->>H: 宿主取得结果，安排下一轮 verify
    end
```

图中投机分支展示稳态。普通 target decode 返回 logits 后走常规采样；prefill 与不支持的调用走宿主原路径。PD 首轮的 seed 来自 P 端，具体见 §7.6。**target forward 返回时尚未完成验收**，所以不能在 target 的 forward 包装器内部，看到 `target_verify` 就直接执行下一轮 draft extend。

### 1.2.1 每个插入点在时序上的位置

| 插入点 | 落在哪个 T 时点 | 一句话要做的事 | 主路线 |
|---|---|---|---|
| **I1** | T3 参数解析 | 设 backend 默认、强制 `decode.backend="disabled"`、把 `decode.bs` 快照给预热 | ✅ 必需 |
| **I2** | T3 参数解析 | `config_disable_reasons` 一次列全所有拒绝原因后 fail-fast | ✅ 必需 |
| **I4** | T4 模型加载后 | REPLACE `post_load_model`：分流 → 校验 → `spec.build` → 装 dispatch → 记录 `built` 供 T9 的 prepare 用（**这里不挂任何钩子**，T9 的 REPLACE 在 T1/T2 就已注册好） | ✅ 必需 |
| **I5** | T4 装 / T9 prepare（经 I5'）/ T12 执行 / T13 回退 | `_Dispatch`：`plan()` 决策 + `forward()` 执行 + `None` 回退原生 | ✅ 必需 |
| **I6** | T8 KV pool 分配 | REPLACE `_build_ascend_mla_kv_pool` 返回 packed FP8 子类（**子类化 in-tree `NPUMLATokenToKVPool`，显存仍由 SGLang 分配，L2 不自管**，见 §3.8.0） | ✅ 必需 |
| **I16** | T1 登记 / T4 匹配 | 自建 spec registry：`register` / `spec_registered` / `find_spec` | ✅ 必需 |
| **I17** | T12 稳态 | 通用 HookRegistry，覆盖 fork 里 10 处「3 行」改动 | ✅ 必需 |
| **I7** | T8 KV pool 分配 | 分页分配器（ascend 分支直接实例化，平台钩子不可达） | ❌ 不可达 |
| **I8** | T7 KV dtype | `register_kv_cache_dtype`（被 OOT 门控，in-tree 一律拒绝） | ❌ 不可达 |
| **I9 / I10** | T10 图捕获 | 图 runner / 图 backend 类（NPU 主路线关图） | ❌ 不需要 |
| **I3** | 后端初始化 | `init_backend`（npu 分支提前 return） | ❌ 结构性不可达 |
| **I11 / I12** | 投机 worker / 图 runner | OOT 类替换受门控；在原 EAGLE worker 的 eager 调用点读取 NextN 能力 | 见 §4.6、§7.6 |
| **I13 / I14** | MoE executor / compile backend | 被 OOT 门控 | ❌ 不可达 |
| **I15** | attention backend | 沿用 in-tree 的 `"ascend"` | ➖ 沿用 |
| **I18** | profile 默认值 | 仅 P6 精度门禁才需要 | ➖ 不用 |
| **I19** | T11 worker warmup | **复用现有 `BaseRunner.warmup()` 调用链**（`base_runner.py:252`）：钩子挂在公开 `warmup()` 外壳（`_warmup()` 之后），由 `EagerRunner.__init__` 对 **target / draft 各自独立**触发；`_warmup()` 在 NPU 早退，不能挂其内部。bs/capture 集合直接复用 SGLang 已有选择，不再单独设计 | ⚠️ 可选（无通知则惰性） |

> **`I5'` 是什么**：它不是独立插入点，而是 **I5 的 prepare 半段**——`_Dispatch` 在 T4 装好（I5），但它依赖的 KV 视图/SHMEM 要到 T9 才能绑。T9 的 REPLACE `alloc_memory_pool` 调 `spec.prepare(built, PreparationView(mr))` 这一段即记为 **I5'**，与 I5 同属一个能力，故不计入「7 个必需插入点」。

### 1.3 插入点清单（标注【现有】/【新增】）

**「现有」= SGLang 已有该机制，L2 只需挂上去；「新增」= SGLang 没有，L2 必须自建。**

| # | 插入点 | L1 机制 | 现有/新增 | 这个点**必须**做的事 | 这个点**不能**做的事 |
|---|---|---|---|---|---|
| **I1** | ServerArgs 默认值 | `handle_platform_defaults` resolution 步骤（**现有**，91 个可覆盖之一） | 【现有】L1 提供步骤<br/>【新增】L2 的 wrapper | ① `previous(server_args)` 先跑；② 设 `model_execution_backend` 默认；③ 强制 `cuda_graph_config.decode.backend="disabled"`；④ 快照 `decode.bs` 给 L2 | 不能读 device 属性（此时无 device 上下文） |
| **I2** | 参数校验 | 同上 wrapper 内，或 `handle_other_validations`（**现有**） | 【现有】L1 提供步骤<br/>【新增】L2 的 `config_disable_reasons` | 校验 device / KV dtype / tp_size / Feature 白名单 / 与 AMD-NV 互斥；**一次列全所有原因** | 不能校验模型实例（还没加载） |
| **I3** | 后端初始化 | `SRTPlatform.init_backend`（**现有但不可达**：`if _is_npu: init_npu_backend() elif is_out_of_tree(): init_backend()`） | 【不可达】 | — | 用 I4 惰性替代 |
| **I4** | 模型加载后 | `current_platform.post_load_model(model)`（**现有**，无条件调用） | 【现有】L1 调用点<br/>【新增】L2 的 REPLACE 实现 | ① 先跑 `_ORIGINAL_POST_LOAD`；② `spec_registered` 分流；③ 构造 `Glm52MegaKernel`；④ SHMEM；⑤ 权重零拷贝；⑥ 装 `_Dispatch`；⑦ 把 `built` 存进 `model.__dict__["_sgl_npu_mega"]`（供 T9 取回；**不在这里挂钩子**——T9 的 REPLACE 是 T1/T2 就注册好的静态 hook） | 不能分配 KV（还没到 `alloc_memory_pool`）；不能无条件接管所有 NPU 模型 |
| **I5** | 模型 forward | **插桩对象是「模型实例上的 `forward` 属性」**，即 `model_runner.model.forward`（`torch.nn.Module` 的实例属性，不是类方法、不是某个模型的 `forward` 实现）。改写发生在 T4 的 `_post_load_model(self, model)` 内：`model.forward = _Dispatch(inst, model.forward).wrapped()`。**模型级入口**——SGLang 的相关 runner 调用 `mr.model.forward(...)` / `model_runner.model.forward(...)`，并保持相同调用签名（详见下方「I5 的调用点清单」） | 【新增】L2 的 `_Dispatch` | L2 提取 CPU 侧 facts，plan 返回 Step 或 None。None 回原生；命中后才转换完整 fbi | ① 不能在 `plan()` 里发起 collective（必须各 rank 一致）；② 必须用 `functools.wraps(original)` 保留签名，否则 `inspect.signature(mr.model.forward)` 的 `pp_proxy_tensors` / `input_embeds` 探测会失效；③ 不能改 `type(model).forward`（类方法），否则会影响同进程内其它模型实例 |
| **I6** | KV pool 类 | `KVCacheConfigurator._build_token_to_kv_pool()` 先调 `self._resolve_kv_pool_class(kind="mla"/"dsa"/"mha")` → `current_platform.get_kv_pool_cls(kind=...)` · `srt/mem_cache/kv_cache_configurator.py`（**现有，但 NPU 主路线「可达无效」**：`attention_backend=="ascend"` 分支走 `_build_ascend_mla_kv_pool` / `_build_ascend_mha_kv_pool`，**硬编码 `NPUMLATokenToKVPool` / `NPUMHATokenToKVPool`，完全不使用 `mla_pool_class` 的返回值**） | 【可达但无效】<br/>替代：【新增】REPLACE `KVCacheConfigurator._build_ascend_mla_kv_pool`（MLA）或 `_build_ascend_mha_kv_pool`（GQA） | 用 HookRegistry 方法级 REPLACE 直接替换对应构造方法，**返回 in-tree pool 的子类实例**（`NpuPackedFp8MlaPool(NPUMLATokenToKVPool)`，显存仍由 SGLang 的 `super().__init__` 分配，L2 不自管，见 §3.8.0）；或改 `attention_backend` 绕开 ascend 分支（不可行，会丢 Ascend 算子） | 不能改 pool 的对外接口（RadixCache 依赖它）；不能自管显存 |
| **I7** | 分页分配器 | `KVCacheConfigurator._build_token_to_kv_pool_allocator()` · `srt/mem_cache/kv_cache_configurator.py`（**现有，但 NPU 主路线不经过**：`_is_npu and attention_backend=="ascend"` 分支**直接实例化** `NPUPagedTokenToKVPoolAllocator`，不走平台钩子；只有 `else` 分支才调 `current_platform.get_paged_allocator_cls() or PagedTokenToKVPoolAllocator`） | 【不可达】NPU 主路线 | 沿用 in-tree 的 `NPUPagedTokenToKVPoolAllocator`（`hardware_backend/npu/allocator_npu.py`）；若 packed 布局要求不同页宽，只能改 in-tree 或换 `attention_backend` 绕开该分支 | 不能改变 `available_size` 语义 |
| **I8** | KV dtype 声明 | `register_kv_cache_dtype` + `supports_kv_cache_dtype`（**现有但被 OOT 门控**：`kv_cache_hook.py`） | 【不可达】in-tree 一律拒绝 | — | 用 `--kv-cache-dtype=fp8_e4m3` 直传 |
| **I9** | 图 runner 类 | `current_platform.get_graph_runner_cls()`（**现有**，无条件） | 【现有但不使用】 | — | MK 自持图，不需要 |
| **I10** | 图 backend 类 | `get_full_graph_backend_cls()`（**现有但不可达**：npu 分支提前 return + OOT 门控） | 【不可达】 | — | 不需要 |
| **I11** | 投机 worker | 平台类工厂受 OOT 门控 | 另设 worker 能力入口 | 验收后 extend 与 draft_forward 分别调用插件 | 保留原有验收、调度和 KV 提交 |
| **I12** | 投机图 runner | 平台类工厂受 OOT 门控 | MK 自持图 | EAGLE 可在 eager 路径调用后缀或整段入口 | MK 入口绕过 SGLang 外层图 |
| **I13** | MoE executor | `get_moe_expert_executor_cls()`（**现有但 OOT 门控**） | 【不可达】 | — | MK 内部做 MoE |
| **I14** | compile backend | `get_compile_backend()`（**现有但 OOT 门控**） | 【不可达】 | — | MK 不用 torch.compile |
| **I15** | attention backend | `get_default_attention_backend()`（**现有**，无条件，返回 `"ascend"`） | 【现有】 | 沿用 | — |
| **I16** | kernel spec 注册 | **SGLang 无 NPU 版**（只有 `kernels/plugin_kernels/{nvidia,amd}/spec.py`） | 【新增】L2 自建 registry | `register(arch, model_type, path)` / `find_spec` / `install`；`_REGISTRY` 只存字符串 | 不能在 `register()` 里 import spec 模块 |
| **I17** | 通用 hook | `HookRegistry` BEFORE/AFTER/AROUND/REPLACE（**现有**） | 【现有】 | 覆盖 fork 里 10 处「3 行」改动 | 不能用于「替换整个 forward」（那是 I5） |
| **I18** | profile 默认值 | `apply_profile_request_defaults()`（**现有**，无条件） | 【现有但不使用】 | — | 仅 P6 精度门禁才需要 |
| **I19** | worker warmup 通知（**仅方案 1**；方案 3 由 `capture_one` warmup，不需要 I19） | **复用 SGLang 现有 warmup 调用链**：`BaseRunner.warmup()`（`base_runner.py:252`）是公开外壳，`EagerRunner.__init__` 末尾调用（`eager_runner.py:142-143`），target / draft **各自独立**触发。`_warmup()` 内部在 `mr.device != "cuda"` 时早退（`:263`），所以钩子挂在 `warmup()` 外壳（`self._warmup()` 之后），不挂 `_warmup()` 内部 | 【现有】L1 的 `warmup()` 调用链<br/>【新增】L2 在该外壳注册可选回调 | 直接复用 SGLang 已选的 bs/capture 集合；L2 定位本 runner，L3 不再做 bucket 分析，L4 按该集合 build（§5.6） | 不能挂 `_warmup()` 内部（NPU 不执行）；不能要求 target/draft 合并成一次 warmup；若 `post_capture_active`，预热需等 `post_capture_resize_kv_pool` 之后（否则 key 的 `num_blocks` 失效）；不能各 rank 不同序 |

普通 target 使用 I1 / I2 / I4 / I5 / I6 / I16 / I17；I6 的类替换仅用于需要定制构造的 pool 配置。**I19 是方案 1 的可选增强**：有通知则启动期预热，无通知则首个有效输入惰性捕获；**方案 3 不需要 I19**（`capture_one` 已完成 warmup）；不计入「7 个必需插入点」。

NextN 的触发点设在现有 worker 的 draft_forward 和验收后的 extend 分支。两者直接消费已协商的能力，适配路径见 §4.6；跨轮状态见 §3.11。

#### I5 的调用点清单：模型级分派的覆盖范围

I5 替换本模型实例的 forward 属性。下表说明哪些 runner 会经过它；需要读取验收结果的 NextN 调用由 worker 发起。

| # | 调用点（函数 · 模块） | 何时走这里 | NPU 主路线 |
|---|---|---|---|
| ① | `EagerRunner._execute_decode()` · `runner/eager_runner.py` | eager decode（无图） | ✅ **主路径** |
| ② | `EagerRunner._execute_extend()` · 同上 | eager prefill / extend | ✅ 走原生（`plan()` 返回 `None`） |
| ③ | `EagerRunner._execute_idle()` · 同上 | idle batch | ✅ 走原生 |
| ④ | `BaseRunner._dummy_run()` 的 `run_once()` → `mr.model.forward(...)` · `runner/base_runner.py` | autotune / PP warmup 的 dummy forward | ⚠️ **会被 `_Dispatch` 拦到**，且**没有 dummy 标记**（见下方细节 1） |
| ⑤ | `DecodeCudaGraphRunner.run_once()` 内的 `forward(...)` · `runner/decode_cuda_graph_runner.py` | 图**捕获**期 | ❌ 主路线关图，不进 |
| ⑥ | `DecodeCudaGraphRunner.forward()` → `self.backend.replay(...)` · 同上 | 图**回放**期 | ❌ 主路线关图，不进 |
| ⑦ | `PrefillCudaGraphRunner` · `runner/prefill_cuda_graph_runner.py` | prefill 图 | ❌ 主路线关图 |
| ⑧ | `cpu_graph_runner.py` | CPU 图后端 | ❌ NPU 不用 |

**三个必须处理的细节**：

1. **④ `_dummy_run` 是陷阱，且没有现成标记**：实测 `_dummy_run` 构造的 `ForwardBatch` 用的是**真实 `ForwardMode`**（`DECODE` / `EXTEND` / `TARGET_VERIFY`，由 `forward_mode_override` 或 `is_generation` 决定），**不是 IDLE**，也没有 `is_dummy` 之类的字段。所以 `_Dispatch.plan()` **无法从 batch 本身区分真假**。

   三个可选解法（需在 P3 实现时选定）：

   | 解法 | 做法 | 代价 |
   |---|---|---|
   | **A. 时序门控**（推荐） | L2 记录 `_prepared` 标志，T9 的 `prepare()` 结束时置 `True`；`plan()` 在此之前一律返回 `None` | 最简单；依赖「T9 之前不会有真实请求」这一事实（成立） |
   | B. 形状白名单 | 只对 `widths` 里声明过的 shape 返回 `Step` | 需要 `_dummy_run` 的 shape 与真实 bucket 不重叠，不保证 |
   | C. 上游加标记 | 请 SGLang 给 `ForwardBatch` 加 `is_dummy` 字段 | 需上游配合，P1 级诉求 |

   **A 的实现**：在每个 installed.binding 上保存 ready 与 pool_generation。T9 校验准备成功后才发布 ready；换池先撤销该实例的 ready。

   **补充（本轮实测）**：`_dummy_run` 的唯一调用者是 `_warmup()` 内的 `_flashinfer_autotune` / PP-DeepGEMM warmup。而 `_warmup()` 在 NPU 上**第一行就 return**（`mr.device != "cuda"`），所以**NPU 主路线根本不会执行 `_dummy_run`**——这条风险在主路线上不存在。方案 A 仍建议保留，作为「未来若上游放开 NPU 的 `_warmup`」的防御。
2. **⑤ 捕获期用的是 `patch_model()` 产出的 `forward` 闭包**（`compilation/torch_compile_decoration.py`），它 `yield model.forward`——**读的正是被我们替换后的属性**，所以捕获期也会进 `_Dispatch`。主路线关图所以无影响，但若未来打开图捕获，这里需要额外判断。
3. **`functools.wraps` 不能省**：`base_runner.py` 用 `inspect.signature(mr.model.forward).parameters` 探测 `pp_proxy_tensors`，`decode_cuda_graph_runner.py` 探测 `input_embeds`。`wraps` 会通过 `__wrapped__` 让 `signature()` 拿到原始签名。

**为什么不改 `type(model).forward`**：类方法是全局的，同进程若加载两个模型实例（target + draft），改类会影响另一个；且 `_propagate_patch` 修的是模块级绑定，对实例属性无效。

> **I6 / I7 的更正（本轮实测）**：master plan 假设 `get_kv_pool_cls` / `get_paged_allocator_cls` 是「无条件调用 ⇒ 可挂」。实测两者都被 `attention_backend=="ascend"` 分支**旁路**：
>
> - **I6**：`_resolve_kv_pool_class()` 确实调了 `get_kv_pool_cls`，但 ascend 分支用 `_build_ascend_mla_kv_pool()` **硬编码** `NPUMLATokenToKVPool`，`mla_pool_class` 变量在该分支里根本不参与。挂 hook 会「静默无效」——比不可达更危险。
> - **I7**：`_build_token_to_kv_pool_allocator()` 的 ascend 分支**直接实例化** `NPUPagedTokenToKVPoolAllocator`，连 `get_paged_allocator_cls()` 都不调。
>
> **替代路径**：I6 改用 HookRegistry 方法级 REPLACE `KVCacheConfigurator._build_ascend_mla_kv_pool`（方法目标允许任意 hook 类型）；I7 若需自定义页宽，同样 REPLACE `_build_token_to_kv_pool_allocator`，否则沿用 in-tree。

### 1.4 Spec 在 L1 侧的三时点职责

Spec 是唯一跨越 L1/L2 的类型：类型定义在 L2（SGLang 无 NPU 版），值由 L2 填，读取与执行在 L2 的 binding（由 L1 的时点触发）。

| 时点 | L1 触发 | L2 读 Spec 的什么 | 产出 |
|---|---|---|---|
| **T3 参数解析** | `handle_platform_defaults` wrapper | `api_version` / `requires`（`soc_versions` / `tp_sizes` / `dtypes`）/ `features` / `config_disable_reasons` | `[]` 或 `[全部拒绝原因]` |
| **T4 模型加载后** | `post_load_model`（REPLACE） | `requires` 再查 / `model_disable_reasons` / `devices[].widths` / `build` / `prepare` | `built` + 已装 `_Dispatch` |
| **T12 单 step** | `_Dispatch.wrapped` | **不读 Spec**——只调 `built.plan()` / `built.forward()` | `Step` 或 `None` |

**Spec 在 forward 热路径上完全缺席**（设计约束：启动期对象不引入每步开销）。

**三时点校验的分工**（对照 gap 第 12 章）：

| 时点 | 回答什么问题 | 为什么必须此时 |
|---|---|---|
| ① 参数解析 | 这个**配置**能不能跑？ | 权重加载昂贵，须提前 fail-fast 并一次列全理由 |
| ② 模型加载后 | 当前 target 或 NextN 实例能执行其角色吗，各 rank 是否一致？ | 检查最终权重与运行时角色。target 解析成功后，单独校验 draft 的 spec、入口与采样能力 |
| ③ 构建后 | 插件**说的**和**做的**是否一致？ | 契约自检，把静态声明升级为可被实现反证的声明 |

**为什么要等 worker 验收。** T12 对 target 模型的一次 forward 只产生 logits 和相应 hidden。有效行从 SGLang 之后的验收产生。T12 的 dispatcher 可以选择 target 模型路径，却不拥有决定下一轮 draft 起点的信息；这个责任属于 §7.6 的验收后调用点。

### 1.5 关键前提：NPU 平台钩子全是空实现

**这是必须纠正的前提。** `NPUSRTPlatform` 没有 override 任何工厂钩子：

```bash
$ for m in apply_server_args_defaults post_load_model get_kv_pool_cls \
           get_paged_allocator_cls get_graph_runner_cls; do
    grep -q "def $m" srt/platforms/npu.py && echo OVERRIDDEN || echo NOT
  done
apply_server_args_defaults       NOT overridden (base no-op)
post_load_model                  NOT overridden (base no-op)
get_kv_pool_cls                  NOT overridden (base returns None)
get_paged_allocator_cls          NOT overridden (base returns None)
get_graph_runner_cls             NOT overridden (base returns None)
```

`NPUSRTPlatform` 只有 13 个方法（全是设备属性：`get_device_total_memory` / `set_device` / `get_device_name` / `seed_everything` …），**没有任何工厂钩子**。

**所以 L1 的「插桩」实际是三段式**：

```mermaid
flowchart LR
    A["① entry point<br/>插件被发现<br/>（只登记字符串）"] --> B["② HookRegistry<br/>REPLACE<br/>补平台空方法<br/>+ 绕开 ascend 分支<br/>（I4 / I6）"]
    B --> C["③ resolution hook<br/>补参数解析期<br/>（I1 / I2）"]
```

**可行性验证**：

| 机制 | 证据 |
|---|---|
| 方法级 REPLACE 合法 | `HookRegistry._apply_target` 对类目标只允许 REPLACE，对方法目标允许任意类型 |
| patch 类方法生效 | `current_platform` 是模块级懒单例（`srt/platforms/__init__.py`），实例方法查找走类 |
| 陈旧绑定会被修 | `_propagate_patch` 修所有 `from ... import NPUSRTPlatform` |
| resolution hook 是纯插件机制 | 全仓 0 处 in-tree 使用；91 个步骤可覆盖，`handle_platform_defaults` 在列表内 |

**风险**：patch 平台类方法会影响**所有** NPU 模型。因此 L2 的 REPLACE 必须按 arch 分流（见 §3.5）。

### 1.6 多模型 match & dispatch（内化到本层）

> 原「第 4 章 多模型注册」的**前半部分**（第二层向上暴露 + 第一/二层 match&dispatch）内化到本节与 §3.4；**后半部分**（模型 forward/capture 实现）落到 §4。

多模型接入需要回答三个问题，分别落在三个位置：

| 问题 | 落点 | 机制 |
|---|---|---|
| **① 怎么登记多个模型** | L2 `plugin.py` 的 `SPECS` 表 + L2 `registry.py` 的三层键 | `backend → (architecture, model_type) → "module:attr"` |
| **② 怎么在运行时选中正确的 spec** | L2 `binding._post_load_model` 的 `spec_registered` 分流 + `find_spec` | 先查 `(arch, model_type)`，再回落 `(arch, None)` |
| **③ 怎么让不同模型走不同的 forward/capture** | L3 的 `blockrt/models/<model>/` | 每个模型自己的 `forward` / `build_graph_for` |

**① 和 ② 是 L1/L2 的事**（本节 + §3.4），**③ 是 L3 的事**（§4.5）。

**match 的完整链路**：

```mermaid
flowchart TB
    A["T1 plugin.register()"] --> B["registry.register<br/>(arch, model_type, path)<br/>只存字符串，不 import"]
    B --> C{"T4 _post_load_model"}
    C -->|"spec_registered<br/>== False"| D["直接返回<br/>原生路径不受影响"]
    C -->|"True"| E["find_spec<br/>(archs, soc_version)"]
    E -->|"None<br/>（SoC 不匹配）"| F["warning 后返回<br/>不静默"]
    E -->|"spec"| G["install(model, spec)"]
    G --> H["spec.build<br/>→ BuiltMegakernel"]
    H --> I["model.forward<br/>= _Dispatch(...)"]
```

**为什么 `spec_registered` 和 `find_spec` 要分两步**：

- `spec_registered` 只看「有没有登记」，**不 import spec 模块**——用于快速分流，避免对未接管的模型付 import 代价；
- `find_spec` 才真正 `importlib.import_module(path)` 并校验 `api_version` / SoC / `requires`。

**三种分流场景**：

| 场景 | `spec_registered` | `find_spec` | 行为 |
|---|---|---|---|
| GLM-5.2（已注册，SoC 匹配） | `True` | spec | 走 `install()` |
| Qwen3（未注册） | `False` | — | 直接返回，原生路径不受影响 |
| 已注册但 SoC 不匹配 | `True` | `None` | **warning 后返回**（不能静默，否则用户以为 MK 生效了） |

---

<a id="interface"></a>

## 2. L1 ↔ L2 接口契约

上一章定位了调用点，这里说明每次调用实际能交付什么。T4 已有最终权重，T8 分配 KV 存储，T9 绑定物理地址。直到 T12，才会有当前请求的位置、页表和写槽。

### 2.1 接口全景图

```mermaid
flowchart LR
    subgraph L1["L1 SGLang"]
        A1["load_plugins()"]
        A2["run_hook<br/>(handle_platform_defaults)"]
        A3["current_platform<br/>.post_load_model(model)"]
        A4["KVCacheConfigurator<br/>._build_ascend_mla_kv_pool()"]
        A5["ModelRunner<br/>.alloc_memory_pool()<br/>（REPLACE，pool 就绪）"]
        A6["model.forward(...)"]
    end

    subgraph L2["L2 sgl-npu-mega"]
        B1["plugin.register()"]
        B2["resolution wrapper<br/>(server_args, previous)"]
        B3["_post_load_model<br/>(self, model)"]
        B4["_build_ascend_mla_kv_pool<br/>(self, ...)<br/>→ packed FP8 子类"]
        B5["binding.prepare<br/>(built, view)"]
        B6["built.plan()<br/>built.forward()"]
    end

    A1 -->|"① entry point"| B1
    A2 -->|"② L2 patch 进去"| B2
    A3 -->|"③ L2 REPLACE 方法"| B3
    A4 -->|"④ L2 REPLACE 方法"| B4
    A5 -->|"⑤ L2 REPLACE 方法"| B5
    A6 -->|"⑥ L1 主动调"| B6
```

### 2.2 接口清单

「L1 侧形态」列区分「L1 主动调」（SGLang 代码里写了调用）与「L2 patch 进去」（SGLang 只留了空方法/可覆盖步骤）。

| # | 交互 | L1 侧形态 | L2 实现 | 签名 | 返回 | 失败语义 |
|---|---|---|---|---|---|---|
| ① | 插件发现 | **L1 主动调** | `plugin.register()` | `() -> None` | — | 记日志跳过 |
| ② | 参数默认值 + 校验 | **L2 patch**（resolution hook） | `wrapper(server_args, previous)` | `(ServerArgs, Callable) -> None` | — | L2 raise `ValueError` |
| ③ | 模型加载后 | **L2 patch**（REPLACE 平台方法） | `_post_load_model(self, model)` | `(SRTPlatform, nn.Module) -> None` | — | raise |
| ④ | KV pool 类 | **L2 patch**（REPLACE `KVCacheConfigurator` 方法；平台钩子在 ascend 分支无效，见 §1.3 I6） | `_build_ascend_mla_kv_pool(self, *, max_total_num_tokens, is_dsa_model)` | `(KVCacheConfigurator, int, bool) -> KVCache` | **in-tree pool 的子类实例**（显存由 SGLang 分配，L2 不自管，§3.8.0） | raise |
| ⑤ | Pool 就绪后准备 | **L2 patch**（REPLACE `ModelRunner.alloc_memory_pool`；`_warmup()` 在 NPU 早退，见 §1.3 T9） | `binding.prepare(built, view)` | `(BuiltMegakernel, PreparationView) -> None` | — | raise |
| ⑥ | 每步 forward | **L1 主动调**（`model.forward`） | `built.plan(...)` / `built.forward(...)` | 见 §3.6 | `Step \| None` / 模型输出 | 异常上抛 |
| ⑦ | 验收后开始 draft | L1 speculative worker | 发布 seed 或调用 fused_draft | §4.6、§7.6 | 首候选 / 整链与首步 hidden | 写入后由宿主清理 |
| ⑧ | 本轮 draft decode | L1 speculative worker | draft_loop 或消费已发布整链 | §7.6 | 线性候选与 verify 输入 | 凭证检查失败时终止该轮 |
| ⑨ | worker warmup | **I19**：复用 `BaseRunner.warmup()` 外壳（`_warmup()` 之后），target/draft 各自独立；bs 集合复用 SGLang 已有选择 | L2 定位本 runner，L3 直接 prewarm | §5.6 | 每个 runner 的结果 | 各 rank 同序处理 |


交互①–⑥说明模型安装及单步执行。加入 NextN 后，⑦–⑧发生在 speculative worker，而⑨属于可选的启动生命周期；三者都不能由 target 实例的 forward 包装器代替。

### 2.3 数据传递详图

#### (a) T3：ServerArgs → 拒绝原因

```mermaid
flowchart LR
    A["ServerArgs<br/>(已 resolve 的配置)"] --> B["L2 wrapper"]
    C["hf_config<br/>(模型架构信息)"] --> B
    B --> D["spec.config_disable_reasons(cfg, hf)"]
    D --> E{"reasons 为空?"}
    E -->|"是"| F["继续启动"]
    E -->|"否"| G["raise ValueError<br/>列出全部原因"]
```

**数据充分性检查**：T3 阶段能拿到 `ServerArgs`（含 `device` / `tp_size` / `kv_cache_dtype` / `cuda_graph_config` / `speculative_*`）和 `hf_config`（含 `architectures` / `num_hidden_layers` / `kv_lora_rank` 等）。**拿不到**：实际 AI Core 数、模型实例、pool 实例——设备与模型在 T4 查，实际 pool 在 T8 分配后于 T9 校验。

#### (b) T4：model → BuiltMegakernel

```mermaid
flowchart TB
    A["model (nn.Module)<br/>权重已加载"] --> B["_post_load_model"]
    C["hf_config"] --> B
    B --> D["_ORIGINAL_POST_LOAD(self, model)"]
    D --> E{"spec_registered<br/>(archs)?"}
    E -->|"否"| F["return"]
    E -->|"是"| G["find_spec<br/>(archs, soc)"]
    G --> H["_requirement_reasons<br/>(tp_size / 图 backend<br/>hf_config / env)"]
    H --> I["_model_disable_reasons<br/>(AI Core 数<br/>forward 未被替换)"]
    I --> J{"reasons 为空?"}
    J -->|"否"| K["_refuse(_gather_reasons)<br/>各 rank 都报"]
    J -->|"是"| L["spec.build<br/>(model, hf, ctx)"]
    L --> M["BuiltMegakernel"]
    M --> N["_agree(widths<br/>graph_ownership)"]
    N --> O["model.__dict__<br/>['_sgl_npu_mega'] = ..."]
    O --> P["model.forward<br/>= _Dispatch(...)<br/>.wrapped()"]
    P --> Q["built 存入 model.__dict__<br/>供 T9 的 prepare 取回"]
```

**数据充分性检查**：

| 需要的数据 | T4 能否拿到 | 来源 |
|---|---|---|
| 模型实例 | ✅ | `post_load_model(model)` 参数 |
| 权重 | ✅ | `model.state_dict(keep_vars=True)` 返回的各张量按需 `detach()` |
| 实际 tp_size | ✅ | `get_parallel().tp_size` |
| AI Core 数 | ✅ | `torch.npu.get_device_properties(...)` |
| 是否已被替换 forward | ✅ | `"forward" in model.__dict__` |
| KV pool | ❌ | 还没分配（T8 才分配）→ 必须延到 T9 的 `prepare`（REPLACE `alloc_memory_pool`） |
| SHMEM | ❌ | 需自己初始化 |

#### (c) T8：KV pool 类的选择

```mermaid
flowchart TB
    A["KVCacheConfigurator<br/>._build_token_to_kv_pool()"] --> B{"attention_backend<br/>== 'ascend'?"}
    B -->|"是<br/>（NPU 主路线）"| C["_build_ascend_mla_kv_pool()"]
    B -->|"否"| D["_resolve_kv_pool_class<br/>(kind, default)"]
    D --> E["current_platform<br/>.get_kv_pool_cls(kind)"]
    E --> F["返回 None<br/>（NPUSRTPlatform 未覆写）<br/>→ 用 in-tree 默认类"]
    C -->|"L2 REPLACE<br/>这个方法"| G["NpuPackedFp8MlaPool(...)<br/>（in-tree pool 的子类实例<br/>显存由 super().__init__ 分配）"]
    F -->|"非 ascend 路径<br/>L2 不介入"| H["in-tree pool 类<br/>→ 实例化"]
    G --> I["返回 pool 实例<br/>→ L1 存入 mr.token_to_kv_pool"]
    H --> I
```

**数据充分性检查**：ascend 分支的 `_build_ascend_mla_kv_pool(self, *, max_total_num_tokens, is_dsa_model)` 能拿到 `self`（含 `kv_cache_dtype` / `model_config` / `layer_info` / `is_draft_worker`）和两个显式参数，足够构造子类。**关键**：这条路径**不使用** `get_kv_pool_cls` 的返回值，所以必须在 `_build_ascend_mla_kv_pool` 这一层 REPLACE，而不是平台钩子层。**L2 不注册 `get_kv_pool_cls`**（NPU 主路线用不到，挂了也是静默无效，见 §3.2 `PLATFORM_HOOKS` 注释）。

**GQA 模型走的是另一条**：`use_mla_backend=False` 时 ascend 分支调 `_build_ascend_mha_kv_pool(self, *, max_total_num_tokens)`（同样硬编码 `NPUMHATokenToKVPool`）。所以新增 GQA 模型时 REPLACE 的是它，不是 `_mla_` 那个（示例见附录 B.6）。

#### (d) T9：PreparationView → 绑定视图（REPLACE `alloc_memory_pool`）

```mermaid
flowchart LR
    A["ModelRunner"] --> B["PreparationView(mr)"]
    B --> C["binding.prepare<br/>(built, view)"]
    C --> D["从 mr 取<br/>pool / allocator / dist"]
    D --> E["绑 KV 视图<br/>(_get_shared_cache<br/>等价物)"]
    D --> F["SHMEM 初始化<br/>(幂等)"]
    E --> G["installed.binding 持视图与代次<br/>L3 持模型所需的张量和句柄"]
    F --> G
```

T9 是 pool 分配完成后适合一次绑定的时点。若 attention backend 尚未初始化，此处只保存 pool 与映射；等待所需后端和通信就绪后再预热。

**⚠️ 时点修正**：原设计挂在 `BaseRunner._warmup()` 的 `prepare_before_cuda_graph_capture` 上，但 `_warmup()` 开头就是 `if mr.device != "cuda": return`，NPU 上直接返回。改为 REPLACE `ModelRunner.alloc_memory_pool()`（其末尾调 `_init_post_memory_pool_components()`，pool 已就绪）。

#### (e) T12：ForwardBatch → ForwardBatchInfo（D1–D11）

```mermaid
flowchart TB
    subgraph 输入["SGLang 侧数据"]
        A1["ForwardBatch<br/>input_ids / positions<br/>seq_lens / out_cache_loc<br/>req_pool_indices<br/>forward_mode / spec_info"]
        A2["attn_backend<br/>forward_metadata<br/>block_tables / seq_lens_k<br/>mamba_cache_indices"]
        A3["token_to_kv_pool<br/>k_cache<br/>get_index_k_buffer<br/>get_index_k_scale_buffer<br/>size / page_size"]
        A4["pool.sin_cos_cache<br/>pool.index_cos_sin_cache"]
    end

    subgraph 转换["L2 metadata.py"]
        B["build_forward_batch_info<br/>(batch, mr)"]
    end

    subgraph 输出["ForwardBatchInfo (L3 定义)"]
        C1["D1 k_cache: list[Tensor]"]
        C2["D2 v_cache: []"]
        C3["D3 block_tables: [batch,128] int32"]
        C4["D4 slot_mapping: [N,1] int64"]
        C5["D5 kv_seq_len: [batch] int32"]
        C6["D6 q_seq_len: [batch] int32"]
        C7["D7 mask"]
        C8["D8 sin_cos_cache / index_cos_sin_cache"]
        C9["D9 index_k_buffer / index_k_scale_buffer"]
        C10["D10 num_blocks: int"]
        C11["D11 num_tokens: int"]
    end

    A1 --> B
    A2 --> B
    A3 --> B
    A4 --> B
    B --> C1 & C2 & C3 & C4 & C5 & C6 & C7 & C8 & C9 & C10 & C11
```

**逐字段数据充分性与转换规则**：

| # | 字段 | SGLang 来源 | 转换 | 数据是否充分 | 风险 |
|---|---|---|---|---|---|
| D1 | `k_cache` | `token_to_kv_pool.k_cache` | 直接引用（pool 子类保证 `view(-1, width)` 连续） | ✅ | 布局强绑定：`_validate_pool` 硬校验 512/64/128 + 656 字节 |
| D2 | `v_cache` | NPU MLA 无独立 V | `[]` 空 list | ✅ | 需显式契约（L3 必须接受空 list） |
| D3 | `block_tables` | `attn_backend.forward_metadata.block_tables` 或 `req_to_token` 推导 | `[batch, 128]` int32，`-1` 填充 | ✅ | 宽度硬编码 128，页大小须与 SGLang 对齐 |
| D4 | `slot_mapping` | `forward_batch.out_cache_loc` | `[num_tokens, 1]` int64 | ✅ | 形状/类型转换 |
| D5 | `kv_seq_len` | `forward_batch.seq_lens` | `[batch]` int32；verify 取每请求最后一个 position+1 | ✅ | 语义转换（last_offsets） |
| D6 | `q_seq_len` | decode=1；verify=`draft_token_num` | `[batch]` int32 | ✅ | TND 累积语义不同（`actualSeqQIsPrefix=0`） |
| D7 | `mask` | `forward_batch.spec_info.custom_mask` | 直接引用 | ✅（仅 verify） | decode 时为 `None` |
| D8 | `sin_cos_cache` / `index_cos_sin_cache` | `pool.sin_cos_cache` / `pool.index_cos_sin_cache` | 直接引用 | ✅ | **两套 RoPE 布局**：indexer 用原始 `[pos,64]`，MLA 用 `repeat(1,2)` 展开 |
| D9 | `index_k_buffer` / `index_k_scale_buffer` | `pool.get_index_k_buffer(owner)` / `get_index_k_scale_buffer(owner)` | flatten 到 `[N,128]` / `[N,1]` | ✅ | 需处理「跳过层复用前一个物理 indexer 层」 |
| D10 | `num_blocks` | `pool.size // block_size + 1` | 直接计算 | ✅ | 与分配器口径须一致 |
| D11 | `num_tokens` | `input_ids.numel()` | 直接 | ✅ | decode=batch；verify=batch×draft |

**数据缺失项（必须补）**：

| 缺失 | 影响 | 补法 |
|---|---|---|
| `mla_cos_cache` / `mla_sin_cache` | `ForwardBatchInfo` 有这两个可选字段，但 SGLang 侧没有直接对应物 | 从 `sin_cos_cache` 派生，或置 `None` 让 L3 用 `sin_cos_cache` |
| `index_rope_positions` | 可选字段 | decode 时为 `positions`；verify 需按 draft 偏移构造 |
| `mask_type` | 默认 `1` | 按 `forward_mode` 映射 |

> **正确性提示**：`_fill_block_tables` 里的 `.max().item()` 会产生 D2H 同步（gap Q5 已指出）。插件版应去掉，改为在 host 侧已知的 `max_seq_len` 上界构造。

### 2.4 L2 → L1 的依赖（L2 读 SGLang 的什么）

| # | L2 读什么 | 用途 | 契约面风险 |
|---|---|---|---|
| ① | `ForwardBatch` 字段（`input_ids` / `positions` / `seq_lens` / `out_cache_loc` / `req_pool_indices` / `forward_mode` / `spec_info`） | 转 `ForwardBatchInfo` | **高**——字段改名即断 |
| ② | `attn_backend.forward_metadata`（`block_tables` / `seq_lens_k` / `mamba_cache_indices`） | MLA / KDA 视图 | **高** |
| ③ | `token_to_kv_pool`（`k_cache` / `v_cache` / `get_index_k_buffer` / `get_index_k_scale_buffer` / `size` / `page_size`） | KV 视图 + 预算 | **高** |
| ④ | `get_parallel()` / `get_spec()` / `get_exec()`（`runtime_context`） | tp_size / speculative 配置 / graph 配置 | 中 |
| ⑤ | `NPUSRTPlatform` 的类方法（被 patch 的那些） | patch 目标 | **高**——类名/方法名变了 patch 就失效 |

**这 5 项必须用 `SGLANG_READS` 风格的 AST 测试锁住**（NV 的 `test/unit/test_contract.py` 做法）。

### 2.5 两边各自要做什么（一页对照）

| 关注点 | L1（SGLang） | L2（sgl-npu-mega 插件） |
|---|---|---|
| 插件发现 | 扫描 entry point、白名单过滤 | `pyproject.toml` 声明 `sglang.srt.plugins` |
| 平台空方法 | 提供 `NPUSRTPlatform`（13 个设备方法，工厂钩子全空） | **必须 REPLACE 补上** `post_load_model`；`get_kv_pool_cls` / `get_paged_allocator_cls` 被 ascend 分支旁路，改 REPLACE `KVCacheConfigurator._build_ascend_mla_kv_pool`（见 §1.3 I6 / I7） |
| 默认值 | 提供 `handle_platform_defaults` 可覆盖步骤 | `register_resolution_hook` 包一层，设 backend 默认、快照 `decode.bs`；**方案 3 保留 SGLang 图，方案 1 才强制关图** |
| 校验 | 提供 91 个可覆盖步骤 | 同上，`spec.config_disable_reasons` 一次列全原因 |
| 模型加载 | 提供 `post_load_model`（空实现） | REPLACE 后：构造 MK 模型、SHMEM、权重绑定、装 dispatch |
| forward 替换 | 允许改 `model.forward` | 提供 `_Dispatch`，`plan()` 决策 + 回退 |
| KV | 提供 `get_kv_pool_cls`（返回 `None`）**但 ascend 分支不用它**；提供 `NPUMLATokenToKVPool` / `NPUMHATokenToKVPool` 作为基类 | REPLACE `KVCacheConfigurator._build_ascend_mla_kv_pool`，返回 **in-tree pool 的子类实例**（packed FP8 / indexer buffer）；显存仍由 SGLang 分配，L2 不自管（§3.8.0） |
| 图 | 提供 `BaseGraphBackend` 契约与 runner 的 bucket、warmup、`_graphs` | **方案 3（已选取）**。`integration/graph_backend.py` 的 `MegaGraphBackend` 在同一次 `capture_one` 里留下 NPU graph 和 Session。方案 1 的关图和自持缓存不是主路径（§5.0） |
| 运行时状态 | 提供 `ForwardBatch` / `attn_backend` / `token_to_kv_pool` | 翻译成 `ForwardBatchInfo` |
| 多 rank 一致性 | 提供 `get_parallel()` / `dist` | 自建 `_agree` 等价物 |
| 精度 | 提供 `Numerics` 类型（可选） | 提供 `TensorDumper` / 逐层对比 |

---

<a id="plugin"></a>

## 3. L2：sgl-npu-mega 插桩对接层

沿安装顺序看本章：先找到模型角色的 spec，再检查本模型安装了哪个 built、绑定的是哪个实际 pool，最后检查本轮的路由与 metadata。§3.11 将不在同一调用栈上的数据串到一起。

### 3.1 包结构：L2 + L3 合为一个单包，L4 独立单包

这一节是目录设计，以 §0.4 为准。`plugins/` 十一文件、`mega-runtime`、`dispatch` 替换 `model.forward`、KV 池子类都不采用。

| 交付物 | 层 | 形态 | 拥有 |
|---|---|---|---|
| **SGLang** | L1 | 不新增包 | `install_megakernels`、`NpuBinding`、`Decline` |
| **`sgl-npu-mega`** | L2 + L3 | 一个 pip 包 | 下面的四块 |
| **`blockrt`** | L4 | `blockrt==0.1.0` | `runtime/`、`opnode/`、`dist/`。服务路径不从这里取模型或算子 |

```
sgl-npu-mega/
├── pyproject.toml
│     npu_megakernel = "sgl_npu_mega.plugin:register"
│     dependencies = ["blockrt==0.1.0"]
└── sgl_npu_mega/
    ├── plugin.py                 登记 models/<arch>/spec.py，AROUND resolve_decode_backend
    ├── integration/              各模型共用。不含某个模型的融合或 KV 布局
    │   ├── binding.py            Binding、open_role
    │   ├── graph_backend.py      MegaGraphBackend
    │   ├── policy.py
    │   ├── draft.py
    │   └── audit.py
    ├── models/<arch>/            这个模型私有
    │   ├── spec.py               TARGET / NEXTN。只把 accept、宽度和 builder 交给 open_role
    │   ├── handoff.py            accept，以及怎么把宿主 batch 和 KV pool 填成 StepInputs
    │   ├── build.py              本模型的 runtime 装配
    │   └── …                     该模型的层和权重。ModelCache 可以留在这里，服务重放不查它
    ├── layers/                   跨模型的层，不放某一个模型的 decoder 或 attention
    └── operators/                按实现分：python/、triton/、ascendc/
```

`layers/` 现在是 `linear`、`moe`、`layernorm`、`activation`、`communicator`、`elementwise`、`quant_linear`。不按草稿拆成 `attention/mla.py` 和 `moe/router.py`，也不做 `OPERATORS` 注册表。GLM 的 decoder 和 attention 在 `models/glm52/`。

能 import SGLang 的只有 `integration/`，以及模型包里面对宿主的三处：`spec.py`、`handoff.py`、`build.py`。`layers/`、`operators/` 和模型的计算文件不 import SGLang。插件不 import `blockrt.models` 或 `blockrt.ops`。`blockrt` 不 import `sgl_npu_mega`。

#### 3.1.0 方案 1 的目录草稿，不实施

下面的表和树是当时的 `plugins/` 包装，不覆盖上面的目录。

**三个交付物，不是四个**（此表按未采用的 `plugins/` 包书写）：

| 交付物 | 层 | 形态 | 说明 |
|---|---|---|---|
| **SGLang 主干** | L1 | **不新增包**，只做适配修改 | 插件机制已在主干（`srt/plugins`、`srt/arg_groups`、平台钩子调用点）；本层零新增代码，仅需上游接受的少量 P0 改动（§8.2） |
| **`sgl-npu-mega`** | **L2 + L3 单包** | 一个 pip 包 | `plugins/` = L2 对接层；`models/` `layers/` `operators/` = L3 模型层 |
| **`mega-runtime`** | L4 | **独立 pip 包** | 跨框架复用，零模型耦合、零宿主耦合（§5.3 实测） |

```
sgl-npu-mega/                      ← L2 + L3 单包
├── pyproject.toml
│     [project.entry-points."sglang.srt.plugins"]
│     sgl_npu_mega = "sgl_npu_mega.plugins.plugin:register"
│     dependencies = ["mega-runtime>=0.1"]
│
├── sgl_npu_mega/
│   │
│   ├── plugins/                     ← 【L2】SGLang 对接层（唯一 import sglang 的地方）
│   │   ├── plugin.py                register() / SPECS / PLATFORM_HOOKS      ~120
│   │   ├── config.py                T3→T4 的配置快照 _CONFIG（载体②）        ~80
│   │   ├── spec.py                  NpuMegakernelSpec + 契约类型             ~250
│   │   ├── registry.py              三层键 + register / find_spec            ~80
│   │   ├── binding.py               install / prepare / 三次校验 / patch     ~600
│   │   ├── capture_backend.py       未采用；方案 3 的类是 integration/graph_backend.py  ~200
│   │   ├── dispatch.py              _Dispatch（plan / forward）              ~150
│   │   ├── metadata.py              ForwardBatch → ForwardBatchInfo          ~400
│   │   ├── kv_pool.py               NPUMLATokenToKVPool 子类 + REPLACE 入口  ~300
│   │   ├── dist.py                  SHMEM 惰性初始化 / _agree                ~150
│   │   └── debug.py                 TensorDumper / Numerics                  ~200
│   │
│   ├── models/                      ← 【L3】模型实现（零 sglang import）
│   │   ├── __init__.py              模型自动发现
│   │   ├── glm5_2/
│   │   │   ├── __init__.py
│   │   │   ├── model.py             Glm52MegaKernel 与 Glm52MTPMegaKernel
│   │   │   ├── model_args.py        ModelArgsGLM5 / ForwardBatchInfo         ~300
│   │   │   ├── prewarm.py           Glm52PrewarmSpec（P4 后；当前为参考实现 ~450）
│   │   │   ├── graph.py             build_graph_for / graph key 派生         ~400
│   │   │   └── spec.py              SPEC + _Glm52Built 适配器                ~300
│   │   └── <future>/                新模型 = 一个目录
│   │
│   ├── layers/                      ← 【L3】可外挂的模型层算子（跨框架复用候选）
│   │   ├── __init__.py              LAYERS 注册表
│   │   ├── attention/
│   │   │   ├── mla.py               MLA 融合层
│   │   │   ├── dsa_indexer.py       DSA indexer
│   │   │   └── sparse_fai.py        sparse flash attention
│   │   ├── moe/
│   │   │   ├── router.py            gate / topk
│   │   │   ├── experts.py           专家计算
│   │   │   └── shared.py            shared expert
│   │   ├── linear.py                packed FP8 线性层
│   │   └── norm.py                  RMSNorm 等
│   │
│   └── operators/                   ← 【L3】单算子（可外挂，粒度比 layers 细）
│       ├── __init__.py              OPERATORS 注册表
│       ├── glm_specific/
│       │   ├── fused_rope.py
│       │   ├── moe_align.py
│       │   └── indexer_topk.py
│       └── ${layernorm/linear/attention等分类}/                  与模型无关的通用算子
│           └── ...
│
└── tests/
    ├── test_contract.py             SGLANG_READS AST 检查
    └── test_layers_standalone.py    layers/operators 脱离 SGLang 可跑
```

```
mega-runtime/                        ← L4 独立单包
├── pyproject.toml                   零依赖 sglang、零依赖 sgl_npu_mega
└── mega_runtime/
    ├── capture/                     DAGCapture / OpNode / KernelBundle
    ├── session/                     MegakernelRuntime / SessionDesc
    ├── compiler/                    GlobalKernelCache / KernelCompiler
    ├── cache/                       （仅方案 1 兜底）GraphCache / GraphCacheEngine / GraphKey / PrewarmDriver
    ├── dist/                        init_shmem / collective_clear / _hccl
    ├── kv/                          KV 视图抽象（pool 无关）
    └── _C/                          ascendmk_rt 绑定 + C++ 产物
```

**行数**：L2 `plugins/` ≈ 2330 行（按上方各文件标注求和），L3 `models/` ≈ 2950 行，L3 `layers/`+`operators/` ≈ 1500 行（从现有 `blockrt/models/glm_5_2/` 与 `megakernel/ops/` 拆出），L4 ≈ 2250 行 Python（§5.2 逐模块求和）+ C++。

**三条硬边界**（比目录名更重要）：

| 边界 | 判据 | 检查手段 |
|---|---|---|
| `plugins/` → `models/` `layers/` `operators/` 单向 | L3 目录下 **0 处** `import sglang`、**0 处** `import sgl_npu_mega.plugins` | `grep -rn "import sglang\|sgl_npu_mega.plugins" sgl_npu_mega/{models,layers,operators}` 必须为空 |
| `sgl_npu_mega` → `mega_runtime` 单向 | L4 包内 **0 处** import `sgl_npu_mega` | 同上，反向 grep |
| `layers/` `operators/` 可独立安装 | 只依赖 `torch` + `mega_runtime` | 见 §3.1.1 |

#### 3.1.1 `layers/` 与 `operators/` 的外挂可行性

这一小节仍按方案 1 的文件名写，不覆盖 §3.1 的目录。共享的 `layers/` 和 `operators/` 以后可以再拆包；GLM 自己的层不在这组里。

**目标**：这两个目录将来能拆成独立包（`mega-layers` / `mega-operators`），被 vLLM、自研 serving 或另一个模型复用。

**可行性分析**：

| 维度 | 现状 | 外挂需要什么 | 难度 |
|---|---|---|---|
| 依赖面 | 只依赖 `torch` + `mega_runtime`（`OpNode` / `DAGCapture`） | 已是干净的 | ✅ 低 |
| 模型耦合 | **有**：`moe/router.py` 读 GLM 的 `n_routed_experts` / `topk`；`dsa_indexer.py` 读 `index_head_dim` | 抽 `LayerConfig` dataclass 作参数，不读 `ModelArgsGLM5` | ⚠️ 中（约 200 行改动） |
| 布局耦合 | **有**：packed FP8 656-byte 行、`repeat(1,2)` 的 MLA RoPE 布局 | 布局参数化（`row_bytes` / `rope_layout` 字段） | ⚠️ 中 |
| 捕获耦合 | 算子体在 `DAGCapture` 上下文里 `record(OpNode)` | 已是 L4 接口，天然解耦 | ✅ 低 |
| 跨框架 | 与 SGLang 无关（不在 `plugins/`） | 无 | ✅ 低 |

**结论**：**`operators/` 今天就能外挂**（纯函数 + `OpNode` 描述，只需把模型超参改成显式参数）；**`layers/` 需要一次「配置对象化」重构**（把对 `ModelArgsGLM5` 的读取换成 `LayerConfig`），约 200–300 行改动，之后可外挂。

**建议的演进节奏**：

| 阶段 | 动作 | 验收 |
|---|---|---|
| P3 | 目录先拆开，`layers/` 内部仍可 import `models/<x>/model_args.py` | 目录清晰，边界可测 |
| P6 | `layers/` 改为只吃 `LayerConfig`，加 `test_layers_standalone.py`（不 import sglang / sgl_npu_mega） | 单测通过 |
| P7 | 拆成独立包 `mega-layers` / `mega-operators` | `pip install mega-layers` 后可在别的框架用 |

**不建议现在就拆包**：P3 阶段模型还在快速演进，过早拆包会让每次改动跨两个仓。目录先分好、边界用测试守住，等 P6 再物理拆。

### 3.2 `plugin.py`：注册入口

```python
# sgl_npu_mega/plugins/plugin.py
SPECS = (
    # (architecture, model_type, "module:attr")
    ("GlmMoeDsaForCausalLM",      None, "sgl_npu_mega.models.glm5_2.spec:SPEC"),
    ("GlmMoeDsaForCausalLMNextN", None, "sgl_npu_mega.models.glm5_2.spec:SPEC_MTP"),
)

# 三处 patch（全部是 REPLACE）：
#  1) NPUSRTPlatform 的工厂钩子全是空实现，必须 REPLACE 补上 post_load_model
#  2) KV pool 在 ascend 分支绕过平台钩子，必须 REPLACE KVCacheConfigurator 的方法
#  3) T9 的 prepare 时点：_warmup() 在 NPU 早退，改 REPLACE alloc_memory_pool
PLATFORM_HOOKS = (
    ("sglang.srt.platforms.npu.NPUSRTPlatform.post_load_model",
     "sgl_npu_mega.plugins.binding:_post_load_model", "REPLACE"),
    ("sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_ascend_mla_kv_pool",
     "sgl_npu_mega.plugins.kv_pool:_build_ascend_mla_kv_pool", "REPLACE"),
    # T9 的 prepare：_warmup() 在 NPU 直接 return（cuda gate），改挂 alloc_memory_pool
    ("sglang.srt.model_executor.model_runner.ModelRunner.alloc_memory_pool",
     "sgl_npu_mega.plugins.binding:_alloc_memory_pool", "REPLACE"),
    # get_kv_pool_cls / get_paged_allocator_cls 在 NPU 主路线被 ascend 分支旁路
    # （见 §1.3 I6 / I7），挂上去会「静默无效」，不要加
)

def register() -> None:
    """SGLang 的 load_plugins() 在每个进程调用，早于任何模型构建。"""
    from sgl_npu_mega.plugins import registry
    for arch, model_type, path in SPECS:
        registry.register(architecture=arch, model_type=model_type, path=path)

    # 补平台空方法（L2 侵入 L1 的唯一方式）
    import pkgutil
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    for target, hook, kind in PLATFORM_HOOKS:
        HookRegistry.register(target, pkgutil.resolve_name(hook), HookType[kind])

    # 参数解析期的默认值与校验
    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook

    @register_resolution_hook("handle_platform_defaults")
    def _defaults(server_args, previous):
        previous(server_args)          # 先跑原逻辑（NPU 的 set_default_server_args）
        _apply_megakernel_defaults(server_args)
        _validate_or_raise(server_args)
```

**两条约束**：

1. `register()` 里**不能** import `torch` / `blockrt` / `megakernel`——否则所有进程（含 CPU-only 的 tokenizer 进程）都要付 import 代价。`pkgutil.resolve_name` 会导入包装器所在模块，因此包装器保持轻量，将设备相关 import 延迟到对应回调内。
2. `register_resolution_hook` 的 wrapper **必须先调 `previous(server_args)`**，否则会覆盖 NPU 的 `set_default_server_args`（`attention_backend="ascend"` 等 10+ 项默认值）。

### 3.3 `spec.py`：契约类型（最小集）

```python
NPU_API_VERSION = 1

class Feature(enum.Enum):
    # 抄 AMD 的 19 项，去掉 PARTITIONED_GPU，加 3 项 NPU 专属
    PIPELINE_PARALLEL = "pipeline parallelism"
    MULTI_NODE_TP = "multi-node tensor parallelism"
    DP_ATTENTION = "DP attention"
    EXPERT_PARALLEL = "expert parallelism"
    EPLB = "EPLB"
    CONTEXT_PARALLEL = "context parallelism"
    SPECULATIVE_DECODING = "speculative decoding"
    RAGGED_VERIFY = "uneven tokens per request in verify"
    TWO_BATCH_OVERLAP = "two-batch overlap"
    LORA = "LoRA"
    PD_DISAGGREGATION = "PD disaggregation"
    RETURN_ROUTED_EXPERTS = "--enable-return-routed-experts"
    RETURN_INDEXER_TOPK = "--enable-return-indexer-topk"
    KV_OFFLOAD = "KV offload"
    HISPARSE = "hierarchical sparse attention"
    MEMORY_RELEASE = "memory release"
    CPU_OFFLOAD = "CPU offload"
    TORCH_COMPILE = "torch-compiled decode"
    DETERMINISTIC_INFERENCE = "deterministic inference"
    # NPU 专属
    MTP_FUSED_DRAFT = "MTP fused draft (MK-owned DAG)"
    MTP_DECODE_LOOP = "recurrent draft suffix (MK-owned DAG)"
    PACKED_FP8_DSA = "packed FP8 DSA (656-byte rows)"
    MEGAKERNEL_OWNED_GRAPH = "MK-owned graph"

class DeviceLimits(msgspec.Struct, frozen=True):
    widths: tuple[int, ...]
    tp_sizes: tuple[int, ...]
    ai_cores: int = 0            # 替代 NV 的 resident_blocks（SM 语义）

class Requirements(msgspec.Struct, frozen=True):
    soc_versions: frozenset[str]        # 替代 isas（"Ascend910B4" 等）
    tp_sizes: frozenset[int]
    dtypes: frozenset[str] = frozenset()
    decode_graph_backends: frozenset[str] = frozenset({"disabled"})   # 主路线只接受 disabled
    server_args: Mapping[str, frozenset] = {}
    hf_config: Mapping[str, Any] = {}
    env: Mapping[str, Any] = {}

class Numerics(msgspec.Struct, frozen=True):
    """精度契约：分路径的容差上界（A2）。"""
    atol: float = 1e-2
    rtol: float = 1e-2
    per_path: Mapping[str, tuple[float, float]] = {}   # {"decode": (atol, rtol), ...}

class PreparationView:
    """T9 传给 spec.prepare 的只读视图（L2 构造，包住 ModelRunner）。"""
    def __init__(self, mr): self._mr = mr
    @property
    def mr(self): return self._mr
    @property
    def token_to_kv_pool(self): return self._mr.token_to_kv_pool
    @property
    def attn_backend(self): return self._mr.attn_backend
    @property
    def req_to_token_pool(self): return self._mr.req_to_token_pool
    @property
    def server_args(self): return self._mr.server_args

class Step(msgspec.Struct, frozen=True):
    # target 支持 decode / target_verify；draft 专用入口由 worker 取出。
    mode: str          # "decode" | "target_verify" | "prefill"
    rows: int
    view: Any = None   # NpuForwardView；**由 L2 的 _Dispatch 填**，plan() 不填

class BuildContext(msgspec.Struct, frozen=True):
    """T4 传给 spec.build 的上下文（L2 构造）。"""
    widths: tuple[int, ...]                # 本机允许的 rows 集合（来自 spec.devices）
    tokens_per_request: int                # decode=1 / verify=draft_token_num
    decode_bs: tuple[int, ...] = ()        # I1 从 cuda_graph_config 快照的 bucket
    tp_size: int = 1
    tp_rank: int = 0
    ep_size: int = 1      # 接口兼容字段；当前只接受 1
    ep_rank: int = 0
    deadline: Optional[float] = None       # 构建超时（None = 不限）
    binding: Any = None                    # 预留：L2 的 binding 句柄

class BuiltMegakernel(Protocol):
    widths: tuple[int, ...]
    graph_ownership: str                       # "MEGAKERNEL"
    # 由每个角色的 build 按能力发布；None 表示这个实例没有相应入口。
    draft_extend: Optional[Callable] = None       # 独立 extend，返回 seed
    draft_loop: Optional[Callable] = None         # seed 已存在，只执行后缀
    fused_draft: Optional[Callable] = None        # 验收后 extend + 后缀
    begin_draft_round: Optional[Callable] = None  # 区分本地 seed 与 PD 首轮
    def summary(self) -> str: ...
    # facts 为 L2 提取的 host 标量（role、mode、rows、采样能力、ready）。
    # 完整 ForwardBatchInfo 在 plan 命中后才构造。
    def plan(self, input_ids, facts, *a, **kw) -> Optional[Step]: ...
    def forward(self, step, original, input_ids, positions, fbi, *a, **kw) -> Any: ...

class NpuMegakernelSpec(msgspec.Struct, frozen=True):
    name: str
    api_version: int
    devices: Mapping[str, DeviceLimits]        # 抄 AMD：per-SoC
    requires: Requirements                     # T4 的 _requirement_reasons 读它
    features: frozenset[Feature]
    numerics: Numerics
    build: Callable[[nn.Module, Any, BuildContext], BuiltMegakernel]
    model_disable_reasons: Callable[[nn.Module, Any], list[str]]
    config_disable_reasons: Optional[Callable[[Any, Any], list[str]]] = None
    prepare: Optional[Callable[[BuiltMegakernel, PreparationView], None]] = None
    load_tensor: Optional[Callable[[dict, nn.Module, str, torch.Tensor], None]] = None
    tokens_per_request: Optional[Callable[[nn.Module], int]] = None
    kv_reserve_extra: Optional[Callable[[Any], int]] = None      # §8.2 的 P0-1
    graph_ownership: str = "MEGAKERNEL"
```

**不抄的字段**：`tensor_verify_*`（死字段，两仓 0 处引用）、`resident_blocks`（SM 语义）、`binding`（NPU 只有一套视图）、`prefill_graph`（主路线不接管 prefill）、`max_rows`（改用 `devices[].widths`）。

枚举列出宿主可能出现的配置，模型实际支持的集合由 spec.features 和启动校验共同决定。本次只允许 TP；例如 EP/DP/CP 的枚举可用于输出明确的拒绝原因。PD 是独立部署维度。新增 draft 入口属于拟定 ABI，发布时应协商契约版本及 entries；旧 provider 不会自动获得新能力。

### 3.4 `registry.py`：三层键（多模型 match 的落点）

```python
# backend -> (architecture, model_type) -> "module:attr"
_REGISTRY: dict[str, dict[tuple[str, Optional[str]], str]] = {}

def register(*, architecture: str, path: str, model_type: Optional[str] = None,
             backend: str = "npu") -> None:
    specs = _REGISTRY.setdefault(backend, {})
    key = (architecture, model_type)
    if specs.get(key, path) != path:
        raise ValueError(f"npu backend {backend!r} already has a spec for {key}: {specs[key]}")
    specs[key] = path

def spec_registered(architectures, model_type=None, *, backend="npu") -> bool:
    """只看登记，不 import。"""
    specs = _REGISTRY.get(backend, {})
    return any((a, model_type) in specs or (a, None) in specs for a in architectures)

def find_spec(*, architectures, soc_version, model_type=None, backend="npu"):
    """先查 (arch, model_type)，再查 (arch, None)；命中后 import 并校验。"""
    ...
```

**为什么三层键**：GLM-5.2 / 5.3 共享 `GlmMoeDsaForCausalLM`，但 kernel 参数不同；DeepSeek-V4 / V4.1 同理。AMD 已经这么做了（`amd/spec.py` 的 `_REGISTRY`）。

### 3.5 `binding.py`：三次校验 + 安装 + patch 分流

```python
# 保存原方法，供 patch 后调用（NPUSRTPlatform 当前是 pass，但未来可能变）
_ORIGINAL_POST_LOAD = NPUSRTPlatform.post_load_model

def _post_load_model(self, model) -> None:
    """I4 的 REPLACE 实现。先跑原逻辑，再按 arch 分流。"""
    _ORIGINAL_POST_LOAD(self, model)
    cfg = config.current()                       # 载体②：T3 的快照
    if not cfg.enabled:
        return                                   # T3 已判定不启用 → 不碰
    archs = model.config.architectures
    if not registry.spec_registered(archs):      # 载体①：只查登记，不 import
        return                                   # 不是我们接管的模型 → 不碰
    spec = registry.find_spec(architectures=archs, soc_version=_soc_version())
    if spec is None:
        logger.warning(
            "sgl-npu-mega: a spec is registered for %s but none matches SoC %s; "
            "running the native forward", archs, _soc_version(),
        )
        return                                   # 不静默
    install(model, spec, cfg)

def install(model, spec, cfg) -> None:
    reasons = _requirement_reasons(spec, model.config)     # ② 再查 requires
    reasons += _model_disable_reasons(spec, model)
    _refuse(_gather_reasons(reasons))                      # 各 rank 都报
    ctx = BuildContext(widths=..., tokens_per_request=spec.tokens_per_request(model),
                       deadline=None, binding=None, decode_bs=cfg.decode_bs)
    built = spec.build(model, model.config, ctx)           # ③ 构造
    _agree(built.widths)  # ④ 所有 TP rank 必须进入相同的执行路径
    _agree(built.graph_ownership)
    _agree(offered_entries(built))  # 示意：各 rank 对外提供的入口集合
    _agree(cfg.mtp_mode)
    # 载体③：挂到模型实例上，供 T9 / T12 取回
    inst = _Installed(built, spec, spec.prepare, NpuBinding(cfg))
    model.__dict__["_sgl_npu_mega"] = inst
    model.forward = _Dispatch(inst, model.forward).wrapped()
    # 不挂 prepare_before_cuda_graph_capture：该钩子在 NPU 不可达（_warmup 的 cuda gate）
    # T9 由 REPLACE alloc_memory_pool 触发，从 model.__dict__ 取回 built 后调 spec.prepare
```

**为什么必须先调 `_ORIGINAL_POST_LOAD`**：`NPUSRTPlatform.post_load_model` 现在是 `pass`，但这是**契约位置**——上游随时可能往里加 NPU 特有的权重后处理。跳过它会在升级后静默丢功能。

**三个载体在这里的交汇**：`config.current()`（②，T3 写的）→ `registry.spec_registered()`（①，T1 写的）→ `model.__dict__["_sgl_npu_mega"]`（③，本函数写的）。详见 §3.11。

**为什么不用 `prepare_before_cuda_graph_capture` / `prepare_megakernel()`（本轮实测修正）**：两者都在 `BaseRunner._warmup()` 里，而 `_warmup()` 的**第一行有效逻辑**是 `if mr.device != "cuda": return`——NPU 的 `mr.device` 是 `"npu"`，**整个函数直接返回**，两个钩子都不会被调用。所以 NPU 的 T9 必须换时点：**REPLACE `ModelRunner.alloc_memory_pool()`**，在其末尾（`_init_post_memory_pool_components()` 之后）从 `model.__dict__["_sgl_npu_mega"]` 取回 `built` 并调 `spec.prepare(built, PreparationView(mr))`。

### 3.6 `dispatch.py`：每步决策 + 回退

```python
class _Dispatch:
    def __init__(self, installed, original):
        self.inst = installed
        self.original = original

    def wrapped(self):
        @functools.wraps(self.original)
        def forward(input_ids, positions, forward_batch, *args, **kwargs):
            binding = self.inst.binding
            if not binding.ready:
                return self.original(input_ids, positions, forward_batch, *args, **kwargs)
            facts = binding.step_facts(input_ids, forward_batch)
            step = self.inst.built.plan(input_ids, facts, *args, **kwargs)
            if step is None:
                return self.original(input_ids, positions, forward_batch, *args, **kwargs)
            fbi = binding.prepare_step(forward_batch, step)
            view = binding.forward_view(fbi)
            return self.inst.built.forward(
                msgspec.structs.replace(step, view=view),
                self.original, input_ids, positions, fbi, *args, **kwargs,
            )
        return forward
```

**与 NV 的差别**：NV 的 `_Dispatch` 里有 `torch.cuda.is_current_stream_capturing()` 分支（因为 SGLang 录图）；NPU 主路线**没有这个分支**——MK 自己在 `built.forward` 内部决定是否建图。

**调度边界。** verified hidden、bonus 和接受数由宿主验收得出。后缀和整段入口由 worker 在不同调用点选择，已经开始写 draft KV 的调用不能再重走另一条路径。

### 3.7 `metadata.py`：D1–D11 转换

（逐字段规则与数据充分性见 §2.3(e)。）

**实现要点**：

| 要点 | 说明 |
|---|---|
| 无 D2H 同步 | 去掉 `_fill_block_tables` 的 `.max().item()`，改用 host 侧已知上界 |
| 两套 RoPE | `sin_cos_cache`（MLA，`repeat(1,2)` 展开）vs `index_cos_sin_cache`（indexer，原始 `[pos,64]`） |
| 层复用 | `index_k_buffer` 需处理「跳过层复用前一个物理 indexer 层」 |
| 引用而非拷贝 | D1/D8 直接引用 pool 的 tensor（零拷贝），只有 D4/D5/D6 需要形状转换 |

<a id="pool"></a>

### 3.8 `kv_pool.py`：pool 子类

#### 3.8.0 SGLang 持有 KV 存储，必要时通过子类补足 packed 布局

以下展开原稿中的 packed FP8 子类构造分支。原生 pool 满足布局要求时，工厂可直接返回该实例。两条建池路径都在 T9 进入 §3.8.1 的公共 resolver。

这是本节最容易被误读的地方，先给结论：

| 问题 | 答案 |
|---|---|
| 用 SGLang 的 KV pool 还是自己管理？ | **用 SGLang 的**。`NpuPackedFp8MlaPool` 继承 `sglang.srt.hardware_backend.npu.memory_pool_npu.NPUMLATokenToKVPool`，是它的**子类** |
| 显存由谁分配？ | **SGLang**。分配发生在 `NPUMLATokenToKVPool.__init__`（`super().__init__()` 内），L2 一行分配代码都没有 |
| 分页分配器谁建？ | **SGLang**。`_build_token_to_kv_pool_allocator()` 的 ascend 分支直接实例化 `NPUPagedTokenToKVPoolAllocator`（见 §1.3 I7），L2 不碰 |
| L2 到底改了什么？ | **只改两件事**：① 换类（`NPUMLATokenToKVPool` → `NpuPackedFp8MlaPool`）；② 在构造后加一组**硬校验**（`_validate_pool`，10 项断言）。**没有覆写任何读写方法** |
| 为什么必须子类化而不是自管？ | `RadixCache` / 前缀复用 / PD 分离 / HiCache / `req_to_token_pool` 的映射，全部依赖 `KVCache` 基类接口（`get_key_buffer` / `set_kv_buffer` / `get_index_k_buffer` 等）。自管等于重写这整条链路 |

> **对照 master plan §5.3 的结论**：托管（子类化）约 **300–500 行**，自管约 **2500–4000 行**，5–8 倍工作量差。本设计选托管。

**因此本节代码只有「换类 + 校验 + 构造参数推导」三块，没有任何内存管理逻辑。** 下面 `_build_ascend_mla_kv_pool` 里逐项传参，就是在 SGLang 既有的构造参数体系内实例化子类——`super().__init__()` 会把这些参数原样交给 in-tree 实现去分配。

> **定位（见 §3.8.7 / §3.8.8）：本设计的优选方案是「继承子类 + resolver + adapter（RSA）」。** 实测 in-tree 的 `_build_ascend_mla_kv_pool` 已经算好 packed FP8 所需的全部推导，`NPUMLATokenToKVPool` 也已经分配 656 字节行、index buffer 和 scale；fork 子类相对 in-tree 只多了一组 `_validate_pool` 断言。这说明子类的价值**不是今天必须改分配**，而是提供「布局所有权 + 构造期不变量 + 未来变更的唯一覆写点」。因此子类必须保持**薄**：`super().__init__` 分配、只覆写差异点；resolver 负责选，adapter 负责翻译与复核。若某部署锁死 in-tree 版本、单模型单布局，可降级为「无子类 + info + 算子断言」。

```python
class NpuPackedFp8MlaPool(NPUMLATokenToKVPool):
    """packed FP8 656-byte 行 + indexer buffer。"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._validate_pool()          # 保留 fork 的硬校验（10 项）

    def _validate_pool(self):
        assert self.kv_lora_rank == 512
        assert self.qk_rope_head_dim == 64
        assert self.index_head_dim == 128
        assert self.kv_cache_dim == get_dsa_fp8_packed_cache_dim(512, 64)
        assert self.k_store_dtype == torch.float8_e4m3fn
        assert self.dsa_kv_cache_store_fp8
        assert self.index_k_scale_buffer is not None
        ...

_ORIGINAL_BUILD_MLA = KVCacheConfigurator._build_ascend_mla_kv_pool

def _build_ascend_mla_kv_pool(self, *, max_total_num_tokens, is_dsa_model):
    """REPLACE KVCacheConfigurator._build_ascend_mla_kv_pool。

    ascend 分支不走 get_kv_pool_cls，只能在这一层替换（见 §1.3 I6）。
    参数必须与 in-tree 版本逐项一致，否则 drop-in 会丢功能。
    """
    # ① 先按 arch 分流：非本插件接管的 MLA 模型 → 原样返回 in-tree 结果。
    #    这是 REPLACE 的强制要求（见 §3.5 的三次校验 / §1.5 的「不能无条件接管」）。
    archs = getattr(self.model_config, "architectures", []) or []
    if not wants_custom_pool(self, archs):  # 公共判定：显式启用、角色、架构与请求布局均匹配
        return _ORIGINAL_BUILD_MLA(self, max_total_num_tokens=max_total_num_tokens,
                                   is_dsa_model=is_dsa_model)

    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    dcp_size = get_parallel().attn_dcp_size
    index_size = max_total_num_tokens if self.is_draft_worker \
        else max_total_num_tokens * dcp_size
    is_arch35 = is_npu_arch35()
    use_compact_indexer_layout = is_dsa_model and _should_elide_dsa_index_k(
        is_draft_worker=self.is_draft_worker
    )
    indexer_layer_ids = None
    if use_compact_indexer_layout:
        indexer_layer_ids = tuple(
            layer_id
            for layer_id in range(self.layer_info.start_layer, self.layer_info.end_layer)
            if not dsa_layer_skips_topk(self.model_config.hf_config, layer_id)
        )
    use_dsa_fp8_kv_cache_storage = (
        self.kv_cache_dtype == torch.float8_e4m3fn and is_arch35
    )
    return NpuPackedFp8MlaPool(
        max_total_num_tokens,
        page_size=get_schedule().page_size,
        dtype=self.kv_cache_dtype,
        kv_lora_rank=self.model_config.kv_lora_rank,
        qk_rope_head_dim=self.model_config.qk_rope_head_dim,
        index_head_dim=(self.model_config.index_head_dim if is_dsa_model else None),
        index_size=index_size,
        index_page_size=get_schedule().page_size,
        indexer_layer_ids=indexer_layer_ids,
        kv_cache_dim=(
            calculate_mla_kv_cache_dim(
                model_config=self.model_config, kv_cache_dtype=self.kv_cache_dtype
            )
            if use_dsa_fp8_kv_cache_storage
            else None
        ),
        is_draft_worker=self.is_draft_worker,
        layer_num=self.layer_info.num_effective_layers,
        device=self.device,
        enable_memory_saver=get_exec().features.enable_memory_saver,
        start_layer=self.layer_info.start_layer,
        end_layer=self.layer_info.end_layer,
        use_combined_kv_buffer=self.use_combined_kv_buffer,
        modelslim_cache_layout=self.modelslim_cache_layout,
    )
```

**三个必须原样复制的推导**（漏一个就丢功能；采用 §3.8.9 的「先调原工厂再换类」时由 in-tree 自动继承，不需要手写）：

| 推导 | 漏掉的后果 |
|---|---|
| `indexer_layer_ids`（`_should_elide_dsa_index_k` + `dsa_layer_skips_topk`） | 丢失「跳过层复用」优化，indexer 显存翻倍；也是 §2.3(e) D9 的前置条件 |
| `kv_cache_dim`（`calculate_mla_kv_cache_dim`，仅 arch35 + FP8） | packed 656-byte 行宽不对，`_validate_pool` 直接 assert |
| `index_size`（draft worker 不乘 `dcp_size`） | DCP 下 indexer 越界或浪费 |

> **更稳的做法**：REPLACE 实现里先 `pool = _ORIGINAL_BUILD(self, ...)` 拿到 in-tree 实例，再把它「改写」成子类（`pool.__class__ = NpuPackedFp8MlaPool`）——这样所有推导自动继承。但 `__class__` 赋值要求布局兼容，需在 P0 阶段验证（这是 §3.8.9 的 RSA 主线做法）。

**必须保留的 10 项硬校验**（来自 fork 的 `_validate_pool`，应原样搬进 spec 的 `model_disable_reasons`）：

```
kv_lora_rank == 512
qk_rope_head_dim == 64
index_head_dim == 128
kv_cache_dim == get_dsa_fp8_packed_cache_dim(kv_lora_rank, qk_rope_head_dim)
kr_cache_dim == 0
k_store_dtype == torch.float8_e4m3fn
pool.dtype == torch.float8_e4m3fn
dsa_kv_cache_store_fp8 == True
index_k_scale_buffer is not None
layer_num == num_hidden_layers
```

#### 3.8.1 从换类到运行时换池：公共 resolver 与布局 adapter

原稿的 `NPUMLATokenToKVPool → NpuPackedFp8MlaPool` 发生在**建池时**。具体含义是在 Ascend MLA 工厂里选择子类，由父类构造函数分配真实存储，子类补查 packed FP8 的形状、索引和 scale 布局。已有请求的 KV 字节不会因此转码或移动。**取 view 是另一个时点**：pool 就绪后，L2 从实际 pool 取得各层 tensor 的引用、stride 和物理层映射，再交给 MK。SGLang 保有 allocator、请求到 token/页的映射及回收权；MK 可在授权写槽直接写入。[Ascend 建池工厂](../migration_worktrees/sglang/python/sglang/srt/mem_cache/kv_cache_configurator.py) · [现有 packed handoff](../migration_worktrees/sglang/python/sglang/srt/hardware_backend/npu/megakernel/glm52_packed_handoff.py)

**建议采用「薄子类 + 公共 resolver + 每种物理布局一个 adapter」（RSA）。** 子类固定分配落点与构造期不变量（分配仍由 `super().__init__` 完成）；resolver 按 `layout_id` 唯一选择；adapter 做零拷贝视图翻译与 T9 复核。若某部署锁死 in-tree 版本且单模型单布局，可降级为「不换类 + adapter」。这样换 dtype、换布局都有明确的落点。

| 情况 | 如何选择或切换 | 对图及请求的处理 |
|---|---|---|
| 初次 prepare | resolver 从真实对象读 pool 类/能力、attention 类型、role、设备、逻辑及物理 dtype、page size、packing、stride、indexer/scale；唯一匹配后调用 adapter.validate / bind | 记录持久 tensor 地址、容量和绑定代次；各 TP rank 协商布局能力，地址只在本 rank 校验 |
| 同类不同布局，例如声明 FP8 但物理行宽不同 | 由 adapter 查 512 字节 latent、128 字节 BF16 RoPE、16 字节 scale，共 656 字节，以及物理 indexer 层映射。仅凭类名或 dtype 不足以选择 | **T8 无匹配 = spec 未声明 → 不接管，正常走原生**；**T8 多重匹配 = 声明歧义 → 启动失败**；**T9 实测与声明不一致 = 契约违约 → 默认启动失败**（仅显式开启的可用性策略才回退原生，且必须告警打点） |
| 新增 BF16 MLA 或 GQA | 注册对应的布局 adapter，并确认 L3 有支持该布局的模型实现 | 跨 dtype 的存量数据由宿主迁移、转换或排空重建；对相同字节换 view 无法完成数值转换 |
| 每轮只换请求、页号或写槽 | 复用原 adapter 和 pool 地址，原位刷新 metadata | 保持 session，按事件保护仍在使用的缓冲 |
| 在线换 pool 对象、容量或底层地址 | 提议按 runner 递增 pool 代次；阻止新调用进入旧代次，排空未完成事件，再绑定新 pool | 失效所有引用旧地址的 session、图输出和预热记录。PD 两端重新核对传输布局；在途请求完成迁移或排空后才切流 |

L2 每步给 MK 的 `ForwardBatchInfo` 对应原稿 D1–D11：长期引用 K 缓冲、适用时的 V 缓冲、RoPE 表和 indexer/scale 缓冲；每轮填逻辑页表、物理写槽、KV 有效长度、query 长度、mask、token 数，并传入与已绑定 pool 一致的块数。页大小 128 的单位是 token/页；表宽 128 的单位是页号槽/请求。verify 的 mask 和逐行位置来自本轮验证输入，不能用普通 decode 的“一行一个 token”规则生成。

以一个模型配置从 packed FP8 改为 BF16 为例：启动时按新配置分配并读取实际布局，resolver 选择对应 adapter；若 L3 仅提供 FP8 kernel，即使 BF16 pool 合法也不能接管。服务中只换请求页号时仍是同一 pool 代次，只更新 block_tables。只有底层存储、布局或容量变化才走排空、重新绑定和图失效流程。前面的子类实现展示需要保留兼容工厂时的做法。

#### 3.8.2 三个待决问题：把「选择机制」和「实现机制」拆开

3.8.0 回答的是「谁来分配、L2 改多少」，3.8.1 回答的是「什么时候选、怎么换」。但还有三个问题没有落到可执行的契约上：

| # | 问题 | 表面问法 | 真正要定的是 |
|---|---|---|---|
| Q1 | resolver/adapter 能不能改成 dispatch？ | 「用一张表分派」是不是更统一 | **选择机制**（谁被选中）与**实现机制**（选中后怎么分配/怎么读写）是两件事，不能互相替代 |
| Q2 | 适配的 target 到底是什么，怎么知道？ | 运行时看 pool 类名？看 dtype？ | 需要一份**可声明、可匹配、可验收的布局标识**；spec 必须补标记 |
| Q3 | 转换后的 pool 信息/pool 类放哪里给 forward 用？ | 在 model 上加 attr？ | 需要一个**与 pool 代次同生命周期**的载体；model attr 只是查找根，不是数据本体 |

**本节定位（先说明，避免误读）：** 下面讨论的 `KVLayoutInfo` / `layout_id` / resolver / T9 断言，**本质上都是多版本、跨组件兼容与变更管理的设计，不是原理上必需的抽象**。原理上只需要「pool 分配 → 算子知道布局 → 不支持就失败」三件事，一个 info 结构加算子侧断言即可满足。只有当你需要跟随 in-tree 升级、支持多模型/多 SoC、支持多消费者、或需要「不支持时回退原生」时，才值得把这些拆成显式接缝。如果部署上锁死 in-tree 版本、单模型单布局、严格失败，完全可以塌缩成单类方案。

先给结论，后面逐项展开：

| 问题 | 结论 |
|---|---|
| Q1 | **选择可以 dispatch 化，实现不能 dispatch 化。** 建池是一次性的「选类 + 构造」，必须返回一个满足 `KVCache` 接口的实例；把它做成每步 dispatch 既无收益也不可行。推荐把「布局注册表 + 唯一匹配」做成一个独立 dispatch，与 forward 的 `_Dispatch` 共用注册思想、分开运行入口 |
| Q2 | target 不是类名，而是 **`layout_id`**。由三方事实求交集：**请求事实**（dtype/page_size/role）、**声明事实**（`spec.kv_layouts`）、**实测事实**（pool 的真实行宽/层映射）。三者必须唯一匹配；仅凭类名或 dtype 不足以选择（3.8.1 已给出反例） |
| Q3 | **不新增 model attr。** pool 自己产出类型化布局信息（SGLang 已有 `get_device_pool_infos()` / `MLABufferInfo`），L2 在 T9 把它连同 adapter、视图、代次一起存进 `installed.binding`；T12 的 `_Dispatch` 闭包已经持有 `inst`，直接读 `binding.kv`。L3 只拿 tensor 和标量，不拿 pool 对象 |

#### 3.8.3 候选方案全集

把「选谁」和「怎么实现」两个维度组合，得到下面 7 个候选。A–D 是「选谁」的不同答案，E–G 是实现层的不同答案；实际落地通常是「一个选择方案 + 一个实现方案」的组合。

| 方案 | 选择机制 | 实现机制 | 一句话 |
|---|---|---|---|
| **A** 纯 resolver/adapter | T9 探测真实 pool，adapter 校验并取 view | 不改类、不改分配，直接用 in-tree pool | 最省事，前提是 in-tree 构造参数已能表达目标布局 |
| **B** 纯 REPLACE + 子类（3.8.0 现状） | REPLACE 工厂，按 arch 分流 | 子类继承 in-tree pool，`super().__init__` 分配 | 控制力最强，但要把工厂推导和构造参数长期镜像一遍 |
| **C** spec 声明 + resolver + adapter | spec 声明支持的 `layout_id`，T8 用请求事实唯一匹配 | 命中 in-tree 布局 → 原工厂；adapter 只做校验/取视图 | 声明式、可测试；RSA 的**选择层 + 契约层** |
| **D** spec 声明 + resolver + 子类 adapter | 同 C | `SUBCLASS`（默认）先调原工厂再换成薄子类；`IN_TREE` 是降级 | **推荐主线的实现层**：子类只承担差异与构造期断言 |
| **E** 独立 `KVExtensionInfo` + 原生 pool | 不选择，info 只描述 | 原生 pool 产出 info，消费者读 info | 适合做**契约层**，不能单独解决「分配不同」 |
| **F** 代理/包装 pool（组合） | 同 A | `KvPoolProxy(KVCache)` 持原生 pool，转发方法 | 看似解耦，实际要转发全部 `KVCache` 方法，且破坏 `isinstance` |
| **G** 全局布局 dispatch 表 | 全局 `layout_id → adapter/factory` | 同所选实现 | 只是 A–D 的注册形式，不是独立方案 |

#### 3.8.4 Q1：dispatch 与 resolver/adapter 是什么关系

**这个问题有两种读法，答案不同：**

- 读法一：「把 adapter 的选择做成一张按 `layout_id` 注册的分派表」→ **可以，而且推荐**。这就是 §3.8.5 的 `KvLayoutRegistry`，它替代的是散落的 `if arch == ...` / `if dtype == ...`。
- 读法二：「复用 forward 的 `_Dispatch` 来做 pool 选择」→ **不行**。两者时点、对象、失败语义都不同；`_Dispatch` 是每步可回退的 forward 包装，pool 选择是一次性的构造决策。

**先消除一个歧义。** 本文里有两个都叫 dispatch 的东西，它们不在同一时点、不操作同一类对象：

| 维度 | forward 的 `_Dispatch`（§3.6） | pool 的布局 dispatch（本节） |
|---|---|---|
| 时点 | T12，每个 decode/verify step | T8 建池一次；T9 绑定一次 |
| 输入 | `ForwardBatch` + host facts | 请求配置 + spec 声明 + 真实 pool 签名 |
| 输出 | `Step` 或 `None`（可回退到原生 forward） | 一个 `KVCache` 实例 / 一个 adapter |
| 频次 | 每步 | 每进程、每 runner、每次换池 |
| 失败语义 | 本步回退原生 | 启动期拒绝，或走原生 pool |
| 能否「每步重选」 | 能 | **不能**：显存已经按某个布局分配，换布局必须排空重建 |

因此：

1. **选择机制可以 dispatch 化。** 把「按 `layout_id` 找 adapter / 找 pool 工厂」做成 `KvLayoutRegistry.resolve(facts)`，本质就是策略模式的 dispatch。它与 `_REGISTRY`（§3.4）可以共用「只存字符串、命中才 import」的原则，但**键不同**：`_REGISTRY` 的键是 `(arch, model_type)`，布局表的键是 `(layout_id)`，匹配条件是 `KvLayoutDecl.matches(facts)`。
2. **实现机制不能 dispatch 化。** 无论怎么分派，最终都要落到「调用哪个构造函数」和「返回哪个类的实例」。`KVCache` 是抽象基类，`RadixCache`、allocator、PD、HiCache 都按它的接口调用；一个返回 `dict`/info 的 dispatch 无法满足这些调用点。子类/原生类不是 dispatch 的替代品，而是 dispatch 的**落点**。
3. **不要把建池塞进 forward 的 `_Dispatch`。** 建池发生在 `alloc_memory_pool` 之前，此时没有 `ForwardBatch`，也没有「本步可回退」的语义；而且 pool 是长期对象，不能每步重建（§3.11.2 已把「T9 重新构造 built」列为反例）。

推荐形态：**一个注册表、两个消费入口**。

```python
# plugins/kv_layout.py —— 选择机制（dispatch）
class KvLayoutRegistry:
    def __init__(self): self._by_id: dict[str, KvLayoutDecl] = {}

    def register(self, decl: KvLayoutDecl) -> None:
        if decl.layout_id in self._by_id:
            raise ValueError(f"duplicate kv layout {decl.layout_id!r}")
        if decl.allocation is KvAllocation.SUBCLASS and not decl.pool_factory:
            raise ValueError(f"{decl.layout_id}: SUBCLASS requires pool_factory")
        self._by_id[decl.layout_id] = decl

    def resolve(self, facts: "RequestedKvFacts") -> KvLayoutDecl | None:
        hits = [d for d in self._by_id.values() if d.matches_request(facts)]
        if len(hits) > 1:
            # 多重匹配是声明错误，必须启动失败；不能静默取第一个
            raise ValueError(
                f"kv layout declarations are ambiguous, got "
                f"{[d.layout_id for d in hits]} for {facts}"
            )
        return hits[0] if hits else None    # None = 本插件不接管，走原生
```

```python
# T8：选择 → 构造（一次性）
decl = KV_LAYOUTS.resolve(requested_facts(self))
pool = construct_for(decl, self, max_total_num_tokens)   # IN_TREE 或 SUBCLASS 在这里分叉

# T9：绑定 → 校验（一次性）
adapter = decl.adapter_cls()
info = adapter.describe(pool)          # 读真实 pool，产出类型化布局信息
adapter.validate(info, decl)           # 声明 vs 实测，不一致就拒绝
binding.attach_kv(adapter, info, pool, generation=...)

# T12：每步（已有 _Dispatch，不新增 dispatch）
fbi = binding.prepare_step(forward_batch, step)   # 内部读 binding.kv
```

#### 3.8.5 Q2：target 怎么确定 —— spec 要补的标记

**target 不是「哪个类」，而是「哪个布局」。** 类只是布局的一种实现。把 target 定义成 `layout_id` 后，问题变成「如何让三方事实唯一确定一个 `layout_id`」。

三方事实：

| 事实 | 何时可得 | 内容 | 来源 |
|---|---|---|---|
| **请求事实** `RequestedKvFacts` | T3/T8 | attention 类型（mla/mha/dsa）、逻辑 dtype、page size、role（target/draft）、TP/DCP、是否 combined buffer | `ServerArgs` / `ModelConfig` / `KVCacheConfigurator.self` |
| **声明事实** `KvLayoutDecl` | T1 注册、T4 可读 | 该模型**声称支持**哪些布局、每个布局的分配方式与 adapter | `NpuMegakernelSpec.kv_layouts`（**新增**） |
| **实测事实** `ObservedKvFacts` | T9 | 真实 pool 的行宽、层数、indexer 层映射、scale 是否存在、stride、device | `pool.get_device_pool_infos()` 或 adapter 直接读 tensor |

**spec 必须补的标记。** 现有 `Feature.PACKED_FP8_DSA` 只是「支持 packed FP8 DSA」的粗粒度开关，回答不了「656 字节还是别的行宽」「indexer 层怎么映射」「用 in-tree 还是子类」。建议新增：

```python
class KvAllocation(enum.Enum):
    IN_TREE = "in_tree"       # 原生构造参数即可表达
    SUBCLASS = "subclass"     # 需要专用子类改变分配/校验
    EXTERNAL = "external"     # 预留：自管（本设计不选）

class KvLayoutDecl(msgspec.Struct, frozen=True):
    layout_id: str                       # 稳定标识，如 "mla_packed_fp8_656"
    attention: str                       # "mla" | "mha" | "dsa"
    dtypes: frozenset[str]               # 逻辑 dtype
    page_sizes: frozenset[int]
    roles: frozenset[str]                # {"target"} / {"draft"} / 两者
    row_bytes: int | None = None         # 656 等；None 表示不约束
    indexer: bool = False
    combined_buffer: bool | None = None
    allocation: KvAllocation = KvAllocation.SUBCLASS   # RSA 主线；IN_TREE 是降级
    pool_factory: str | None = None      # "module:attr"，仅 SUBCLASS 需要
    adapter: str = "sgl_npu_mega.plugins.kv_adapters:MLAAdapter"
    requires_features: frozenset[Feature] = frozenset()

class NpuMegakernelSpec(msgspec.Struct, frozen=True):
    ...
    kv_layouts: Mapping[str, KvLayoutDecl] = {}   # 新增；空表示不接管 KV 选择
```

**为什么标记放 spec，而不是 hf_config 或模型代码：**

| 候选位置 | 问题 |
|---|---|
| `hf_config` | 属于模型作者的上游契约，插件不应往里塞私有字段；且同一 `hf_config` 在不同 SoC/后端下布局不同 |
| 模型类常量（如 `model.KV_LAYOUT`） | 要改模型代码；多模型/多实现时分散；且模型实例在 T3 还拿不到 |
| `ServerArgs` 自定义字段 | `msgspec.Struct` 字段类创建时收集，运行期加不了（§3.11.2 已列为「做不到」） |
| **`NpuMegakernelSpec`** | 插件自己的契约类型；T1 就能注册，T4 能读，T8 能匹配；天然支持多模型、多 SoC、多 layout |

**匹配算法（两阶段，缺一不可）：**

```python
# T8：只用请求事实选声明；此时还没有真实 pool
def matches_request(self, f: RequestedKvFacts) -> bool:
    return (
        self.attention == f.attention
        and f.logical_dtype in self.dtypes
        and f.page_size in self.page_sizes
        and f.role in self.roles
        and (self.combined_buffer is None or self.combined_buffer == f.combined_buffer)
    )

# T9：用实测事实复核声明；不一致说明 in-tree 行为漂移或配置被旁路
def matches_observed(self, o: ObservedKvFacts) -> bool:
    return (
        (self.row_bytes is None or self.row_bytes == o.row_bytes)
        and self.indexer == o.has_indexer
        and o.pool_class in self.allowed_pool_classes
    )
```

**spec 能拦什么、拦不住什么：**

| 能在 T3/T4 拦住 | 拦不住，必须留到 T9 |
|---|---|
| 模型/架构/SoC 是否在支持列表 | in-tree `create_buffer` 实际分配出的行宽/stride |
| 请求的 dtype / page_size / role 是否被声明 | ascend 分支是否被上游改动或参数被旁路 |
| 是否启用 MK、是否要求 packed FP8 | indexer 层映射、scale buffer 是否真的创建 |
| 多声明歧义 | 声明与实际分配是否一致（升级漂移） |

因此 T9 的检查**不是第二次「支持性判断」**，而是**「声明是否兑现」的契约断言**。默认策略应是启动失败；「回退原生」只在明确选择「可用性优先」时开启，并且必须告警 + 打点，不能静默。

**四种结果的处理：**

| 结果 | 语义 | 处理 |
|---|---|---|
| 恰好 1 个声明且 T9 实测一致 | 支持且兑现 | 接管；记录 `layout_id` 到 binding，供 T12 和调试使用 |
| 0 个声明（T8） | **不支持**（spec 未声明） | 不接管，正常走原生 pool。这是**分流**，不是 fallback |
| ≥2 个声明（T8） | 声明歧义 | 启动失败；不允许「先到先得」或静默取第一个 |
| T8 命中但 T9 实测不一致 | **契约违约**（声明与实测不符） | 默认启动失败，列出 `decl` 与 `observed` 的差异；仅显式 lenient 策略才回退原生并告警 |

**跨 rank 一致性。** `layout_id` 必须参与 §3.9 的 `_agree`：各 TP rank 选出的 `layout_id` 不一致时，说明各 rank 的模型配置或 SoC 探测不一致，必须在建池前失败，而不是各自按不同布局跑。

#### 3.8.6 Q3：转换后的 pool 信息放哪里

候选载体与评估：

| 载体 | 能否放 pool 信息 | 生命周期 | 多 runner / target+draft | 评价 |
|---|---|---|---|---|
| `model.__dict__["_sgl_npu_mega"]` | 能，但它是**查找根**，不是数据本体 | 随模型实例 | ✅ 每模型一份 | 已有载体③；不建议再往里塞第二套 pool 字段，避免 `_Installed` 膨胀 |
| **`installed.binding`（推荐）** | ✅ `binding.kv = KvBinding(adapter, info, pool, generation, views)` | 随 runner 的 pool 代次；换池时整体替换 | ✅ 每 runner 一份 | `_Dispatch` 闭包已持有 `inst`，T12 零额外传参；代次/ready 与现有 `binding` 语义一致 |
| pool 自身（`pool.get_device_pool_infos()` / `pool.kv_layout_info()`） | ✅ 类型化描述 | 随 pool | ✅ | SGLang 原生模式，HiCache/PD 等宿主消费者也能用；但 L3 不应直接读 pool |
| 全局 dict / `current_platform` | ✅ | 进程级 | ❌ 键冲突、模型无法释放 | §3.11.2 已否决 |
| 内联进 `ForwardBatchInfo` | 只能放每步字段 | 单步 | ✅ | 持久视图/地址不应每步复制；只适合 block_tables 等易变字段 |

**推荐三层分工：**

```text
pool（SGLang 所有）
  └─ get_device_pool_infos() → MLABufferInfo / MHABufferInfo（类型化、由真实 tensor 派生）
        │  T9 adapter.describe(pool)
        ▼
binding.kv（L2 所有，随 pool 代次）
  └─ KvBinding(layout_id, adapter, info, pool_ref, generation, ready, views)
        │  T12 _Dispatch 读 binding.kv
        ▼
ForwardBatchInfo / NpuForwardView（L3 消费）
  └─ 只含 tensor 引用、stride、层映射、标量；不含 pool 对象、不含 SGLang 类型
```

**为什么不在 model 上加一个新 attr：**

1. **作用域不对。** pool 是 runner 级对象，model 是模型级对象；PP/PD/多 runner 下二者不是一一对应。`binding` 本来就是按 runner 建的（§3.11.1 载体③）。
2. **已有查找根。** T9 通过 `installed(self.model)` 已经能从 model 找到 `binding`；再加 `model._kv_info` 只是多一条需要同步的路径。
3. **代次语义。** 换池时 `binding.attach_kv(..., generation=n+1)` 一次性替换，旧引用随 `ready=False` 失效；散落在 model attr 上的字段容易漏改。
4. **T8 拿不到稳定 runner 状态。** 虽然 `KVCacheConfigurator` 有 `self.model`，但此时 allocator/attn backend 尚未就绪，T9 才是绑定视图的正确时点（§2.3(d)）。

**L3 边界。** `built.bind_kv_view(view.kv)` 只接收 adapter 产出的视图（k/v/index/scale/RoPE 的 tensor 与 stride），不接收 `pool`、`allocator`、`req_to_token_pool`。这与 §3.11.1「L3 只接收已翻译的张量与标量」一致。

#### 3.8.7 为什么不单独做一个 `KVExtensionInfo` 来替代继承 + 换类

**先纠正一个前提：SGLang 已经有这类扩展信息类，而且 NPU MLA pool 已经实现了。**

| 现有类型 | 位置 | 用途 |
|---|---|---|
| `DevicePoolInfo` | `mem_cache/device_pool_info.py` | 宿主消费者的统一入口：`pool_name` + `layer_ids` + `buffer_info` |
| `MLABufferInfo` | 同上 | MLA 的持久行/原生分体缓冲、`packed_fp8`、`kv_cache_dim`、index 视图 |
| `MHABufferInfo` | 同上 | MHA 的 K/V 视图、scale、page envelope |
| `IndexKeyBufferInfo` | 同上 | indexer 的页布局与压缩比 |
| `DSV4PagedBufferInfo` | `mem_cache/deepseek_v4_buffer_info.py` | DSV4 的物理页描述 |

`KVCache.get_device_pool_infos()` 是统一 provider（默认 `NotImplementedError`），`MLATokenToKVPool` 已实现，NPU 子类覆写 `_mla_buffer_info()` 并填入 `packed_fp8=self.dsa_kv_cache_store_fp8`、`kv_cache_dim=self.kv_cache_dim + self.kr_cache_dim`、`index_k`/`index_scales` 等。也就是说，**「单独做个 info 类」不是没做，而是已经做了**；问题只是插件有没有用它。

那为什么还需要继承/换类？因为 info 和子类解决的是**不同职责**：

| 职责 | 能否由 info 类完成 | 说明 |
|---|---|---|
| **分配**：决定 656 字节行宽、indexer 独立容量、page padding、combined/split | ❌ | 必须在 `__init__` / `create_buffer` 内发生；info 是分配**之后**的描述，改不了已分配的字节 |
| **接口**：`get_key_buffer` / `set_kv_buffer` / `get_index_k_buffer` / `get_contiguous_buf_infos` / `get_device_pool_infos` | ❌ | `RadixCache`、allocator、PD、HiCache 按 `KVCache` 接口调用；info 不实现这些方法 |
| **类型身份**：`isinstance(pool, MLATokenToKVPool)` 等 | ❌ | 返回 info 或代理会破坏宿主分支；子类则天然保持 |
| **描述**：行宽、层映射、dtype、packed 标志、scale | ✅ | 这正是 `MLABufferInfo` 的职责 |
| **校验**：10 项硬断言 | ⚠️ 可做，但需要 info 由真实 tensor 派生 | 放在 adapter.validate 比放在子类 `_validate_pool` 更灵活 |

**关键实测：子类不是「为了改分配」才需要，但本设计仍优选子类。** in-tree 的 `KVCacheConfigurator._build_ascend_mla_kv_pool` 已经算好了 `index_size`、`indexer_layer_ids`、`use_dsa_fp8_kv_cache_storage`、`kv_cache_dim`（512 + 16 + 128 = 656），`NPUMLATokenToKVPool` 也已经在 `dsa_kv_cache_store_fp8` 分支里分配 packed 行、index buffer 和 `index_k_scale_buffer`；fork 的 `NpuPackedFp8MlaPool` 相对 in-tree 只多了 `_validate_pool` 的 10 项断言。

这说明：**如果只看「今天能不能跑」，可以不加子类。** 本设计仍把「继承子类 + resolver + adapter」作为优选方案，理由不是今天的 in-tree 分配不出来，而是下面四件事需要一个**固定的落点**：

| 子类的目的 | 解决什么问题 | 今天的兑现方式 |
|---|---|---|
| **布局所有权** | in-tree 工厂分支、构造参数或默认值被上游改动时，插件仍能固定自己需要的布局；分配仍由 `super().__init__` 完成 | 子类把构造参数和 `create_buffer` 的差异收在自己手里，不依赖工厂分支的当前行为 |
| **构造期不变量** | packed FP8 的 10 项约束必须在 allocator/图/服务启动前失败，而不是第一次 forward 才发现 | `__init__` 末尾 `_validate_pool()`；adapter 在 T9 再复核一次 |
| **变更的唯一落点** | 未来布局变化（对齐、stride、PD 导出、buffer 创建）不应散落到工厂、metadata、多个算子里 | 只覆写 `create_buffer` / 构造参数；resolver 和 adapter 的接口不变 |
| **选择与实现分离** | 多模型/多 SoC/多布局时，需要一个稳定的「选谁」和「怎么翻译」的接口 | resolver 按 `layout_id` 选子类；adapter 按 `layout_id` 选视图和算子变体 |

**子类必须保持「薄」，否则就退化成 3.8.0 的镜像工厂：**

1. **分配归 `super().__init__`**：子类不出现 `torch.zeros`，不碰 allocator、页映射、回收。
2. **只覆写差异点**：`create_buffer` / 构造参数 / 校验；禁止复制 `index_size`、`kv_cache_dim`、`indexer_layer_ids` 的推导。
3. **构造参数逐项对齐 in-tree**：用契约测试锁签名；优先「先调原工厂再换类」或「super 委托」，而不是重写一份工厂。
4. **校验可以双层**：子类做构造期断言，adapter 在 T9 用真实 tensor 复核；二者不冲突，前者早、后者准。
5. **新增布局 = 注册一条 decl + 一个薄子类（可选）+ 一个 adapter**：不改已有路径，旧 `layout_id` 继续可用。

**什么时候可以降级为「无子类」：** 锁死 in-tree 版本、单模型单布局、不需要版本化、严格失败即可。这时用 `KVLayoutInfo.from_pool()` + 算子断言就够。这是**优化路径，不是默认**；一旦需要跟随升级或多布局，子类的落点价值就会显现。

**为什么 info 不能替代子类，子类也不能替代 info：**

- 只有 info、没有子类：当 in-tree 分配不满足布局时，info 只能「如实描述错误布局」，无法纠正；adapter 只能拒绝接管。
- 只有子类、没有 info：消费者只能靠属性嗅探（`pool.kv_lora_rank` / `pool.dsa_kv_cache_store_fp8` / `pool.indexer_layer_ids`），字段改名即断；跨版本、跨消费者（HiCache/PD/MK）各写一套判断，必然漂移。
- **正确关系：子类负责「把字节分配对」，info 负责「把分配结果说清楚」，adapter 负责「把声明与实测对上」。** 三者是流水线，不是替代关系。

**info 必须由 pool 从真实 tensor 派生，不能手写常量。** 否则会出现「info 说 656、pool 实际 640」的静默不一致。`MLABufferInfo` 的 `page_bytes`/`kv_cache_dim` 应从 `buffer.shape`/`nbytes` 计算，或至少由 pool 在构造末尾填；adapter 在 T9 用实测值复核声明。

#### 3.8.8 方案对比与推荐

评估维度：① 分配期控制力；② `KVCache` 接口兼容；③ 多模型/多 runner 正确性；④ 上游侵入与升级稳定性；⑤ 工作量；⑥ 可回退性；⑦ 可测试性。

| 方案 | ① 分配 | ② 接口 | ③ 多实例 | ④ 升级稳定 | ⑤ 工作量 | ⑥ 回退 | ⑦ 可测 | 结论 |
|---|---|---|---|---|---|---|---|---|
| A 纯 resolver/adapter | 低（只读） | ✅ | ✅ | ✅ 最好 | 低 | ✅ 原生 | ✅ | **降级路径**：锁死 in-tree 版本、单模型单布局时可用 |
| B 纯 REPLACE + 子类（镜像工厂） | ✅ 高 | ✅ | ✅ | ❌ 工厂/参数漂移 | 中高 | ⚠️ 需保留原方法 | ✅ | 不推荐；RSA 的子类不是 B（见下） |
| C spec + resolver + adapter | 低 | ✅ | ✅ | ✅ | 中 | ✅ | ✅ | **选择层 + 契约层**，RSA 的组成部分 |
| D spec + resolver + 子类 | ✅ 高 | ✅ | ✅ | ⚠️ 子类面积可控 | 中 | ✅ | ✅ | **推荐主线的实现层**（薄子类） |
| E 独立 info + 原生 pool | 低 | ✅（pool 仍是原生） | ✅ | ✅ | 低 | ✅ | ✅ | **契约层必选**，可独立也可与 D 组合 |
| F 代理/包装 pool | 中 | ⚠️ 需转发全部方法 | ✅ | ❌ 新方法漏转发 | 高 | ⚠️ | ✅ | 不推荐 |
| G 全局 dispatch 表 | 取决于实现 | 取决于实现 | ⚠️ 全局键冲突 | 中 | 低 | ✅ | ✅ | 只作为 C/D 的注册形式 |

**推荐方案：继承子类 + resolver + adapter（RSA）。**

**目的：** 把「KV 布局」当成插件自己拥有、可版本化的能力，而不是 in-tree 工厂当前行为的副产品。子类提供**固定的分配落点**，resolver 提供**唯一的选择**，adapter 提供**稳定的翻译与复核**。

**解决什么问题：**

| 问题 | 由谁解决 | 具体做法 |
|---|---|---|
| in-tree 工厂分支/参数/默认值变化导致布局漂移 | **子类** | 固定构造参数与 `create_buffer`；`super().__init__` 仍负责分配 |
| packed FP8 的 10 项约束要到第一次 forward 才暴露 | **子类 + adapter** | 子类 `__init__` 末尾断言（早）；adapter 在 T9 用真实 tensor 复核（准） |
| 多模型/多 SoC/多布局的选择散落成 `if arch/dtype` | **resolver** | spec 声明 `kv_layouts`，T8 按请求事实唯一匹配 `layout_id` |
| 物理布局 → 算子视图的转换重复、易漂移 | **adapter** | 统一 `describe` / `bind`，零拷贝 view/stride/slice |
| 新增布局要改已有路径 | **三者配合** | 注册新 `decl` + 薄子类 + adapter；旧 `layout_id` 路径不动 |
| 升级/回退没有版本边界 | **resolver + layout_id** | `layout_id` 即版本号；旧布局保留，可灰度/回退 |

**三条边界（防止 RSA 退化成 B 或自管）：**

1. **子类只负责「分配对 + 构造期不变量」**：不出现 `torch.zeros`，不碰 allocator、页映射、回收；分配仍由 `super().__init__` 完成。
2. **resolver 只负责「选哪个 `layout_id`」**：不做构造、不做视图、不碰 tensor。
3. **adapter 只负责「描述/翻译/复核/选算子变体」**：不做物理重排、不拷贝；只允许 view/stride/slice。

**与 B 的区别：** B 是「复制整个工厂推导 + 子类」，RSA 是「`super` 委托 + 只覆写差异点 + resolver 选 + adapter 翻译」。B 的问题不是用了子类，而是**把 in-tree 的推导镜像了一遍**。

**降级路径（不是默认）：** 锁死 in-tree 版本、单模型单布局、不需要版本化时，可把子类退化为 `IN_TREE`（原工厂 + adapter），甚至把 adapter 折叠进 `KVLayoutInfo`。这是部署优化，不是设计主线。

**不选 F**：代理要转发全部 `KVCache` 方法，且 `isinstance` 失效；收益不抵成本。**不选「model 上加 attr」**：用 `binding.kv`，理由见 §3.8.6。

**决策树：**

```mermaid
flowchart TB
    A["T8: 收集 RequestedKvFacts"] --> B["spec.kv_layouts 唯一匹配"]
    B -->|"0 个"| C["不支持（spec 未声明）<br/>不接管，正常走原生"]
    B -->|">1 个"| D["启动失败：声明歧义"]
    B -->|"1 个"| E{"decl.allocation"}
    E -->|"SUBCLASS（默认）"| G["薄子类：super 分配<br/>+ 只覆写差异 + 构造期断言"]
    E -->|"IN_TREE（降级）"| F["调用原 Ascend 工厂<br/>（参数由 in-tree 推导）"]
    F --> H["T9: adapter.describe(pool)"]
    G --> H
    H --> I{"decl.matches_observed?"}
    I -->|"否"| J["契约违约：默认启动失败<br/>仅显式 lenient 才回退原生 + 告警"]
    I -->|"是"| K["binding.attach_kv(adapter, info, pool, gen)"]
    K --> L["T12: _Dispatch 读 binding.kv<br/>构造 ForwardBatchInfo"]
```

**分阶段落地：**

| 阶段 | 做什么 | 验收 |
|---|---|---|
| P0 | **薄子类 + adapter（单布局）**：REPLACE 工厂返回薄子类（`super` 分配 + 10 项构造期断言）；T9 adapter 用 `get_device_pool_infos()` 复核并绑定 | GLM-5.2 packed FP8 数值 parity；10 项断言在子类与 adapter 两层都通过；子类内零 `torch.zeros` |
| P1 | **加 `spec.kv_layouts` 与 `KvLayoutRegistry`**：把 P0 的隐式判断显式化为 `layout_id` | 0/1/多匹配三种路径各有单测；`layout_id` 参与 `_agree` |
| P2 | **多布局/版本化**：新增 `SUBCLASS`/`IN_TREE` 声明与对应 adapter；旧 `layout_id` 路径不动 | 新增布局不改已有子类/adapter；升级时只需复核 `create_buffer` 签名 |
| P3 | 在线换池：`pool_generation` + 排空 + 图失效 | 换池前后在途请求不串代次；旧 session 全部失效 |

#### 3.8.9 推荐实现骨架

```python
# plugins/kv_layout.py —— 声明 + 选择（RSA）
class KvLayoutDecl(msgspec.Struct, frozen=True):
    layout_id: str
    attention: str
    dtypes: frozenset[str]
    page_sizes: frozenset[int]
    roles: frozenset[str]
    row_bytes: int | None = None
    indexer: bool = False
    combined_buffer: bool | None = None
    allocation: KvAllocation = KvAllocation.SUBCLASS   # 主线；IN_TREE 是降级
    pool_factory: str | None = None
    adapter: str = "sgl_npu_mega.plugins.kv_adapters:MLAAdapter"
    requires_features: frozenset[Feature] = frozenset()

KV_LAYOUTS = KvLayoutRegistry()

def requested_facts(cfg) -> RequestedKvFacts:
    return RequestedKvFacts(
        attention="mla" if cfg.use_mla_backend else "mha",
        logical_dtype=str(cfg.kv_cache_dtype),
        page_size=cfg.pool_page_size,
        role="draft" if cfg.is_draft_worker else "target",
        combined_buffer=cfg.use_combined_kv_buffer,
    )
```

```python
# plugins/kv_pool.py —— 薄子类：分配归 super，子类只加差异与断言
class NpuMlaPool(NPUMLATokenToKVPool):
    """RSA 的默认实现：不复制工厂推导，不自己分配。

    子类只做三件事：
      1) 固定本插件需要的构造参数（由调用方传入）；
      2) 覆写真正变化的 create_buffer（若没有变化就不覆写）；
      3) 构造末尾做布局不变量断言。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)   # ← 656 字节行/index/scale 仍由 in-tree 分配
        self._validate_pool()               # ← 构造期失败，早于 allocator/图/服务

    def _validate_pool(self) -> None:
        assert self.kv_lora_rank == 512
        assert self.qk_rope_head_dim == 64
        assert self.index_head_dim == 128
        assert self.kv_cache_dim == get_dsa_fp8_packed_cache_dim(512, 64)
        assert self.store_dtype == torch.float8_e4m3fn
        assert self.dsa_kv_cache_store_fp8
        assert self.index_k_scale_buffer is not None
        # 注意：这里不再复制 index_size / indexer_layer_ids / kv_cache_dim 的推导；
        # 它们由 in-tree 工厂算出后作为参数传入，避免与上游镜像。
```

```python
# plugins/kv_pool.py —— T8：选择 + 构造
_ORIGINAL_BUILD_MLA = KVCacheConfigurator._build_ascend_mla_kv_pool

def _build_ascend_mla_kv_pool(self, *, max_total_num_tokens, is_dsa_model):
    facts = requested_facts(self)
    decl = KV_LAYOUTS.resolve(facts)          # 歧义会 raise；None 表示不接管
    if decl is None:
        return _ORIGINAL_BUILD_MLA(
            self, max_total_num_tokens=max_total_num_tokens, is_dsa_model=is_dsa_model
        )

    if decl.allocation is KvAllocation.SUBCLASS:
        # 主线：先跑原工厂拿到正确推导与分配，再换成薄子类。
        # 这样既不复制 index_size/kv_cache_dim 推导，又让子类只承担差异与断言。
        pool = _ORIGINAL_BUILD_MLA(
            self, max_total_num_tokens=max_total_num_tokens, is_dsa_model=is_dsa_model
        )
        pool.__class__ = pkgutil.resolve_name(decl.pool_factory)   # P0 需验证布局兼容
        pool._validate_pool()
    else:
        # 降级：in-tree 已完全满足，不换类
        pool = _ORIGINAL_BUILD_MLA(
            self, max_total_num_tokens=max_total_num_tokens, is_dsa_model=is_dsa_model
        )

    # T8 只记录选择结果；绑定留到 T9（allocator/backend 就绪）。
    # 挂在 pool 上而不是 configurator 上：T9 的 self 是 ModelRunner，
    # 只有 token_to_kv_pool 能把 T8 的选择带到 T9。
    pool._sgl_npu_mega_decl = decl
    return pool
```

> **为什么用「先原工厂再换类」而不是「直接实例化子类」**：直接实例化要求子类把 `index_size`、`indexer_layer_ids`、`kv_cache_dim` 等推导逐项复制一遍，正是 B 的漂移来源。先调原工厂可以自动继承这些推导；`__class__` 赋值要求子类不新增 `__slots__`、不改变实例布局、不在 `__init__` 里新增必需属性（换类不会执行子类 `__init__`），需在 P0 用真实 pool 验证。若验证不通过，退化为「子类 `__init__` 接收原工厂算好的参数」，仍不复制推导。

```python
# plugins/kv_adapters.py —— T9：描述 + 校验 + 绑定（E）
class MLAAdapter:
    def describe(self, pool) -> MLABufferInfo:
        # 复用 SGLang 已有 provider；不要手写常量
        (info,) = pool.get_device_pool_infos()
        return info.buffer_info

    def validate(self, info: MLABufferInfo, decl: KvLayoutDecl) -> None:
        native = info.native_buffers() if info.native_buffers else None
        observed = ObservedKvFacts(
            row_bytes=info.kv_cache_dim * info.dtype.itemsize,
            has_indexer=bool(native and native.index_k is not None),
            pool_class=type(info).__name__,
        )
        if not decl.matches_observed(observed):
            raise ValueError(f"kv layout {decl.layout_id}: {decl} != {observed}")

    def bind(self, info: MLABufferInfo) -> "KvViews":
        native = info.native_buffers() if info.native_buffers else None
        return KvViews(
            k=info.buffers if native is None else native.k,
            v=None if native is None else native.v,
            index_k=None if native is None else native.index_k,
            index_scale=None if native is None else native.index_scales,
            layer_indices=info.layer_indices,
            page_size=info.page_size,
            row_bytes=info.kv_cache_dim * info.dtype.itemsize,
        )
```

```python
# plugins/binding.py —— 载体：binding.kv（不是 model attr）
class KvBinding(msgspec.Struct):
    layout_id: str
    adapter: Any
    info: Any
    pool: Any                 # 仅 L2 持有；不交给 L3
    generation: int
    views: "KvViews"
    ready: bool = False

def _alloc_memory_pool(self, *args, **kwargs):
    result = _ORIGINAL_ALLOC(self, *args, **kwargs)
    inst = installed(self.model)
    pool = self.token_to_kv_pool
    decl = getattr(pool, "_sgl_npu_mega_decl", None)   # T8 写在 pool 上
    if inst is not None and decl is not None:
        adapter = pkgutil.resolve_name(decl.adapter)()
        info = adapter.describe(pool)
        adapter.validate(info, decl)
        inst.binding.attach_kv(
            KvBinding(decl.layout_id, adapter, info, self.token_to_kv_pool,
                      generation=inst.binding.next_generation(), views=adapter.bind(info))
        )
        if inst.prepare is not None:
            inst.prepare(inst.built, inst.binding.model_view())
        inst.binding.publish_ready_if_complete()
    return result
```

```python
# T12：_Dispatch 不新增参数，直接读 binding.kv
def prepare_step(self, forward_batch, step):
    kv = self.kv                      # KvBinding
    return build_forward_batch_info(forward_batch, kv.views, step)
```

**换池时的失效顺序**（与 §3.8.1 表一致）：

1. `binding.kv.ready = False`，阻止新调用进入旧代次；
2. 排空在途事件/图输出，撤销引用旧地址的 session；
3. `binding.attach_kv(... generation+1)`；
4. 重新 `prepare` + 预热；PD 两端重新核对传输布局；
5. 全部成功后才 `ready = True`。

#### 3.8.10 本节验收清单

| # | 检查项 | 通过标准 |
|---|---|---|
| 1 | `spec.kv_layouts` 覆盖所有接管模型 | 每个接管的 `(arch, model_type, soc)` 至少一个声明；无声明时明确走原生 |
| 2 | 唯一匹配 | 0/1/多匹配三路径均有单测；多匹配必须启动失败，不允许隐式优先 |
| 3 | 声明 vs 实测 | T9 用 `get_device_pool_infos()` 复核；不一致默认启动失败并打印 `layout_id` + 差异；仅显式 lenient 才回退原生 + 告警 |
| 4 | 子类保持薄 | 子类内零 `torch.zeros`；`SUBCLASS` 分支先调 `_ORIGINAL_BUILD_*` 再换类（或接收原工厂参数）；禁止复制 `index_size`/`kv_cache_dim` 推导 |
| 5 | 不新增 model attr | pool 信息只进 `binding.kv`；`model.__dict__` 仍只有 `_sgl_npu_mega` |
| 6 | L3 边界 | `built.bind_kv_view` 的入参不含 pool/allocator/req_to_token_pool |
| 7 | 跨 rank | `layout_id` 参与 `_agree`；不一致在建池前失败 |
| 8 | 换池 | 旧代次 `ready=False` 后无新调用进入；旧 session/图输出全部失效 |
| 9 | 升级回归 | in-tree 工厂或 `MLABufferInfo` 字段改名时，契约测试（AST）能报出 |
| 10 | 数值 | packed FP8 与 BF16 两条路径各有 parity；断言失败信息包含实测行宽与期望行宽 |

### 3.9 `dist.py` / `debug.py`

| 模块 | 内容 | 对应 GAP |
|---|---|---|
| `dist.py` | `init_shmem(rank, world_size)` 惰性初始化（进程级去重）；`_agree(value)` 跨 rank 一致性（`all_gather_object` + 比较） | C1 / C3 |
| `debug.py` | `TensorDumper`（逐层 dump）；`Numerics` 分路径 bounds；覆盖率报告接入 `summary()` | A1 / A2 / A3 |

### 3.10 L2 内部时序

| L1 时点 | L2 入口 | L2 内部动作 |
|---|---|---|
| T1 | `plugin.register()` | ① 遍历 `SPECS` 调 `registry.register()`（只存字符串）；② `HookRegistry.register` 补平台空方法；③ `register_resolution_hook` 注册参数 wrapper |
| T2 | `apply_hooks()` | L1 应用 hook，L2 的 REPLACE 方法被装上 |
| T3 | `_defaults(server_args, previous)` | `previous()` 先跑 → 改默认值 → `spec.config_disable_reasons` → 非空则 raise |
| T4 | `_post_load_model(self, model)` | `_ORIGINAL_POST_LOAD` → `spec_registered` 分流 → `find_spec` → `_requirement_reasons` → `_model_disable_reasons` → `spec.build` → `_agree` → 装 `_Dispatch` → 存 `model.__dict__["_sgl_npu_mega"]`（供 T9 取回；不在此挂钩子） |
| T8 | `_build_ascend_mla_kv_pool(self, *, max_total_num_tokens, is_dsa_model)`（MLA）<br/>`_build_ascend_mha_kv_pool(self, *, max_total_num_tokens)`（GQA） | `KvLayoutRegistry.resolve(请求事实)` 唯一匹配 `layout_id`；`SUBCLASS`（默认）先调原工厂再换成薄子类，`IN_TREE`（降级）直接复用原工厂；把 `decl` 挂到返回的 pool 上（§3.8.5） |
| T9 | `_alloc_memory_pool(self, ...)`（REPLACE `ModelRunner.alloc_memory_pool`） | 取回 built 与 `pool._sgl_npu_mega_decl` → `adapter.describe/validate`（读 `get_device_pool_infos()`）→ `binding.attach_kv(...)` 绑视图 + SHMEM（§3.8.6） |
| T12 | installed.binding → built.plan / built.forward | 轻量 facts 匹配后构造完整 ForwardBatchInfo，再进入 MK |
| T11 | **I19** 复用 `BaseRunner.warmup()`（target/draft 各自独立）或惰性入口 | 直接复用 SGLang 已选 bs 集合，L4 建 session（§5.6） |

<a id="ownership"></a>

### 3.11 L2 插桩点之间的数据记录与传递

#### 3.11.1 从进程配置到请求凭证：按所有权读图

下图以**存储位置**命名节点。箭头上的文字分别标明是传参数、写实例属性、取 tensor 引用，还是跨进程传值。带 `_sgl_npu_mega` 和 `pool_generation` 的名称为建议接口。

```mermaid
flowchart LR
    G["每进程模块全局 registry<br/>架构与 spec 路径"]
    C["本 runner 的配置快照<br/>TP、角色、模式、形状"]
    F["install 的局部参数<br/>model、spec、BuildContext"]
    I["model._sgl_npu_mega<br/>installed、built、binding、original"]
    P["ModelRunner 实例属性<br/>token_to_kv_pool、req_to_token_pool"]
    V["binding 实例属性<br/>kv_view、pool_generation、ready"]
    B["单次函数参数<br/>ForwardBatch、positions、select_index"]
    T["本次 Step 和 ForwardBatchInfo<br/>引用固定地址的 staging"]
    S["MK runner 实例与设备资源<br/>session、固定输入、图输出"]
    E["宿主本请求的 next_draft_input<br/>候选、首步 hidden、round"]
    D["另一服务的请求和本地 pool"]
    G -->|查路径| F
    C -->|传配置| F
    F -->|写模型属性| I
    P -->|prepare 传入 pool| V
    V -->|挂在 installed.binding| I
    I -->|dispatch 闭包取 binding| T
    B -->|读本轮数据| T
    T -->|填 staging 并传参数| S
    S -->|事件完成后持有或复制输出| E
    E -->|PD 首轮经传输协议传 seed 和状态| D
```

| 位置 / 寿命 | 写入者 → 读取者 | 保存内容与释放条件 |
|---|---|---|
| L2 模块全局，每个 OS 进程各一份 | register → install | 架构/角色到工厂路径、只读能力定义。原稿的模块级 `_CONFIG` 可供单引擎进程启动过渡；将有效配置冻结在 runner 后，运行中按实例取值 |
| target 或 draft **模型实例** | install → pool-ready 回调、forward 包装器 | `model.__dict__["_sgl_npu_mega"]` 保存 installed；`model.forward` 闭包引用该实例的 built、binding 和 original。target 就绪不能将 draft 标记为就绪 |
| L1 runner 与 L2 binding，各自长期持有 | allocator 建池 → prepare 绑定 → dispatch | runner 拥有真实 pool/allocator；binding 持视图、代次、ready、稳定 staging 的引用。pool 重建时作废。用 `binding.ready` 取代原稿进程级 `_PREPARED` |
| 单次调用的参数与局部变量 | worker → dispatch → L3 | input_ids、positions、ForwardBatch、select_index、逐步 metadata。Python 包装对象可重建；已捕获图绑定的设备地址要稳定 |
| L3/L4 执行对象与设备内存 | 模型 runner → session → 本轮消费者 | 每个图条目关联其持久输入、输出和完成事件。首步和后续各步有独立可写 metadata；图输出是借用缓冲 |
| L1 请求/轮次 | 验收与 draft worker → 下一轮 worker | 原有 EagleDraftInput/FutureMap 继续承载 relay；整段模式增加整链及消费凭证。先取得可安全持有的输出，再发布一次；EOS、取消或请求槽复用使旧凭证失效 |
| P/D 进程间 | P 端 sender → D 端 receiver | 经协议传输 KV 内容和请求元数据。D 侧恢复自己的请求、地址及槽位。P 端的 tensor 指针、binding 和 session 只在本进程有效 |

原稿示例把 `ModelRunner` 存入 `built._mr`。建议将需要读取宿主对象的代码收在 L2 binding；L3 只接收已翻译的张量与标量。这能同时维持四层边界和多 runner 的正确性。[候选消费凭证](../migration_worktrees/sglang/python/sglang/srt/kernel_plugins/npu/fused_mtp.py) · [现有 step/result 字段](../migration_worktrees/sglang/python/sglang/kernels/plugin_kernels/npu/spec.py)

#### 3.11.2 为什么不用其它方案

| 备选 | 为什么不用 |
|---|---|
| 全局可变字典存 `built` | 多模型 / 多 worker 场景下键冲突；且 `built` 生命周期应与模型绑定，模型卸载时字典会泄漏 |
| 把 `built` 挂到 `current_platform` 上 | 平台是进程级单例，挂模型对象会导致模型无法释放 |
| 让 T9 重新构造 `built` | 权重零拷贝 + 图缓存都在 `built` 里，重建代价极高且会丢图 |
| T3 的信息塞进 `ServerArgs` 自定义字段 | `ServerArgs` 是 `msgspec.Struct`，字段类创建时收集，运行期加不了（§7.4 已列为「做不到」） |

#### 3.11.3 关键代码

```python
# plugins/config.py —— 载体②
@dataclass(frozen=True)
class _MegakernelConfig:
    enabled: bool = False
    decode_bs: tuple[int, ...] = ()          # 从 cuda_graph_config.decode.bs 快照
    kv_cache_dtype: str = ""
    scheduling_mode: str = "static"
    mtp_mode: str | None = None              # 未设置时走旧配置解析
    reject_reasons: tuple[str, ...] = ()     # T3 校验结果

_CONFIG: _MegakernelConfig = _MegakernelConfig()

def snapshot_from_server_args(server_args) -> None:
    """T3 调用：把 server_args 里后续时点还需要的信息固化下来。"""
    global _CONFIG
    _CONFIG = _MegakernelConfig(
        enabled=server_args.model_execution_backend == "megakernel",
        decode_bs=tuple(server_args.cuda_graph_config.decode.bs or ()),
        kv_cache_dtype=server_args.kv_cache_dtype,
        scheduling_mode=getattr(server_args, "megakernel_scheduling_mode", "static"),
        mtp_mode=resolve_mtp_mode(server_args),
        reject_reasons=tuple(_gather_reasons(...)),
    )

def current() -> _MegakernelConfig:
    """启动期间取快照；T12 读本模型的 installed.binding.cfg。"""
    return _CONFIG
```

```python
# plugins/binding.py —— 载体③
class _Installed(msgspec.Struct, frozen=True):
    built: BuiltMegakernel
    spec: NpuMegakernelSpec
    prepare: Optional[Callable[[BuiltMegakernel, PreparationView], None]]

    binding: NpuBinding   # L2 持有配置、视图、代次和 ready

def install(model, spec, cfg):
    # 上下文构造与 TP 检查见 §3.5。
    built = spec.build(model, model.config, ctx)
    inst = _Installed(built, spec, spec.prepare, NpuBinding(cfg))
    model.__dict__["_sgl_npu_mega"] = inst
    model.forward = _Dispatch(inst, model.forward).wrapped()

def installed(model) -> Optional[_Installed]:
    return model.__dict__.get("_sgl_npu_mega")
```

```python
# plugins/binding.py —— T9 的替代时点：REPLACE alloc_memory_pool
_ORIGINAL_ALLOC = ModelRunner.alloc_memory_pool

def _alloc_memory_pool(self, *args, **kwargs):
    result = _ORIGINAL_ALLOC(self, *args, **kwargs)
    inst = installed(self.model)
    if inst is not None:
        inst.binding.attach_pool(PreparationView(self))
        if inst.prepare is not None:
            inst.prepare(inst.built, inst.binding.model_view())
        inst.binding.publish_ready_if_complete()
    return result
```

```python
# L2 在这一步持有宿主对象。model_view() 只交给 L3 张量和布局。
def prepare(built, view):
    built.bind_kv_view(view.kv)
    built.bind_shmem(view.shmem)
```

#### 3.11.4 数据流校验表

| 从 → 到 | 需要的数据 | 载体 | 是否够用 |
|---|---|---|---|
| T1 → T4 | spec 的模块路径 | ① `_REGISTRY` | ✅ 只存字符串，T4 才 import |
| T3 → T4 | 是否启用 MK / 拒绝原因 | ② `_CONFIG` | ✅ |
| T3 → T11（预热） | `decode_bs` bucket | ② `_CONFIG` → T4 传给 `built` → L3 读 | ✅ |
| T3 → T8 | `kv_cache_dtype` | ② `_CONFIG`（也经 `self.kv_cache_dtype` 可得） | ✅ 双重来源，以 `self` 为准 |
| T4 → T9 | `built` / `spec.prepare` | ③ `model.__dict__` | ✅ |
| T4 → T12 | `built` / `original` | ③ + 闭包 | ✅ |
| T8 → T9 | pool **实例** + `layout_id` / `KvLayoutDecl` | L1 的 `mr.token_to_kv_pool`；decl 挂在 pool 上 | ✅ T9 能拿到 `mr`；T8 的 `self` 是 configurator，T9 的 `self` 是 runner，只有 pool 能跨这两个对象 |
| T9 → T12 | KV 视图与通信资源 | installed.binding 持有宿主侧引用；L3 保存所需的张量视图或句柄 | 检查每个实例的绑定代次 |
| T9 → T12 | 类型化布局信息（`MLABufferInfo`） | `binding.kv.info`；**不放进 model attr** | ✅ 与 pool 代次同步替换 |
| T12 → T12 | 每步 `ForwardBatchInfo` | ④ 临时对象 | ✅ 无状态 |

**进程级配置只用于启动过渡。** 不同 engine、P/D 角色和 target/draft runner 的可变状态各自持有；一个实例完成 prepare 不会改变其他实例的 ready。

---

从 T3 到 T4 的代码示例展示单引擎进程。多引擎共进程时由宿主把配置与 runner 配对并传给 install；发布后从 installed.binding 取实例配置。不要依赖后一个引擎覆盖模块全局状态来隔离已安装的模型。

<a id="model"></a>

## 4. L3：megakernel 模型层

到 L3 时，框架已确定角色和执行阶段。模型接收准备好的张量，执行 target 单步、后缀递推或整段计算。先看已有 MK 入口，再看适配层需要追加什么；§4.6 把这些接口逐项对应到 worker 调用点。

### 4.1 定位

**L3 是「模型 forward / capture 实现」层**，在单包里占三个目录：`models/`（模型本体）、`layers/`（层算子）、`operators/`（单算子）。

**与 L2 的关系不是「直接调用」**，而是**按 L2 的接口契约做适配**：

```mermaid
flowchart LR
    subgraph L2["L2 契约（plugins/ 定义）"]
        A1["BuiltMegakernel<br/>widths / plan<br/>forward / summary"]
        A2["ForwardBatchInfo<br/>（11 字段）"]
        A3["BuildContext<br/>widths / tokens_per_request<br/>deadline / binding"]
        A4["PreparationView"]
    end

    subgraph L3M["L3 models/"]
        B1["glm5_2/spec.py<br/>SPEC.build → _Glm52Built"]
        B2["_Glm52Built.plan()"]
        B3["_Glm52Built.forward()"]
        B4["glm5_2/model.py<br/>Glm52MegaKernel"]
        B5["glm5_2/graph.py<br/>build_graph_for"]
        B6["glm5_2/prewarm.py<br/>Glm52PrewarmSpec<br/>（4 回调；P4 目标形态）"]
    end

    subgraph L3LO["L3 layers/ + operators/"]
        C1["layers/attention/mla.py"]
        C2["layers/moe/experts.py"]
        C3["operators/glm_specific/*.py"]
    end

    A1 -.->|"实现"| B1
    A2 -.->|"消费"| B3
    A3 -.->|"消费"| B1
    A4 -.->|"消费"| B4
    B1 --> B2
    B1 --> B3
    B2 --> B4
    B3 --> B4
    B4 --> B5
    B4 --> B6
    B4 -->|"调用"| C1
    B4 --> C2
    B4 --> C3
```

**四层适配关系（L2 契约 / L2 适配器 / L3 模型 / L3 层与算子）**：

| 层 | 角色 | 位置 | import 约束 |
|---|---|---|---|
| L2 契约 | 定义「插件要提供什么」 | `plugins/spec.py` 的 `BuiltMegakernel` Protocol | — |
| L2 适配器 | 把 MK 原生接口桥接到 L2 契约 | `plugins/binding.py` 的 `install` / `_Installed` | 可 import 全部 |
| L3 模型 | MK 自己的模型实现 | `models/glm5_2/model.py` 的 `Glm52MegaKernel` | **零 `import sglang`、零 `import sgl_npu_mega.plugins`** |
| L3 层/算子 | 可外挂的层与单算子 | `layers/` / `operators/` | 只依赖 `torch` + `mega_runtime` + 本目录 |

**`_Glm52Built` 放哪**：放 **`models/glm5_2/spec.py`**（L3 目录内），但它 import `plugins/spec.py` 的 `NpuMegakernelSpec`。这打破了「L3 零 L2 import」——所以更准确的说法是：

> **`models/` 允许 import `plugins/spec.py`（只 import 契约类型，不 import `binding` / `registry` / `metadata` 等实现）**；`layers/` 与 `operators/` 则严格零 `sgl_npu_mega` 内部 import。

这条放宽是必要的：适配器天然要引用契约类型。用 AST 测试守住「只允许 `from sgl_npu_mega.plugins.spec import ...`」这一条白名单即可。

### 4.2 L3 现有接口（L2 适配器直接调用）

| 接口 | 新位置（单包内） | 现位置（megakernel 仓） | 签名 | L2 怎么用 |
|---|---|---|---|---|
| `Glm52MegaKernel.__init__` | `models/glm5_2/model.py` | `blockrt/models/glm_5_2/glm5_2.py` | `(model_args: ModelArgsGLM5, weight_dict=None, tp_size=1, tp_rank=0, ep_size=1, ep_rank=0)` | `build()` 里构造 |
| `Glm52MegaKernel.forward` | 同上 | 同上 | `(fbi, input_ids, positions, intermediate_tensors, inputs_embeds=None)` | `built.forward()` 里调 |
| `Glm52MegaKernel.build_graph_for` | `models/glm5_2/graph.py` | 同上 | `(fbi, input_ids, positions, ...) -> (graph, key)` | 不直接调（`forward` 的 miss path 会调） |
| `Glm52MegaKernel._maybe_lazy_prewarm` | `models/glm5_2/model.py` | 同上 | `(fbi, input_ids) -> None` | 不直接调（首个 forward 后自触发） |
| `Glm52MTPMegaKernel.forward_mtp_fused_extend` | 同上 | 同上 | 首步 M 行和 N−1 份后缀 metadata | 验收后由 `built.fused_draft` 适配 |
| `Glm52MTPMegaKernel.forward_mtp_sequence` | 同上 | 同上 | seed、hidden、步数及写槽 | 由 `built.draft_loop` 适配 PD 或同机后缀 |
| `Glm52GraphPrewarmer` | `models/glm5_2/prewarm.py` | `blockrt/models/glm_5_2/prewarm.py` | **当前验证用的参考实现，非目标形态**：P4 阶段被**删除**，替换为 `Glm52PrewarmSpec`（4 回调）+ L4 的 `PrewarmDriver`（见 §5.6） | 不直接调 |
| `ForwardBatchInfo` | `models/glm5_2/model_args.py` | `blockrt/models/glm_5_2/model_args.py` | dataclass，D1–D11 字段 | `metadata.py` 构造 |
| `ModelArgsGLM5` | 同上 | 同上 | dataclass，模型超参 | 从 `hf_config` 映射 |
| **层算子** | `layers/attention/mla.py` 等 | `blockrt/models/glm_5_2/glm5_2_layer.py` 等 | 见 §3.1.1 | 由 `model.py` 内部调，L2 不直接碰 |
| **单算子** | `operators/glm_specific/*.py` | `megakernel/ops/*_npu.py` | 见 §3.1.1 | 同上 |

### 4.3 L3 需要的改动点（按优先级）

| # | 改动 | 位置 | 为什么 | 工作量 | 必需? |
|---|---|---|---|---|---|
| **M1** | `ModelArgsGLM5` 增加 `from_hf_config(hf_config)` 类方法 | `models/glm5_2/model_args.py` | L2 不应手工映射 50 个字段 | ~40 行 | ✅ |
| **M2** | `ForwardBatchInfo` 增加 `graph_ownership` 字段 | 同上 | 让 MK 知道「图归自己」，影响 `_maybe_lazy_prewarm` 的触发 | ~5 行 | ✅ |
| **M3** | 模型提供 `plan(input_ids, facts)` | 模型 spec / built | 用 CPU 可得的模式与行数判定是否覆盖；命中后由 L2 构造 view | 取决于模型 | 推荐 |
| **M4** | `_maybe_lazy_prewarm` 接受外部 bucket 列表（而非只读 `MK_PREWARM_BATCH_SIZES`） | 同上 | L2 从 I1 拿到 `decode.bs`，需要注入 | ~20 行 | 可选 |
| **M5** | 分别声明后缀与整段模型入口 | NextN spec / 模型 adapter | 独立返回 seed、后缀或整链；由 worker 在正确时点消费 | 见 §4.6 | NextN 必需 |
| **M6** | ~~`GraphCache` 增加 `pin_all()`~~ **已废弃** | `cache/graph_cache.py`（**L4**） | 本方案不 pin；recapture 后的新图与普通图同权参与 TinyLFU-like 淘汰 | 0 | 不做 |
| **M7** | ~~`prewarm.py` 的 `sync_inputs` 增加「外部 staging 模式」~~ **被 §5.6 吸收** | `models/glm5_2/prewarm.py` | 改由 L4 `GraphCacheEngine.replay → Staging.sync` 处理 | 0 | 不做 |

首个 target 里程碑需要 M1–M2；NextN 阶段还需要 M5 及 §4.6 的 worker/relay 契约。M3、M4、M6、M7 可按可测收益分期落地。

> **注意 M7**：`sync_inputs` 的「外部 staging 模式」在 §5.6 下沉后由 L4 的 `GraphCacheEngine.replay → Staging.sync` 提供，L3 侧不再需要单独改——M7 可视为被 §5.6 吸收。

### 4.4 L3 不需要改的部分

| 能力 | 现状 | 为什么不用改 |
|---|---|---|
| 图构建 | `DAGCapture`（**L4**） | 与 SGLang 无关，原样复用 |
| 图缓存 | 方案 3：SGLang `_graphs` + L2 backend；方案 1：`GraphCache`（L4） | 见 §5.0；L3 不持缓存 |
| 地址绑定**骨架** | 方案 3：backend `capture_inputs`/`prepare_replay`；方案 1：`PrewarmDriver`（L4） | 见 §5.0/§5.6；L3 只留回调（方案 1） |
| 融合 kernel | `layers/` `operators/`（**L3**） | 只做目录搬迁 + 配置对象化（§3.1.1） |
| collective | `_hccl.py`（**L4**） | 同上 |
| KV 视图 | `kv_cache.py`（**L4**） | 同上（L2 只做 pool 子类） |

### 4.5 新增一个模型的实现清单（原第 4 章后半部分）

> 这是「模型 forward / capture 实现本身」，属于 L3，不属于注册机制。

| 步骤 | 层/目录 | 文件 | 工作量 | 必需 |
|---|---|---|---|---|
| 1 | **L3** `models/` | `models/<arch>/spec.py`：写 `SPEC` + `_XxxBuilt` 适配器（实现 `BuiltMegakernel`） | 200–300 行 | ✅ |
| 2 | **L3** `models/` | `models/<arch>/model.py` / `graph.py` / `model_args.py` / `prewarm.py` | 由模型复杂度定 | ✅ |
| 3 | **L3** `models/` | `models/<arch>/prewarm.py`：实现 `PrewarmSpec` 的 4 个回调（§5.6） | ~170 行 | ✅ |
| 4 | **L3** `layers/` `operators/` | 若需新层/新算子，加文件并注册到 `LAYERS` / `OPERATORS` | 视模型 | 视模型 |
| 5 | **L2** `plugins/` | `plugin.py` 的 `SPECS` 加一行 | 1 行 | ✅ |
| 6 | **L2** `plugins/` | 若 pool 布局不同：`kv_pool.py` 加子类 + REPLACE 对应构造方法（MLA 模型 → `_build_ascend_mla_kv_pool`；GQA 模型 → `_build_ascend_mha_kv_pool`，见附录 B.6） | 100–300 行 | 视模型 |
| 7 | **L2** `plugins/` | 若 metadata 语义不同：`metadata.py` 加分支 | 20–50 行 | 视模型 |
| 8 | **L2** `plugins/` | 契约测试：`test_contract.py` 加该模型的 `SGLANG_READS` | 10 行 | ✅ |

**不需要改**：`registry.py` / `binding.py` / `dispatch.py` / `dist.py` / `plugin.py` 的 `PLATFORM_HOOKS` 表 / L1 的任何代码 / **L4 的任何代码**。

**注意步骤 1–3 在 L3、5–8 在 L2**：新增模型的主要工作量在 L3（模型实现），L2 只加一行 `SPECS` 和可能的 metadata 分支。这印证了「L2 是薄适配层」的定位。

**关键**：`PLATFORM_HOOKS` 基本是**一次性**的（补平台空方法），与模型数量无关。新增模型通常只动 `SPECS` 表，不动 hook 表。

> **唯一例外**：首次接入**不同 attention 形态**的模型时，可能要补一条 pool 构造方法的 REPLACE——GLM-5.2（MLA）已注册 `_build_ascend_mla_kv_pool`；首个 GQA 模型需再注册 `_build_ascend_mha_kv_pool`（见 §3.2 注释与附录 B.6）。这条也是**一次性**的：之后所有 GQA 模型共用同一条 hook，由架构筛选后再按实际物理布局匹配。

> **完整示例见附录 B**：以虚构 `Qwen3_5MoeForCausalLM`（GQA + MoE，非 MLA / 非 DSA）为例，按上面 8 个步骤给出 python-like 伪代码，并附与 GLM-5.2 的差异对照表。正文只保留清单，示例整体放在附录。


<a id="nextn-api"></a>

### 4.6 GLM-5.2 NextN 的落点：从宿主 worker 到现有模型入口

借鉴 NV 的**按架构注册、构建后发布可选入口、由对应 worker 调用**。NV 宿主的 `EagleDraftExtendIO` 给出验收后的选中行和首步输出，`EagleDraftLoopIO` 有 seed、hidden、逐步写槽和候选输出，`EagleDraftRoundIO.from_served_extend` 区分本地 extend 与 PD 首轮。NV GLM TP8 的 `FusedDraft` 可接管单次 extend/decode 模型步骤，其 whole-loop factory 为 `None`。NPU 必须为整个后缀和整个 extend+后缀各提供明确 ABI。[NV EAGLE IO](sgl_nvidia_mega_glm52/sources/sglang/python/sglang/srt/kernel_plugins/nvidia/eagle_binding.py) · [NV GLM NextN](../sgl-nvidia-mega/sgl_nvidia_mega/glm5_3/draft_step.py)

| 所属层 / 文件 | 入口或改动 | 参数、结果与边界 |
|---|---|---|
| L1 SGLang `srt/speculative/eagle_worker_v2.py` | `draft_forward` 提供后缀入口；`_draft_extend_for_decode` 在验收后提供整段入口；`draft()` 消费已生成的整链 | 保留原生分支、KV 分配、验收、stop/EOS 与 overlap。一次调用前确定模式，已写 speculative KV 后的异常交由宿主清理 |
| L1 生命周期 / L2 binding | model post-load → install；pool-ready → prepare；`BaseRunner.warmup()` → 可选 prewarm（I19，target/draft 各自独立） | 两个模型分开建实例，启动期逐 rank 协商 ABI、模式与 sampler 能力；普通 plan 热路径只查已协商的信息 |
| L2 `plugins/plugin.py`、`spec.py`、`binding.py` | 分别登记 `GlmMoeDsaForCausalLM`、`GlmMoeDsaForCausalLMNextN`；按后端、架构、角色和 SoC 匹配 | 有版本的能力表区分 target、独立 extend、decode_loop、fused_extend、输出所有权与 sampler。旧 provider 只声明已有能力 |
| L2 `kv_pool.py`、`metadata.py` | `resolve_pool / bind / prepare_step`；初版可委托已有 `glm52_packed_handoff.py` | 返回长期视图和逐步元数据；避免为不命中的 prefill 构造页表。target/draft 的输入对象、地址与完成事件各自追踪 |
| L2/L3 target.run | DECODE 或 TARGET_VERIFY + prepared inputs → `Glm52MegaKernel.forward` | 返回原宿主消费的 logits，verify 另提供所需 target hidden |
| L2/L3 standalone draft_extend | 在原有 prefill/验收后位置保留独立 extend；可先委托宿主，再单独接 MK | 返回首候选、topk_p、对应 hidden 及所需的 indexer 状态，保持原 relay 形状 |
| L2/L3 draft_loop | seed、seed hidden、positions、N−1 个写槽及 metadata → `forward_mtp_sequence(phase="mtp_decode")` | MK 返回后缀；adapter/worker 负责在首列拼 seed，明确 positions 由一方推进。N=1 时直接消费 seed |
| L2/L3 fused_draft | M 行输入与 hidden、设备 select_index、N−1 份 metadata → `forward_mtp_fused_extend` | 返回整链和首步所选 hidden；worker 对下一轮发布一次 |
| L3/L4 图执行 | `glm5_2_mtp_graph.py`、BlockRT `runtime/tracer.py` 与 session | 复用已有图捕获和 run，公开输出按约定 retain。worker/plugin 适配自身不要求改写底层算子 |

本地兼容层已有 target 和整段工厂，构建时接收已初始化的 runtime。新的工作包括将权重 build 与 post-pool prepare 拆开、把 decode 后缀正式列入能力表，以及打通 PD 首轮和采样门控。接口名是设计，文件落点以目标宿主最终采用的目录为准。[本地 provider](../migration_worktrees/sgl-ascend-mega/sgl_ascend_mega/glm52.py) · [本地 EAGLE worker](../migration_worktrees/sglang/python/sglang/srt/speculative/eagle_worker_v2.py)

<a id="runtime"></a>

## 5. L4：mega runtime 层（跨框架复用）

L4 把捕获的算子序列编成 session。图命中时有两个独立问题：设备能否看到本轮新数据，下一次 replay 会不会覆盖宿主仍在消费的输出。§5.5.1 与 §5.6 分别沿在线执行和预热来解释。

### 5.0 方案选取：现行方案 3，以及 L4 GraphCache 不进入主路径

**已选取方案 3。** 插件 backend 挂在 SGLang 的 decode / draft graph runner 上。runner 继续持有 bucket、warmup 和 `_graphs`。L4 的 `GraphCache` / `GraphCacheEngine` / `PrewarmDriver` / `TinyLfuPolicy` / `Staging` 不进入这条路径。方案 1（关图，由 MK 自持 `ModelCache`）不是主路径。

同一个 `shape_key` 留两份产物，这是回退，不是第二套 L4 缓存：`_graphs[shape_key]` 是父类录下的整张 NPU graph，`_sessions[shape_key]` 是这次记录走访建成的 Session。同一次 forward 只重放一种。准入在捕获和重放时各判一次；重放时 greedy、embedding、proxy 或序列长度仍可能变化，变化后走 NPU graph。

> 方案 3 不使用 `megakernel-native` 的 `CaptureCompiler` / `capture_fixed`。那条路径录的是原生算子。早先把「`_graphs` 改成 `list[GraphUnit]`、`region_primitives`、按 region 预留分段多图」写成方案 3 的定义，那一版没有采用。

#### 5.0.1 已选取的挂载和产物

类是 `sgl_npu_mega/integration/graph_backend.py` 的 `MegaGraphBackend`，继承 `NPUCudaGraphBackend`。

- 安装：`ModelRunner.init_attention_backends` 调用 `install_megakernels`。`prepare` 要求 `cuda_graph_config.decode.backend == "full"`，不满足则拒绝安装并写出原因。
- 挂载：`plugin.register` 对 `resolve_decode_backend` 做 `HookRegistry.AROUND`。不改这个函数的源码，也不 REPLACE `post_load_model`，不用 `_Dispatch` 替换 `model.forward`。
- 捕获：`capture_one` 先调用父类，把 NPU graph 写入 `_graphs[shape_key]`。准入通过后再记录一次，Session 写入 `_sessions[shape_key]`。记录被拒绝或切成多段时不留 Session。
- 重放：target 的 `replay` 再次做准入。通过则 `Session.run`，否则重放这张 NPU graph。draft 由 runner 把 `ShapeKey` 传进 `execute_draft_graph`，按 `_sessions` 取 Session；没有这个键就回到逐步 NPU graph。

```python
class MegaGraphBackend(NPUCudaGraphBackend):
    uses_capture_batch = True

    def capture_one(self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None):
        if not self._admits_session(capture_inputs):
            super().capture_one(shape_key, forward_fn, capture_inputs, post_warmup_hook)
            return
        super().capture_one(
            shape_key,
            self._execute_without_session(forward_fn),
            capture_inputs,
            post_warmup_hook,
        )
        self._capture_session(shape_key, capture_inputs, forward_fn)

    def replay(self, shape_key, static_forward_batch, **kwargs):
        unit = self._sessions.get(shape_key)
        if unit is not None and self._admits_session(
            static_forward_batch, record=True, proxy=kwargs.get("pp_proxy_tensors")
        ):
            return self._replay_target(static_forward_batch, unit)
        return super().replay(shape_key, static_forward_batch, **kwargs)
```

父类 `capture_one` 仍把 NPU graph 放进 `_graphs`。`can_run` 仍看 `shape_key in self._graphs`。组图细节见 [blockrt_backend_改造与混图.md](blockrt_backend_改造与混图.md) §4 和 §11。

#### 5.0.1a 宿主侧已经有的 bucket 和 NPU graph

| 事实 | 代码位置 | 含义 |
|---|---|---|
| `BaseGraphBackend` 定义 `capture_session` / `capture_one` / `can_run` / `replay_session` / `replay` / `cleanup` | `srt/model_executor/runner_backend/base_graph_backend.py:28-117` | **外层 capture 循环与 bucket 在 runner，不在 backend**；backend 只负责「record/replay 一个 shape 的产物」 |
| NPU backend 在 `capture_one` 里 warmup 两次后录图，并写入 `self._graphs[shape_key]` / `self._outputs[shape_key]` | `hardware_backend/npu/graph_runner/npu_cudagraph_backend.py:426-466` | **缓存就是 `_graphs`**；`can_run` 只查 `shape_key in self._graphs`（`:468-469`），`replay` 直接取图执行（`:475+`） |
| runner 用 `get_batch_sizes_to_capture` 决定 bucket | `runner/base_cuda_graph_runner.py` / `base_runner.py:_widest_decode_rows` | bucket 决策已在 SGLang；MK 不需要第二套 bucket 分析 |
| `EagerRunner.__init__` 调 `self.warmup()` | `runner/eager_runner.py:142-143` | warmup 循环已在 SGLang；MK 不需要 `PrewarmDriver` 再跑一遍 |
| `capture_inputs` 用于保留「图记录了地址」的输入 owner | `base_graph_backend.py:53-55`、`capture_one(..., capture_inputs, post_warmup_hook)` | 地址绑定由 `capture_inputs` 和 `GraphUnit.update` 承担，不需要 L4 `Staging` |

上表是宿主已经提供的外壳。方案 3 在这层外壳上加 `_sessions`，不替换 `_graphs` 里的 NPU graph。

#### 5.0.2 方案 3 下 MK 仍需要的能力，以及它们应该放哪

| 能力 | 方案 3 放哪 | 为什么不是 L4 GraphCache |
|---|---|---|
| shape → NPU graph | 父类 `_graphs[shape_key]` | 回退用的原生图，生命周期跟 runner |
| shape → Session | `MegaGraphBackend._sessions[shape_key]` | 和上面同一 key、同一 backend，不是 L4 的第二套缓存 |
| bucket 选择 | SGLang `get_batch_sizes_to_capture` / `decode.bs` | 已有且与宿主调度对齐 |
| warmup 循环 | 父类 `capture_one` 的两次 warmup | 已有；再跑 `PrewarmDriver` 会重复建图 |
| 地址绑定 | `capture_inputs`，replay 前 `GraphUnit.update` | 不需要 L4 `Staging` |
| 重放选择 | `replay` 里再做一次准入；draft 用传入的 `ShapeKey` 查 `_sessions` | 同一次 forward 只跑 Session 或 NPU graph |
| 未建成 Session 的 shape | `_sessions` 没有这个键，重放 `_graphs` 里的 NPU graph | 不需要 L4 淘汰策略 |

Session 的键就是宿主的 `ShapeKey`。draft 的多张图各用自己的 `shape_key`，存在同一个 `_sessions` 里。这张表不另做 `(shape_key, extra_dims)`，也不做 L4 `GraphCacheEngine`。

#### 5.0.3 为什么主路径不应保留 L4 GraphCache（双账/双控风险）

| 风险 | 再加 L4 GraphCache | 已选取的方案 3 |
|---|---|---|
| 缓存 | `_graphs`、`_sessions` 之外再加一套整图缓存 | 同一 backend 里 NPU graph 与 Session 各一份，分别用于回退和命中 |
| bucket | 宿主 bucket 之外再做一套 prewarm bucket | 只有宿主 bucket |
| warmup | `capture_one` 的两次 warmup 之外再跑 `PrewarmDriver` | 只有宿主 warmup |
| 淘汰 | 宿主 cleanup 与 TinyLFU 各淘汰一次 | `MegaGraphBackend.cleanup` 先关掉 Session，再调用父类 |
| 地址绑定 | `capture_inputs` 之外再加 L4 `Staging` | `capture_inputs` 与 `GraphUnit.update` |
| 挂载 | 要求宿主关图，退回方案 1 | `HookRegistry.AROUND`，`decode.backend` 保持 `full` |

选取方案 3，是为了让 runner 继续持有 bucket 和原生图，插件只替换 backend。L4 GraphCache 再叠上去，就会和这套回退抢同一份 shape。模型源码里的 `ModelCache` 不参与这条 replay。

#### 5.0.4 方案 1 不再作为主路径或过渡阶段

方案 3 已经按上一节落地。方案 1（关图、由 MK 自持缓存）不再作为主路径，也不再作为方案 3 就绪前的过渡。下文的 `GraphCacheEngine` / TinyLFU / `PrewarmDriver` 不实施。模型源码里仍有 `ModelCache`，服务路径的重放不查它。

#### 5.0.5 对本文后续章节的约束

- **§5.1 起列出的 `GraphCache` / `GraphCacheEngine` / `PrewarmDriver` / TinyLFU 不实施。** 阅读时先看本节。
- 方案 3 使用 `DAGCapture`、`MegakernelRuntime` / `Session`、单张 `GraphUnit`，backend 是 `integration/graph_backend.py` 的 `MegaGraphBackend`。不使用 `CaptureCompiler` / `capture_fixed`。
- I19（warmup 通知）不在方案 3 上。预热就是父类 `capture_one` 里的两次 warmup。
- 实施顺序见 [接入实施计划](接入实施计划.md)，不在本文排期。

### 5.1 定位与边界

> **前置约束（见 §5.0）**：下面出现的 `GraphCache` / `GraphCacheEngine` / `PrewarmDriver` / TinyLFU **不实施**。方案 3 的多图字典是 `MegaGraphBackend._sessions`，键为宿主 `ShapeKey`。L4 实施的是 `DAGCapture`、`MegakernelRuntime`/`Session`，以及单张 `GraphUnit`（`replay` / `outputs` / `update`）。

**L4 是「与宿主框架无关、与模型无关」的运行时层**，包含：

1. **Python 侧的 runtime 封装**：`DAGCapture`、`MegakernelRuntime`、`opnode`、`dist`、`megakernel` 核心；**`GraphCache` / `GraphCacheEngine` / `PrewarmDriver` 仅方案 1 兜底**（方案 3 不需要，见 §5.0）
2. **C++ 侧的执行原语**：`Session`、launch plan、collective、tiling、内存规划

**交付形态**：独立的 `mega-runtime` pip 包（见 §3.1），不依赖 `sglang`、不依赖 `sgl_npu_mega`。

> **图缓存的归属（不在方案 3 上，见 §5.0）**：下面的 `GraphCache` / `GraphCacheEngine` 不实施。方案 3 的 NPU graph 在 `_graphs`，Session 在 `MegaGraphBackend._sessions`。
>
> - **`GraphCache`（低层）只存 entry**：「`GraphKey.hash()` → `CacheEntry`」的映射、TinyLFU-like 淘汰执行、evict 回调、stats；**不造 entry、不算 key、不分配 staging**。
> - **`GraphCacheEngine`（高层）是 entry 生命周期唯一所有者**：`get_or_build`（staging/capture/commit）、`replay`（sync/rebind/rebuild）、`evict/rebuild/clear/stats`。
> - L3 **只通过 Engine 使用**，不实现、不持有缓存，也不直接调用低层 `GraphCache`（低层仅调试/测试）。
> - **淘汰改为 TinyLFU-like，满即淘汰，不按 FIFO，不 pin**；总容量提前配置、运行期不扩容。
> - key 由 Adapter 的 `key()` 回调返回完整 `GraphKey(ns, values)`；L4 提供可继承的 `BaseGraphKey` 默认字段，引擎不写死字段。
> - C++ 侧虽有 `src/graph_cache.cpp`（`TilingCacheKey` 级别的 tiling 缓存），但那是**算子级**缓存，与 L4 Python 层的**整图级** `GraphCache` 是两层不同的东西（见 §5.5）。
> - 当前该能力散在 `blockrt/models/model_cache.py`（`ModelCache`），迁入 L4 后更名/定位为 `mega_runtime.cache.GraphCache`。
> - 详细契约见 [`graph-cache-prewarm-design.md`](graph-cache-prewarm-design.md)。

**目标**：换一个宿主框架（vLLM / 自研 serving）时，L4 一行不改即可复用。

```mermaid
flowchart TB
    subgraph L4["L4 mega runtime"]
        subgraph Py["Python 封装"]
            P1["DAGCapture<br/>捕获 OpNode 序列"]
            P2["MegakernelRuntime<br/>DAG → SessionDesc<br/>→ Session"]
            P3["GraphCache（低层）<br/>key → CacheEntry<br/>TinyLFU-like、不 pin"]
            P3a["GraphCacheEngine（高层）<br/>entry 生命周期唯一所有者<br/>get_or_build / replay"]
            P3b["PrewarmDriver<br/>预热骨架<br/>+ 地址绑定（下沉）"]
            P4["OpNode / KernelBundle<br/>算子描述"]
            P5["GlobalKernelCache<br/>Triton 二进制缓存"]
            P6["init_shmem<br/>collective_clear<br/>分布式原语"]
            P7["megakernel 核心<br/>_direct / _fixed<br/>_hccl / kv_cache"]
        end
        subgraph Cpp["C++ 执行原语"]
            C1["ascendmk_rt<br/>PYBIND11_MODULE"]
            C2["Session / SessionDesc<br/>建图 + 执行"]
            C3["launch_plan<br/>launch packet"]
            C4["graph / tiling / memory_planner"]
            C5["collective"]
        end
    end
    P1 --> P2
    P2 --> P4
    P2 --> P5
    P3b --> P3a
    P3a --> P3
    P3a --> P2
    P2 --> C1
    C1 --> C2
    C2 --> C3
    C2 --> C4
    C2 --> C5
    P6 --> C5
```

### 5.2 组成清单

> **方案 3 主路径只使用前 10 行（`DAGCapture` → `init_shmem`）；从 `GraphCache` 开始的行是方案 1 兜底，方案 3 不实现、不启用（见 §5.0）。**

| 模块 | 现路径 | 新位置（`mega_runtime/`） | 职责 | 行数 |
|---|---|---|---|---|
| `DAGCapture` | `blockrt/runtime/tracer.py` | `capture/tracer.py` | 捕获 `OpNode` 序列，`build()` 返回 `MegakernelRuntime` | 173 |
| `MegakernelRuntime` | `blockrt/runtime/__init__.py` | `session/runtime.py` | DAG → SessionDesc → `create_session` → `build` → `run` | 440 |
| `GlobalKernelCache` | `blockrt/runtime/compiler/cache.py` | `compiler/cache.py` | 两级缓存（内存 + `registry.json`） | 197 |
| `KernelCompiler` | `blockrt/runtime/compiler/compiler.py` | `compiler/compiler.py` | Triton ASTSource → `.npubin` | 111 |
| `static_tuning` | `blockrt/runtime/static_tuning.py` | `session/static_tuning.py` | 慢 rank 计时归约 | 43 |
| `runtime/utils` | `blockrt/runtime/utils.py` | `session/utils.py` | stream 获取 + 设备映射 | 41 |
| `OpNode` / `KernelBundle` | `blockrt/opnode/` | `capture/opnode/` | 算子描述 + 哈希 | 398 |
| `ops/registry` | `blockrt/ops/registry.py` | `capture/registry.py` | 捕获上下文 + layer_id | 55 |
| `init_shmem` / `collective_clear` | `blockrt/dist/` | `dist/` | SHMEM 引导 + collective 清理 | 213 |
| **`GraphCache`**（原 `ModelCache`，**仅方案 1**） | `blockrt/models/model_cache.py` | `cache/graph_cache.py` | **低层整图容器（L4）**：`key_hash → CacheEntry`、TinyLFU-like 淘汰执行 + evict callback；**不造 entry、不算 key、不分配 staging** | 299（容器部分） |
| **`GraphCacheEngine`**（**仅方案 1**） | 新增 | `cache/engine.py` | **entry 生命周期唯一所有者**：`get_or_build` / `replay` / `evict` / `rebuild` / `clear` / `stats`；预热薄委托 | ~250（新） |
| **`CacheEntry`**（**仅方案 1**） | 新增（替代 `PrewarmEntry` + 模型旁账） | `cache/entry.py` | 单账：`{key, graph, outputs, staging, persistent_refs, extra}` | ~40（新） |
| **`Staging`**（**仅方案 1**） | 新增（从模型侧上提） | `cache/staging.py` | 字段分类、snapshot/copy/verify、`SyncResult` | ~200（新） |
| **`EvictionPolicy` / `TinyLfuPolicy`**（**仅方案 1**） | 新增 | `cache/eviction.py` | 可插拔淘汰策略；默认 W-TinyLFU 风格（无 pin） | ~150（新） |
| **`GraphKey` / `BaseGraphKey`**（**仅方案 1**） | 替代 `GraphCacheKey` | `cache/key.py` | 引擎只见 `GraphKey(ns, values)`；`BaseGraphKey` 提供可继承默认字段 | ~80（新） |
| **`PrewarmDriver`**（原 `PrewarmManager`，**仅方案 1**） | `blockrt/models/glm_5_2/prewarm.py`（**下沉，见 §5.6**） | `cache/prewarm.py` | 预热骨架 + staging + 地址校验；**不 pin、不持有 keyed 状态** | ~280（新） |
| **`GraphCacheAdapter` ABC / `BaseGraphCacheAdapter`**（**仅方案 1**） | 新增 | `cache/base_adapter.py` | 契约 + 机制基类（key/hash 默认、Staging 默认、capture 外壳、PrewarmSpec 默认）；L3 复用 | ~120（新） |
| `megakernel` 核心 | `python/megakernel/` | `native/` | 独立的 native-capture 栈（见 §5.3 注） | ~40 个文件 |
| C++ | `blade/builder/{src,python}/` | `_C/` | Session / launch / tiling / collective | — |

### 5.3 可复用性实测

**结论：runtime 树零模型耦合。** 实测 grep 结果：

| 模块 | import `blockrt.models.*`? | 说明 |
|---|---|---|
| `runtime/__init__.py` | **No** | 有 GLM 专属逻辑（见下） |
| `runtime/tracer.py` | No | 干净 |
| `runtime/compiler/*` | No | 干净 |
| `runtime/static_tuning.py` / `utils.py` | No | 干净 |
| `models/model_cache.py`（→ `GraphCache`） | No | 通用；GLM 只在 docstring |
| `opnode/*` | No | 干净 |
| `ops/registry.py` | No | 干净 |
| `dist/*` | No | 干净 |

**需要 de-GLM 化的唯一文件**：`runtime/__init__.py`

| 位置 | GLM 专属逻辑 | 建议 |
|---|---|---|
| `independent_moe_tiles` 集合 | 硬编码的 op-name 集合 | 推到 `OpNode.attrs` 或 runtime policy hook |
| `moeExpertsPerTile` 字段 | MoE expert lane 逻辑 | 同上 |

**（仅方案 1）`GraphCache`（原 `ModelCache`）可以整体迁入 L4，且由 L4 Python 层全权实现与管理**：它只 import `torch` + stdlib，从不碰模型类型。`GraphCacheKey` 的字段是通用 transformer 维度，但 docstring 写着「derived from `ModelArgsGLM5`」——需要改文档 + 字段命名解耦。迁移后拆成「低层 `GraphCache`（容器）+ 高层 `GraphCacheEngine`（生命周期）」，key 类型改为 `GraphKey(ns, values)`，模型侧用 `BaseGraphKey` 子类扩展。

**两层缓存要分清**：

| 缓存 | 层 | 粒度 | 键 | 管理方 |
|---|---|---|---|---|
| **`GraphCache` + `GraphCacheEngine`** | **L4 Python** | **整图**（一个 `MegakernelRuntime` = 一个 shape 的完整 DAG） | `GraphKey`（batch/seq/num_blocks/mask + 模型静态维度；由 Adapter 回调产出） | **L4 Python 层**：TinyLFU-like、满即淘汰、不 pin |
| `src/graph_cache.cpp` | L4 C++ | **算子级**（tiling 结果） | `TilingCacheKey` | C++ runtime 内部 |

两者**不是同一层的东西**：`GraphCache` 决定「这个 shape 的图要不要重建」，C++ 的 graph cache 决定「这个算子的 tiling 参数能不能复用」。前者失效会重建整图（秒级），后者失效只重算 tiling（毫秒级）。

> **重要架构注记**：`blockrt.runtime` 和 `python/megakernel` 是**两条并行的 runtime**：
>
> - `blockrt.runtime`：`DAGCapture` → `SessionDesc` → C++ `Session`（AscendC / Triton via `ascendmk_rt`）
> - `python/megakernel`：FX / `DirectGraph` / `FixedGraph` native-capture（`native_torch_rt`）
>
> 两者**今天不共享代码**。L4 化时需要先决定：选一条，还是定义共同的 `Session` / `DAGCapture` / launch-plan 接口横跨两者。**主路线用 `blockrt.runtime`**（`Glm52MegaKernel` 走 `DAGCapture`）。

### 5.4 L4 的对外接口（L3 只依赖这些）

> **方案 3**：对 SGLang 暴露的是 `MegaGraphBackend`（`integration/graph_backend.py`），不是 `GraphCacheEngine`。捕获和重放的形状见 §5.0。下面列出的 `GraphCacheEngine` / `GraphCache` / `PrewarmDriver` 不在这条路径上。

```python
# 方案 3（行为见 §5.0；这里只列仍沿用的宿主方法）
class MegaGraphBackend(NPUCudaGraphBackend):
    def capture_session(self, stream): ...
    def capture_one(self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None): ...
    def can_run(self, forward_batch, shape_key) -> bool: ...
    def replay_session(self): ...
    def replay(self, shape_key, static_forward_batch, **kwargs): ...
    def cleanup(self): ...

# 方案 1 兜底（L4 整图缓存；方案 3 不使用）
# L4 对外暴露的最小接口
class DAGCapture:
    def capture(self) -> "DAGCapture": ...      # 返回 with 上下文（__enter__/__exit__）
    def __enter__(self) -> "DAGCapture": ...
    def __exit__(self, *args) -> None: ...
    def record(self, node: OpNode) -> Tensor | tuple: ...
    def retain_output(self, tensor: Tensor) -> None: ...
    def build(self, **runtime_kwargs) -> "MegakernelRuntime": ...

class MegakernelRuntime:
    def build(self, dag: DAGCapture) -> None: ...
    def run(self) -> None: ...
    def get_output_ptr(self, name: str) -> int: ...
    @property
    def graph_id(self) -> int: ...

class GraphCacheEngine:          # 新增；L4 高层，entry 生命周期唯一所有者
    def __init__(self, adapter: GraphCacheAdapter, *, capacity: int,
                 eviction: EvictionPolicy | None = None, env_prefix="MK_GRAPH"): ...
    def get_or_build(self, raw) -> tuple[CacheEntry, bool]: ...
    def replay(self, entry: CacheEntry, raw) -> Any: ...
    def prewarm(self, shapes, *, min_free_mb=0) -> PrewarmReport: ...
    def get_or_build_for_prewarm(self, inputs, key: GraphKey) -> CacheEntry: ...
    def evict(self, key_hash: int) -> None: ...
    def rebuild(self, key_hash: int) -> CacheEntry: ...
    def clear(self) -> None: ...
    def stats(self) -> dict: ...

class GraphCache:                # 原 ModelCache；L4 低层容器，仅 Engine/调试使用
    def get(self, key_hash: int) -> CacheEntry | None: ...
    def insert(self, key_hash: int, entry: CacheEntry) -> None: ...
    def clear(self) -> None: ...
    def set_evict_callback(self, fn: Callable[[int], None]) -> None: ...
    def stats(self) -> dict: ...
    # 无 pin/unpin；淘汰策略由 EvictionPolicy 注入

class PrewarmDriver:             # 见 §5.6；原 PrewarmManager
    def __init__(self, engine: GraphCacheEngine, spec: PrewarmSpec, template: Any): ...
    def prewarm(self, sizes, *, warm_run=False, min_free_mb=0) -> PrewarmReport: ...

def init_shmem(rank: int, world_size: int) -> None: ...
def clear_collective_persistent(*args, **kwargs) -> None: ...  # 签名示意
```

**方案 3**：L3 只依赖 `DAGCapture` / `MegakernelRuntime` / `Session`；缓存与 bucket 由 SGLang runner 持有（不经 `CaptureCompiler`/`capture_fixed`）。
**方案 1（兜底）**：L3 只依赖 `GraphCacheEngine` + 2 个函数（另有 `PrewarmSpec` Protocol、`GraphKey` / `BaseGraphKey` 纯类型），不依赖 `opnode` / `compiler` / `dist` 的内部细节；低层 `GraphCache` 仅调试/测试可直接使用，生产路径必须走 `GraphCacheEngine`。

### 5.5 C++ 层（仅标注）

| 模块 | 路径 | 职责 |
|---|---|---|
| Python 绑定 | `blade/builder/python/rt_bind.cpp` | `PYBIND11_MODULE(ascendmk_rt)`：`Session` / `SessionDesc` / `TensorDesc` / `DType` / `create_session` |
| 捕获绑定 | `native_capture.cpp` | 图捕获原语 |
| collective 绑定 | `native_collective.cpp` | AllReduce / AllGather launch |
| 编译器绑定 | `native_compiler.cpp` | kernel 编译 |
| 图 | `src/graph/` | DAG 表示 |
| **算子级 tiling 缓存** | `src/graph_cache.cpp` | `TilingCacheKey` → tiling 参数；**注意不是 L4 Python 层的 `GraphCache`**（见 §5.1 的「两层缓存要分清」） |
| launch plan | `src/launch_plan/` | `session.cpp` / `callback.cpp` / `skip_inactive_prepare.cpp` |
| 内存规划 | `src/memory_planner.cpp` | buffer 分配 |
| tiling | `src/tiling/` | 算子 tiling |
| registry | `src/registry/` | 算子注册 |
| fusion | `src/fusion/` | kernel 融合 |

**L2/L3 用到的 C++ 接口只有 3 个**：

| Python 侧 | C++ 侧 | 用途 |
|---|---|---|
| `ascendmk_rt.create_session(desc)` | `mk::Session(desc)` | 建图 |
| `session.build()` / `session.run(stream)` | `mk::Session::build` / `run` | 构建 / 执行 |
| `session.set_shmem_memory(base, size)` | `setShmemMemory` | SHMEM 绑定 |

**需要标注但不细化的风险点**：

| 风险 | 说明 |
|---|---|
| `ENABLE_PLATFORM_A3` / `A5` 编译开关 | collective 变体按平台不同，L2 的 `Feature` 需要感知 |
| `ENABLE_TENSOR_DUMP` | 精度调试能力由编译期决定，L2 的 `Numerics` 需对齐 |
| `SessionDesc.aicpuBlockDim` / `aicoreBlockDim` | 与 `DeviceLimits.ai_cores` 对应 |
| `clear_collective_persistent_async` | 每个 collective 前需同步，L2 的 `dist.py` 要包一层 |

### 5.5.1 一次在线调用怎样命中 MK 图

> 下表描述**方案 1**（MK 自管理图）。方案 3 下「查图/hit」由 SGLang runner 的 `_graphs` + backend `can_run`/`replay` 完成，MK 不维护 `GraphCache`（§5.0）。

| 阶段 | L3/L4 行为 | L1/L2 责任 |
|---|---|---|
| 查图 | 分开 target、draft 后缀、整段 extend 图族。已有 MTP key 含首步 token 数、步数和输出模式等。建议以权重版本、角色、布局、pool 代次和采样 ABI 隔离缓存域 | 检查 shape、dtype、stride、offset、长期绑定；按需原位刷新固定地址的输入 |
| miss | L3 以模型语义进入 DAGCapture，L4 捕获自定义 op、保留公开输出、build session；按 key 关联该图及其输出 | 明确记录捕获与初始化同步，区分冷、热耗时；不在外层套 ACL Graph |
| hit | 在已建 session 上执行 `graph.run()`。整段图内首步 M 行，后续每步 1 行即可固定；动态接受数通过设备数据改变 | 生产者填完缓冲再提交；通过设备事件衔接 MK 和宿主调用流，保持 overlap |
| 输出与销毁 | graph-owned 输出在下一次 replay 可被覆盖，session 和输出表配套管理 | 消费完成前复制或独占缓冲；回收、换权重、换池或取消时排空在途事件，再淘汰相关条目 |

MK 管理 capture/replay 的意思是 L1 调用普通插件入口，进入 L3 后按模型策略调用 L4。L1 的 scheduler 和 verify 仍照常运行。原稿拟抽出 `PrewarmDriver` 时，可将 staging、地址校验与缓存操作沉到 L4；形状选择、合成输入含义和何时启动留在 L3。[target 与两个 draft 入口](../migration_worktrees/megakernel/python/blockrt/models/glm_5_2/glm5_2.py) · [MTP graph runner](../migration_worktrees/megakernel/python/blockrt/models/glm_5_2/modules/glm5_2_mtp_graph.py)

<a id="warmup"></a>

### 5.6 地址绑定 / 预热机制：L4 提供公共接口能力，L3 保留发起权与适配

> **适用路径（重要）**：本节的 `PrewarmDriver` **不实施**（§5.0.5）。方案 3 的 warmup 由 `capture_one` 的两次 eager 跑完成，地址更新是单张 `GraphUnit.update`。方案 1 过渡也不新做 Driver：现有 prewarm 只负责调用 `capture_units`，直到 runner 接管 bucket 循环。

> **定位澄清（重要）**：下沉到 L4 的是**公共接口的封装能力**，不是「预热由 L4 自行管理/发起」。
>
> - **发起权仍在 L3**：什么时候预热、预热哪些 bucket、warm_run 与否，全部由 L3 的 `_maybe_lazy_prewarm` 决定并调用。
> - **L4 只提供可复用的实现骨架**：staging 分配、地址快照与校验、缓存淘汰这些**跨模型完全一样**的机械逻辑，封装成 `PrewarmDriver` 供各模型复用。
> - **目的**：① 降低跨模型开发工作量（新模型不再重写 280 行）；② **规范模型的接口实现**——所有模型都必须通过同一组 `PrewarmSpec` 回调暴露自己的字段语义，避免各写各的。

> **`Glm52GraphPrewarmer` 的定位（重要）**：它是**当前用于验证的参考实现**，**不是目标形态**。
>
> - 它把「通用骨架」和「GLM 专属适配」混在一个类里，是**历史产物**（先跑通再拆）。
> - 它存在的价值是**证明地址绑定契约可行**（persistent 校验 + staging 拷贝 + 缓存淘汰），而不是定义最终接口。
> - **目标形态**：`PrewarmDriver`（L4 骨架）+ `Glm52PrewarmSpec`（L3 的 4 个回调），二者分离。`Glm52GraphPrewarmer` 在 P4 阶段被**替换掉**，而不是被继承或包装。
> - 因此下文的「450 行拆分」是**分析其构成**，不是「保留它的结构」——拆分完成后这个类不再存在。

**问题**：`Glm52GraphPrewarmer`（450 行）是 L3 里最"像 runtime"的一块——它管 staging 缓冲、persistent 地址校验、图缓存淘汰与淘汰回调。但它今天**同时**含三类逻辑：

| 逻辑 | 是否模型相关 | 现状 |
|---|---|---|
| ① 图构建循环（`for n in sizes: build_graph_for(...)`） | ❌ 通用 | 在 prewarm.py |
| ② staging 缓冲分配 / 复用 / `sync_inputs` 拷贝 | ❌ 通用 | 在 prewarm.py |
| ③ persistent 地址快照 + 每次 hit 校验 | ❌ 通用 | 在 prewarm.py |
| ④ `GraphCache` 容量调整 + 淘汰回调（TinyLFU-like、不 pin） | ❌ 通用 | 在 prewarm.py |
| ⑤ **字段分类**（token / request / persistent 三分类） | ⚠️ **部分** | `_TOKEN_SCALED_FIELDS` / `_REQUEST_FIELDS` / `_PERSISTENT_FIELDS` 三个硬编码白名单 |
| ⑥ **字段合成**（`_synthesize` 的 shape 推导） | ⚠️ **部分** | 依赖 `ForwardBatchInfo` 的字段语义 |
| ⑦ **key-hash 计算**（`compute_graph_cache_key`） | ⚠️ **部分** | `GraphKey` 的静态字段来自 `ModelArgsGLM5`；模型用 `BaseGraphKey` 子类拼装 |
| ⑧ `tokens_per_request` 推导 | ⚠️ **部分** | 从 `q_seq_len.shape[0]` + `num_tokens` 推 |
| ⑨ `_prepare_runtime_weights()`（MLA 派生权重） | ✅ **模型专属** | 调 `model._prepare_runtime_weights()` |

**结论：①②③④ 应下沉 L4（占 450 行里的 ~280 行）；⑤⑥⑦⑧ 用回调/继承适配；⑨ 留在 L3。**

#### 5.6.0 从 SGLang warmup 触发插件的实际条件

**适用范围：仅方案 1（MK 自管理图）。** 方案 3 下 SGLang 的 `capture_one` 已经完成两次 warmup，**不触发 I19、不需要 `PrewarmDriver`**。

**结论：I19 直接复用 SGLang 现有的 `BaseRunner.warmup()` 调用链，不新增独立通知点、不单独设计「预热哪些 bs」。**

**现有调用链：**

```text
Scheduler.init_model_worker()
  → init_memory_pools()                      # target + draft KV pool
  → init_all_attention_backends()            # attention backend 就绪
  → init_all_cuda_graphs()
       → capture_cuda_graphs()
            → EagerRunner(model_runner)      # target / draft 各自构造
                 → self.warmup()             # ← I19 钩子（公开外壳）
                      → self._warmup()       # NPU 早退，但外壳仍执行
  → prewarm_sampling()
  → post_capture_resize_kv_pool()            # 仅 post_capture_active 时
  → dispatch model_worker → 接请求
```

**关键事实与做法：**

1. `BaseRunner.warmup()` 是公开方法（`base_runner.py:252`）；`_warmup()` 在 `mr.device != "cuda"` 时 return（`:263`）。因此 **I19 挂在 `warmup()` 外壳、`self._warmup()` 调用之后**，NPU 可达；不能挂 `_warmup()` 内部。
2. `EagerRunner.__init__` 末尾调 `self.warmup()`（`eager_runner.py:142-143`），且 EagerRunner 在 attention backend 之后创建（`cuda_graph_setup.py:415-422`）。**target 与 draft 各自构造、各自 warmup**，允许分开。
3. **bs/capture 集合直接复用 SGLang 已有选择**（`get_batch_sizes_to_capture` / `decode.bs` / eager registry 的 max_bs），L3 不再做 bucket 分析，也不新增「预热哪些 bs」的设计；I19 只是把该集合交给 L4 建图。
4. 唯一需要保留的守卫：若 `token_to_kv_pool.post_capture_active` 为真，`post_capture_resize_kv_pool()` 会改变 `pool.size → num_blocks`（`num_blocks` 在 `GraphKey` 里）。此时把**实际 build** 推迟到该 runner 的 resize 之后，或让引擎在 resize 后按新 key 重建；这是正确性守卫，不是 bucket 设计。
5. 旧版本/无 `warmup()` 可达点时：先完成 prepare，在首个有效输入上惰性捕获；记录冷启动耗时。若预热会执行真实 kernel，须使用隔离的 scratch 页和写槽，避免污染业务 KV；用假 pool 地址录制的 session 不能直接服务真 pool。

#### 5.6.1 下沉后的接口设计

```python
# mega_runtime/cache/prewarm.py  (L4)
@dataclass(frozen=True)
class FieldClassification:
    """⑤ 的返回值：把 fbi 字段按「随什么变化」分类。"""
    token_scaled: frozenset[str] = frozenset()   # 随 num_tokens 缩放
    request: frozenset[str] = frozenset()        # 每请求一条
    persistent: frozenset[str] = frozenset()     # 跨步地址必须不变
    ignored: frozenset[str] = frozenset()        # 合成时直接丢弃
    overridden: frozenset[str] = frozenset()     # 合成时显式覆盖

@dataclass(frozen=True)
class SynthesizedInputs:
    """⑥ 的返回值：一次预热用的完整输入 + staging 视图。"""
    fbi: Any
    input_ids: torch.Tensor
    positions: torch.Tensor
    staging: Any = None                          # L4 分配的 staging 缓冲（可 None）
    persistent_refs: tuple = ()                  # 需做地址快照的 tensor 引用

# 注意：没有 PrewarmEntry。staging / persistent_addrs 全部收进 CacheEntry（单账，D-14）。
# PrewarmDriver 不持有任何 keyed 状态；entry 由 GraphCacheEngine 创建与持有。

@dataclass(frozen=True)
class PrewarmReport:
    built: int = 0
    skipped: int = 0
    failed: tuple[tuple[int, str], ...] = ()     # [(size, reason)]

class PrewarmSpec(Protocol):
    """模型侧必须提供的适配点。"""

    def field_classification(self) -> FieldClassification:
        """⑤ 哪些 fbi 字段是 token / request / persistent。"""
        ...

    def synthesize(self, num_tokens: int, template: Any) -> SynthesizedInputs:
        """⑥ 按目标 shape 合成 fbi + input_ids + positions。"""
        ...

    def cache_key(self, fbi: Any, num_tokens: int) -> GraphKey:
        """⑦ 本次 shape 的缓存键（含模型静态维度）。

        返回完整 GraphKey(ns, values)；模型可用 BaseGraphKey 子类拼装，
        引擎只取 hash、不感知字段（D-05 F）。
        """
        ...

    def tokens_per_request(self, template: Any) -> int:
        """⑧ 每个请求的 token 数（verify=8 / decode=1）。"""
        ...


class PrewarmDriver:
    """L4：与模型无关的预热骨架（**被动被调用，不自己发起预热**）。

    生命周期由 L3 掌控：
      - L3 收到 worker-ready 通知后选择需要预热的 bucket；兼容路径允许首个有效输入惰性触发。
      - L3 构造 PrewarmDriver 并调用 prewarm(...)
      - 之后每次 forward 命中缓存时，由 GraphCacheEngine.replay 做 staging.sync
        （Driver 不再提供 sync_inputs，也不持有 entry）
    L4 只负责把 ①②③④ 这些机械逻辑做对、做一遍。
    """

    def __init__(self, engine: GraphCacheEngine, spec: PrewarmSpec, template: Any):
        # ①②③④ 全部在这里实现；entry 创建/持有由 Engine 负责
        # 注意：不持有 model 引用——模型语义只经 spec 的 4 个回调进来
        ...

    def prewarm(self, sizes, *, warm_run=False, min_free_mb=0) -> PrewarmReport:
        for n in sizes:
            tpr = self._spec.tokens_per_request(self._template)
            if n % tpr: continue                      # 过滤
            inputs = self._spec.synthesize(n, self._template)   # ← 回调 ⑥
            key = self._spec.cache_key(inputs.fbi, n)           # ← 回调 ⑦（返回 GraphKey）
            entry = self._engine.get_or_build_for_prewarm(inputs, key)  # ← Engine 建 entry、单账
            # 不 pin；预热图与普通图同权参与 TinyLFU-like 淘汰
        return report
```

```python
# sgl_npu_mega/models/glm5_2/prewarm.py  (L3，约 170 行)
class Glm52PrewarmSpec:
    """只实现 4 个回调，不含任何 staging / 缓存 / 校验逻辑。"""

    def field_classification(self):
        return FieldClassification(
            token_scaled=frozenset({"mla_cos_cache", "mla_sin_cache",
                                    "slot_mapping", "index_rope_positions"}),
            request=frozenset({"q_seq_len", "kv_seq_len", "block_tables"}),
            persistent=frozenset({"sin_cos_cache", "index_cos_sin_cache",
                                  "k_cache", "v_cache",
                                  "index_k_buffer", "index_k_scale_buffer"}),
            ignored=frozenset({"mask"}),
            overridden=_OVERRIDE_FIELDS,
        )

    def synthesize(self, n, template): ...       # 现 _synthesize 的 shape 推导部分
    def cache_key(self, fbi, n): ...             # 现 compute_graph_cache_key + 静态维度
    def tokens_per_request(self, template): ...  # 现 _requests_for 的推导

# Glm52MegaKernel 侧（L3）——「发起权」在这里
class Glm52MegaKernel:
    def _maybe_lazy_prewarm(self, fbi, input_ids):
        """L3 决定「要不要预热、预热哪些 bucket」；L4 只负责执行。"""
        if self._prewarmer is not None:
            return
        self._prewarmer = PrewarmDriver(
            engine=self.graph_engine,                  # L4 Engine；不直接持有低层 GraphCache
            spec=Glm52PrewarmSpec(self.model_args),
            template=fbi,
        )
        buckets = self._prewarm_buckets      # 来自 I1 注入的 decode.bs
        self._prewarmer.prewarm(buckets)     # ← L3 发起，L4 执行
```

**职责边界一句话**：`PrewarmDriver` 是**能力提供方**（capability provider），不是**生命周期所有者**（lifecycle owner）。它不订阅任何事件、不自己触发预热、不持有模型引用做决策、不持有 keyed entry 状态（单账由 Engine 保证）。

#### 5.6.2 三个关键设计选择

| 选择 | 方案 | 理由 |
|---|---|---|
| **谁发起预热** | **L3 发起，L4 执行** | L4 不知道「什么时候该预热」（那是模型的性能策略），也不该持有 `_maybe_lazy_prewarm` 的触发条件 |
| **回调 vs 继承** | **回调（`PrewarmSpec` Protocol）+ 可选继承** | 回调更适合「只替换 4 个点」；但 `Glm52PrewarmSpec` 需要读 `model_args`，用继承 `GenericPrewarmSpec` 更省样板。**已定 A′：Protocol 定义契约，L3 用普通类实现，模型 Adapter 内部按 family 委托 handler**（不做 L4 继承，避免 L4 被迫暴露内部状态） |
| **key-hash 谁算** | **L3 算，L4 只存** | `GraphKey` 的字段（含 `num_layers` / `hidden_size` / `tp_size` 等静态维度）来自模型；L4 若自己算必然要读模型。**L4 只要求 `key.hash()` 可用**；模型用 `BaseGraphKey` 子类拼装字段，引擎不写死（D-05 F） |
| **staging 谁分配** | **L4 分配** | staging 是纯 `torch.zeros(shape, dtype, device)`，形状由 L3 的 `synthesize` 给出。L4 分配 + 管理生命周期，L3 不持有 |

#### 5.6.3 下沉的收益与代价

| 维度 | 收益 / 代价 |
|---|---|
| **代码复用** | ✅ 新增模型（DeepSeek-V4 / Qwen3.5）不用重写 280 行 staging + 校验 + 缓存逻辑，只写 4 个回调（~170 行） |
| **跨框架** | ✅ L4 包被 vLLM 复用时，预热骨架可直接用 |
| **正确性** | ✅ persistent 地址校验只写一遍，不会某个模型漏校验 |
| **风险 1** | ⚠️ `_synthesize` 里有大量 GLM 特有的「字段缺失即不设置」语义（`hasattr` 检查）。下沉后 L4 必须**完全按 `SynthesizedInputs` 返回的对象操作**，不能假设字段存在 |
| **风险 2** | ⚠️ `_classify_tensor_field` 的「未知字段按模板几何兜底」逻辑要留在 L4（通用），但白名单由 L3 提供 |
| **风险 3** | ⚠️ `warm_run` 的 TP 语义（所有 rank 必须同序调用）是运行时约束，L4 要保留这条断言 |

#### 5.6.4 落地节奏

本节原来的 P3/P4/P6（把预热下沉成 `PrewarmDriver`）**不实施**。采用的顺序见 [接入实施计划](接入实施计划.md)：先把单步拷贝和地址校验收成 `GraphUnit.update`，把捕获收成 `capture_units`；预热循环留在现有调用方，直到 SGLang `capture_one` 接管。不要求删除 `Glm52GraphPrewarmer` 作为本阶段验收。

---

<a id="boundaries"></a>

## 6. 层间责任边界

```mermaid
flowchart TB
    L1["L1 · SGLang 宿主"]
    L2["L2 · plugins/ 适配"]
    L3["L3 · models/layers/operators"]
    L4["L4 · mega-runtime"]
    subgraph 关注点
        A1["插件发现"]
        A2["平台空方法"]
        A3["默认值 / 校验"]
        A4["模型构造"]
        A5["forward 替换"]
        A6["路由决策"]
        A7["状态翻译"]
        A8["KV pool"]
        A9["图构建 / 缓存"]
        A10["预热骨架"]
        A11["地址绑定 / staging"]
        A12["collective"]
        A13["精度"]
        A14["执行原语"]
    end
    A1 --> L1
    A2 --> L2
    A3 --> L2
    A4 --> L2
    A5 --> L2
    A6 --> L2
    A7 --> L2
    A8 --> L2
    A9 --> L4
    A10 --> L4
    A11 --> L4
    A12 --> L4
    A13 --> L2
    A14 --> L4
```

**表格版**：

| 关注点 | L1 SGLang（主干适配） | L2 `plugins/` | L3 `models/` `layers/` `operators/` | L4 `mega-runtime` |
|---|---|---|---|---|
| 插件发现 | entry point 扫描 | pyproject 声明 | — | — |
| 平台空方法 / patch 点 | 提供 `NPUSRTPlatform`（工厂钩子全空） | REPLACE 三处：`post_load_model` / `KVCacheConfigurator._build_ascend_mla_kv_pool` / `ModelRunner.alloc_memory_pool`（§3.2 `PLATFORM_HOOKS`） | — | — |
| 默认值 / 校验 | 提供可覆盖步骤 | resolution hook 包装 | — | — |
| 模型构造 | 提供 `post_load_model` | 调 MK 构造 | 提供 `__init__` | — |
| forward 替换 | 允许改 `model.forward` | 提供 `_Dispatch` | — | — |
| 路由决策 | — | `plan()` → `Step\|None` | 提供 `plan` 能力（M3） | — |
| 状态翻译 | 提供 `ForwardBatch` | `metadata.py` | 提供 `ForwardBatchInfo` | — |
| KV pool | 提供 `get_kv_pool_cls`（ascend 分支不用）与 pool 基类/分配器 | REPLACE `_build_ascend_mla_kv_pool` 返回 **in-tree pool 的子类**（显存仍由 SGLang 分配，L2 不自管，§3.8.0） | — | — |
| 图构建（方案 3） | **持有 capture 循环/bucket**（`get_batch_sizes_to_capture`） | 实现 `BaseGraphBackend.capture_one`（用 `DAGCapture` 录制 MK 整 step forward） | 提供 MK 整 step forward | `DAGCapture` / `Session` |
| 图缓存（方案 3） | **`_graphs` / `can_run` / `replay`** | backend 私有 `(shape_key, extra_dims) → artifact` | — | — |
| 图 key（方案 3） | `ShapeKey` | 追加 MK 私有维度（如 `num_spec_steps`） | — | — |
| 预热（方案 3） | **`capture_one` 两次 warmup / `BaseRunner.warmup()`** | 无 | — | — |
| 地址绑定（方案 3） | `capture_inputs` | `prepare_replay` / `replay` 更新输入 | — | — |
| 图缓存（方案 1 兜底） | 关图 | — | 只通过 Engine（`get_or_build` / `replay`） | **`GraphCache` + `GraphCacheEngine`**：实现 + 管理 |
| 图 key（方案 1 兜底） | — | — | `key()` 回调返回 `GraphKey`（可用 `BaseGraphKey` 子类） | 只做 `hash()` 与存储 |
| 预热（方案 1 兜底） | 提供 `decode.bs` | 注入 bucket | 实现 `PrewarmSpec` 的 4 个回调 | `PrewarmDriver`（下沉） |
| 地址绑定（方案 1 兜底） | — | 声明 persistent 分类 | 提供 `field_classification()` 白名单 | `PrewarmDriver` 的校验 + staging |
| collective | 提供 `dist` | 提供 `_agree` / SHMEM | 使用 | `_hccl` / `init_shmem` |
| 精度 | 提供 `Numerics` 类型 | `TensorDumper` | 提供 override 钩子 | — |
| 执行原语 | — | — | 调用 | `Session` / `ascendmk_rt` |

**三条判据**（判断一段逻辑该放哪层）：

1. **它需要知道 SGLang 的字段名吗？** → 是则 L2，否则 L3/L4。
2. **它需要知道具体模型的语义吗？** → 是则 L3，否则 L4。
3. **它是「什么时候调用」还是「调用时做什么」？** → 前者 L1，后者 L2/L3/L4。

---

### 6.1 一轮请求跨层的所有权检查

| 交接 | 谁拥有决定权 | 谁只持借用数据 |
|---|---|---|
| 本轮可写哪些 KV 槽 | L1 allocator 分配、提交与撤销 | L2 交付写槽；L3 在这些槽内写 |
| 何时开始整段 draft | L1 worker 在 verify 完成后决定 | L2 将接受边界翻译为设备 select_index |
| 一步如何采候选、如何递推 | L3 配合已协商 sampler 在图内执行 | L4 记录并运行；L1 保留最终 target 验收 |
| 下一轮使用哪条链 | L1 按 request/round 消费一次 | L3/L4 图输出在 replay 时可能覆写 |
| pool 重建或模型卸载 | L1 排空旧请求，L2 作废绑定代次 | L3/L4 等待设备完成再释放 session 和暂存 |

<a id="gaps"></a>

## 7. GAP 对照检查表

G、D、L、C、A 分别核对结构、数据、生命周期、通信和精度。先检查静态契约是否齐全，再用 §7.6 的一条候选链从头走到尾。表中“覆盖”指设计已安排处理位置；实机放行以 [接入实施计划](接入实施计划.md) 的证据为准。

> 对照 `sglang-plugin-vs-megakernel-gap-analysis.md` 第 3 章，逐项确认本设计是否覆盖。
>
> 状态描述本设计的覆盖程度。设备精度、PD 交接与性能是否可放行，按 [接入实施计划](接入实施计划.md) 的实测证据判定。

### 7.1 结构性 GAP（G1–G8）

| # | GAP | 本设计的解决位置 | 状态 |
|---|---|---|---|
| G1 | 无 NPU 版 kernel spec 契约 | §3.3 `NpuMegakernelSpec` + §3.4 registry（I16） | ✅ |
| G1b | **（本轮新增）** 平台工厂钩子在 NPU 主路线被 ascend 分支旁路 | §1.3 I6 / I7 的更正 + §3.2 `PLATFORM_HOOKS` 改为 REPLACE `_build_ascend_mla_kv_pool` | ✅ |
| G2 | `device_isa()` CUDA-only | §3.3 `Requirements.soc_versions` + `_soc_version()` | ✅ |
| G3 | `resident_blocks` 是 SM 语义 | §3.3 `DeviceLimits.ai_cores` | ✅ |
| G4 | `decode_graph_backends` 只有 `full`/`disabled` | §3.3 `graph_ownership="MEGAKERNEL"` + `decode_graph_backends={"disabled"}` | ✅ |
| G5 | `Feature` 枚举是 NVIDIA/AMD 视角 | §3.3 抄 AMD 19 项 + 加 3 项 NPU 专属 | ✅ |
| G6 | `ForwardView`/`KvPoolView` 是 NVIDIA 布局语义 | §3.7 `metadata.py` 转成 `ForwardBatchInfo`；§3.8 pool 子类（**注意**：NPU 主路线的 pool 由 `_build_ascend_mla_kv_pool` 构造，`get_kv_pool_cls` 无效，见 §1.3 I6） | ✅ |
| G7 | `prepare` 只暴露 `hybrid` | §3.5 `PreparationView(mr)` 暴露完整 ModelRunner | ✅ |
| G8 | NextN 缺宿主 eager 入口 | §3.3 能力表、§4.6 worker 调用点、§7.6 首轮/稳态数据契约 | 已有 MK 模型入口；插件化及 PD 联调待做 |

### 7.2 数据契约 GAP（D1–D11）

| # | 字段 | 本设计的解决位置 | 状态 |
|---|---|---|---|
| D1 | `k_cache` 布局强绑定 | §3.8 pool 子类（**in-tree `NPUMLATokenToKVPool` 的子类，不自管内存**，§3.8.0）+ `_validate_pool` 10 项硬校验 | ✅ |
| D2 | `v_cache` 空 list | §3.7 显式 `[]` | ✅ |
| D3 | `block_tables` 宽度 128 | §3.7 转换规则；**去掉 D2H 同步** | ⚠️ 需实现时确认 |
| D4 | `slot_mapping` 形状/类型 | §3.7 | ✅ |
| D5 | `kv_seq_len` last_offsets | §3.7 | ✅ |
| D6 | `q_seq_len` TND 语义 | §3.7 | ✅ |
| D7 | `mask` verify 专用 | §3.7 | ✅ |
| D8 | 两套 RoPE 布局 | §3.7 显式区分 | ✅ |
| D9 | `index_k_buffer` 层复用 | §3.7 | ✅ |
| D10 | `num_blocks` 口径 | §3.7 | ✅ |
| D11 | `num_tokens` | §3.7 | ✅ |

### 7.3 生命周期 GAP（L1–L8）

| # | 项 | 本设计的解决位置 | 状态 |
|---|---|---|---|
| L1 | 图捕获 | 方案 3：§3.3 `graph_ownership` + SGLang `BaseGraphBackend`；方案 1：§5.4 `DAGCapture` | ✅ |
| L2 | 图缓存 | 方案 3：SGLang `_graphs` + L2 backend artifact map（§5.0）；方案 1：§5.4 `GraphCache` | ✅（按方案选择） |
| L3 | 地址绑定 | 方案 3：backend `capture_inputs`/`prepare_replay`；方案 1：§5.6 `PrewarmSpec` + `PrewarmDriver` | ✅（按方案选择） |
| L4 | staging buffer | 方案 3：不需要（backend 直接绑/更新）；方案 1：§5.6.1 `PrewarmDriver` + `Staging.sync` | ✅（按方案选择） |
| L5 | 权重更新 | §3.3 spec 声明「不支持在线更新」 | ✅ |
| L6 | 内存预算 | §3.3 `kv_reserve_extra`（§8.2 的 P0-1） | ✅ |
| L7 | prefill 可见性 | 原生 prefill + MK decode 共享 storage（`invalidate_native_writes` 已是 no-op） | ✅ |
| **L8** | **（本轮新增）** `prepare` 时点在 NPU 不可达 | §1.3 T9 的修正：`_warmup()` 有 `mr.device != "cuda"` 早退，改 REPLACE `alloc_memory_pool` | ✅ |

### 7.4 分布式 / 通信 GAP（C1–C4）

| # | 项 | 本设计的解决位置 | 状态 |
|---|---|---|---|
| C1 | SHMEM | §3.9 `dist.py` 的 `init_shmem` 惰性初始化 | ✅ |
| C2 | TP collective | §5.4 `_hccl` / `init_shmem`（L4） | ✅ |
| C3 | 跨 rank 一致性 | §3.9 `_agree`（widths / entries / graph_variants） | ✅ |
| C4 | DP attention、EP、PP 或 CP | 本次只支持 TP；启动期按实际分组拒绝超范围配置 | 部署边界 |

### 7.5 精度 / 调试 GAP（A1–A3）

| # | 项 | 本设计的解决位置 | 状态 |
|---|---|---|---|
| A1 | Tensor dump | §3.9 `debug.py` | ✅ |
| A2 | 精度对比 | §3.9 `Numerics` 分路径 bounds | ✅ |
| A3 | 覆盖率报告 | §3.9 接入 `summary()` | ✅ |

#### 7.5.1 官方 test_contract 和 parity 各覆盖哪类错误

用户提到的 `test_contact` 对应官方仓的 **`test/unit/test_contract.py`**。它在 CPU 上读取插件和已安装 SGLang 源码，用 AST、符号及 token 摘要检查契约。它能发现声明读取的宿主字段改名、binding callable 越界、agreement 函数签名变化，以及插件镜像的宿主函数发生改动。部分可选 DSA 或 draft 检查可跳过，要结合 skip 原因阅读结果。设备上的 KV 数值、TP 通信顺序和候选接受长度必须另测。[官方契约测试](../sgl-nvidia-mega/test/unit/test_contract.py)

与它互补的 NV GLM `parity` 用相同输入比较 eager 数值。`control` 跑两遍原模型，给出重复运行误差；`1` 比较原模型与插件的 stock 计算组合，draft 还比较返回 hidden。真正录入生产图的融合 kernel 另需设备对照。这一区分也适用于 NPU 插件验收。[官方 parity](../sgl-nvidia-mega/sgl_nvidia_mega/glm5_3/runtime/parity.py)

<a id="nextn-round"></a>

### 7.6 NextN 一轮推理：PD 后缀、同机整段与 sampling

以下用一条具体请求说明。令 **N=7** 为每轮候选数，对应 `speculative_num_steps`；**M=N+1=8** 为 target verify 行数，对应 `speculative_num_draft_tokens`，包含一个已知 token；**A** 为本轮接受的正确 draft 前缀长度加 1，包含 bonus，范围 1…M。**B** 为请求数，这里为 1；**H** 为单行 hidden 的特征数。若 N=8，相应 M=9。分支判断中的 EAGLE topk=1 表示线性候选树；API 的采样 top-k 是用户对词表分布的过滤参数。

#### 7.6.1 PD 首轮与独立 extend

```mermaid
sequenceDiagram
    participant P as P 端 worker
    participant X as PD 传输
    participant D as D 端 worker
    participant M as D 端 MK
    P->>P: prefill 后独立 draft extend，取得首候选 d1 和 hidden
    P->>X: 提交请求的 KV、首候选、hidden 和必要索引
    X->>D: 完成传输，绑定 D 端本地页与请求
    D->>D: 恢复 seed 和 FutureMap，分配本轮各步写槽
    D->>M: 用 d1 和 hidden 一次运行六步 recurrent decode
    M-->>D: d2 到 d7
    D->>D: 拼 d1 到 d7，交 target verify 与验收
    loop D 端后续轮次
        D->>D: 根据本轮接受边界独立 extend，产生新的 d1
        D->>M: 一次运行剩余六步
        M-->>D: 后缀候选，继续本地 verify
    end
```

- **首轮交接。** P 端已有代码保存 `output_topk_index`、`output_topk_p`、`hidden_states_tensor` 及可选 `output_dsa_topk_indices`；D 端恢复这些字段，并以已知末 token、请求槽与 FutureMap 构造 `build_disagg_draft_input`。联调须核对所选传输后端是否交付 target/draft 实际读取的 KV、indexer 与 scale，以及 D 侧映射到哪个物理层。CPU 收到 seed 不能作为设备 KV 已就绪的信号。按请求和交接代次处理重试；两边各自运行 TP collective。[P 端发送准备](../migration_worktrees/sglang/python/sglang/srt/disaggregation/prefill.py) · [D 端接收](../migration_worktrees/sglang/python/sglang/srt/disaggregation/decode.py) · [恢复 draft input](../migration_worktrees/sglang/python/sglang/srt/disaggregation/decode_schedule_batch_mixin.py)
- **后缀。** 现有 `_draft_forward_fused_mtp_sequence` 可用首候选、其 hidden、positions 和每步 out_cache_loc 调模型；MK 返回形状 `[1,6]`。宿主将 d1 与后缀合成 `[1,7]` 并交还原 verify 组装过程。只拼一次 d1，只推进一次位置；前缀树 parent/score 的约定与原线性路径一致。D 端稳态不会每轮回到 P 端做 extend。
- **IndexShare。** 旧后缀 worker 有 `not self.index_share_for_mtp_iteration` 门控；本地整段 MK 入口则检查 MK 模型自己的 IndexShare 为 true。必须逐入口区分**宿主跨调用携带的 indexer 状态**与**MK 在单次调用内生成和复用索引**。保留 MK 配置为权威，不向 MK 传入宿主布尔值。在 PD 首轮核对 seed 的索引来源及首个 recurrent step 的生成/复用规则后再扩大门控。[worker 两种门控](../migration_worktrees/sglang/python/sglang/srt/speculative/eagle_worker_v2.py) · [MK proposer](../migration_worktrees/megakernel/python/blockrt/models/glm_5_2/modules/glm5_2_mtp.py)

#### 7.6.2 同机整段融合

假设上一轮 verify 后 A=3。SGLang 在验收后的 draft extend 调用点准备首步 **8 行** input、position、target hidden 和设备端 `select_index=A−1=2`，再准备后续六步各一行的 metadata。MK 首步选择第 3 行产生 d1，接着按 d1…d6 递推得到 d2…d7。最终交回 `token_ids[1,7]` 和 `first_hidden_states[1,H]`；relay 需要首步所选 hidden，取最后一次递推的 hidden 会影响下一轮。每一步的页表、长度、写槽与位置必须按该轮实际接受边界准备。

这条路径提前写入未来的六个 draft 槽。本地 BS=1 overlap 实现沿用 `reserve = 2 × alloc_len + (N−1)`，其中 alloc_len 是宿主原每轮分配宽度。若取 8，共预留 22 个 token 槽；这是容量预留量。每步仍用独立、连续、零 storage offset 的 `[1,128]` 页表。整段完成后按事件依赖复制或取得可安全持有的候选与首步 hidden，写入本请求的下一轮输入；下轮消费链一次，再组织 target verify。不能因为看到有候选而重复调用后缀，或把候选直接提交给用户。

**现有边界。** 本地 `validate_config` 仍要求 `MK_FUSED_DRAFT=1`、外层图关闭、overlap 打开等，整段 worker 的校验还要求 `disaggregation_mode == "null"`。新增 `decode_loop` 应把这些校验按角色和入口拆开；不能通过删除整段的 PD 限制来实现分离模式。[本地 binding](../migration_worktrees/sglang/python/sglang/srt/kernel_plugins/npu/binding.py) · [预留与输出所有权契约](../migration_worktrees/MIGRATION_PLAN.md)

**逐行看同机稳态。** 下表沿同一请求展开 N=7、M=8、A=3 的例子。下标从 0 开始，d₁…d₇ 是为下一轮生成的候选。

| 时点 | 此时可用的输入 | 输出的去向 |
|---|---|---|
| target verify 完成 | 8 行 target logits 与相应 hidden | 交给 L1。此刻还没有下一轮的 d₁ |
| L1 验收完成 | 两项匹配 draft 加一个 bonus，A=3 | L2 取 select_index=2，准备 8 行首步 metadata 和六份独立的后缀 metadata |
| MK 首步 extend | 图的输入宽度仍为 8；从索引 2 取有效首步输出 | 保存所选首步 hidden，生成 d₁，立即送给下一节点 |
| MK 第一次和最后一次后缀递推 | 均取 1 行，分别以 d₁ 和 d₆ 为输入，使用各自的位置和写槽 | 依次得到 d₂…d₇，此刻七项候选均待验证 |
| 下一轮 verify 开始 | 已知起点与七个候选合成 8 行 | 宿主消费该请求本轮的凭证一次，再由 target 验收 |

若 A 从 3 变到 1，首步改取行 0；A 变到 8，首步改取行 7。图内各节点的编译形状仍可复用，但位置、写槽与 KV 有效长度必须按新的接受边界更新。仅改 select_index 而沿用上轮长度或页表会读错上下文。

#### 7.6.3 融合之后怎样完整保留 sampling

要分别回答“每个候选怎样产生”和“哪些 token 对用户生效”。**draft 图里选出的 token 会立即决定下一步输入、hidden 和 KV；target 的采样、验收及提交仍在宿主。** 不能先按 argmax 跑完整条图，再在图外随机替换其中某个 token，后续计算已经依赖原值。

| 策略 | draft 侧必需结果 | target 侧处理与当前状态 |
|---|---|---|
| greedy draft + greedy target | 每步返回全局词表 argmax ID，作为下一步输入。TP 分片 logits 要先获得一致的全局选择，统一 tie-break、词表偏移和 padding 处理 | 宿主对处理后的 target logits 做 greedy，沿链匹配。首次不匹配处提交 target token；全部匹配从额外一行取 bonus。覆盖首阶段精度验收 |
| greedy draft + 随机 target | 候选仍可取 argmax，无需伪造随机 proposal 概率 | 本地已有 NPU target-only sampler，按 temperature、top-k/p/min-p、seed 和位置采样 target，再沿线性链验收。其约束含完整线性链、两项接受阈值均为 1、rejection 关闭、backend 为 ascend/pytorch。当前整段门控还要求全 batch greedy，需逐项对齐 logits 处理、RNG 与 seed 后再放开 |
| 随机 draft + 随机 target，使用 rejection | 图内按实际 proposal 分布 q 采样出 x，将同一 x 反馈给所有 rank 的下一步；保留每步验收和拒绝重采样所需的 q。若 seed 来自 P 端，协议也须包含其采样状态和必要概率 | 标准拒绝算法按 min(1,p(x)/q(x)) 接受，拒绝时从归一化正部 (p−q) 取替代 token，全接受后从 target 取 bonus。p、q 均为对应前缀经实际处理的分布。本地 NPU target-only 路径显式拒绝此模式；需要新的兼容 verifier 或宿主已验证实现 |
| grammar、penalty、logit bias、logprobs 等请求语义 | 影响 proposal 的规则必须按该步临时前缀处理；多分支树需单独 ABI | target 延用宿主约束、EOS/stop 与已提交 token 的 logprobs。路由前检查能力；支持原生的组合在任何 speculative KV 写入前转原生，两端均不支持则明确拒绝配置或请求 |

例如候选为“甲、乙、丙”，target 沿此前缀依次采出“甲、丁”，本轮提交“甲、丁”，A=2，由“丁”作为下一轮已知起点。relay 中用于 greedy 单分支的 `topk_p=1` 不能当作随机 draft 的真实概率。若扩展图内随机采样，契约需增加 sampler 类型、seed/逻辑位置或 counter、逐步概率表示与词表映射；所有 rank 使用同一采样结果，重试/取消须按规定推进 RNG。验收分别验证固定 seed 的重放行为与整体分布等价性。[NPU 采样实现与限制](../migration_worktrees/sglang/python/sglang/srt/speculative/npu_sampling.py)
<a id="decisions"></a>

## 8. 决策对照（Q1–Q16）

### 8.1 逐项对照

| # | 问题 | 推荐 | 本设计落点 |
|---|---|---|---|
| Q1 | 走哪条插件化路线 | **方案 3（已选取）**：`HookRegistry.AROUND` 换 `resolve_decode_backend`，`MegaGraphBackend` 同时留下 NPU graph 和 Session。方案 1 不是主路径 | 文首方案选取 / §5.0 |
| Q2 | spec 契约放在哪 | 插件包内自建起步，目标上游合入 | §3.3（L2 自建） |
| Q3 | 图的所有权归谁 | **方案 3（已选取）**：runner 持有 bucket、warmup 和 `_graphs` 里的 NPU graph；Session 在 `MegaGraphBackend._sessions`。同一次 forward 只重放一种。不关图 | §5.0 |
| Q4 | KV pool 怎么接管 | 子类化 + REPLACE `_build_ascend_mla_kv_pool`（~~`register_kv_cache_dtype`~~ 被 OOT 门控，见 I8） | §3.8 + §1.3 I6 |
| Q5 | `ForwardBatch`→`ForwardBatchInfo` 怎么转 | Python 逐字段默认，Triton 融合 opt-in | §3.7（去掉 D2H） |
| Q6 | 地址绑定怎么保证正确 | persistent 校验 + per-step staging 分层 | §4.3 M7 |
| Q7 | prefill 边界怎么划 | prefill 全原生，MK 只覆盖 decode/verify | §0.2 L3 边界 |
| Q8 | NextN 各阶段怎样融合 | 一个模式开关选择 native / decode_loop / fused_extend；PD 使用独立 extend 和后缀，验收后的整段限同机 | §0.0.4、§4.6、§7.6 |
| Q9 | 权重 handoff 零拷贝还是复制 | 零拷贝为主，必须重排的显式复制 | §3.5 `load_tensor` |
| Q10 | 分布式通信归谁 | 首版仅 TP，同组各 rank 协商 ABI 与图形状；P/D 间复用宿主传输协议 | §3.9、§7.6.1 |
| Q11 | 精度契约怎么定 | `TOLERANCE` + 分路径 bounds + CI | §3.3 `Numerics` |
| Q12 | 版本兼容怎么锁 | `api_version` + `SGLANG_READS` AST 测试 | §2.4 |
| Q13 | 部署形态单包还是双包 | **两个 pip 包**：`sgl-npu-mega`（L2+L3 单包）+ `mega-runtime`（L4 独立包）；L1 只在主干做适配修改 | §3.1 |
| Q14 | 失败语义 fail-fast 还是降级 | fail-fast，一次列全所有原因 | §3.5 `_refuse(_gather_reasons(...))` |
| Q15 | 调度模式 dynamic 还是 static | **默认 `static`**；`dynamic` 作为后续可开启项，**保留扩展能力**（接口与配置位一次性留好，实现分期） | L4 `SCHEDULING_MODE`（`Literal["static","dynamic"]`，默认 `"static"`）；L2 在 I1 里透传 `--megakernel-scheduling-mode` |
| Q16 | 与 AMD/NVIDIA 互斥怎么处理 | `--device npu` 校验 + `config_disable_reasons` | §3.3 `config_disable_reasons` |

### 8.2 对上游的诉求（P0/P1/P2）

| 优先级 | # | 诉求 | 一行改动? | 本设计的绕法 | 本期? |
|---|---|---|---|---|---|
| **P0** | 1 | `MegakernelSpec.kv_reserve_extra` | 是 | 若无：复制 40 行 `get_alloc_reserve_per_decode` | ✅ 申请 |
| **P0** | 2 | 跳过重复 metadata 初始化 | 需审查 | 仅对已命中且输入完整的步骤开放，保留原生回退 | target |
| **P0** | 3 | verify 后的 draft_extend / fused_draft eager 入口 | worker 扩展 | 返回首 token 或整条链与首步 hidden | NextN |
| **P0** | 4 | draft_loop eager 入口 | worker 扩展 | seed 由独立 extend 提供，PD 在 D 端补齐后缀 | NextN |
| **P0** | 5 | `run_batch` 跳过 CPU seq_lens | **不需改** | hook 包 `resolve_seq_lens_cpu`（~70 行纯函数） | ✅ 本期用 hook |
| P1 | 1 | 统一 draft 模式与旧 env 兼容 | 配置扩展 | 解析一次，将相同能力分发给各 TP rank | §0.0.4 |
| P1 | 2 | 复用现有 `BaseRunner.warmup()` 的预热钩子（**I19**，target/draft 各自独立） | 生命周期扩展 | 缺少可达外壳时惰性捕获；bs 集合复用宿主选择 | §5.6 |
| P1 | 3 | 图地址与池代次校验 | 插件与 runtime | build / replay / eviction 生命周期内检查 | §5.5.1 |
| P1 | 4 | EagleDraftInput 携带候选凭证 | 宿主扩展 | 跟随过滤、取消和槽位回收，确保消费一次 | §3.11 |
| P2 | 1 | 减少重复 staging 和额外 H2D | 性能项 | 用两方向间隙及数值对照决定是否启用 | 正确性之后 |

target 路径先验证权重、pool 与 verify。下一阶段增加两处 worker 调用点；随机 draft 的 proposal 和 rejection verifier 单独验收。

---

<a id="validation"></a>

### 8.3 逐阶段验收与交付

验收顺序、证据和交付阶段已移到 [接入实施计划](接入实施计划.md)。本文不再排期。

<a id="mapping"></a>

## 附录 A：与 master plan 的对应

| 本文 | master plan |
|---|---|
| §1.1 时序 T1–T13 | §2.1 时序总表 |
| §1.3 插入点 | §4.1 18 个插入点 + §6.1 8 个必需（**本文更正为 7 个**：I7 在 NPU 主路线不可达） |
| §1.5 平台空方法（新增） | 无（master plan 假设「无条件调用」= 可挂，实际是空实现） |
| §1.6 多模型 match（内化） | §4 的前半部分 |
| §2 层间接口 | 新增（master plan 只给「对应关系」） |
| §3 L2 | §6.1 / §7.3 的部分内容，重写为包结构 |
| §4 L3 | §6.4 图/预热/生命周期 ↔ MK 代码；§4 的后半部分 |
| §5 L4 | 新增（master plan 没有 runtime 层概念） |
| §6 责任边界 | §5.2 六个职责归属，扩展为四层 |
| §7 GAP 对照 | gap 第 3 章 |
| §8 决策对照 | gap 第 7 章 Q1–Q16 + draft §5A.4 |

---

<a id="qwen"></a>

## 附录 B：§4.5.1 完整示例——新增 `Qwen3_5MoeForCausalLM`

> 本附录按未采用的 `plugins/` 包书写，不能当作新增模型的步骤。现行新增一个模型，是在 `models/<arch>/` 里实现 `accept` 和 handoff，再由 `integration/` 的公共 `prepare` 调用。见 §0.4.6。

> 示例模型选 **`Qwen3_5MoeForCausalLM`**（GQA + MoE，非 MLA / 非 DSA），刻意与 GLM-5.2 对照：复用 L4 全部骨架与 L2 的 `binding/registry/dispatch`，但必须新写 L3 模型、新写 KV pool 子类、新增 metadata 分支。
> 约定：`...` 表示省略；L3 只允许 `from sgl_npu_mega.plugins.spec import ...`。

### B.1 步骤 1 · L3 · `sgl_npu_mega/models/qwen3_5_moe/spec.py`

```python
# 唯一被允许的 L2 import：只取契约类型，不碰 binding / registry / metadata
from sgl_npu_mega.plugins.spec import (
    NpuMegakernelSpec, BuiltMegakernel, Step, Feature, DeviceLimits, Numerics,
)
from .model import Qwen35MegaKernel
from .model_args import ModelArgsQwen35, ForwardBatchInfoQwen35
from .prewarm import Qwen35PrewarmSpec

class _Qwen35Built:
    """实现 BuiltMegakernel：L2 契约 ↔ L3 原生的桥，自身不做计算，只做字段翻译 + 转调。"""
    widths: tuple[int, ...]
    graph_ownership: str = "MEGAKERNEL"
    draft_loop = None        # 此 Qwen 示例只声明普通 decode
    fused_draft = None
    draft_extend = None
    begin_draft_round = None

    def __init__(self, model: Qwen35MegaKernel, ctx):
        self._m = model
        self.widths = ctx.widths
        self.graph_ownership = "MEGAKERNEL"

    def summary(self) -> str:
        return (f"qwen3_5_moe tp={self._m.tp_size} ep={self._m.ep_size} "
                f"layers={self._m.num_layers} widths={self.widths}")

    # plan：只做「能不能跑 mega 路径」的决策，不构造 view（view 由 L2 的 _Dispatch 填）。
    # 该示例的能力限普通 decode；GLM NextN 独立注册。
    def plan(self, input_ids, facts, *a, **kw) -> Step | None:
        if facts.mode != "decode" or facts.rows not in self.widths:
            return None
        return Step(mode="decode", rows=facts.rows)

    # forward：签名与 L2 的 _Dispatch 对齐（见 §3.6）——
    #   built.forward(step, original, input_ids, positions, forward_batch, *a, **kw)
    def forward(self, step: Step, original, input_ids, positions, fbi, *a, **kw):
        return self._m.forward(fbi, step.rows, *a, **kw)

# ── 构建入口：binding.install 里 spec.build(model, model.config, ctx) 调用 ──
def _build(model, hf_config, ctx) -> BuiltMegakernel:
    args = ModelArgsQwen35.from_hf_config(hf_config)
    mk = Qwen35MegaKernel(args, weight_dict=model.state_dict(),   # 零拷贝引用
                          tp_size=ctx.tp_size, tp_rank=ctx.tp_rank,
                          ep_size=ctx.ep_size, ep_rank=ctx.ep_rank)
    mk.set_prewarm_buckets(ctx.decode_bs)                          # I1 注入的 bucket
    return _Qwen35Built(mk, ctx)

# ── 禁用原因：返回非空即拒绝接管（各 rank 都报，不静默）──
def _model_disable_reasons(model, hf_config) -> list[str]:
    reasons = []
    if getattr(hf_config, "num_experts", 0) <= 0:
        reasons.append("qwen3_5_moe: num_experts must be > 0")
    if hf_config.hidden_size % 128 != 0:
        reasons.append(f"hidden_size {hf_config.hidden_size} not 128-aligned")
    return reasons

def _config_disable_reasons(server_args, hf_config) -> list[str]:
    reasons = []
    if server_args.enable_torch_compile:
        reasons.append("torch.compile is not supported on the mega path")
    if server_args.speculative_algorithm:
        reasons.append("this Qwen example only implements ordinary decode")
    return reasons

def _prepare(built: BuiltMegakernel, view) -> None:
    # T9 触发：绑定 KV 视图 + SHMEM；L3 只认 view 协议
    built._m.bind_kv_view(view.kv)       # L2 已校验的模型视图
    built._m.bind_shmem(view.shmem)

def _load_tensor(state_dict: dict, module, name: str, tensor) -> None:
    state_dict[module.map_weight_name(name)] = tensor    # HF name → MK name

SPEC = NpuMegakernelSpec(
    name="qwen3_5_moe",
    api_version=NPU_API_VERSION,
    requires=QWEN_TP_REQUIREMENTS,  # TP-only / dtype / 图约束
    devices={   # per-SoC；widths 是 MK 允许的 rows 集合
        "Ascend910B4": DeviceLimits(widths=(1, 2, 4, 8, 16, 32), tp_sizes=(1, 2, 4, 8)),
        "Ascend910B3": DeviceLimits(widths=(1, 2, 4, 8, 16),    tp_sizes=(1, 2, 4)),
    },
    features=frozenset({
        Feature.MEGAKERNEL_OWNED_GRAPH,  # 本例使用 TP，EP=1
        # Qwen 普通 decode 没有 GLM NextN 的 draft entries。
    }),
    numerics=Numerics(...),
    build=_build,
    model_disable_reasons=_model_disable_reasons,
    config_disable_reasons=_config_disable_reasons,
    prepare=_prepare,
    load_tensor=_load_tensor,
    tokens_per_request=lambda m: 1,          # decode 每请求 1 token
    kv_reserve_extra=lambda args: 0,         # GQA 无 indexer buffer
    graph_ownership="MEGAKERNEL",
)
```

---

### B.2 步骤 2 · L3 · `models/qwen3_5_moe/{model.py, graph.py, model_args.py}`

```python
# ── model_args.py：HF 配置 → MK 超参 + ForwardBatchInfo ──
@dataclass
class ModelArgsQwen35:
    num_layers: int; hidden_size: int; num_heads: int; num_kv_heads: int
    head_dim: int; num_experts: int; num_experts_per_tok: int; moe_intermediate_size: int
    tp_size: int = 1; ep_size: int = 1

    @classmethod
    def from_hf_config(cls, hf) -> "ModelArgsQwen35":
        # L2 不应手工映射 50 个字段（对应 §4.3 M1 的同类改动）
        return cls(hf.num_hidden_layers, hf.hidden_size, hf.num_attention_heads,
                   hf.num_key_value_heads, hf.head_dim, hf.num_experts,
                   hf.num_experts_per_tok, hf.moe_intermediate_size)

@dataclass
class ForwardBatchInfoQwen35:
    # 与 GLM 的 D1–D11 同构，但 GQA 无 indexer 字段（D9 缺省）
    k_cache: list; v_cache: list          # D1 / D2（GQA 有独立 V，MLA 是 []）
    block_tables: Any; slot_mapping: Any  # D3 / D4
    kv_seq_len: Any; q_seq_len: Any       # D5 / D6
    sin_cos_cache: Any                    # D8
    num_blocks: int; num_tokens: int      # D10 / D11
    mask_type: int = 1                    # D7 的派生（decode 时无 mask，默认 1）
    graph_ownership: str = "MEGAKERNEL"   # §4.3 M2

# ── model.py：MK 原生实现，零 sglang import ──
class Qwen35MegaKernel:
    def __init__(self, args, weight_dict=None, tp_size=1, tp_rank=0, ep_size=1, ep_rank=0):
        self.args = args
        self.tp_size, self.tp_rank = tp_size, tp_rank
        self.ep_size, self.ep_rank = ep_size, ep_rank
        self._prewarmer = None
        self._prewarm_buckets: list[int] = []
        self.graph_cache = GraphCache()          # 仅方案 1；方案 3 由 SGLang _graphs 持有（§5.0）
        self.layers = build_layers(args, tp_rank, ep_rank)   # layers/ 注册表装配

    def set_prewarm_buckets(self, decode_bs) -> None:
        self._prewarm_buckets = list(decode_bs or [])


    def can_run(self, fbi, input_ids) -> bool:
        # 「这个 shape 能不能跑」的判断留在 L3（对应 §4.3 M3）
        return fbi.num_tokens in self._prewarm_buckets or fbi.num_tokens <= 32

    def forward(self, fbi, rows, *a, **kw):
        out = self._run_or_build(fbi, rows)     # miss path 内部调 build_graph_for
        self._maybe_lazy_prewarm(fbi, rows)     # 首个 forward 后触发
        return out

    def _maybe_lazy_prewarm(self, fbi, rows):
        if self._prewarmer is not None:
            return
        from mega_runtime.cache.prewarm import PrewarmDriver      # L4，非 sgl_npu_mega
        self._prewarmer = PrewarmDriver(
            engine=self.graph_engine, spec=Qwen35PrewarmSpec(self.args), template=fbi)
        self._prewarmer.prewarm(self._prewarm_buckets)

# ── graph.py：DAG 构建，复用 L4 的 DAGCapture ──
def build_graph_for(self, fbi, num_tokens):
    from mega_runtime.capture import DAGCapture
    cap = DAGCapture()
    with cap.capture() as dag:
        for layer in self.layers:
            layer.forward(fbi, num_tokens)
    return dag.build(), self._cache_key(fbi, num_tokens)
```

---

### B.3 步骤 3 · L3 · `models/qwen3_5_moe/prewarm.py`

```python
from mega_runtime.cache.prewarm import FieldClassification, SynthesizedInputs
from mega_runtime.cache.key import BaseGraphKey, GraphKey

@dataclass(frozen=True)
class Qwen35GraphKey(BaseGraphKey):
    """公共默认字段来自 BaseGraphKey；本模型暂不追加字段。"""
    ns: str = "qwen35.target"

class Qwen35PrewarmSpec:
    """只实现 4 个回调；staging / 校验 / 缓存管理全由 L4 PrewarmDriver + Engine 负责。"""
    def __init__(self, args: "ModelArgsQwen35"):
        self.args = args

    # ⑤ 字段分类：token 缩放 / 每请求 / 持久地址 / 忽略 / 覆盖
    def field_classification(self) -> FieldClassification:
        return FieldClassification(
            token_scaled=frozenset({"slot_mapping", "sin_cos_cache"}),
            request=frozenset({"q_seq_len", "kv_seq_len", "block_tables"}),
            persistent=frozenset({"k_cache", "v_cache"}),
            ignored=frozenset({"mask"}),
            overridden=frozenset({"num_tokens", "num_blocks"}),
        )

    # ⑥ 按目标 shape 合成输入（模板几何兜底，不假设字段存在）
    def synthesize(self, num_tokens: int, template) -> SynthesizedInputs:
        batch = num_tokens // self.tokens_per_request(template)
        fbi = replace(template,
                      slot_mapping=torch.zeros(num_tokens, 1, dtype=torch.int64, device="npu"),
                      q_seq_len=torch.ones(batch, dtype=torch.int32, device="npu"),
                      num_tokens=num_tokens)
        return SynthesizedInputs(
            fbi=fbi,
            input_ids=torch.zeros(num_tokens, dtype=torch.int64, device="npu"),
            positions=torch.arange(num_tokens, dtype=torch.int64, device="npu"))

    # ⑦ 缓存键：返回完整 GraphKey；模型用 BaseGraphKey 子类填字段，引擎只取 hash。
    def cache_key(self, fbi, num_tokens: int) -> GraphKey:
        a = self.args
        return Qwen35GraphKey(
            batch_size=int(fbi.q_seq_len.shape[0]),
            seq_len=self.tokens_per_request(fbi),
            num_blocks=int(fbi.num_blocks),
            mask_type=int(fbi.mask_type),
            num_tokens=num_tokens,
            num_layers=a.num_layers, num_heads=a.num_heads,
            num_kv_heads=a.num_kv_heads, head_dim=a.head_dim,
            hidden_size=a.hidden_size, num_experts=a.num_experts,
            top_k=a.top_k, intermediate_size=a.intermediate_size,
            expert_weight_dim=a.expert_weight_dim, vocab_size=a.vocab_size,
            max_position_embeddings=a.max_position_embeddings,
            tp_size=a.tp_size, layers_to_capture_hash=a.layers_to_capture_hash,
        ).to_graph_key()

    # 这个 Qwen 示例每请求 1 行；GLM 的 verify 宽度在 §7.6 定义。
    def tokens_per_request(self, template) -> int:
        return 1
```

---

### B.4 步骤 4 · L3 · `layers/attention/gqa.py` + `operators/moe/topk.py`

```python
from sgl_npu_mega.layers.registry import register_layer      # L3 自有注册表
from sgl_npu_mega.operators.registry import register_operator

@register_layer("qwen35_gqa_attention")
class Qwen35GqaAttention:
    """GQA：num_kv_heads 组 KV 被 num_heads/num_kv_heads 个 Q 头共享。"""
    def __init__(self, cfg, tp_rank: int):
        self.cfg, self.tp_rank = cfg, tp_rank

    def forward(self, fbi, num_tokens: int):
        # 只依赖 torch + mega_runtime，零 sgl_npu_mega 内部 import
        from mega_runtime.kv.kv_cache import gather_kv
        k, v = gather_kv(fbi.k_cache, fbi.v_cache, fbi.block_tables, fbi.slot_mapping)
        ...   # rope → flash attention → o_proj
        return out

@register_operator("qwen35_moe_topk")
def qwen35_moe_topk(logits, top_k: int):
    ...   # 路由 top-k，纯 torch
    return indices, weights

# ── 模型侧按名字取用（配置对象化，避免硬编码类名）──
#   self.attn = get_layer("qwen35_gqa_attention")(cfg, tp_rank)
#   self.topk = get_operator("qwen35_moe_topk")
```

> 约束：`layers/` 与 `operators/` 严格零 `sgl_npu_mega` 内部 import（注册表是 L3 自有的 `layers/registry.py`，不属于 `plugins/`）。新增算子只增文件 + 一行装饰器。

---

### B.5 步骤 5 · L2 · `sgl_npu_mega/plugins/plugin.py`

```python
SPECS = (
    ("GlmMoeDsaForCausalLM", None, "sgl_npu_mega.models.glm5_2.spec:SPEC"),
    ("GlmMoeDsaForCausalLMNextN", None, "sgl_npu_mega.models.glm5_2.spec:SPEC_MTP"),
    # ↓ 新增：只加这一行。registry 三层键天然支持多模型
    ("Qwen3_5MoeForCausalLM", None, "sgl_npu_mega.models.qwen3_5_moe.spec:SPEC"),
)
# PLATFORM_HOOKS 表保持不动：它是一次性补平台空方法，与模型数量无关（§4.5 关键结论）
```

---

### B.6 步骤 6 · L2 · `sgl_npu_mega/plugins/kv_pool.py`

> 与 §3.8.0 同一原则：**子类化 in-tree pool（`NPUMHATokenToKVPool`），显存仍由 SGLang 分配，L2 不自管**。这里只换类 + 加校验 + 按 arch 分派。

```python
class NpuGqaKvPool(NPUMHATokenToKVPool):
    """GQA 布局：k_cache/v_cache 分离，无 indexer buffer，无 656-byte packed 行。"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._validate_pool()

    def _validate_pool(self):
        assert self.head_dim == 128
        assert self.k_cache[0].dtype in (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
        ...

# REPLACE 目标：KVCacheConfigurator._build_ascend_mha_kv_pool（不是 _mla_）
# 原因（§1.3 I6）：ascend 分支按 use_mla_backend 二选一——
#   use_mla_backend=True  → _build_ascend_mla_kv_pool()（GLM-5.2 走这条）
#   use_mla_backend=False → _build_ascend_mha_kv_pool()（GQA 模型走这条）
# 两个方法都硬编码 in-tree pool 类，get_kv_pool_cls 在该分支不参与。
_ORIGINAL_BUILD_MHA = KVCacheConfigurator._build_ascend_mha_kv_pool

def _build_ascend_mha_kv_pool(self, *, max_total_num_tokens):
    # ① 按 arch 分派：非本插件接管的模型 → 原样返回 in-tree 结果
    archs = getattr(self.model_config, "architectures", []) or []
    if not wants_custom_pool(self, archs):  # 公共判定：显式启用、角色、架构与请求布局均匹配
        return _ORIGINAL_BUILD_MHA(self, max_total_num_tokens=max_total_num_tokens)

    # ② GQA 模型：走自己的 pool 子类。
    #    参数必须与 in-tree `_build_ascend_mha_kv_pool` 逐项一致（§3.8 同一原则），
    #    特别是 head_num 的算法与 modelslim_cache_layout，否则 drop-in 会丢功能。
    return NpuGqaKvPool(
        max_total_num_tokens,
        page_size=self.pool_page_size,
        dtype=self.kv_cache_dtype,
        head_num=self.model_config.get_num_kv_heads(
            get_parallel().attn_tp_size, get_parallel().attn_dcp_size
        ),
        head_dim=self.model_config.head_dim,
        layer_num=self.layer_info.num_effective_layers,
        device=self.device,
        enable_memory_saver=get_exec().features.enable_memory_saver,
        start_layer=self.layer_info.start_layer,
        end_layer=self.layer_info.end_layer,
        modelslim_cache_layout=self.modelslim_cache_layout,
    )
```

> **MLA 模型（GLM-5.2）走的是另一个方法**：`_build_ascend_mla_kv_pool`（§3.8），由同一张 `PLATFORM_HOOKS` 表注册第二条 REPLACE。两者互不干扰——分派由 in-tree 的 `use_mla_backend` 决定，L2 不需要自己判。
>
> 若某 fork 的 ascend 分支只对 MLA 模型进入（GQA 落到 `else` 走 `get_kv_pool_cls`），则 GQA 侧应改挂 `get_kv_pool_cls` 的平台钩子——判定方法见 §1.3「钩子可达性」：**先确认调用点分支顺序**。

---

### B.7 步骤 7 · L2 · `sgl_npu_mega/plugins/metadata.py`

```python
def build_forward_batch_info(batch, mr) -> ForwardBatchInfo:
    if mr.model_config.architectures[0] == "Qwen3_5MoeForCausalLM":
        return _build_qwen35_fbi(batch, mr)      # 20–50 行分支
    return _build_glm52_fbi(batch, mr)           # 现有实现

def _build_qwen35_fbi(batch, mr) -> ForwardBatchInfoQwen35:
    pool = mr.token_to_kv_pool
    return ForwardBatchInfoQwen35(
        k_cache=pool.k_cache, v_cache=pool.v_cache,   # 直接引用，零拷贝
        block_tables=_block_tables(batch, mr),        # 去掉 .max().item() 的 D2H 同步
        slot_mapping=batch.out_cache_loc.view(-1, 1).to(torch.int64),
        kv_seq_len=batch.seq_lens.to(torch.int32),
        q_seq_len=torch.ones_like(batch.seq_lens, dtype=torch.int32),
        sin_cos_cache=pool.sin_cos_cache,
        num_blocks=pool.size // pool.page_size + 1,
        num_tokens=int(batch.input_ids.numel()),
        mask_type=_mask_type_of(batch),              # decode → 1（D7 的派生）
        # graph_ownership 由 M2（§4.3）新增到 ForwardBatchInfo；
        # 若该改动未落地，则改由 built.graph_ownership 传递（见 §3.3）
        graph_ownership="MEGAKERNEL")
```

---

### B.8 步骤 8 · L2 · `sgl_npu_mega/plugins/test_contract.py`

```python
# 每个模型一份白名单：列出它读了 SGLang 的哪些属性路径（契约面，改名即断）。
SGLANG_READS = {
    "qwen3_5_moe": {
        "sglang.srt.model_executor.forward_batch_info.ForwardBatch": {
            "input_ids", "positions", "seq_lens", "out_cache_loc",
            "req_pool_indices", "forward_mode", "spec_info"},
        "sglang.srt.mem_cache.memory_pool.NPUMHATokenToKVPool": {
            "k_cache", "v_cache", "size", "page_size", "sin_cos_cache"},
        "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator": {
            "_build_ascend_mla_kv_pool"},
        "sglang.srt.runtime_context": {"get_parallel", "get_spec", "get_exec"},
    },
    # "glm5_2": { ... }   ← 已有
}

# AST 检查：遍历 L2/L3 源码，所有对上述类的属性访问必须落在白名单内
# （多读 = 契约面扩大，需显式更新白名单）。
def test_sglang_reads_are_whitelisted():
    import ast, pathlib
    allowed = SGLANG_READS["qwen3_5_moe"]
    for py in pathlib.Path("sgl_npu_mega").rglob("*.py"):
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and _owner_is_sglang_type(node):
                owner, attr = _resolve_owner(node)
                assert attr in allowed.get(owner, set()), \
                    f"{py}:{node.lineno} reads {owner}.{attr} outside SGLANG_READS"

# 另一条守卫：L3 的 import 白名单（只允许 plugins.spec）
def test_l3_imports_only_spec():
    for py in pathlib.Path("sgl_npu_mega/models").rglob("*.py"):
        for mod in _imports(py):
            if mod.startswith("sgl_npu_mega.plugins"):
                assert mod == "sgl_npu_mega.plugins.spec", f"{py} imports {mod}"
```

---

### B.9 与 GLM-5.2 的差异对照表

| 文件 | GLM-5.2 | Qwen3.5-MoE | 性质 |
|---|---|---|---|
| `models/<arch>/spec.py` | `_Glm52Built` + `SPEC` | `_Qwen35Built` + `SPEC` | **新写**（结构复用，字段翻译不同） |
| `models/<arch>/{model,graph,model_args}.py` | MLA + DSA + MTP | GQA + MoE | **新写**（方案 3 复用 L4 `DAGCapture`/`Session`；方案 1 才复用 `GraphCache`） |
| `models/<arch>/prewarm.py` | `Glm52PrewarmSpec`（含 indexer 字段） | `Qwen35PrewarmSpec`（无 D9 字段） | **新写**（4 回调，L4 `PrewarmDriver` 复用） |
| `layers/` `operators/` | MLA / DSA indexer / 融合算子 | GQA / MoE topk | **新写**（注册表复用） |
| `plugins/plugin.py` | target、NextN 各一条登记 | Qwen 再加一条 | 注册机制复用 |
| `plugins/kv_pool.py` | packed FP8 MLA 子类 | `NpuGqaKvPool` + 分派分支 | **新写子类**，REPLACE 骨架复用 |
| `plugins/metadata.py` | `_build_glm52_fbi` | 加 `_build_qwen35_fbi` 分支 | **新增分支**（20–50 行） |
| `registry/binding/dispatch/dist`、L1、L4 | — | — | **完全复用，零改动**（`PLATFORM_HOOKS` 需补一条 MHA pool 的 REPLACE，见 §3.2 注释） |