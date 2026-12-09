# blockrt 图捕获/重放/缓存 backend 化 + 单算子混图混跑改造方案

> **📌 状态：设计分析文档（2026-12-07）。** 现行统一口径见 [megakernel-plugin-design.md](megakernel-plugin-design.md)；本文哪些设计点已采用见该文 §0.2.4（backend 化 ✅、单张 `GraphUnit` + `capture_units` ✅、混图 ✅、多引擎扩展 ❌）。
> **不要再当实施依据**：`megakernel/python/blockrt` 与 `python/megakernel` 路径已不存在（现在是 `blade/`）、D1「保留模型自管图」、D3「mk 与原生算子收进同一张 Session」的旧口径、D4 的 `model_execution_backend=megakernel`、`sglang_npu/` 路径。
> 仍可引用：§0.1 方案 3 细化、§4 混图策略、§7 多引擎扩展的设计分析。

> 本文的 blockrt 捕获、重放和缓存仍以 `megakernel/python/blockrt`、`megakernel/python/megakernel` 为准。
> 和 SGLang 的对接以 [SGLang接入.md](SGLang接入.md) 为准，尤其是方案 3（4.2.2 的当前包结构、3.1 的 backend 工厂）。
>
> 和那份文档对齐后的结论：
>
> - 已选取的路径是方案 3：SGLang 的 `DecodeCudaGraphRunner` 仍持有 bucket 和 `_graphs`，插件替换 `resolve_decode_backend` 返回的 backend。
> - 挂载是 `register()` 里的 `HookRegistry.AROUND`。不改 `runner_backend/utils.py` 里 `device == "npu"` 的提前返回。`capture_one` 的调用循环不用改。
> - 插件 backend 继承 `NPUCudaGraphBackend`。捕获和重放用同一个校验。通过时 `replay` 走 `Session.run`；同一 `shape_key` 上仍留着父类的 NPU graph，校验失败时重放它。同一次 forward 不混用。`can_run` 看 `_graphs`。详见 §4 和 §11。插件类是 `MegaGraphBackend`，不另建 `capture_backend.py`。
> - 不走 `megakernel-native` / `capture_fixed`。那条路径录的是原生算子，和方案 3 的整 step 图不是同一张。
> - 下文图里的 `sglang_npu/` 是旧工作区路径。当前对照代码在 `/Users/yinghaoli/Workspace/infra_proj/sglang_npu` 与 `npu-mega-oss/sglang`、`npu-mega-oss/megakernel/python`。插件包结构见 SGLang接入.md 4.2.2。

## 0.1 按当前代码细化的方案 3，以及待确认项

`sglang_npu` 里现在是三条互斥入口，不是一个 backend：

- `model_execution_backend == "megakernel"`：旧工作区的 `ModelRunner.init_cuda_graphs` 在约 1003–1013 行把 `capture_decode_cuda_graph` 置为 false。当前 `npu-mega-oss/sglang` 的 `init_cuda_graphs` 在 `model_runner.py:1265`，没有这几行。整步图仍可由 `forward_megakernel` 用 blockrt `DAGCapture` 和 `ModelCache` 自管。
- `model_execution_backend == "megakernel-native"`：`maybe_init_megakernel_compiler` 调用 `install_compiler(model, capture=True)`（约 666–672 行）。`NPUCudaGraphBackend.capture_one` 若存在 `_native_compiler`，走 `compiler.capture`，图对象放进 `_graphs[shape_key]`（`npu_cudagraph_backend.py` 约 146–157 行）。这是单算子 / region 捕获，不是整 step `DAGCapture`。
- 其他：`capture_one` 用 `torch.npu.graph` 录 SGLang 原生 forward。

方案 3 要的是 SGLang runner 的外壳。MK 接得住的 shape 用 §4 的一张 Session；接不住的 shape 用父类的整张 NPU graph。挂载方式见 §11：`register()` 用 `HookRegistry.AROUND` 换掉 `resolve_decode_backend` 的返回值；插件继承 `NPUCudaGraphBackend`，重写 `capture_one`、`can_run` 和 `replay`。插件类是 `MegaGraphBackend`。

下面几项已确认（2026-11-23）。按这些写后续设计，不再并列成未决选项。

| 编号 | 决定 |
| --- | --- |
| D1 | 做方案 3：SGLang runner 持有 bucket 和 `_graphs`，插件的 `capture_one` 录 MK 整 step。现有 `megakernel` 自管图和 `megakernel-native` 单算子路径先留着，不在这一步删掉。 |
| D2 | 不改 `resolve_decode_backend` 的源码。在插件 `register()` 里用 `HookRegistry.AROUND` 包住它。NPU 且插件启用时返回插件 backend，否则调用原函数。 |
| D3 | 本期就要在同一次 `capture_one` 里把整 step 的 `mk_*` 和原生算子收进同一张 Session。做法见 §9，不再另存一张 DirectGraph。 |
| D4 | 继续使用 `model_execution_backend=megakernel`。拿掉 `ModelRunner.init_cuda_graphs` 里因此把 `capture_decode_cuda_graph` 置为 false 的几行，让 SGLang 图捕获还能跑。 |

`capture_backend.py` 仍未创建。按 D2，它不负责自己挂上，只提供 `NPUCudaGraphBackend` 的子类；挂载发生在 `register()` 的 AROUND 钩子里。按 D3，MK 接得住的那一次 `capture_one` 要把整 step 的 `DAGCapture` 和原生算子收进同一张 Session，不另存 DirectGraph。同一 `shape_key` 上再留父类的 NPU graph，供同一次校验在重放时失败的 batch 使用。同一次 forward 只重放一种。接不住的 shape 只留这张 NPU graph。按 D4，`init_cuda_graphs` 不能再因为 backend 名字是 `megakernel` 就跳过捕获。

这一步内部怎么组图，策略在 §4，图示和伪代码在 §9。§8 是对比过的候选和收紧过程，其中「Eager 留在图外按原函数重放」「用 `torch.npu.graph` 把多段包起来」「把 DirectGraph 的 `_Scope` 另存一张图」都不再采用。

> 目标：一个 `shape_key` 可以同时留下 Session 和一张 NPU graph，同一次 forward 只重放其中一种。捕获和重放调用同一个 `target_supported` / `forward_ready`。校验通过且记录没有被拆开就 `Session.run`。同一 key 上仍可能出现非 greedy、带 embedding、带 proxy，或 draft 的 scheduler batch 不满足 `can_decode`，这时重放留下的那张 NPU graph，不把 Session 套进 NPU graph。记录被标量读回或 kind 1 拆开时也重放这张 NPU graph。Session 内部：有 schema 的算子用 `DAGGraph` 只记录；没有 schema 的设备算子用 `Eager` 真实执行，一次 launch 一个 OpNode。两种节点在同一张图里，一次 `Session.run` 发出去，不再合并。
>
> 本文的 blockrt 与 megakernel 代码位置以本仓 `python/blockrt`、`python/megakernel` 为准。SGLang 调用点以 `npu-mega-oss/sglang` 为准。下文若出现 `sglang_npu/`，只表示旧工作区里的同一棵树。

---

## 0. 术语与两条现状路径

当前仓库存在**两套相互独立的捕获体系**，选型互斥（由 `model_execution_backend` 决定）：

| 路径 | 触发 | 捕获引擎 | 图所有权 | 架构 |
| --- | --- | --- | --- | --- |
| **blockrt 整图** | `--model-execution-backend megakernel` | blockrt `DAGCapture` → C++ `Session` | blockrt `ModelCache` | 整模型（`Glm52MegaKernel`） |
| **compile_graph 单算子** | `--model-execution-backend megakernel-native` 或 torch.compile | megakernel `_direct.capture` → `DirectGraph`/`PackedGraph` | `_PLANS`（`megakernel/_runtime.py`） | FX 单 region / 单算子 |

两条路径**不共享图、不共享缓存、不共享捕获引擎**。本文的核心工作就是把它们统一到一个
backend 抽象下，并能混图混跑。

下图给出两条现状路径在 SGLang 运行栈中的**位置与归属**（每条链标注了函数所在文件:行号）：

```mermaid
flowchart TB
    subgraph SGLang["SGLang 运行栈 sglang_npu"]
        MR["model_runner.py:666 maybe_init_megakernel_compiler"]
        GPR["decode 图 runner / NPUCudaGraphBackend npu_cudagraph_backend.py:41"]
    end

    subgraph B1["路径① —— blockrt 整图 (megakernel)"]
        M1["glm4_moe.py:1829 forward_megakernel"]
        M2["glm5_2.py:469 __capture"]
        M3["tracer.py:20 DAGCapture → OpNode"]
        M4["runtime/__init__.py:297 MegakernelRuntime.build → C++ Session"]
        M5["model_cache.py:162 ModelCache"]
        C1[["C++ Session (依赖调度/静态融合)"]]
    end

    subgraph B2["路径② —— compile_graph 单算子 (megakernel-native / torch.compile)"]
        N1["model_runner.py:672 install_compiler(capture=True)"]
        N2["compiler_backend.py:32 MegaKernelBackend.__call__"]
        N3["backend.py:76 compile_backend (Dynamo)"]
        N4["_direct.py:455 capture → DirectGraph"]
        N5["_runtime.py _PLANS 缓存"]
    end

    MR -- "旧树 model_runner.py:1003-1013 曾关闭 SGLang 图；当前 init_cuda_graphs 在 1265 行，没有这段" --> B1
    MR -- "model_execution_backend=megakernel-native → 由 SGLang runner 驱动" --> B2
    B1 -. "NPUCudaGraphBackend._graphs 不生效" .- GPR
    B2 --> GPR
```

图归属结论（§1.5 详述）：路径①的图**完全属于 blockrt**（C++ Session + ModelCache），
SGLang 关闭自己的 `capture_decode_cuda_graph`；路径②的图属于 SGLang runner 驱动的
DirectGraph/`_PLANS`。`model_execution_backend` 二选一，**同一模型上不叠加**。

---

## 1. 现状一：blockrt 整图的捕获/重放/缓存

### 1.1 捕获（`DAGCapture`）

- 切入点：`Glm52MegaKernel.__capture`（`blockrt/models/glm_5_2/glm5_2.py:469`）
  `with DAGCapture() as cap:` 包住 `self.model.model(...)` 与 `lm_head(...)`，
  跑一次 forward，然后 `cap.build(device_id=..., **moe_callback_options)`。
- 拦截机制：`DAGCapture.__enter__`（`blockrt/runtime/tracer.py:74`）把 `self` 写进
  contextvars `_capture_ctx`。每个自定义 op（`torch.ops.mk_ascendc.*`/`mk_triton.*`）实现里
  `ctx = _get_capture_context()`（`blockrt/runtime/registry.py:21`）——**活跃就只记录不执行**，
  否则走 pybind 跑内核（见 `ops/ascendc/abs.py:33`）。
- 记录内容：`DAGCapture.record`（`tracer.py:85`）组装 `OpNode`，**隐含按 tensor 身份建生产者→消费者边**；
  被下游消费的中间量 `storage.resize_(0)` 归还（`tracer.py:111`）；`cap.retain_output(...)`
  （`tracer.py:144`）保活图输出。每个 op 还带 `kernel_bundle`（预编译 `.o`/schema）。

### 1.2 构建（DAG → C++ Session）

- `cap.build` → `MegakernelRuntime.build(dag)`（`blockrt/runtime/__init__.py:297`）：
  1. 遍历 OpNode，`GlobalKernelCache` 编译缓存 + `aclrt_registry_triton_op` 注册 schema/tiling（L307/L135）;
  2. 汇总所有输入/输出张量为 `SessionDesc`（`_extract_session_desc`，L172），地址按「图内/边界」——
     `resize_(0)` 释放的中间量 `addr=0`（回收池），保留输出用真实 `data_ptr`（External）;
  3. `create_session(desc)` + `session.build()`（L312-318）：**C++ 端构图、依赖调度、静态融合、MoE tile 调度**全在 C++ `Session`。

### 1.3 缓存（`ModelCache`）

- `Glm52MegaKernel.forward`（`glm5_2.py:637`）：`compute_graph_cache_key(forward_batch_info, input_ids)`
  → `model_cache.get_graph(key)`，MISS 则 `build_graph_for`（捕获+编译+insert），HIT 则直接 replay。
- `GraphCacheKey`（`blockrt/models/model_cache.py:47`）：**static 字段**（模型结构）+ **runtime-varying 字段**
  （batch_size / seq_len / num_blocks / mask_type / num_tokens），后两者变化即重建——这是按 **shape** 缓存。
- FIFO 淘汰 + `pin()` 预热固定 + 淘汰回调（`model_cache.py:162`，容量 16）。
- 输出句柄：`_graph_outputs[key.hash()] = (outs, last_hidden_states)`（`glm5_2.py:567`）。

### 1.4 重放

- `graph._run_with_static_tuning()`（`glm5_2.py:685`）：静态调度下首次先 `_warmup_static()` 校准静态队列
  （跨 TP 取最慢，`runtime/static_tuning.py`），然后 `run()`。
- `run()`（`runtime/__init__.py:341`）= `self._session.run(current_stream)`：**不再跑模型 Python forward**。
- 动态输入：prewarmer 的 `sync_inputs` 把本 step 的 KV/slot 拷进固定 staging buffer 再 replay
  （`glm5_2.py:666` / `prewarm.py`）。

### 1.5 现状小结（blockrt）

- **图所有权在 blockrt 侧**（C++ Session + ModelCache + 固定 buffer + replay），SGLang 完全不参与。
- 旧工作区曾在 `model_runner.py:1003-1013` 把 `capture_decode_cuda_graph` 置为 `False`。当前 `npu-mega-oss/sglang` 的 `init_cuda_graphs` 在 `model_runner.py:1265`，没有这段。
- 局限：整图为模型耦合（模型 forward 用 blockrt op 手写），无法用单个 MK 算子替换局部 region，
  也无法与 SGLang eager 算子混跑。

blockrt「捕获 → 构图 → 缓存 → 重放」的完整时序（关键节点标注文件:行号）：

```mermaid
sequenceDiagram
    participant R as SGLang model_runner
    participant F as Glm52MegaKernel.forward (glm5_2.py:637)
    participant DC as DAGCapture (tracer.py:20)
    participant RT as MegakernelRuntime (runtime/__init__.py:62)
    participant MC as ModelCache (model_cache.py:162)
    participant RK as C++ Runtime/Session

    R->>F: forward(fbi, input_ids, positions)
    F->>MC: compute_graph_cache_key(fbi, ids) → key
    alt key 命中
        MC-->>F: get_graph(key) HIT
        F->>RK: _run_with_static_tuning() (glm5_2.py:685)
        RK-->>R: 输出（不再跑 Python forward）
    else key 未命中 (MISS)
        F->>DC: with DAGCapture(): run model.forward + lm_head (glm5_2.py:469)
        DC->>DC: record() 逐 op 建 OpNode / 中间量 resize_(0) (tracer.py:85/111)
        F->>DC: cap.build() (tracer.py:163)
        DC->>RT: MegakernelRuntime.build(dag) (runtime/__init__.py:297)
        RT->>RT: _extract_session_desc (L172) + 注册 kernel/schema
        RT->>RK: create_session(desc) + session.build() (L308/312)
        RT-->>F: MegakernelRuntime(graph)
        F->>MC: insert(key, graph) + _maybe_lazy_prewarm (glm5_2.py:574)
        MC-->>F: 返回当前 step 输出
    end
```

---

## 2. 现状二：compile_graph 单算子入 blockrt 图

### 2.1 触发链路

- `--model-execution-backend megakernel-native` → `model_runner.py:667`
  `install_compiler(self.model, capture=True)`（`hardware_backend/npu/megakernel/compiler_backend.py:99`）
  → `CaptureCompiler`（整模型 native）——这是「整模型 native」，与 blockrt 无关。
- **单算子/单 region 路径是 torch.compile 的 Dynamo backend**：
  `megakernel.backend.compile_backend(gm, example_inputs)`（`megakernel/backend.py:76`），注册为
  `torch_dynamo_backends` entry point（`megakernel/setup.py:93`）。
  SGLang 侧封装：`MegaKernelBackend.__call__`（`hardware_backend/npu/megakernel/compiler_backend.py:32`）
  → `megakernel.compile_backend(graph, example_inputs)`。

### 2.2 DirectGraph 捕获（单 region）

- `backend.py`：`specialize_inputs` 拆 FX graph + 例（L79），`pack_swiglu`/`PackedGraph`（融合，L91-92），
  `_Graph` 包住（L28）。首调 `capture(self.forward, args)`（`megakernel/_direct.py`）→ `DirectGraph`。
- `DirectGraph`（`_direct.py:313`）：记录实际 Torch dispatch/launch（复用 `_trace.CallGraph`），
  按依赖折叠成 `_Scope`（`_direct.py:205`，一次 native launch）——**单 region 内的算子被录成一个
  MK 原生 launch 的 DAG**。
- SDK 资源 / 全局属性：`_launch_capture.observe_launches`、`compile_static_capture`（准备 descriptor/bin）。
- 缓存：`_PLANS[(cache_id, stream)]`（`megakernel/_runtime.py`，`backend.py:54/61`）——按 region + 流缓存。

### 2.3 PackedGraph 融合

- `megakernel/fusion.py:81`：把一批算子（如 SwiGLU + residual）打包成单 launch（`pack_swiglu`）。
- `_fx.py`、`_triton_mixed.py` 等做 FX 重写与 Triton 混合。

### 2.4 现状小结（compile_graph）

- 粒度为 **FX region / 单算子**，可作用于任意模型的局部（经 torch.compile），但**没有整模型图所有权**、
  没有 shape 维度的整图缓存（`_PLANS` 是 region+stream 级）。
- 与 blockrt 整图**体系隔离**：一个管整模型（C++ Session），一个管 FX 单 region（DirectGraph）。

---

## 3. 改造方向：把 blockrt 整图改造成 backend 形式

目标：让 blockrt 的「捕获/重放/缓存」对齐 SGLang 的
`BaseCudaGraphBackend` 抽象（`sglang_npu/.../runner_backend/base_cuda_graph_backend.py:28`），
从而：`model_execution_backend` 一套开关、SGLang 的 decode graph runner 统一驱动、blockrt 作为
一个 backend 插件被调用。

改造的核心原则（贯穿全文，多引擎论证见 §7.1）：

> **实现位置：单张图归 blockrt，多张图归 backend。控制权归推理引擎。**
> blockrt 保留图 IR、执行引擎，以及一张图的 `GraphUnit`（`replay` / `outputs` / `update`）和 `capture_units`。
> **不**把多图容器、FIFO、pin 或预热循环留在 blockrt。多图字典由 backend 持有，bucket、捕获时机和 `cleanup` 由引擎驱动。
> 方案 1 里模型自己的 `ModelCache` 只是 backend 就绪前的过渡，退出时删除，不泛化成 blockrt 的缓存库。

### 3.1 目标 backend 抽象（对齐 base_cuda_graph_backend.py）

```
BaseCudaGraphBackend (ABC)
 ├─ capture_session(stream)          # blockrt：DAGCapture 进入权/捕获上下文
 ├─ capture_one(shape_key, forward_fn, capture_inputs, post_warmup_hook)
 │                                    # backend 持有 _graphs；blockrt 只提供 capture_units
 ├─ can_run(forward_batch, shape_key) # backend：shape_key 是否已有 list[GraphUnit]
 ├─ replay_session()                  # backend：重放前调用 GraphUnit.update
 ├─ replay(shape_key, static_forward_batch, **kwargs)
 │                                    # GraphUnit.replay（Session.run）
 ├─ replay_with_input_update(...)     # GraphUnit.update 后 replay
 └─ cleanup()                         # backend 丢掉对应 list[GraphUnit]，不是 blockrt FIFO
```

### 3.2 目标分层：能力提供方（blockrt）vs 控制方（引擎 backend）

```mermaid
flowchart TB
    subgraph SGL["SGLang 侧（控制方，持有状态）"]
        BB["BlockRTGraphBackend<br/>BaseCudaGraphBackend 实现"]
        SK["_graphs[ShapeKey] 缓存实例<br/>（何时捕获/重放/淘汰、键、fallback）"]
        BB --- SK
    end

    subgraph MK["megakernel/blockrt 仓库（被动能力库，无 SGLang 语义）"]
        IR["图 IR + 执行引擎<br/>DAGCapture (tracer.py:20) / build (runtime/__init__.py:297) / run (L341)"]
        POL["单张 GraphUnit<br/>replay / outputs / update<br/>不含 FIFO、不含 pin"]
        PW["单步地址更新<br/>（由 sync_inputs 收成 GraphUnit.update）"]
        NEU["中立接口：裸张量 + 绑定表<br/>（替代 ForwardBatchInfo 入参）"]
    end

    BB == "实例化并持有" ==> POL
    BB == "按生命周期调用" ==> IR
    BB == "按生命周期调用" ==> PW
    IR --- NEU
```

| 层 | 职责 | 不该有的东西 |
| --- | --- | --- |
| **blockrt 被动库** | 图 IR、构图、融合、执行、单张 `GraphUnit` 的 replay / update | 多图容器、FIFO、pin、bucket、捕获时机、`ShapeKey` |
| **引擎 backend（薄）** | 图的所有权、生命周期控制流、shape 键构造、batch → 裸张量翻译、fallback | 任何构图/融合/执行逻辑 |

### 3.3 关键映射（现在 blockrt 内部 → backend 方法）

| blockrt 现状 | 位置 | backend 方法 | 说明 |
| --- | --- | --- | --- |
| `DAGCapture.__enter__/__exit__` | tracer.py:74/78 | `capture_session` | 捕获上下文进出权 |
| `cap.build(...)` | tracer.py:163 | `capture_one` | DAG→Session→按 `shape_key` 缓存 |
| `ModelCache.get_graph(key)` | model_cache.py:201 | `can_run` | 用 `GraphCacheKey` == `shape_key` |
| `compute_graph_cache_key(fbi, ids)` | model_cache.py:117 | shape_key 构造 | 纳入 runner 的 `ShapeKey` |
| `forward` 命中分支 `_run_with_static_tuning` | glm5_2.py:657/685 | `replay` | 只重放，不跑 Python |
| `prewarmer.sync_inputs` | glm5_2.py:666 | `replay_with_input_update` | 动态 KV/slot 写入固定 staging |
| `clear_graph_cache` / 淘汰回调 | model_cache.py:286 | `cleanup` | 释放 C++ Session + 输出 buffer |

映射后各行的**实现归属**（§3.2）：捕获上下文、构图、`_run_with_static_tuning`、单张图的 `update` 留在 blockrt。多图的存取、淘汰时机和键留在 backend。`GraphCacheKey` 退役，由 runner 的 `ShapeKey` 取代；`ShapeKey` 盖不住的维度放在 backend 私有索引，不放进 blockrt。不把 FIFO 或 pin 抽成 blockrt 库。

### 3.4 backend 化后的效果

- **SGLang 的 decode graph runner 统一驱动**：blockrt 不再自己管 `forward` 的缓存分支，
  而是实现 backend 的 `capture_one/can_run/replay`; runner 遍历 `shape_key` 捕获、每步 `can_run` 判定、`replay` 执行。
- **`capture_decode_cuda_graph=False` 的 hack 可去掉**：不再是「两套互斥关一方」，
  而是 blockrt backend 与 `NPUCudaGraphBackend` 一样，作为 runner 的一个可选 backend 被实例化。
- **与现有 `NPUCudaGraphBackend` 同构**：`megakernel-native` 走的 native 捕获也应接同一接口，
  形成「blockrt 整图 backend」与「native/单算子 backend」的统一抽象。
- **多引擎免费搭车（§7）**：因为能力已按 §3.2 分层沉淀为被动库，支持 vLLM 只需再写一份
  薄适配层，图 IR / 融合 / 执行 / 缓存策略零改动复用。

---

## 4. 混图策略

现行策略以本节为准，捕获和 replay 的图示、伪代码在 §9。§8 里的方案 S / N / M / G 是收紧过程中的候选，不再采用。

一个 decode step、一个 `shape_key`，同一次 forward 只重放一种图。

- 校验通过：重放 Session。模型内的 `mk_*`、显式 wrapper、默认 wrapper 收下的原生算子，都是这张图的节点。这次重放不调用 `torch.npu.graph`，也不把 Session 套进 NPU graph。
- 校验不通过：重放同一 `shape_key` 上留下的整张 NPU graph。不建 Session 的 shape 只有这一张。

捕获和重放用同一个实现。target 是 `Binding.target_supported`（greedy、无 embedding、无 pipeline proxy、`batch_size == 1`、token 宽度、`window_fits`）。draft 的 forward batch 形状是 `forward_ready`，`can_decode` 在它上面再加上 scheduler batch 才有的条件（`reqs`、greedy、hot token、hidden 的 dtype 和宽度）。`shape_key` 不含 greedy、embedding、proxy，也不含 draft 的 scheduler batch，所以捕获通过之后，重放仍可能失败。因此只要这次捕获建了 Session，就再调用父类 `capture_one` 留下 NPU graph，并且不把它盖掉。Session 与这张 NPU graph 分开保存。同一次 forward 只重放一种。

`MegaCapture` 的 mode 只决定捕获这一趟是否真实执行算子：

- `mode=DAGGraph`：只记录，不跑 kernel。用于已有 `KernelBundle` 的 `mk_*` 和显式 wrapper。
- `mode=Eager`：捕获时真实执行。`observe_launches` 记下这次设备 launch。一次 launch 一个 OpNode，字段是 name、inputs、outputs、blocks、`provider=captured`，各自带上这次的 function。不记 Python 函数。一个 aten 打出多次 launch 时，按观察顺序各记一个 OpNode，不把它们合成一个 OpNode，也不按这次调用另开一张图。这些 OpNode 已经在同一张 Session 里，一次 `Session.run` 发出去，不再做合并。

两种模式记下来的节点进同一张 Session。`Session::buildOpGraph` 里，`KernelBundle` 节点仍走 `addOpWithShapeInfer`。`provider=captured` 的节点走 `NativeCall` 已经在用的粗粒度 schema，插进同一个 `GraphBuilder`。重放仍是一次 `Session.run`。不另挂一张 FixedGraph，也不把 `capture_fixed` 当作整步录制器。切换 mode 不切图。

`observe_launches` 收来的参数包和 function 随这个 OpNode 留下。图边是这次 launch 的真实输入和输出，后面的 `mk_*` 和内存规划都看这些边。`bindOpHandles` 会先把张量地址填进发射槽；默认路径的算子在这之后把槽改成参数包的设备指针和捕获到的函数。核类型用这次函数的 `KERNEL_TYPE`：1 为 cube，2 为 vector，3 为 mix。指定路径不改槽。参数包里的 placeholder 按包的设备基址重定位；与捕获时 `data_ptr` 相等的槽改成这张 Session 规划后的地址。kind 1 没有 host 参数包，不进图。dynamic 在发射时拷贝这两槽。static 在同一个 graph id 上 Prepare 一次。不另调 `NativeCall.run`。function 仍是捕获时记下的那次 CANN 函数。

target 与 draft 分开。每个通过校验的 `shape_key` 各有一张 Session，draft 不并进 target。draft 的多步 suffix 仍由 `propose_chain` 重放，不折进 `replay(shape_key)`，因为准入还要看 scheduler 的 `batch`。draft runner 用它给逐步 NPU graph 用的同一把 `ShapeKey`（pad 后的 batch 宽度、greedy 变体、attention 变体）交给 `execute_draft_graph`。插件按 `_sessions[shape_key]` 取这张 Session。没有这个键就返回空，同一次 `execute` 再重放这个键上的逐步 NPU graph。不使用最后一次捕获留下的那张。模型前的 `build_batch_info`、模型后的组装输出是主机步骤，留在这次 `Session.run` 的前后，不产生 OpNode。从设备读回标量并据此选择后面的 Python，或者 kind 1 的 launch 落在两组张量算子中间，这次记录不成一张可用的 Session。这个 `shape_key` 重放已经留下的整张 NPU graph，不把拆开的 OpNode 再开一组来重放。每个通过校验的 `shape_key` 各建一张 Session，不因为同一个 role 已经捕获过就省掉。

`build_batch_info`、`mark_complete`、组装 `LogitsProcessorOutput` 不产生节点。它们出现在整段张量节点之前或之后时，replay 在 `Session.run` 的前后按原顺序执行，不另开一张图。若这种主机调用夹在两组张量节点中间，又必须每次 replay 都跑，当前 Session 会在这里断开，否则 replay 无法把它插回原来的位置。GLM5.2 现在的 `build_batch_info` 在模型前，组装输出在模型后，所以仍然是一张 Session。

两条路径按这个算子有没有 `schema_builder` 自动分，不维护一份算子名单。有 schema 的走指定路径：注册 schema 和 tiling，`addOpWithShapeInfer`，发射槽是张量地址，`mode=DAGGraph` 时只记录。没有 schema 的走默认路径：一次 launch 一个 OpNode。`add`、`mul`、`index` 在补上 schema 之前走默认路径。以后给某个算子补上 schema，它就改走指定路径，组图方式不变。〔R1〕服务捕获不把 `aten.copy_` 记进 Session。handoff 填缓冲在 `MegaCapture` 外完成。

先前写过的两条做法不再采用：

- 把 FixedGraph 留在 Session 旁边，一次 forward 先 `Session.run` 再 `NativeCall.run`。launch 描述进 Session 自己的 `GraphBuilder`，重放仍是一次 `Session.run`。
- 方案 N：backend 按事先划定的 region 分片重放（Session、DirectGraph、原函数各跑一次）。原生算子要进同一张图，而不是在图外再跑一遍。

---

### 4.6 两个悬而未决问题的结论

### Q1：上层的 compiler_backend 能不能跑 blockrt DAGCapture 的图？

**今天不行，而且现行方案也不走这条。** `compiler_backend.py` 的 `MegaKernelBackend.__call__` 只调 `megakernel.compile_backend`（`backend.py:76`），得到的是 DirectGraph。blockrt 整图在 `Glm52MegaKernel.__capture`（`glm5_2.py:469`）里用 `DAGCapture` 建成 Session。两条路径的引擎和图缓存都不相通。现行方案由 `capture_one` 走访 `run_once`，把节点收进一张 Session（§4），不把 `compile_backend` 当成这张图的驱动。

### Q2：blockrt 有 ModelCache、上方 backend 又做 graph，是否重复？

**现状是重复的（两套同构缓存靠关一方互斥）；改造后的终态是"单一缓存"，且 ModelCache 从 blockrt 挪出、归 backend 层所有，blockrt 只剩图结构定义与执行。**

- **现状：重复但互斥**。SGLang 的 `NPUCudaGraphBackend._graphs` 与 blockrt 的 `ModelCache`
  （`model_cache.py:162`）功能同构——都是"按 shape 缓存图 + 重放"。当前靠
  旧树 `capture_decode_cuda_graph=False`（曾写在 `model_runner.py:1013`）**关掉 SGLang 侧**来避免同一模型
  被捕获两次、replay 两遍。这是"重复存在、用开关掩盖"。
- **改造后的终态：唯一缓存在 backend 层**。
  - `BlockRTGraphBackend._graphs[ShapeKey]` 是唯一的图缓存（对齐 `NPUCudaGraphBackend._graphs`
    的持有方式）；`ModelCache` **整体退役并删除**，不把 FIFO 或 `pin()` 上移。backend 按 runner 给出的 shape 保存 `list[GraphUnit]`，`cleanup` 按图释放。`GraphCacheKey`（`model_cache.py:47`）退役，改用 runner 统一的
    `ShapeKey`。
  - **blockrt 退化为无状态的"图 IR + 执行引擎"**：只保留 `DAGCapture` 捕获（`tracer.py:20`）、
    `OpNode`/`KernelBundle` 定义、`MegakernelRuntime.build/run` → C++ `Session`
    （`runtime/__init__.py:297/341`）。blockrt 不再持有任何跨 step 的缓存状态。
  - 依赖方向变为单向：backend（SGLang 侧）持图、管生命周期，调 blockrt 构图/执行；
    blockrt 变成被调用的库，而不是自带缓存的运行时。

> **多引擎视角（§7.1）**：blockrt 跨引擎复用的是单张图的捕获、执行和 `update`，不是多图容器。SGLang 与 vLLM 各自的 backend 持有自己的表，用各自的键。不在 blockrt 保留 FIFO / pin 库供 backend 实例化。

> 与 §3.3 映射表的关系：表中「ModelCache.get_graph → can_run」只描述**方案 1 过渡期**模型仍在查自己的缓存。终态按本节执行：`ModelCache` 删除，`can_run` 查 backend 的 `_graphs`。分阶段见 [接入实施计划](接入实施计划.md)。

---

### 4.7 对比：如果反过来「全由 blockrt 管理」，能否实现混图混跑？

**结论：图内容层可以，编排层不行——且存在多个结构性不合理点。本方案（backend 化）与它并不冲突于「合图」，分歧在「谁持有图的生命周期」。**

#### 4.7.1 它做不到的部分

「全由 blockrt 管理」= 维持现状架构不动（ModelCache/DAGCapture/Session 都在 blockrt，
SGLang 侧继续 `capture_decode_cuda_graph=False`），在此基础上扩展混图能力。

- **不可行**：混跑不只是合图，还包括 shape 分派、捕获时机、draft/target 区分、prefill/decode runner 区分。这些是 SGLang runner 的语义。全由 blockrt 管理，就要在 blockrt 里再实现一遍 runner。合图本身按 §4：能记成节点的调用进同一张 Session，不把 DirectGraph 留成另一张图。

#### 4.7.2 不合理点（对比本方案）

| # | 不合理点 | 说明 | 本方案（backend 化）如何避免 |
| --- | --- | --- | --- |
| 1 | **层级倒置** | blockrt 定位是引擎无关的「图 IR + 执行库」（tracer/runtime）。让它持有 `GraphCacheKey`、prewarm、淘汰策略，就要把 SGLang 的批处理语义（batch/seq/mask/num_blocks，`model_cache.py:47`）**下沉复制**进 blockrt，每支持一个新模型/新 runner 都要同步改 blockrt | 缓存键用 runner 统一的 `ShapeKey`，批处理语义留在 SGLang；blockrt 无状态（§4.6 Q2 终态） |
| 2 | **缓存语义重复且永久分裂** | `GraphCacheKey` vs `ShapeKey` 两套键、两套淘汰（ModelCache FIFO vs runner 捕获策略）。旧树用 `capture_decode_cuda_graph=False`（曾写在 `model_runner.py:1013`）做互斥；当前 `init_cuda_graphs` 在 1265 行，没有这行 | 单一缓存 + 单一键；互斥开关随 Phase 1 移除 |
| 3 | **控制流倒挂** | region 级 fallback 需要「C++ Session 反向回调 Python/SGLang 执行 eager 段」——跨语言边界、难调试、每步有开销 | runner 天然按 `can_run` → 图 / eager 顺序兜底，控制流单向 |
| 4 | **演进耦合** | SGLang `runner_backend/` 已有 full / piecewise / breakable / dedup 多个实现，每演进一次，blockrt 侧都要平行跟进 | blockrt 只实现一次 `BaseCudaGraphBackend` 接口，runner 演进对其无感 |
| 5 | **draft/target 场景重复实现** | EAGLE draft worker 与 target worker 的图管理差异。旧树在 `model_runner.py:1004-1012` 有 `SGLANG_MEGAKERNEL_TARGET_ONLY` 分支；当前文件的 `init_cuda_graphs` 从 1265 行起，没有这个分支 | 复用 runner 现成的 worker 区分逻辑 |
| 6 | **可观测/回归割裂** | SGLang 侧的图捕获指标、日志、`test_native_backend.py` 等回归资产对 blockrt 内部路径不生效，需另建一套 | blockrt 作为 backend 插入后，天然被 runner 的统计/回归覆盖 |

#### 4.7.3 什么情况下「全 blockrt 管理」反而合理

- 混图范围**封闭**在：单模型、decode-only、单一 runner、团队同时完全掌控 blockrt 与 SGLang 两仓；
- 此时它的优势是**少改 SGLang 核心**（`runner_backend/` 完全不动），接口改动小、落地快。
- 但一旦要支持新 runner 语义（piecewise、MTP extend）、多模型或开源协作，维护成本立刻反超——
  这正是 §3 选择 backend 化作为目标形态的原因：图的内容按 §4 收成一张 Session，图的生命周期归 SGLang runner。

---

## 5. 实施路线

分阶段实施见 [接入实施计划](接入实施计划.md)。本文只保留目标形态：backend 持有 `_graphs`，blockrt 只提供单张 `GraphUnit`。不把 `ModelCache` 泛化成带 FIFO / pin 的 blockrt 缓存库。

---

## 6. 风险与待确认

本节是方案 M 收紧前的记录。组图以 §4 为准，下面几条不再作为未决项。

- **C++ Session 是否接受单算子节点**：`SessionDesc.ops` 目前是 blockrt `OpNode` 生成
  （`runtime/__init__.py:231 make_session_op_desc`）。混入 DirectGraph 节点需确认 C++ 端
  `op` 结构（provider=captured/native）是否已支持——这是方案 M 的最大不确定点。
- **依赖识别跨 region**：DirectGraph 用 `_capture_access.dependencies`，blockrt 用 tensor 身份；
  两点建边需统一到单一实现。
- **MoE 单算子在整图内**：SkipInactive callback 契约是否对直入的单算子 region 生效。
- **性能**：方案 N（分片）达不到内核级融合，仅作过渡；最终性能依方案 M 的 C++ 融合。
- **两套实现并存期的回归**：`megakernel`（blockrt 整图）与 `megakernel-native`（native/DirectGraph）
  目前互斥，改造后仍需保持各自可独立开关。

---

## 7. 多引擎扩展：支持 vLLM 时要重写多少？

**结论：要再写一份 backend，但只是"薄适配层"（生命周期胶水，量级数百行）；捕获/构图/融合/重放核心全部复用。前提是 §4.6 Q2 的分层严格执行。**

### 7.1 归一的公共部分放在哪里？—— blockrt，但以「被动库」形式

跨引擎的公共能力，**实现位置**确实应该归一到 blockrt（megakernel 仓库）——它是两个引擎共享的代码的自然归宿。但要把两个容易混淆的维度分开：

| 维度 | 归属 | 说明 |
| --- | --- | --- |
| **实现位置**（代码在哪） | **blockrt 仓库** | 图 IR、Session、单张 `GraphUnit` 的 replay / update。不含多图容器、FIFO、pin、预热循环 |
| **控制权**（谁来驱动） | **推理引擎侧 backend** | 什么时候捕获/重放/淘汰、用什么键、怎么 fallback，全由 SGLang / vLLM 的 backend 决定；**状态（缓存实例）也由 backend 持有** |

即：**blockrt 提供公共能力（被动库），实际逻辑（控制流）在推理引擎侧跑**。

这与 §4.7 否定的「全由 blockrt 管理」**不矛盾**，判别标准是**控制流方向**：

- 全 blockrt 管理（否定）：blockrt 是**主动拥有者**——它吸收 SGLang runner 语义、自己决定生命周期，引擎只是调用方；
- 归一到 blockrt 的库（本节）：blockrt 是**被动提供者**——只暴露单张图的捕获、执行和 `update`。多图的表由各引擎的 backend 自己持有，不实例化 blockrt 的淘汰策略。

从 blockrt 删掉的是多图容器、FIFO、pin 和预热循环。留下的单张图代码不带 SGLang 的 batch 语义，也不自己决定生命周期。

### 7.2 一次实现、两引擎复用（引擎无关核，实现在 blockrt）

| 组件 | 位置 | 为什么引擎无关 |
| --- | --- | --- |
| 捕获引擎 | `tracer.py:20 DAGCapture` | 只认 torch op 与 contextvars，不感知引擎 |
| DAG→Session 构建 | `runtime/__init__.py:297 build` | 输入是 OpNode 列表，与引擎无关 |
| 单算子进 Session | 有 `schema_fn` 的 `KernelBundle`，以及没有 schema 时 `observe_launches` 记下的 launch（§4） | `copy_` 有 schema，捕获时记 `KernelBundle`。`add` / `mul` / `index` 还没有 schema，一次 launch 一个 OpNode。不再做 DirectGraph → OpNode 的适配器 |
| 重放原语 | `_run_with_static_tuning`（`runtime/__init__.py:380`） | 裸张量 + 固定 buffer |
| 单张图的地址更新 | `GraphUnit.update`（由 prewarmer `sync_inputs` 收成） | 绑定表是参数，不感知 batch 语义；预热循环不在 blockrt |
| **单算子 compile_graph 路径** | `backend.py:76 compile_backend` | **torch.compile Dynamo backend，天然引擎无关——vLLM 里零改动可用** |

### 7.3 必须按引擎重写（薄适配层）

| 组件 | SGLang 侧 | vLLM 侧 |
| --- | --- | --- |
| 图生命周期接口 | `BaseCudaGraphBackend`（capture_one/can_run/replay） | vLLM 的 CUDAGraphRunner / compilation 接口 |
| shape/batch 键 | `ShapeKey` ← `ForwardBatchInfo` | vLLM batch metadata → 自己的键 |
| 捕获触发点 | runner 遍历 capture_bs | vLLM 的 capture_one_batch_size 流程 |
| KV/输入绑定 | SGLang KV 布局、slot 分配 | vLLM KV 布局 |
| eager fallback | runner 的 `can_run` → eager | vLLM 的等价路径 |

### 7.4 对当前设计的反推（现在就要做对的事）

1. **`ModelCache` 退役时不要把 FIFO / pin 留成库**：多图的表和键都在引擎 backend。blockrt 不接收 batch/seq/mask。SGLang 用 `ShapeKey`，vLLM 用自己的键，两边都不调用 blockrt 的淘汰策略。
2. **`Glm52MegaKernel` 的模型层也要拆**：当前 `forward` 直接消费 SGLang 的
   `ForwardBatchInfo`（`glm5_2.py:637`）。引擎无关核应暴露"裸张量 + 绑定表"接口，
   SGLang / vLLM 各自做 batch → 裸张量的翻译。
3. **这再次否定"全 blockrt 管理"（§4.7）**：那个方案把 SGLang runner 语义吸收进 blockrt，
   支持 vLLM 时要在 blockrt **内部**平行维护两套 runner 语义；backend 方案把引擎差异留在
   引擎侧的自然位置，blockrt 核心保持中立——多引擎成本 = 每引擎一份薄适配层。

---

## 8. 一个 step 里怎么组图

本节记录收紧过程。方案 S / N / M / G 没有被采用。现行策略是 §4，图示和伪代码在 §9。

### 8.1 原生算子今天怎么入图

`compile_backend`（`backend.py:76`）先拿 Dynamo 的 FX 图，`pack_swiglu` 只改 FX 上的元数据。入图发生在第一次真实调用：`_Graph.__call__`（`backend.py:45`）调用 `_direct.capture`（`_direct.py:455`）。

这次 forward 在 `observe_launches` 下真实执行。`capture_calls`（`_trace.py:223`）按 Torch dispatch 记下每次调用，并把两次 checkpoint 之间的 CANN launch 挂到这次调用上。

`DirectGraph`（`_direct.py:313`）再按调用顺序处理：

- `_pure`（`_direct.py:47`）要求这次调用有 schema、参数没有写别名、返回值不是 view，tags 里也没有 `nondeterministic`、`dynamic_output_shape`、`data_dependent_output`。
- `_children`（`_direct.py:80`）把一次纯调用里的 launch 收成 cube/vector 子节点。张量要是连续 ND，指针要能对上 ABI，每个输出都要由受支持的 launch 写出。
- 连续成功的子节点收进同一个 `_Scope`（`_direct.py:205`），对应一次 `NativeCall`。
- 下面任一情况会 `flush`：当前 scope 先结束，这次调用留在 `steps` 里，重放时仍调用原来的函数。
  - 调用不满足 `_pure`（view、原地写、有状态）。
  - `_children` 抛 `NotImplementedError`（没有可识别的 launch、ABI 对不上、执行过程中 shape 变了）。
  - cube 的 block 宽度不一致，或 vector 的 block 数大于最小 cube 宽度的 2 倍（`_direct.py:361`）。
- 整图 `eager_only`（`_direct.py:329`）：输出里出现从设备读回的标量、存在 Torch dispatch 之外的 launch，或输入输出树不是静态的。这时不建 scope，整段走原来的 forward。

重放（`DirectGraph.__call__`，`_direct.py:411`）按 `steps` 往下走。`_Scope` 做 MK launch，其余步骤调用原来的函数。某个 scope 的输入签名对不上时，只把这个 scope 退回 eager，后面的 scope 继续。

原生算子进入的是这条 `steps` 列表：能降下的连续 launch 合成一个 `_Scope`，夹在中间的计算留在原位。这里没有 blockrt `Session`，也没有 `torch.npu.graph`。当前流已经在做 NPU graph capture 时，`_Graph` 直接拒绝预热（`backend.py:55`）。

### 8.2 DAGCapture 的边界标在哪里

边界是 `with DAGCapture()` 这一个 context（`tracer.py:74`）。只有 `torch.ops.mk_ascendc.*` 和 `mk_triton.*` 会查它（`blockrt/runtime/registry.py:21`）。context 开着时，算子记录一个 `OpNode` 并返回占位张量，不启动 kernel（`abs.py:40`）。普通 Torch 算子不查这个 context，照常执行，Session 看不见它们。

被下游 MK 算子吃掉的中间张量会 `resize_(0)`。SessionDesc 里地址记 0，C++ 放进可回收池（`runtime/__init__.py:198`）。还要被段外读取的张量，必须在第一次被消费之前 `retain_output`。`glm5_2.py:486` 对 `hidden_states` 就是这样做的：它既进 `lm_head`，又要留给 SGLang。Session 把这些张量标成 External，建图后核对设备地址（`_validate_retained_output_addresses`）。

今天 `__capture` 用一个 `with` 包住 `model.forward` 和 `lm_head`，整步是一张 Session。context 中途不关，就不会出现第二段。

同一次调用里，同一个算子只能进一种捕获。DAGCapture 跳过 launch，DirectGraph 要看到真实 launch 才能收下子节点。混图按算子种类切段，一段只用一种捕获。

### 8.3 「一张图」指哪一种产物

| 产物 | 一个 shape 下有什么 | 现在谁在做 | 中间还有其他计算时 |
| --- | --- | --- | --- |
| 顺序计划 | 按调用顺序排列的段 | `DirectGraph.steps` | 中间计算成为下一段，顺序重放 |
| 一张设备图 | 一个 `torch.npu.NPUGraph` | `NPUCudaGraphBackend.capture_one` 的非 native 分支。`capture_fixed` 是另一套固定地址图 | 录下的是 launch 顺序。中间计算不会融进 MK 的 DAG |
| 一张 Session，或一个 `_Scope` | 一次 C++ 调度能看见的节点 | `DAGCapture` → Session；DirectGraph 里的一个 `_Scope` | 中间计算也变成节点时，才能收进这张图 |

上表是今天已经存在的三种产物。现行方案要的是第三行里的一张 Session，原生算子也记成这张 Session 的节点，不用 `torch.npu.NPUGraph`。做法在 §8.5。

### 8.4 并图什么时候合法

下面三条是收紧前、按「原生 launch 留在 `_Scope`」写的限制。现行方案不再沿用第 1 条里对原地写的排除：view 和原地写都记进当前 Session（§8.5）。没有 `KernelBundle` 的 launch 按 §4 的默认路径进同一张 Session，一次 launch 一个 OpNode。仍然有效的限制是第 3 条。

1. 中间没有这张图看不见的计算。看不见的计算包括普通 eager、原地写、有状态调用、从设备读回的标量、Torch dispatch 之外的 launch，以及 shape 随数据变化。
2. 中间若有计算，这段计算本身要能变成节点。DirectGraph 用 `_pure`、`_children` 和 block 宽度决定能不能留下当前 `_Scope`。DAGCapture 只看见查过 context 的自定义 op。没有查过 context 的 op，不能凭张量身份相同，事后粘进同一张 Session。
3. 跨出本段、还要被段外读取的张量保持真实地址（`retain_output`）。已经 `resize_(0)` 的存储不能再当段间边界。

两段 MK 算子中间夹着一段 eager 时，把两侧抽进同一张 Session、让 C++ 跨过这段 eager 做静态融合，不满足第 1 条。Session 按自己看见的依赖调度，中间那段副作用不在图里。

相邻的 blockrt op 已经在同一个 `with DAGCapture()` 里，这就是今天的整步图。相邻的原生 launch 已经由 `flush` 规则收成一个 `_Scope`（`_direct.py:350`）。这两种合并都在现有代码里。

`_Scope` 上的 `definitions`（name、inputs、outputs、blocks、provider）和 `OpNode.make_session_op_desc` 用的 `KernelBundle` 不是同一套描述。`provider=captured` 是 CANN launch 的指针 ABI，`provider=registered` 是已注册 kernel。Session 现有的 op 来自 blockrt 的 `.o` 和 schema。把 `_Scope` 塞进 Session，要给 Session 增加一种新的 op 来源。

### 8.5 实现路径

实现路径已经确定，就是 §4 的策略。不按方案 S / N / M / G 分叉实现。

`capture_one` 走访整个 `run_once`，能记成 OpNode 的调用收进同一张 Session：

1. 有 `schema_builder` 的算子记指定路径的 OpNode。`mode=DAGGraph` 时只记录，不跑 kernel。〔R1〕服务路径上的 `mk_*` 走这里。`aten.copy_` 不在这次捕获里记成节点。
2. 没有 schema 的设备算子走默认路径。`mode=Eager` 时真实执行。一次 launch 一个 OpNode，不把多次 launch 合成一个。
3. view 记成别名，原地写记成写回原存储的节点。这两类不切图。
4. 上述 OpNode 一起 `build` 成一张 Session，按 `shape_key` 另存。`_graphs[shape_key]` 仍是父类留下的 NPU graph。主机步骤不进这张图。
5. replay 在 `Session.run` 前后跑 `build_batch_info` 和组装 `LogitsProcessorOutput`。图本身只调用一次 `Session.run`。这次重放不调用 `torch.npu.graph`。
6. 上面五步只用于 MK 接得住、并且记录没有被拆开的 shape。接不住的 shape 只留父类的 NPU graph。记录被标量读回或 kind 1 拆开时，不保存这张 Session，replay 走同一 key 上的 NPU graph。同一次 forward 只跑一种。判定见 §4。

切换 `MegaCapture` 的 mode 不新建一张图，也不在 OpNode 进图之后再合并。

路径按有没有 schema 自动分。`add`、`mul`、`index` 在补上 schema 之前走第 2 条。

### 8.6 和先前几条路径的对照

现行方案是 §8.5。下表用来看它和收紧前四条路径的差别。

| | 现行方案（§8.5） | 方案 S | 方案 N | 方案 M | 方案 G |
| --- | --- | --- | --- | --- | --- |
| 一个 step 里的内容 | 一张 Session。`mk_*`、显式 wrapper、默认 wrapper 的节点都在里面 | Session、原生 `_Scope`、eager 按调用自动切成多段 | 同样三类，按事先写好的 region | 段内能并的才并；跨引擎靠 M3 | S 或 N 的多段外面再包一张 `NPUGraph` |
| 捕获模式 | `DAGGraph` 只记录不执行；`Eager` 执行并记节点。两种都进同一张图 | 不区分这两种模式。原生 launch 收成 `_Scope`，其余按原函数重放 | 不区分。region 名单决定谁进哪张图 | 同 S 或 N，再判断相邻段能不能并 | 先按 S 或 N 切好，第二趟用 `torch.npu.graph` 录重放 |
| 中间夹着其他计算 | 能记成节点的（含 view、原地写、Eager 下的设备算子）留在这张 Session 里 | 成为下一段，顺序重放 | 落在 region 之间，顺序重放 | 中间计算 Session 看不见时不能并，退回分段 | 成为设备图里的下一段 launch |
| 什么时候不使用这张 Session | 读回标量并据此选择后面的 Python，或 kind 1 落在两组张量算子中间。这个 shape 改走同一 key 上的 NPU graph | 每次算子种类变化，或 `_Scope` 的 `flush` | 每多写一个 region | 不能并进 Session 时 | 不减少段数，只是外面多一层设备图 |
| 重放 | 主机步骤在一次 `Session.run` 的前后。`_graphs` 里仍是 NPU graph | `Session.run`、`_Scope`、原函数交替 | 按 region 名单逐段重放 | 合并成功的一段 `Session.run`，其余仍分段 | 一次 `NPUGraph.replay` |
| 已有代码能复用的部分 | `DAGCapture`→Session；显式 wrapper 用 `ops/tensor_copy.py`、`tensor_arithmetic.py`、`tensor_index.py` 已有的 lowering | `DirectGraph.steps`；DAGCapture 目前是整步一段 | 没有这段编排 | M2 已有；M1 是今天的整步；M3 没有 | `NPUCudaGraphBackend` 会录 `torch.npu.graph`，不会录 Session |

差别集中在三处。现行方案把能记成节点的调用收进一张 Session，S 和 N 把它们分成多段各自重放。`Eager` 在现行方案里仍然进图，在 S 里会变成原函数重放。G 是在已经切好的多段外面再包一层 `torch.npu.graph`，现行方案不这么包。MK 接不住的 shape 是另一条路：整次 forward 只录父类的 NPU graph，不建 Session，也不是 G 那种「Session 外面再套一层」。

### 8.7 待定与已确认

组图的现行结论在 §9。本节表格保留收紧过程。Q1 已按 §9 执行。

| 编号 | 状态 | 决定 |
| --- | --- | --- |
| Q1 | 按 §4、§9 执行 | MK 接得住的 shape：走访整个 `run_once`。有 schema 的算子和默认路径的 OpNode 进同一张 Session。一次 launch 一个 OpNode，不另做合并。`Eager` 与 `DAGGraph` 只差捕获时跑不跑算子。这次捕获不用 `torch.npu.graph`。读回标量或 kind 1 把走访拆开时，不重放拆开的 Session，改走同一 key 上的 NPU graph。接不住的 shape 只录整张 NPU graph。同一次 forward 不混用。 |
| Q2 | 已确认 | `MegaCapture` 的 mode 只决定捕获时是否真实执行算子。`DAGGraph` 只记录不跑 kernel；`Eager` 捕获时真实执行。两种模式的算子都记进同一张 Session，支持 replay，并与前后的 MK 节点融成一张图。模式切换不切图。只有无法记成节点的调用才把 Session 断开。 |
| Q3 | 两条路径都要 | 有 `schema_builder` 的算子走指定路径，记录带 `KernelBundle` 的 OpNode。没有 schema 的走默认路径，一次 launch 一个 OpNode。不把多次 launch 合成一个 OpNode，也不为没有 schema 的算子补 schema。两者都进同一张 Session，replay 走一次 `Session.run`。不套 `torch.npu.graph`。 |

### 8.8 Q1：按当前 forward 的形状选底

§8.8 是按当时 forward 形状做的记录。组图结论以 §4 和 §8.5 为准。

`capture_one` 录的是 `DecodeCudaGraphRunner` 的 `run_once`（`decode_cuda_graph_runner.py:1104`）。megakernel 模式下它进 `Glm4MoeForCausalLM.forward_megakernel`。这个函数前后是宿主逻辑，中间才是 MK 模型：

- 模型之前：`build_batch_info`、可选的 dump。dump 里对 `kv_seq_len` 做 `.item()`，再 `index_select` / `torch.cat`（`glm4_moe.py:1976` 起）。这是主机同步和按步变化的下标，不能收进 Session，也不能收进 DirectGraph。
- 模型：`Glm52MegaModel.forward`，embed → 各层 → norm → `lm_head`。TP=1 的 embed 是一次 `gather_v2`（`glm5_2_model.py:77`）。层和 norm 走 `mk_ascendc` / `mk_triton`。今天的 `__capture` 用一个 `with DAGCapture()` 包住这段。
- 模型之后：`mark_complete`、按层 dump、拼 `LogitsProcessorOutput`。这是 Python，用的是 `retain_output` 留下的 logits 和 `last_hidden_states`。

TP>1 的 embed 是现成的反例。`glm5_2_model.py:73` 的注释写明：对 `gather_v2` 的捕获占位做普通 PyTorch mask，会在图外求值，把 embedding 和它要当 residual 的那份张量断开。所以 TP=1 故意收成一个 mk op。decoder 层里没有这种夹层。

MTP draft（`glm5_2_mtp.py`）里有 `argmax` 之后再 `scatter` 的 Python 循环，输出里有设备读回的标量。DirectGraph 会把这种图标成 `eager_only`。它不是本期 target decode 的第二段。

由此得到四条和决策有关的事实：

1. 已验证的 target decode，MK 模型内部是一段连续的 mk op。方案 S 在这段上走一遍，切出来的还是一张 Session，和现在的 `__capture` 相同。
2. 方案 S 如果去切整个 `run_once`，会碰到 `.item()`、dump 和 `mark_complete`。这些要么把图打成 `eager_only`，要么在每次换手时 `retain_output`。切出来的段不是可融合的算子段。
3. 方案 N 的第一份名单可以只有一段，名字就是 `mk_model`，范围等于现在的 `__capture`。`capture_one` 的重放列表长度为 1。DirectGraph 要混进来时，是往这份名单加一段，并写清它读哪几个 External 张量。没有这段声明之前，没有第二段的地址契约可测。
4. 方案 G 包住的是重放，不是捕获。现在列表里只有一次 `Session.run`（`runtime/__init__.py:341`），C++ 已经在这次调用里调度完整段。再套 `torch.npu.graph` 少掉的 host launch 只有这一次。同时 `_warmup_static` 和 DirectGraph 预热都拒绝 capturing 流（`backend.py:55`，`_direct.py:293`）。MoE callback 和 replay 前的 `sync_inputs` 也要留在图外。段数变成 2 段以上、而且每段都是多次小 launch 时，再评估 G。

M1/M2 不是另一条底。M1 就是 `mk_model` 这一个 `with`。M2 是 DirectGraph 已有的 `flush`，名单里还没有原生 region 时不会被调用。两条都保持打开，避免现有段内融合退步。

上面这四条还没把「模型 forward 外面的算子」算进去。`capture_one` 录的是 `run_once`，它调用的是 `ForCausalLM.forward`，不是 `Glm52MegaModel.forward`。

`Glm4MoeForCausalLM.forward`（`glm4_moe.py:1390`）先跑 `self.model`，再跑 `self.logits_processor`。后者在模型外面，里面有剪枝、`_compute_lm_head`、可选的 TP all-gather、写 logits buffer（`logits_processor.py:332`、`646`）。`run_once` 在这次 forward 返回之后还会跑 `capture_tail_hooks`（`decode_cuda_graph_runner.py:1110`）。

两条 MK 路径对这段的处理不一样：

- target decode 的 `forward_megakernel` 不调用 `logits_processor`。`lm_head` 在 `Glm52MegaModel` 里面，返回前只是把已有 logits 装进 `LogitsProcessorOutput`（`glm4_moe.py:2078`）。模型前面还有每次 step 都要做的 `build_batch_info`。
- draft 的 `forward_megakernel_mtp` 在 MK 给出 hidden 之后，显式调用 `self.logits_processor`（`glm4_moe.py:2405`）。这里的 matmul、gather、拷贝都在模型外面。

方案 3 的 replay 只重放 `capture_one` 存下来的图，不会再执行 Python forward。模型外面的算子若没进这张图，replay 时就不会跑。

| 路径 | 模型外面的算子会怎样 |
| --- | --- |
| S，扫描整个 `run_once` | 顺序能留住。`build_batch_info`、dump 里的 `.item()`、`LogitsMetadata` 的分支留在原函数。`_compute_lm_head` 若满足 `_pure`，收成 `_Scope`。不会并进 Session。dump 的设备标量可能把尾部整段打成 `eager_only`，执行仍然按原函数走，只是没有图。 |
| N，名单只有 `mk_model` | 接不住。replay 只跑 Session。draft 的 `logits_processor` 和 `capture_tail_hooks` 不会再执行。target 上现在碰巧没有第二段 kernel，这个漏洞在 draft 上是实的。 |
| N，名单是 `mk_model` + `after_model` | 接得住。`after_model` 放 `logits_processor` 和 `capture_tail_hooks`。target 上这段当前只是把 Session 已经算好的 logits 交出去。draft 上这段是真计算：能降下的 matmul 用 M2，其余调用按原函数重放。 |
| G | 只包已经切好的段。`logits_processor` 里的 Python 分支不会进设备图。它不能补上「名单里漏了模型外面」这件事。 |

`build_batch_info`、dump、`logits_processor`、`capture_tail_hooks` 都在同一次走访里。能降下的收成 `_Scope` 或 Session，不能降下的留成原函数段。依赖本步 batch 的下标不冻进 Session，重放时用本步输入再跑那一段。

### 8.9 多段和合并，不假设段数

方案 N 的容器是一张有序列表。长度可以是 0、1 或多段，方案本身不规定段数。「两段：`mk_model` + `after_model`」和「模型前没有算子」是按当前 GLM 调用填的一份名单，不是 N 的能力上限。

N 自己不合并。名单上相邻的两段保持两次重放。合并是方案 M：

- M1：相邻的 blockrt op 收成一张 Session。中间若有 Session 看不见的计算，context 关掉，前后各是一段。
- M2：相邻、能降下的原生 launch 收成一个 `_Scope`。`flush` 之后就是下一段。
- M3：把 `_Scope` 和 Session 收成同一张 Session。本期不做。

所以「多段 + 合并」是 N 的列表加上 M1/M2，不是 N 单独完成的。合并只发生在相邻且合法的段上，合完之后列表变短。模型前、模型中、模型后都按同一条规则处理，不单独假定某一侧为空。

事先写死的名单做不到这件事。名单没写上的调用，replay 不会跑。要段数和位置都随 forward 变化，走访必须覆盖 `run_once` 里的每一次调用。

下面这条是当时的推荐，已被 §9 替换：Eager 也进同一张 Session，不再把原生算子留成单独的 `_Scope`，也不套 `torch.npu.graph`。

~~**推荐（待确认）：一次 `capture_one` 走访整个 `run_once`。相邻合法段用 M1/M2 合并。`_graphs[shape_key]` 存合并后的有序列表，长度不固定。事先写死的 region 只作验证。不上 G，不做 M3。**~~

换手处被下一段读取的张量做 `retain_output`。`.item()` 并据此选择后续调用时，Session 在这里断开。§8.10 到 §8.12 里「aten 单独成 `_Scope`、图外按原函数重放」是收紧前的分析，现行做法见 §9。

### 8.10 为什么曾经推荐 N，以及 S 加上入口/出口标记

曾经推荐 N，是因为当时看到的 forward 只有一块连续的 MK，一份写死的名单就能把现有 `__capture` 原样留下，不必新写走访。N 也不碰到「同一次调用里 DAGCapture 不启动 kernel、DirectGraph 却要看真实 launch」这件事：MK 段继续用现在的 `with`，外面的函数单独再捕一次。

这个理由依赖两件事：段的个数和位置事先知道，以及名单不会漏调用。这两件在 `run_once` 上都不成立。模型前、模型后、draft 的 `logits_processor` 都会变。名单漏掉的调用，replay 不会跑。

S 是更通用的切法。它不规定段数，也不规定 MK 段在列表的第几位。MK 段的入口和出口仍然由模型标记，就是现在的 `with DAGCapture()`。走访看到标记就收成一张 Session（M1），标记外面的调用按 DirectGraph 的 `flush` 切段（M2）。标记可以出现零次或多次。模型前有计算时，它自然成为标记之前的段。

### 8.11 更多 native 算子混入时，选择变不变

底不变，仍然是 S。native 算子变多，改变的是一段 MK 会被切成几段、M2 合掉多少、以及以后要不要为融合加 M3、为提交开销加 G。

按插入的疏密分四种，走访规则相同：

| 形态 | 走访得到什么 | 对选择的影响 |
| --- | --- | --- |
| native 只在整块 MK 的前面或后面（当前 target 的打包，draft 的 `logits_processor`） | 一张 Session，前后各若干原函数段或 `_Scope` | 和现在的结论一样 |
| 少数几块连续的 native（某一层、TP embedding 的 mask、lm_head 留在 SGLang） | 每块 native 把 MK 拆开。块内部若是连续可降的 launch，M2 收成一个 `_Scope` | 底仍是 S。手写标记要从「模型前后各一个 `with`」变成「每块连续 MK 一个 `with`」 |
| 算子级交错：mk、aten、mk、aten | 每个 aten 都是边界。M1 合不出跨过它的 Session。能降下的 aten 自己成 `_Scope`，不能降下的留原函数 | 执行顺序仍然正确。MK 侧的静态融合退回到两段 MK 各自的内部。要跨过这个 aten 合成一张 Session，才需要 M3 |
| 数据相关或通信（MTP 的 `argmax` 后再 `scatter`；Torch 的 HCCL） | 标量回读让该段 `eager_only`（`_direct.py:329`）。HCCL 在 DirectGraph 里是主机提交包，不是 AICore 子节点（`_hccl.py` 开头）。未知集合通信留在原调用。blockrt 自己的 `allreduce` 只有在 `DAGCapture` 里才成为 OpNode | 这些调用留在列表里按原函数重放。G 录不进 `.item()` 和 Python 分支。M3 也吃不下未建模的集合通信 |

TP>1 embedding 已经是算子级交错的例子。`glm5_2_model.py:73` 说明：`gather_v2` 的占位张量一旦拿去做 `torch.where` 和乘法，求值发生在图外，embedding 和后面要当 residual 的那份张量就断开。一个包住整段模型的 `with DAGCapture()` 盖不住这种洞。洞的两边要各有入口和出口，或者走访在遇到非 mk 调用时先结束当前 Session。

因此：

- S 和 N 的取舍不变。洞越多，事先名单越容易漏。走访仍然是切段的来源。
- M1/M2 继续叠在走访上。native 若是成块的纯 launch，M2 把它们收成少量 `_Scope`，段数不会等于 aten 调用次数。
- 能进 Session 的 native launch 走 M3，和相邻的 blockrt op 在同一张图里。进不去的调用留在图外按原函数重放。合法性仍是 §8.4：中间有 Session 看不见的计算时，不能为了合成一张图把两侧抽到一起。
- 不用 G。提交开销不靠 `torch.npu.graph` 解决。

标记的粒度要跟着洞变。连续的 MK 一块一个 `with DAGCapture()`。一块标记内部再出现 native 调用时，走访先看这次调用能不能变成 Session 节点。能，就留在当前 Session 里。不能，就结束当前 Session，这次调用按原函数留下，后面的 MK 另开一块。

### 8.12 原生算子进 MK 的图，不套 NPU graph

MK 接得住的 shape，目标是一张 Session。blockrt 的 `mk_*` 算子和能降下的原生 launch 都是这张图的节点，重放只调用一次 `Session.run`。不使用 `torch.npu.graph` 把这张 Session 包起来，也不把 `NPUCudaGraphBackend` 的 `NPUGraph` 当作它的外壳。接不住的 shape 不进入这张 Session，整次 forward 单独录一张 NPU graph。

原生 launch 的记录沿用 `capture_fixed` 的观察：`observe_launches` 看见 function、blocks、kind、参数包和地址槽。一次 launch 一个 OpNode，不把连续 launch 收成一个节点。重放不再另建 FixedGraph。`Session::buildOpGraph` 对 `provider=captured` 的节点使用 `NativeCall` 已有的粗粒度 schema 和 `CAPTURED_NATIVE_FLAG`，和 `mk_*` 插进同一个 `GraphBuilder`。`KernelBundle` 节点仍走 `addOpWithShapeInfer`。一次 forward 一次 `Session.run`。target 与 draft 分开，每个 `shape_key` 各一张。

走访仍然先跑。能记成节点的调用留在当前 Session，包括 `mode=Eager` 下真实执行并观察到的 launch。读回标量并据此选择后续 Python 调用时，当前 Session 结束。主机步骤留在 `Session.run` 前后。终态不保留「Session 一段、FixedGraph 一段」的两张图。

### 8.13 显式 wrapper 和默认 wrapper

进同一张 Session 的有两条 wrapper，显式的优先。

**显式 wrapper（细粒度）。** 针对一个 Torch 算子手写，调用点改走这个 op。形式和现在的 `mk_ascendc` 相同：`DAGCapture` 开着时 `OpNode.from_capture` 然后 `record`，关着时调用原来的实现。节点带自己的 `KernelBundle`、schema 和 tiling，`make_session_op_desc` 能直接描述它。

**默认 wrapper（按观察到的 launch）。** 调用点仍然是原来的 aten。显式 wrapper 没有接住这次调用时，`mode=Eager` 下算子真实执行，`observe_launches` 记下这次设备 launch。一个 aten 可以对应多次 launch，每次 launch 一个 OpNode。节点字段是 name、inputs、outputs、blocks、`provider=captured`，各自带这次的 function，不保存 Python 函数，也不把多次 launch 合成一个 OpNode。这些 OpNode 和前后的 `mk_*`、显式 wrapper 进同一张 Session，由 `Session::buildOpGraph` 插进同一个 `GraphBuilder`。对不上调用的 launch、以及从设备读回标量，不收进这张图。

方案 S 的走访规则变成：

- 走访按 `run_once` 的调用顺序记录。
- 显式 wrapper、默认 wrapper 收进来的节点、已有 `mk_*`，在同一次 `DAGCapture` 里都是 `OpNode`，收成一张 Session。
- `MegaCapture` 的 mode 只决定捕获这一趟要不要真实执行算子，不决定这段在不在图里。`mode=DAGGraph` 等于今天的 `DAGCapture`：记 `OpNode`，不跑 kernel。`mode=Eager` 捕获时真实执行，同时把这次调用记成同一张 Session 的节点。没写 `with` 的代码按 `Eager` 捕获：真实执行，并且进图。
- Eager 节点和前后的 `mk_*`、显式 wrapper、默认 wrapper 收成一张 Session。replay 走 `Session.run`，不再把 Eager 那段退回 Python 原函数。来回切换 mode 不切图。
- 只有无法记成节点的调用才让这张 Session 不能用，例如从设备读回标量并据此走了另一条 Python 分支，或 kind 1 落在两组张量算子中间。这时不把后面的节点再开一张 Session 来重放，这个 shape 改走已经留下的 NPU graph。
- 同一趟记录里，`DAGGraph` 不产生真实数值。后面的 `Eager` 若在这一趟里读取它的输出，读到的是占位张量。需要真实数值时，先做一次真实执行的 warmup，再做只记录节点的那一趟。这不额外拆图。

显式 wrapper 覆盖了某个 aten 时，默认 wrapper 不再为这次调用记第二个节点。默认 wrapper 记下的是 `observe_launches` 看到的每次设备 launch，一次 launch 一个 OpNode。这些 OpNode 落在这张 Session 里，不另建 FixedGraph，也不再合并。

### 8.14 组图选择

U1、U4 已由两种路径定下。U2、U5 按「Eager 也进同一张 Session、replay 走一次 `Session.run`」收紧（2026-11-23）。有没有 schema 自动分路，不再用一份算子名单决定谁进图。U3 只记录哪些算子已经带了 schema、哪些还走默认路径。

| 编号 | 状态 | 事项 |
| --- | --- | --- |
| U1 | 已确认 | 没有显式 wrapper 的算子走默认 wrapper。记下 `observe_launches` 看到的每次设备 launch，一次 launch 一个 OpNode，并入当前 Session。不把多次 launch 合成一个 OpNode。不记 Python 函数，不另建 FixedGraph。 |
| U2 | 已收紧 | 默认 wrapper 的节点在 `Session.run` 时按捕获到的 launch 发射，不回调 Python。字段与 `NativeCall` 的 `provider=captured` 相同。显式 wrapper 仍用自己的 `KernelBundle`。 |
| U3 | 当前验证集已定，名单继续加 | 见 §8.16。当前只把 megakernel 已有 native 实现、且出现在 GLM5.2 模型 forward 之外的算子做成显式 wrapper。其余先走默认 wrapper。 |
| U4 | 已确认 | 显式 wrapper 在调用点。默认 wrapper 在 dispatch。显式优先。 |
| U5 | 已收紧 | view 记成别名，不单独发射 kernel，也不切图。原地写记成写回原存储的节点，不切图。从设备读回标量并据此选择后续 Python 调用时，这次读回断开 Session。 |

### 8.15 U2 和 U5

默认 wrapper 的节点要能被 `Session.run` 重放，replay 时不能再进 Python。`mode=Eager` 捕获时算子真实执行，这次执行的设备 launch 就是节点要重放的内容。节点记下这次 launch 的 kernel、指针和 block，Session 按这个描述发射。这和 DirectGraph 的 `_children` 看到的是同一次 launch，区别是节点进当前 Session，不再单独成为一个 `_Scope`。

`mode=DAGGraph` 不跑 kernel，默认 wrapper 在这一模式下看不到设备 launch。因此走默认 wrapper 的原生算子用 `mode=Eager` 捕获。已经有 `KernelBundle` 的显式 wrapper 和 `mk_*` 继续用 `DAGGraph`，只记录不执行。两种节点仍然进同一张 Session。

三类调用分开处理：

- **view** 没有设备 launch。默认 wrapper 把它记成输入存储上的别名（shape、stride、offset），不生成 kernel 节点，不结束 Session。后面的算子继续用这份别名。
- **原地写** 有设备 launch，并且写回已有存储。节点的输出与被写的输入是同一块存储，沿用现在 `record` 里对原地写调用 `retain_output` 的约定（`tracer.py:133`，方法定义在 144 行）。不因为「不是纯函数」而切图。
- **读回标量再分支** 没有静态的后续节点。`.item()` 以及用这个值选择下一次调用的 Python，默认 wrapper 无法把后面的调用收进当前 Session。这次读回结束当前 Session。读回之前的节点仍是一张图。

U3 不阻塞这套规则。显式 wrapper 用在默认节点的 kernel 或 tiling 不够的算子上。当前验证集和以后怎么加，见 §8.16。

### 8.16 U3：当前验证哪些显式 wrapper

显式 wrapper 的名单会继续加。当前阶段只取两边的交集：`megakernel/python/megakernel/ops` 里已经有 native 实现，并且这个算子出现在 GLM5.2 的 `Glm52MegaModel.forward` 外面。验证的是「模型外的算子记成 `OpNode`，和模型内的 Session 融成一张图」。不在这个交集里的算子先走默认 wrapper。

〔R1〕下面这份「模型外算子进同一张 Session」仍是以后的显式 wrapper 目标，不是当前服务捕获。当前 target / draft 的 handoff 填缓冲在 `MegaCapture` 外完成，replay 用 `unit.update` 重填，不把这些 `copy_` 编进 Session。target 的 `forward_megakernel` 在模型外没有第二段 kernel，`lm_head` 已经在模型里面。dump 里的 `.item()` 不进这张图。原先列为模型外、准备进图的调用是 draft padding 的 `copy_`，以及 `logits_processor` 里的下标选择、`logit_scale` 的 `mul_`、logits buffer 的 `copy_`（`glm4_moe.py:2390`、`logits_processor.py:676`、`859`）。

| 当前显式 wrapper | 已有实现 | 模型外的出现位置 |
| --- | --- | --- |
| `aten.copy_`（含 `tensor_copy` 已接纳的同族 copy） | `ops/tensor_copy.py`、`ops/sdk_view_copy.py` | MTP padding；logits buffer 的 `copy_` |
| `aten.add` / `aten.mul`（含对应的原地形式，`tensor_arithmetic` 已接纳的） | `ops/tensor_arithmetic.py` | `logits_processor` 的 `logit_scale` `mul_` |
| `aten.index_select`、`aten.embedding`、`aten.index` | `ops/tensor_index.py` | `logits_processor` 按 sample index 取 hidden |

〔R1〕这三项现在不进服务 Session。`copy_` 现有的 `copy_kernel` 经 `@native` 包成 `_NativeKernel`，不是 BlockRT 编译器要的 `JITFunction`，签名也不是 `(io_tensors, tile_id, tile_count)`。等有可编译的 mega-kernel 之后，再按有没有 schema 分路径：`copy_` 走指定路径，`add`、`mul`、`index` 在补上 schema 之前走默认路径。

先不做成显式 wrapper 的：

- `logits_processor` 里的 `lm_head` 矩阵乘、TP all-gather、`log_softmax`。megakernel 里有 `batch_matmul` 等实现，但是当前验证先不包进来。
- `ops/tensor_reduce.py` 的 ArgMax、attention、norm、量化 matmul。它们要么已经在模型内部用 `mk_*` 覆盖，要么不在这条模型外的路径上。
- dump 的 `.item()`、`index_select`。那是调试路径，读回标量会断开 Session。

以后新增显式 wrapper 仍用同一条标准：已有 native 实现，并且需要比默认 wrapper 更明确的 kernel 或 tiling。加上之后组图方式不变。

---

## 9. 现行组图

本节替换 §8 里已被收紧掉的做法：不把原生算子留成单独的 `_Scope`，不用 `torch.npu.graph` 把多段包起来，也不按 `with` 的次数切图。

先按 §4 选定这一个 `shape_key` 用哪种图。MK 接得住时，一次 `capture_one` 走访整个 `run_once`，能记成节点的调用进同一张 Session，replay 只对这张图调用 `Session.run`。`MegaCapture` 的 mode 只决定捕获这一趟是否真实执行算子。接不住时不走下面的走访，只调用父类 `capture_one`，把这次 forward 录成一整张 NPU graph。

| 调用 | 捕获时 | 进图方式 |
| --- | --- | --- |
| 有 `schema_builder` 的算子，服务路径上是 `mk_*`。〔R1〕`aten.copy_` 不在这次捕获里 | `mode=DAGGraph` 时只记录，不跑 kernel | 指定路径的 OpNode，自带 `KernelBundle`。发射槽是张量地址 |
| 没有 schema 的设备算子 | `mode=Eager`，真实执行。一次 launch 一个 OpNode | 默认路径。图边是真实张量，发射槽是参数包指针和这次的 function。不把多次 launch 合成一个 OpNode |
| view | 不发射 kernel | 记成输入存储上的别名，不切图 |
| 原地写 | 有 schema 则只记录；没有 schema 则真实执行并记下这次 launch | 输出写回被写的那块存储，沿用 `retain_output`。不因为不是纯函数而切图 |
| 拼 batch、`mark_complete`、组装 `LogitsProcessorOutput` | 照常执行 | 不产生 OpNode。replay 时仍在 `Session.run` 前后按原顺序调用 |
| `.item()` 以及用这个值选择后面的 Python 调用，或夹在中间的 kind 1 | 真实执行 | 这次记录不成一张可用的 Session。这个 shape 重放 NPU graph |

`add`、`mul`、`index` 还没有 schema，走表里的默认路径。补上 schema 之后改走指定路径。

### 9.1 捕获时怎么收成一张图

```mermaid
flowchart TD
    A["capture_one 走访 run_once"] --> B{"这次调用是什么"}
    B -->|"主机簿记，无张量节点"| C["留在 Session.run 前后，不产生 OpNode"]
    B -->|"读回标量，或 kind 1 夹在中间"| D["这张 Session 不用"]
    B -->|"view"| E["记别名，留在当前 Session"]
    B -->|"有 schema"| F["记指定路径 OpNode"]
    B -->|"没有 schema 的设备 launch"| G["一次 launch 一个 OpNode"]
    C --> A
    E --> A
    F --> A
    G --> A
    D --> H["这个 shape 重放已留下的 NPU graph"]
    A --> I["走访没被拆开，建成一张 Session"]
```

模式切换不经过「结束当前 Session」那个节点。`DAGGraph` 和 `Eager` 记下来的节点都进同一张图。

### 9.2 捕获与重放的时序

```mermaid
sequenceDiagram
    participant R as DecodeCudaGraphRunner
    participant B as 插件 capture_one
    participant W as 走访
    participant S as Session

    R->>B: capture_one(shape_key, run_once)
    alt MK 接得住
        B->>W: warmup 两次：真实执行，不建 Session，不写 ModelCache
        B->>W: 记录走访一次。DAGGraph 只记节点；Eager 执行并记 launch
        W->>S: 走访没被拆开，一次 launch 一个 OpNode，建成一张 Session
        Note over B: _graphs[shape_key] 仍是 NPU graph<br/>Session 另存
        R->>B: replay(shape_key)
        B->>B: 主机步骤（build_batch_info 等）
        B->>S: Session.run
        S-->>B: logits / hidden
        B->>B: 主机步骤（组装 LogitsProcessorOutput）
    else MK 接不住
        B->>B: 只调用父类 capture_one，录一整张 NPU graph
        R->>B: replay(shape_key)
        B->>B: NPUGraph.replay
    end
    B-->>R: 输出
```

### 9.3 伪代码

```python
def capture_one(shape_key, run_once, batch):
    # 父类 warmup 并留下整张 NPU graph。_graphs[shape_key] 不被 Session 盖掉。
    super().capture_one(shape_key, run_once_without_session(run_once))
    if not admits(batch):
        return

    nodes = []
    for call in walk(run_once):
        if branches_on_device_scalar(call) or kind1_between_tensor_nodes(call):
            return  # 不保存 Session。replay 用上面留下的 NPU graph。
        if is_host_bookkeeping(call):
            continue  # 不产生 OpNode
        if is_view(call):
            alias(call)  # 不切图，也不占一个 launch
            continue
        if has_schema(call):
            nodes.append(record_kernel_bundle(call, execute=False))
        else:
            for launch in observe_launches(call):
                nodes.append(one_opnode(launch))  # 一次 launch 一个 OpNode

    sessions[shape_key] = build_session(nodes)


def replay(shape_key, batch):
    if admits(batch) and shape_key in sessions:
        host_before(batch)          # build_batch_info
        update_captured_buffers(batch)
        sessions[shape_key].run()   # 一次
        return host_after(batch)    # 组装 LogitsProcessorOutput
    return graphs[shape_key].replay()
```

`mk_covers` 就是 §4 的宽度判定：`batch_size == 1`，target decode 宽度 1，target verify 宽度 `steps + 1`，draft 为单 token seed。`with MegaCapture(mode=...)` 不在这里把 `nodes` 拆开。它只改变 `mode(call)`。连续的 `DAGGraph` 与 `Eager` 调用都 `append` 到同一个 `nodes`。GLM5.2 上，`build_batch_info` 和 handoff 填缓冲是节点之前的 host 步骤，组装 `LogitsProcessorOutput` 是节点之后的 host 步骤。〔R1〕中间这一张 Session 记的是模型自己的 `build`，当前不包含模型外的 `copy_` / `mul` / `index`。这段走访只发生在 `mk_covers` 为真的 shape 上。

---

## 10. 实现缺口

对照 §8.5 和现有代码。已经落地的见 §12.1。下表只留还没完成的部分，以及完成了一半、剩下的缺口。

| 编号 | 状态 | 还缺什么 |
| --- | --- | --- |
| T1 | 模式开关已落地 | `MegaCapture` 能在 `DAGGraph` / `Eager` 之间切换，嵌套不新开节点列表。`mk_*` 在捕获开着时仍只记录不执行 |
| T2 | 已接到 `MegaCapture` | `ObserveLaunches` 对一次 host 参数包 launch 记一个 OpNode。已有 OpNode 的调用不再记第二次。设备上需要 `libmk_capture.so` |
| T3 | 〔R1〕服务捕获不记 `copy_` | `add` / `mul` / `index` 仍没有 schema，不在服务捕获里记 `KernelBundle`。`aten.copy_` 也不记。可编译的 copy mega-kernel 做好之前，不把 `copy_` 放进 Session |
| T4 | 建图时换槽 | `bindCapturedIo` 在 `bindOpHandles` 之后把槽改成参数包和函数，并重写包内地址。static 调用 `prepareCaptured`。需要重新编译 `ascendmk_rt` |
| T5 | target 与 draft 都记录模型自己的 build | 宿主 `forward_fn` 在 `MegaCapture` 之外。Session 只记录 `build_target` / `build_draft`。记录结束后若 `rejected` 或多段，关掉全部 runtime，不写入 `_sessions` |
| T6 | 挂载已落地 | 插件 backend 和 AROUND 已接上。SGLang 的 `runner.model.forward` 不是 `Glm52MegaKernel.forward`，服务路径不查 `ModelCache`。`ModelCache` / `execute_only` 留在模型源码里，这条接入走不到 |
| T7 | 已关闭 | 当前 `init_cuda_graphs` 在 `model_runner.py:1265`，没有因为 megakernel 关掉 capture |
| T8 | 已接到模型记录 | `CaptureAux` 在模型 build 打开的 `MegaCapture` 里记 view 别名。宿主 forward 不进这张 capture |
| T9 | 不建 steps 列表 | 主机步骤留在一次 `Session.run` 的前后。走访被拆开时关掉各段 runtime，改走 NPU graph，不按段重放 |
| T10 | 已接到走访 | `.item()` 在这次 `MegaCapture` 里结束节点组。多段或 kind 1 夹在中间则不保存 Session，重放 NPU graph |

收尾前以 §4 和 §12 为准。target 与 draft 的记录走访都已包进 `MegaCapture`。`bindCapturedIo` 要重新编译 `ascendmk_rt` 后才在设备上生效。

---

## 11. 插件 backend 接入 SGLang

组图方式是 §4。本节只写这张 Session 怎么接到 SGLang 的 decode 图 runner。挂载点以 [SGLang接入.md](SGLang接入.md) 方案 3 为准，方法是否还能用父类实现，按 `NPUCudaGraphBackend` 的现有代码核对。

### 11.1 SGLang 侧已经定下的挂载

[SGLang接入.md](SGLang接入.md) 的方案 3 把 bucket、捕获循环和 `_graphs` 留在 `DecodeCudaGraphRunner`。插件不改 `resolve_decode_backend` 的源码。`sgl_npu_mega.plugin.register` 用 `HookRegistry.AROUND` 包住它（D2）。NPU、已有 `ascend_binding`、且 `graph_backend` 不返回 `None` 时使用插件 backend。memory saver 打开，或 runner 不是 decode / EAGLE draft 时，`graph_backend` 返回 `None`，钩子调用原函数。

`runner_backend/utils.py` 在 `device == "npu"` 时仍直接 `return NPUCudaGraphBackend`。这和并入的主干 `d96ae9588b` 相同。钩子在 `load_plugins()` 的 `apply_hooks()` 里包住这个函数，所以不改这几行插件也能进去。`DecodeCudaGraphRunner.__init__` 调用的就是这个函数。适配分支曾在这个函数里直接问插件的 `graph_backend()`，随后已删掉，避免和 AROUND 叠成两处选择。

`init_cuda_graphs` 在分叉点上没有因为 `model_execution_backend == "megakernel"` 关闭 capture。D4 要防止的那几行不在 `c09ff83ef4`、`d96ae9588b` 或当前分支上，不需要再删，也不要加回去。

插件类是 `sgl_npu_mega.integration.graph_backend.MegaGraphBackend`，继承 `NPUCudaGraphBackend`。不使用 `megakernel-native` 的 `install_compiler` / `capture_fixed`。那条路径在父类 `capture_one` 的 `_native_compiler` 分支里，录的是另一张图。

### 11.2 哪些方法必须换掉

父类 `replay`（`npu_cudagraph_backend.py:467`）对 `_graphs[shape_key]` 调用 `.replay()`。没有 `_native_compiler` 时，这个对象是 `torch.npu.NPUGraph`，调用之后返回 `_outputs`。`_graphs[shape_key]` 保持这张 NPU graph。Session 另存。沿用父类 `replay` 只会重放 NPU graph，不会跑 `Session.run`。

父类 `replay` 在非 DSA 模型上会调用 `replay_with_input_update`（同文件 558 行），用 `NPUGraph.update(cpu_update_input=...)` 重绑 `seq_lens`。MK 的图不走这个接口。本步的 `input_ids`、`positions` 和 batch 里的 KV/slot 由 `GraphUnit.update(forward_batch_info, input_ids, positions)` 写入捕获时的 buffer，这和 prewarm 的 staging 拷贝是同一件事，发生在 `replay()` 之前。`capture_units` 不传 `update` 时默认是空操作，调用了也不会拷。draft 的参数是 suffix 那组输入，不是 `cpu_update_input`。

`can_run` 沿用父类，只看 `shape_key in self._graphs`。NPU graph 在这个键上，所以校验失败的 batch 仍然进 `replay`，由 `replay` 改走 NPU graph，而不是退出到 eager。

`capture_one`（父类）先做两次 warmup，然后用 `torch.npu.graph` 把 `forward_fn()` 录进去。插件每次都调用它，把 NPU graph 留在 `_graphs[shape_key]`。准入通过时再记一张 Session，与 NPU graph 分开保存，不覆盖 `_graphs[shape_key]`。父类录的是 SGLang 模型 forward，不会进入 `Glm52MegaKernel.forward`，所以 `execute_only` 在这条路径上不起作用。父类的 `capture_inputs` 用来把 `forward_batch` 交给准入。`can_run` 仍只看 `shape_key in self._graphs`。

`cleanup` 要释放 Session。父类在 native 分支上调用的是 `graph.reset()`。

| 方法 | 插件 |
| --- | --- |
| `capture_one` | 重写。总是调用父类，留下整张 NPU graph。同一个校验通过时再建成 Session，与 NPU graph 分开保存，不盖掉 NPU graph |
| `replay` | 重写，只服务 target。同一个校验通过且这个 key 有 Session：先 `GraphUnit.update`，再 `Session.run`。否则调用父类，重放 NPU graph。draft 不在这里取 Session |
| `can_run` | 沿用父类。键在 `_graphs` 里就可以进 `replay`，由 `replay` 在 Session 和 NPU graph 之间选 |
| `cleanup` | 重写。释放 Session |

runner 里调用 `capture_one` 的循环不改，只在 `uses_capture_batch` 时填已有的 `capture_inputs`。target 的成功路径不再在 `execute` 里提前返回。runner 照常 `load_batch`，然后 `backend.replay(shape_key, forward_batch)`。draft 不走这个入口，见 §11.5。

### 11.3 warmup 与 capture

`capture_one` 先调用父类，留下 NPU graph。Session 只在同一个校验通过时再捕获一次，父类 warmup 已经跑过，不再另做两轮。每个 shape 都重新 `build()`，不复用上一张的 `_capture_inputs`。

| 阶段 | 调用次数 | 捕获模式 | 产出 |
| --- | --- | --- | --- |
| warmup | 两次，由父类 `capture_one` 做 | 关闭。算子真实执行，不记 `OpNode` | 无 Session。同时录下一张 NPU graph |
| 记录 | 宿主 `forward_fn` 在 `MegaCapture` 外跑一次。Session 只包住模型 `build` | 模型记录用 `DAGGraph`。无张量返回值时，placeholder 若不是输入地址，这次 launch 不进图；否则把输入当作原地写 | Session 与 NPU graph 分开保存。`_graphs[shape_key]` 仍是 NPU graph。多段或 `rejected` 则关掉全部 runtime，不留 Session |
| replay | 不调用 `run_once` | 无 | 校验通过则先 `GraphUnit.update` 再 `Session.run`。地址对不上时默认 warning 并重放这张 NPU graph；`SGLANG_NPU_MEGAKERNEL_STRICT_UPDATE=1` 则抛出 `RuntimeError` |

warmup 里每次执行后仍调用 runner 传入的 `post_warmup_hook`，用来恢复 attention 被 warmup 改过的状态。记录那一次不再调它。

dump 对 `kv_seq_len` 做 `.item()`（`glm4_moe.py:1977`）。记录阶段不包住这段。它留在 warmup 的真实执行里；若记录阶段读到它，会按 §9 断开 Session。

[SGLang接入.md](SGLang接入.md) 方案 3 的 `capture_one` 伪代码若在 warmup 之后用一个 `with DAGCapture()` 包住整个 `forward_fn`，和上表冲突：那样模型外的算子不会按 `Eager` 执行并入图，而且 warmup 里的 `ModelCache` 命中路径也没有关掉。以本节的三阶段为准。

### 11.4 时序

```mermaid
sequenceDiagram
    participant P as 插件 register
    participant H as HookRegistry
    participant R as DecodeCudaGraphRunner
    participant B as NpuMegaKernelGraphBackend
    participant M as forward_megakernel / run_once

    P->>H: AROUND resolve_decode_backend
    R->>H: 构造时解析 backend
    H-->>R: 插件 backend，不再直接 new NPUCudaGraphBackend
    R->>B: capture_one(shape_key, run_once)
    alt MK 接得住
        B->>B: 父类 capture_one，留下 NPU graph
        B->>M: 同一个校验通过才记录 Session
        Note over B,M: Session 与 NPU graph 分开保存<br/>不覆盖 _graphs 里的 NPU graph
        B->>R: 两种图都在这个 shape_key 上
        R->>B: replay(shape_key)
        alt 同一个校验通过
            B->>B: GraphUnit.update 然后 Session.run
        else 校验失败
            B->>B: NPUGraph.replay
        end
    else MK 接不住
        B->>B: 父类 capture_one，整张 NPU graph
        R->>B: replay(shape_key)
        B->>B: NPUGraph.replay
    end
```

### 11.5 适配分支相对分叉点

对照的是 `sglang` 分支 `codex/ascend-glm52-megakernel` 相对并入的 `upstream/main`（`d96ae9588b`）。净差 17 个文件，+368/−7。本地 `origin/main`（`e75e3b8a98`）更早，用它做 diff 会卷进无关的上游提交。第一条 megakernel 提交 `2dee1b6708` 的父提交是 `c09ff83ef4`。这两个点上，NPU 的 `resolve_decode_backend` 都是直接返回 `NPUCudaGraphBackend`。

| 差异 | 哪边合适 | 处理 |
| --- | --- | --- |
| 文档写 `init_cuda_graphs` 关掉 capture | 代码和主干。分叉点上没有这几行 | 改文档，见 T7。不往主干加这几行 |
| `resolve_decode_backend` 里直接问插件 | 文档的 AROUND。分支曾加过 5 行，已删 | 保持现状。选择只在插件 `register()` |
| `capture_inputs=forward_batch` | 代码。父类参数本来就有，§4 的分叉需要这个 batch | 保留这一处。循环结构不改 |
| target 在 `execute` 里调用 `try_target_graph` 并提前返回 | 文档。成功路径应是 `load_batch` 然后 `backend.replay(shape_key)` | 已删掉提前返回。`replay` 用 `target_supported` 决定跑 Session 还是同一 key 上的 NPU graph |
| 捕获通过但重放可能失败 | 需要 fallback。`shape_key` 不含 greedy、embedding、proxy，draft 的 `can_decode` 还要看 scheduler batch | 建 Session 的同时保留父类 NPU graph。同一次 forward 只重放一种 |
| draft 的 `execute(batch=)` / `execute_draft_graph` | 一次 `Session.run` 产出多步 token。`replay` 没有 scheduler 的 `batch`。多张 draft 图时不能用最后一次捕获的那张 | 保留 `propose_chain`。runner 把和 NPU graph 相同的 `ShapeKey` 传进来，按 `_sessions[shape_key]` 取。没有这个键就返回空，再重放这个键的逐步 NPU graph |
| `kernel_plugins/npu/eagle.py` 和 `init_eagle_draft_runtime` 的薄钩子 | 代码。钩子必须留在 worker 上才能把 scheduler batch 交进去；图的重放仍是插件 backend 的 `execute_draft_graph` | 保留。不把这段准入塞进 `replay` |
| PD 的 `npu_draft_kv_generation` | 不在这张图的设计里 | 不动 |

---

## 12. 收尾前要核对的差异

本章是 2026-11-23 对照现行设计和代码后的清单。一项做完或结论变了，先改这一章，再算完成。

### 12.1 已经对齐

`resolve_decode_backend` 不再内嵌选择，挂载用插件的 AROUND。target 成功路径是 `load_batch` 然后 `backend.replay`。同一个校验决定走 Session 还是这张 key 上的 NPU graph，一次 forward 只跑一种。动态输入用 `GraphUnit.update`，不走 `replay_with_input_update`。draft 的多步 suffix 仍走 `execute_draft_graph`。runner 在 `propose_chain` 之前算出和逐步 NPU graph 相同的 `ShapeKey`，按 `_sessions[shape_key]` 取 Session；没有这个键或校验失败，再落到这一步的 NPU graph。

`MegaCapture` 能切换 `DAGGraph` 和 `Eager`。嵌套只改当前捕获的模式，不新开节点列表。外面已经开着捕获时，`capture_units` 记进这一张，不再另开。宿主 forward 不放进这张 capture。〔R1〕服务捕获不用 `LowerCopies`。handoff 的 `copy_` 在 `MegaCapture` 外执行，不记成 `OpNode`；replay 由 `unit.update` 重填缓冲。`cleanup` 先 `runtime.close()`，多段图还关掉 `segment_runtimes` 里的其余 Session。draft 按传入的 `ShapeKey` 从 `_sessions` 取图。`unit.update` 地址失配的退回见 §11.3。

### 12.2 还没做完，设计更合适

| 差异 | 代码现在 | 更合适的一边 |
| --- | --- | --- |
| 设备上的发射槽 | `bindCapturedIo` / `prepareCaptured` 在源码里 | 重新编译 `ascendmk_rt` 后才进入正在跑的进程。`ObserveLaunches` 还依赖 `libmk_capture.so`，尚未在 NPU 上跑过 |
| 参数包里对不上本次调用张量的指针 | 无张量返回值时，placeholder 槽的值不是输入地址则这次 launch 不进图；否则输入视为原地写。其余 8 字节槽保持捕获原值，只重写 placeholder 和已匹配的 address slot | 不把所有 8 字节都当成指针。长度、标志和没被认出来的张量地址怎么分开，见 layered-design §0.4.7，后面再定 |

### 12.3 代码更合适，保持不动

| 差异 | 为什么留着代码 |
| --- | --- |
| draft 不进 `replay(shape_key)` | 一次 `Session.run` 产出多步 token，而且 `replay` 看不到 scheduler 的 `batch`。图按 runner 传入的 `ShapeKey` 从 `_sessions` 取 |
| `eagle.py` 和 `init_eagle_draft_runtime` 的薄钩子 | 钩子必须留在 worker 上才能把这份 batch 交进去。图的重放仍是插件的 `execute_draft_graph` |
| `ModelCache` 仍在 `glm5_2.py` | SGLang 接入不调用 `Glm52MegaKernel.forward`。这套缓存和 `execute_only` 是模型源码里的另一条入口，不是这张 Session 的回退 |
| 主机步骤没有单独的 steps 列表 | 现行不建 steps 列表。多段时整张 Session 丢掉，改走 NPU graph，不按段重放 |

---

## 附：本文引用的关键代码位置

- blockrt DAGCapture：`megakernel/python/blockrt/runtime/tracer.py`（record L93 / build L203）
- blockrt 构建/重放：`megakernel/python/blockrt/runtime/__init__.py`（build L298 / run L342 / _run_with_static_tuning L365）
- blockrt 缓存：`megakernel/python/blockrt/models/model_cache.py`（GraphCacheKey L47 / ModelCache L162）
- blockrt 整模型：`megakernel/python/blockrt/models/glm_5_2/glm5_2.py`（__capture L469 / forward L637）
- 单算子 compile_graph：`megakernel/python/megakernel/backend.py`（compile_backend L76）
- DirectGraph：`megakernel/python/megakernel/_direct.py`（_Scope L205 / DirectGraph L313）
- 融合：`megakernel/python/megakernel/fusion.py`（PackedGraph L81）
- SGLang 侧：`sglang_npu/.../megakernel/compiler_backend.py`（install_compiler L99）
- SGLang backend 抽象：`sglang_npu/.../runner_backend/base_cuda_graph_backend.py`（L28）
- SGLang 整图/原生 backend：`sglang_npu/.../npu_cudagraph_backend.py`（NPUCudaGraphBackend L41）
- 双路径互斥：`sglang_npu/.../model_runner.py`（L667 megakernel-native / L1003 megakernel）

---

## 修订记录

| 编号 | 日期 | 修改 |
| --- | --- | --- |
| R1 | 2026-11-25 | 服务捕获不再用 `LowerCopies` 把 `aten.copy_` 记进 Session。target 的 handoff `build` 和 `block_tables.zero_()` 挪到 `MegaCapture` 外，与 draft 的填缓冲相同；捕获里只记录模型自己的 `build`。原因：`copy_kernel` 是 `@native` 包出来的 `_NativeKernel`，BlockRT 编译器要求 `JITFunction`，并且签名也不是 `(io_tensors, tile_id, tile_count)`。这些拷贝在 replay 时由 `unit.update` 重填。§8.16 里「模型外 `copy_` / `mul` / `index` 进同一张 Session」留到有可编译的 mega-kernel 之后。正文〔R1〕标在 §4、§8.5、§8.16、§9、§9.1、T3、§12.1。 |
| R2 | 2026-11-25 | 修复推理回放时在 `batch.seq_lens.cpu()` 暴露的异步 NPU 内核异常（`507011`）。原因：`megakernel_oss` 中 `GraphBuilder::addOpWithShapeInfer`（`graph.cpp`）和 `Session::buildOpGraph`（`session.cpp`）将双算子集合通信（`all_reduce_publish` / `all_reduce_rsag_stage` / `all_gather_publish`）声明为输出张量的 `ShmemRecyclable` / `ShmemPersistent` 覆写成了普通 HBM `Recyclable`，导致 AIV kernel 调用 `shmem_ptr` 解析非对称堆地址触发内存异常；同时 `memory_planner.cpp` 将所有 `ShmemRecyclable` alias 到 offset 0 且将 `publish/consume`、`RSAG`、`onehot` 三类协议的 `ShmemPersistent` 混排在同一偏移段。修复：保留 schema 的 `Shmem*` 输出池属性，在固定 128 MiB `ShmemPersistent` 前缀内划分三类协议独立 sync 区间，并为 `all_reduce_publish` / `all_reduce_onehot` 分配位于共享 stage 之后的私有 `ShmemRecyclable` 槽位。 |
| R3 | 2026-11-25 | 修复 R2 之后仍然复现的 `507011`：原生 NPU Graph（target decode/verify）在 `KvQuantSparseFlashAttention` 上报 AIV `errcode:(341)` UB 越界。定位依据：`[SYNC-DBG]` 最后停在全部 rank 的 `enter=before_native_replay role=target`，且未加载 `libmk_capture.so` 时 `MegaCapture` 已被拒、没有任何 Session 重放过，说明故障发生在**纯原生路径**，只可能来自安装期的副作用。根因：权重是零拷贝交接的（`build.py:_rank_local_weights` 直接取 `model.state_dict(keep_vars=True)`，并用 `embed_tokens.weight.data_ptr()` 相等来断言共享），而 `Glm52MegaKernel._prepare_runtime_weights` 对 78 层调用 `Glm52Attention.preprocess_weights`，其中 `source.resize_(0)` 把**宿主仍在使用的** `kv_b_proj.weight` 存储直接释放，并且每层还跟一次 `torch.npu.empty_cache()` 把块还给驱动；`kept` 白名单里只有 MegaKernel 自己 `.contiguous()` 出来的 `w_kc` / `w_vc`，永远拦不住宿主张量。SGLang 的 `ascend_backend` 以及 `deepseek_v2_attention_mla_npu` 的 prefill/extend 仍走 `layer.kv_b_proj(kv_a)`，于是读到被回收重用的显存 → KV cache 与 indexer 输入变成随机字节 → `npu_quant_lightning_indexer` 产出越界的 `sparse_indices` → `npu_kv_quant_sparse_flash_attention`（`sparse_mode=3`、`sparse_block_size=1`、`tile_size=128`）按这些索引计算 UB 搬运偏移，触发 AIV UB 越界、邻近 AIC 等待超时 trap。修复：`_rank_local_weights` 一并返回宿主自有的 storage 指针集合（在本函数里用 `torch.cat` 重建的 KV-B 不计入），`build_runtime` 通过 `Glm52MegaKernel.mark_host_owned_storages` 下发，`preprocess_weights(host_owned_storages)` 把它并入 `kept` 白名单并记在模块上供 `prepare_attn` 的惰性调用复用；删除逐层的 `torch.npu.empty_cache()`。同时在 `Binding.build` 前后快照宿主全部权重的 `(data_ptr, nbytes)`，一旦运行时搬动或释放宿主存储就在安装期直接报错，避免以后再出现同类静默破坏。附带两处：`MegaGraphBackend._capture_{target,draft}_session` 去掉 `MegaCapture` 之前多余的那次 `forward_fn()`（`capture_one` 已经走过两次 warmup 加一次录制，第四次只会在两次图捕获之间搅动分配器和 KV 槽位）；`_dbg_sync` 改为 `SGLANG_NPU_MK_SYNC_DEBUG=1` 显式开启，默认不再为每次重放付一次全设备同步。 |
