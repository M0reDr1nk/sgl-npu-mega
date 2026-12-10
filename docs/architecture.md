# A5 原生融合架构

> **📌 状态：部分过时（2026-12-07，含 `ba459b0` 复核）。** 现行统一口径见 [megakernel-plugin-design.md](megakernel-plugin-design.md)；仓库根 [README.md](../README.md) 的「文档索引」仍列本文。
> 仍可引用：仓库边界、双/三份图、编译与缓存、性能验证边界。
> **已修正（2026-12-07）**：「算子和录图」一节原写「手写 `operators/ascendc/` 与 `operators/triton/` 暂未随本分支加入；服务路径不依赖 `blockrt_ops.so`，也不需要 CMake、Catlass 或 SHMEM」——现已改为「native 是默认、手写 AscendC 按算子按窗口回归」，与 `glm5_2_layer.py:489-491` 的 `try_direct_route` 一致。
> **仍需修正**：出包与部署见统一设计 §12。Catlass 与 SHMEM 输入已于 2026-12-08 整体移除，本文相关描述已同步。

## 仓库边界

- **megakernel / Blade**：公共录图、张量和依赖图、原生子函数编译、缓存、设备静态调度及 SDK 通信。
- **sgl-npu-mega**：SGLang 插件、GLM 权重与 KV 零拷贝绑定、模型组图、逐算子的原生 tile 契约。
- **SGLang 主仓**：沿用原生模型、调度器、KV 池和图 runner 生命周期。插件使用其公共 entry point，不改框架来迁就 MK。

`pyproject.toml` 在 `sglang.srt.plugins` 登记 `sgl_npu_mega:register`。回调只用
`sglang.kernels.plugin_kernels.npu.spec.register` 发布 architecture 对应的
`models/glm52/spec.py` 路径，不导入模型、不初始化 NPU。由 SGLang 延迟选择 Target / NextN provider。

## 算子和录图

`operators/native/` 每个 CANN 算子一个 `TiledOperator` 契约，命名与算子一致。
模型显式使用原生 Torch/TorchNPU 调用；Blade 根据重载找到契约，编译并复用子函数。
通信属于 Blade 的通用 SDK 接入，按实际 ProcessGroup 保持顺序，不依赖插件手写算子。

模型只通过 `blade.graph.capture.current_capture()` 和 `layer_scope()` 查询或标注录图。
上下文 token、张量身份实现和私有 registry 留在 Blade 内部。

`operators/native/` 是服务路径的**默认**算子契约目录。**按需手写 AscendC / Triton** 是受支持的形态，允许按算子、按窗口回归；当前落地的只有 AscendC 的 `moe_init_routing`，Triton 目录预留、随后加入：
当前 `operators/ascendc/` 只有 `moe_init_routing` 一个算子，用 `blade.graph.ops` 的
`AscendCOp` + `@register` 注册，由 `models/glm52/glm5_2_layer.py` 在录图上下文里通过
`try_direct_route` 调用——它把算子收窄到 direct ranking 优于通用 SDK routing 的小批量窗口
（`DIRECT_ROUTE_MAX_ROUTES = 128`），窗口外回退到 SDK 路径。

因此服务路径**会**加载 `ascendc_ops.so`（`operators/ascendc/_payload.py` 在 import 期加载，旧名 `blockrt_ops.so` 仍兼容，
失败只记 warning 并返回 `None`；命中窗口却没有 payload 时 `try_direct_route` 打**一次** warning 后回退，服务继续运行），带 payload 的部署需要
CMake 与 CANN；SHMEM 与 Catlass 输入已整体移除，构建与运行都不再需要。
`operators/python/` 已撤销。

发布包按带 AscendC 载荷的形态准备。服务命中 direct-route 窗口时才会 import
`operators.ascendc`，未命中时不加载——这只是加载时机，不作为一种「native-only
部署形态」对外声称。

## 回放和输出所有权

`integration/graph_backend.py` 复用 `NPUCudaGraphBackend` 生命周期。录图时全 TP
确认每个 Session 的就绪状态。默认 `replicated` 模式下，回放使用各 rank 一致的调度批次，不额外发起 CPU 投票。
PD Draft 的 KV readiness 是本地状态，仍须全体准入。

每个桶保留宿主原生图，供不受 MK 支持的采样、布局和长上下文使用。Target 和融合 Draft 录通用 MK Session，
满足条件时再录短上下文 Session。分步 Draft 录单步 Session。额外 Session 有启动和显存成本。capture 日志记录每桶耗时、
已分配显存增量，以及原生图、通用图和短上下文图是否存在；增量是 allocator 统计，不是图对象独占字节数。
当前不存在保证永不回退的部署模式，因此不能无条件删除原生图或通用 Session。

短上下文采用逐 token 的 `position + 1` 顺序前缀，范围受 `index_topk` 与 MTP 步数约束。
长上下文 Draft 复用首步 QLI 时保持首步 KV 可见长度。两类拓扑和缓存键分离，越过阈值后
切回通用图，不能把短图继续用于长请求。

Target 和融合 Draft 的 Session 输出通过预分配双缓冲交给宿主，保留隔离、避免逐次分配；准入仍拒绝
`SGLANG_ENABLE_OVERLAP_PLAN_STREAM`。返回张量只按 runner 的逐步消费契约使用，不能长期持有。

## 编译与缓存

`MK_CACHE_DIR` 指定进程统一的绝对缓存根；未指定时使用
`${XDG_CACHE_HOME:-~/.cache}/megakernel`。配置在公共缓存模块首次载入时读取一次，
CANN / Triton / SDK 通信 / native runtime 共用该根，切换 CWD 不改变缓存位置。

相同静态请求跨节点去重、并行编译，全部输出校验成功才发布。每 rank 最多四个 worker，
再按 CPU affinity 与本机 rank 数分配预算；未提供 LOCAL_WORLD_SIZE 时采用通信组规模保守限流。

## 性能验证边界

MlaPrologV3 与 interleaved 分解路径遵循宿主 MLA/RoPE 布局选择，不能单方面改 MK 开关
导致原生 fallback 的 KV 布局失配。归一化权重转换在预处理完成，Indexer 系数由元数据 kernel
一次写出，图内直接读取。分解路径的投影 Gather 仍承担连续存储物化，删除前须补齐通用 stride
接入并做数值验证。

Verify → 宿主 Draft Extend → MK Draft Decode 是当前执行边界。已禁用的旧 FusedMTP proposer
删除；Extend 进入 Session 必须另行验证采样、隐藏状态交接和 KV 生命周期，不能靠恢复旧开关。

硬件同步方向与消费者 prewait 必须在相同 tile 排布、精度通过后用 A5 单变量实测决定。
源码简化和 CPU 回归不能替代 TP8 的 Verify / TPOT / 接受长度 / 精度对照。
