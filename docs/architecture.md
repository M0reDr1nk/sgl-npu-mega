# A5 原生融合架构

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

`operators/ascendc/` 与 `operators/python/` 只保留尚有旧 EP、独立 MLA、分片 Embedding
调用方的手写内核与包装；调用方替换并验证后，接口、实现、构建项一起删除。
`operators/triton/` 是 Triton 实现与适配，不把手写实现放到 native 契约目录。

## 回放和输出所有权

`integration/graph_backend.py` 复用 `NPUCudaGraphBackend` 生命周期。录图时全 TP
确认每个 Session 的就绪状态，普通回放只读各 rank 一致的调度批次，不逐步 CPU 投票。
PD Draft 的 KV readiness 是本地状态，仍须全体准入。

每个桶保留宿主原生图，供不受 MK 支持的采样、布局和长上下文使用；另录通用 MK Session，
满足条件时再录短上下文 Session。三者有额外启动和显存成本，capture 日志记录每桶耗时、
已分配显存增量与三类图是否存在；增量是 allocator 统计，不是图对象独占字节数。
当前不存在保证永不回退的部署模式，因此不能无条件删除原生图或通用 Session。

短上下文采用逐 token 的 `position + 1` 顺序前缀，范围受 `index_topk` 与 MTP 步数约束。
长上下文 Draft 复用首步 QLI 时保持首步 KV 可见长度。两类拓扑和缓存键分离，越过阈值后
切回通用图，不能把短图继续用于长请求。

Session 输出通过预分配双缓冲交给宿主，保留隔离、避免逐次分配；准入仍拒绝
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

Verify → 宿主 Draft Extend → MK Draft Suffix 是当前执行边界。已禁用的旧 FusedMTP proposer
删除；Extend 进入 Session 必须另行验证采样、隐藏状态交接和 KV 生命周期，不能靠恢复旧开关。

硬件同步方向与消费者 prewait 必须在相同 tile 排布、精度通过后用 A5 单变量实测决定。
源码简化和 CPU 回归不能替代 TP8 的 Verify / TPOT / 接受长度 / 精度对照。
