# 统一设计：本分支待办与代码/设计差异对照

> 2026-12-08 建立并复核。来源：统一设计 §13 的 D-1…D-10 差异记录，以及 §9.2 / §10 / §11 的 M、I、B、N 条目。
>
> 本文只保留**尚未对齐**的项。已经回改文档或已有裁决的差异不再单列：D-4 / D-5 / D-6 / D-7 / D-8 已回改设计；D-1 的文档已按代码更新，去 hook 化本身已于 2026-12-08 落地；D-9 已决策；D-2 的单测与 D-10 的总表行已补。**已解决项（A1 / A2 / A6 / B2 / B3 / B4 / C1 / C3）已从本文删除**，历史见 git。「实现与预期有落差、但不属设计冲突」的项（`SCHEDULING_MODE` 静默禁用、SHMEM 构建期门禁、旧文档基线过期）仍记录在设计 §9.2 / §12.7。
>
> 状态取值：`TODO` 未开始 / `WIP` 进行中 / `BLOCKED` 等跨仓或设备。
>
> 2026-12-08 验证轮次：C 组待办已做三仓 + 已安装 site-packages 的静态核对（未占卡），结论并入 §4 与 §5。

## 0. 总览

| 分组 | TODO | BLOCKED | 合计 |
| --- | --- | --- | --- |
| A. 设计更合适、代码未做 | 1（A5） | — | 1 |
| B. review 遗留 | 1（B1） | — | 1 |
| C. 需设备或实测 | 2（C2、C4） | — | 2（另有 C5 索引，见 `known_issues.md`） |

优先级：**P1 插件内收尾（B1、A5、C4）→ P2 文档 → 设备量测（C2）**（上游化不再作为诉求，fork 分支即部署基线；已知问题见 C5）。

## 1. 差异结论速查（代码 vs 设计）

| 待办 | 关联记录 | 差异结论 | 以哪边为准 |
| --- | --- | --- | --- |
| A5 | M7 | 代码保留 `sglang_fused_extend_abi = 2` / `forward_mtp_sequence`，无服务调用点 | 设计：删除或明确标为「未开放」 |
| B1 | D-3 | 两侧签名已对齐，插件多一个没人传的 `shape_key=None`（`a64b0c3` 为旧 worker 兼容引入） | 代码：删参数、key 恒由插件重建，补 key 等价单测 |
| C2 | B19 | **原结论部分成立、因果说反**：生产路径上 `resize_(0)` 不执行；持有者不阻止释放，只会造成 use-after-free | 代码：需上机量的是 KV-B 重复占用，不是「是否释放」 |
| C4 | N7 | `_capture_inputs` 只有写和清，三仓 + site-packages 零读取点 | 代码：删除写与清（4 处改动），风险极低 |
| C5 | D-6 | 未解决项已收敛到 `known_issues.md` | 见该文档各条「下一步 / 待查」 |

## 2. A. 设计更合适、代码还没做

| # | 事项 | 代码证据（2026-12-08 核对） | 关联记录 | 归属 | 建议动作 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| A5 | draft extend 单步接入 / `fused_extend` 处置 | `models/glm52/glm5_2_mtp_runtime.py:358` 声明 `sglang_fused_extend_abi = 2`，`:360` 有 `forward_mtp_sequence`，`:416-419` 的 `clear_graph_cache` 还在清 `_fused_extend_graph_runner`；sglang、megakernel 与插件内均无调用点 | M7 | 插件 | 明确标为「未开放」或删除入口，避免死能力 | TODO |

## 3. B. 本次 review 产生的遗留

| # | 事项 | 代码证据（2026-12-08 核对） | 关联记录 | 归属 | 建议动作 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 插件残留 `shape_key=None` | `integration/draft.py:41` 的 `replay_draft_graph` 比宿主声明多一个 `shape_key=None`。来历：`f06961f` 最初就是必填 `shape_key`（旧宿主契约）；`a64b0c3`（2026-12-04）改为 `can_run_graph=False, shape_key=None`，docstring 写明「Older SGLang workers pass the completed shape_key directly」，并新增「`shape_key is None` 时插件重建 key」分支；宿主 `348a20381e` 之后只传 `can_run_graph`（`eagle_worker_v2.py:805`），该参数在受支持组合里恒为 `None`。设计形态：签名与宿主声明逐字一致、门禁只看 `can_run_graph`、key 恒由插件用 `_pad_to_bucket` / `_make_graph_key` / `_sampling_variant` / `_resolve_attention_variant` 重建 | D-3 | 插件 | 删参数；`:58-64` 门禁改为 `can_run_graph`；`:69` 的 `if shape_key is None:` 分支取消；同步改 `tests/unit/test_decode_loop.py:184` 的 `replay(shape_key=captured_key)`（唯一锁旧 worker 兼容路径的用例）；补单测断言「插件算出的 shape key 与宿主 `execute()` 选中的 key 相同」 | TODO |

## 4. C. 需要设备或实测才能定（2026-12-08 已做静态验证）

| # | 事项 | 验证结论与证据 | 关联记录 | 建议动作 | 状态 |
| --- | --- | --- | --- | --- | --- |
| C2 | KV-B 预处理是否真的释放原存储 | **部分成立、因果说反**：`host_owned` 由 `build.py:14-19` 从 `model.state_dict(keep_vars=True)` 的 `.detach()` 逐张量收集 storage 首地址，因此所有 live 权重必然在 `host_owned` 内 → `glm5_2_attention.py:397` 的 `source.data_ptr() not in kept` 为假 → **生产路径上 `resize_(0)` 不执行**（`build.py:20-49` 的重建分支当前不可达）。且 `UntypedStorage.resize_(0)` 不看引用计数（CPU 实测：持有者一起变 `data_ptr()==0`），所以「持有者阻止释放」是反的——`kept` / `host_owned_storages` 是**安全**护栏（防 use-after-free），不是活性护栏。真正待量的是重复占用：按 `model_args.py` 默认值估算 TP=8 时每 rank 约 **286 MB** HBM（`w_kc + w_vc` 与宿主 `kv_b` 并存） | B19 | 上机量一层 attention 的 `memory_allocated()` 前后差、`w_kc`/`w_vc`/`kv_b_proj.weight` 的 `data_ptr` 与 `nbytes`；把重复占用写进容量表 | TODO（上机量测） |
| C4 | `_capture_inputs` 只写不读 | **成立**：写 `glm5_2_kernel.py:405`，清 `graph_backend.py:146-152` + `glm5_2_kernel.py:422-424`；三仓 + site-packages 全量搜索零读取点（含反射式：`tensor_bind.py:116-124` 的字段扫描排除下划线名，megakernel `blade/graph` 无对应属性约定）；`reset_capture_inputs` 唯一调用方是 `graph_backend.py:148` | N7 | 删 4 处：`:405` 写、`:422-424` 整个 `reset_capture_inputs()`、`graph_backend.py:146-152` 整块（含 `:146-147` 注释与 `:151-152` 的死 `elif`）；`tests/` 无引用，无需改测试 | TODO（可执行） |
| C5 | `docs/known_issues.md` 的未解决条目 | MK-KI-007（BS≥4 capture abort / OOM）、MK-KI-009 A（首点被 `static_tune` 污染）；数值等价门禁定义（原 MK-KI-004）已关闭、不再跟踪 | D-6 | 见该文档各条「下一步 / 待查」 | 见文档 |

## 5. 2026-12-08 验证轮次的顺带发现（未处理）

| 发现 | 证据 | 影响 |
| --- | --- | --- |
| `note_opaque_launch()` 零调用 → `_opaque_count` 恒 0 → `log_skipped_launches()` 恒 no-op | `megakernel/blade/graph/capture/dag.py:330`、`:165` | 设计 §0.4.7「跳过的 launch 不进图」也没有实际生效路径 |
| `bindCapturedIo` 缺两张槽表的重叠检查（旧 `ArgumentImage.materialize` 有）、`writeCapturedU64` 不查 8 字节对齐 | `session.cpp:378-380`、`:341-347` | captured-launch 生产者已随 native 执行层删除，该能力休眠、无参数包可 dump；复活该路径前必须补。`resolveShmem*Ptr` 已随 Shmem 内存池整体删除 |
| `graph_backend.py:28` 的 `uses_capture_batch = True` 三仓无读取点 | `grep -rn uses_capture_batch` 只命中定义 | 死标志或给未来宿主契约预留 |
| `graph_backend.py:90-91` 的 `capture_inputs is not None` 分支对 `MegaGraphBackend` 不可达 | 两个宿主 runner 都硬编码 `capture_inputs=None`（`decode_cuda_graph_runner.py:1620`、`eagle_draft_cuda_graph_runner.py:643`）；`capture_native()` 是唯一产生 `_graphs[shape_key]` 的调用，fallback / draft 主路径 / `can_run()` 都依赖它 | 死分支；「把宿主捕获降级为一次 warmup」只是可选优化，需同 shape 对比 `dag_nodes_target.txt` 逐行 diff，且必须全 TP rank 一起改 |
| `glm5_2_attention.py:485` 的无参懒调用若在 `mark_host_owned_storages` 之前触发，会把宿主活权重 `resize_(0)` 掉 | `:354-357`、`:485`；`tests/models/test_glm52_mtp.py:84` 就是无参调用 | 当前不可达（`build.py:87-103` 保证顺序），但是 use-after-free 形状的隐患 |
| sglang `plugin_kernels/README.md` 的「How a plugin runs」主句与 NPU 实际不符 | `:36-39` 写 binding 在 argument resolution 期、权重加载前校验 spec 并 `stops the server`；NPU 实际是 `arg_gate` 只 warning、`prepare` 期温和 decline（括号已补「finish the check when the spec is prepared」，未点明 NPU） | 按 NPU 语义改写或点明例外，否则易误导接入方 |
| 设计 §11.2 仍把 MK-KI-012 / MK-KI-013 列为 OPEN，而 `known_issues.md` 已按「已解决」删除这两条 | `docs/megakernel-plugin-design.md:689-690`；`docs/known_issues.md:3` 与现行条目 | 两处状态表不一致，按 `known_issues.md` 同步 |

## 6. 2026-12-08 上机验证记录

| 项 | 结果 |
| --- | --- |
| CI forward（4.9 容器，TP=2，真实权重 `GLM-5.3-W4A8C8-from-MXFP8`） | `ci.sh forward` exit 0；`test_glm52_forward.py` PASS（15 层 / 100 iters，`min=3.92 ms`、`steady_avg=3.95 ms`）；`test_glm52_mtp.py` PASS（两 rank 各 100 次 replay）。修复了离线 MTP 测试向 `unit.update` 多传 `num_spec_steps` 的问题（`32457a2`） |
| 分步 MK draft 服务路径（本机 8 卡，`mega_spec_no_fuse_draft`，MTP=5，ctx 16384） | `role=nextn mode=native` 8/8；`capture_draft_decode_step` 8/8；`replay_draft_decode_step` 8/8；`MK capture shape=… host=True generic=True short=True` 16 行；四类回退标记 0 命中 |
| 已知限制 | ① 准入硬要求 `tp_size == 8`，TP=2 时 MK 不装（arg_gate 会 warning + 回退原生）；391 GB 权重在 TP=2 下每 rank ~195 GB > 单卡 91.75 GiB，物理上也不可行 ② 只有 `padded bs == 原始 bs` 的 batch 用单步 Session，其余回宿主 eager ③ step Session 生命周期等于进程（宿主未对 EAGLE draft runner 调 `backend.cleanup()`） |
| 未完成 | GSM8K 100 题精度与 perf 数字：harness 用 subprocess 调 `aiperf` / `ais_bench`，需保证 `/usr/local/python3.12.15/bin` 在 `PATH`（见 `benchmark/docs/runbook.md` §6）；配置见 `benchmark/configs/runs/stage4_mk_stepwise_mtp5_tp8{,_bs2}.yml`。仓内现有报告是 `mega_spec_fused_draft` 的 1319 题全量（`benchmark/reports/2026-12-08-quality-gsm8k-mtp5.md`），不是分步模式的数字 |
