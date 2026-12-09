# 统一设计：本分支待办与代码/设计差异对照

> 2026-12-08 建立并复核。来源：统一设计 §9.2 / §10 / §11 的 M、I、B、N 条目，以及历史差异记录。
>
> 本文只保留**尚未对齐**的项；已解决项已从本文删除，历史见 git。「实现与预期有落差、但不属设计冲突」的项（`SCHEDULING_MODE=dynamic` 下的 MK 录图、SHMEM 构建期门禁、旧文档基线过期）仍记录在设计 §0.2.6 / §12.7。
>
> 状态取值：`TODO` 未开始 / `WIP` 进行中 / `BLOCKED` 等跨仓或设备。
>
> 2026-12-08 验证轮次：C 组待办已做三仓 + 已安装 site-packages 的静态核对（未占卡），结论并入 §4 与 §5。
>
> 2026-12-09：C 组转入 [known_issues.md](known_issues.md)（MK-KI-007 / -009 / -010），本文只留 §5 的扩展点结论与 §6 的验证记录。

## 0. 总览

| 分组 | TODO | BLOCKED | 合计 |
| --- | --- | --- | --- |
| A. 设计更合适、代码未做 | — | — | 0 |
| B. review 遗留 | — | — | 0 |
| C. 需设备或实测 | — | — | 0（已转入 `known_issues.md`：MK-KI-007 / -009 / -010） |

优先级：**本文已无待办**。设备侧只剩 `known_issues.md` 的三条：MK-KI-007（BS≥4 capture abort / OOM）、MK-KI-009 A（首点被 `static_tune` 污染）、MK-KI-010（KV-B 重复占用，待量测）。

## 1. 差异结论速查（代码 vs 设计）

| 待办 | 关联记录 | 差异结论 | 以哪边为准 |
| --- | --- | --- | --- |
| — | — | 需设备或实测的项已全部转入 `known_issues.md`，本文不再重复登记 | — |

## 2. A. 设计更合适、代码还没做

本组无未完成项。A5（`fused_extend`）已于 2026-12-09 定为**未来扩展项**：代码保留、不删，文档标注当前不开放（统一设计 §9.2 M7）。

## 3. B. 本次 review 产生的遗留

本组无未完成项。

## 4. C. 需要设备或实测才能定

本组事项已全部转入 `known_issues.md` 跟踪，本文不再保留副本：

- KV-B 重复占用（原 C2）→ MK-KI-010；
- BS≥4 capture abort / OOM（原 C5）→ MK-KI-007；
- 首点被 `static_tune` 污染（原 C5）→ MK-KI-009 A。

> C4（`_capture_inputs` 只写不读）与 §5 的 `note_opaque_launch` / `uses_capture_batch` 已于 2026-12-09 定为**扩展点**：代码保留、不删（性能调优阶段可能重新启用），只在文档标注当前没有生产使用者。

## 5. 顺带发现（前四条保留为扩展点）

| 发现 | 证据 | 影响 |
| --- | --- | --- |
| `note_opaque_launch()` 零调用 → `_opaque_count` 恒 0 → `log_skipped_launches()` 恒 no-op | `megakernel/blade/graph/capture/dag.py:330`、`:165` | 保留为扩展点（2026-12-09）：captured-launch 生产者回来后即可复用，不删；设计 §0.4.7「跳过的 launch 不进图」当前没有生效路径 |
| `bindCapturedIo` 缺两张槽表的重叠检查（旧 `ArgumentImage.materialize` 有）、`writeCapturedU64` 不查 8 字节对齐 | `session.cpp:378-380`、`:341-347` | 保留为扩展点：captured 入口已由 `Session::build()` 显式拒绝（`cbe6145dc`），复活该路径前必须补检查并放开该门禁。`resolveShmem*Ptr` 已随 Shmem 内存池整体删除 |
| `graph_backend.py:28` 的 `uses_capture_batch = True` 三仓无读取点 | `grep -rn uses_capture_batch` 只命中定义 | 保留为宿主契约扩展点（2026-12-09）：宿主当前不读该标志，两个 runner 都传 `capture_inputs=None` |
| `graph_backend.py:90-91` 的 `capture_inputs is not None` 分支对 `MegaGraphBackend` 不可达 | 两个宿主 runner 都硬编码 `capture_inputs=None`（`decode_cuda_graph_runner.py:1620`、`eagle_draft_cuda_graph_runner.py:643`）；`capture_native()` 是唯一产生 `_graphs[shape_key]` 的调用，fallback / draft 主路径 / `can_run()` 都依赖它 | 保留为扩展点；「把宿主捕获降级为一次 warmup」只是可选优化，需同 shape 对比 `dag_nodes_target.txt` 逐行 diff，且必须全 TP rank 一起改 |
| `glm5_2_attention.py:485` 的无参懒调用若在 `mark_host_owned_storages` 之前触发，会把宿主活权重 `resize_(0)` 掉 | `:354-357`、`:485`；`tests/models/test_glm52_mtp.py:84` 就是无参调用 | 当前不可达（`build.py:87-103` 保证顺序），但是 use-after-free 形状的隐患 |
| sglang `plugin_kernels/README.md` 的「How a plugin runs」主句与 NPU 实际不符 | `:36-39` 写 binding 在 argument resolution 期、权重加载前校验 spec 并 `stops the server`；NPU 实际是 `arg_gate` 只 warning、`prepare` 期温和 decline（括号已补「finish the check when the spec is prepared」，未点明 NPU） | 按 NPU 语义改写或点明例外，否则易误导接入方 |

## 6. 上机验证记录

| 项 | 结果 |
| --- | --- |
| CI forward（2026-12-08，4.9 容器，TP=2，真实权重 `GLM-5.3-W4A8C8-from-MXFP8`） | `ci.sh forward` exit 0；`test_glm52_forward.py` PASS（15 层 / 100 iters，`min=3.92 ms`、`steady_avg=3.95 ms`）；`test_glm52_mtp.py` PASS（两 rank 各 100 次 replay）。修复了离线 MTP 测试向 `unit.update` 多传 `num_spec_steps` 的问题（`363aebe`） |
| CI 复验（2026-12-09，重建后的 blade 0.3.2 + 插件 0.3.2，synthetic 权重） | `ci.sh ops forward weights=synthetic` exit 0：`tests/unit` 236 passed（1 skipped）、`tests/operators` 8 tests OK（857 s）、forward PASS（TP=2 / 15 层，279.6 s） |
| 分步 MK draft 服务路径（本机 8 卡，`mega_spec_no_fuse_draft`，MTP=5，ctx 16384） | `role=nextn mode=native` 8/8；`capture_draft_decode_step` 8/8；`replay_draft_decode_step` 8/8；`MK capture shape=… host=True generic=True short=True` 16 行；四类回退标记 0 命中 |
| 精度与 perf（2026-12-09，bs2 / MTP=5 / GSM8K 100 题，ctx 16384，4-shot，greedy） | `sglang_spec` 99/100、`mega_spec_fused_draft` 98/100、`mega_spec_no_fuse_draft` 99/100；fused 唯一差异是第 87 题算术分歧（10080 vs 9360，McNemar p=1.0），no_fuse 与基线逐题一致。TPOT p50 依次 9.02 / 7.59 / 8.84 ms，accept length 4.39 / 4.38 / 4.39；`unparsed=0`，mega 服务日志有 `Ascend MK dispatch` 标记 |
| 已知限制 | ① 准入硬要求 `tp_size == 8`，TP=2 时 MK 不装（arg_gate 会 warning + 回退原生）；391 GB 权重在 TP=2 下每 rank ~195 GB > 单卡 91.75 GiB，物理上也不可行 ② 只有 `padded bs == 原始 bs` 的 batch 用单步 Session，其余回宿主 eager ③ step Session 生命周期等于进程（宿主未对 EAGLE draft runner 调 `backend.cleanup()`） |
| 未完成 | 全量 1319 题只有 `mega_spec_fused_draft` 的历史报告（`benchmark/reports/2026-12-08-quality-gsm8k-mtp5.md`）；分步模式与 bs≥4 的 1319 题数字未跑。KI-009 A 的复测数据与结论已写入 `known_issues.md`；KI-007（MTP=5）与 KI-010 仍待测 |
