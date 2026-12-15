# 已知问题

> **📌 现行（2026-12-15 更新）。** 本文只保留仍需关注的条目：现存缺陷，以及已记录但暂不修改的条目。已关闭条目已删除，历史记录见 git 历史（`git log --follow docs/known_issues.md`）。
>
> 与统一设计的对应关系见 [megakernel-plugin-design.md](megakernel-plugin-design.zh.md) §9.2（保留的扩展点）。设备侧未验证的条目只在本文件跟踪，统一设计不重复登记。

面向 `sgl-npu-mega` 的 megakernel（MK）插件。每条记录包含现象、证据、影响范围、
已排除的原因和后续处理。

状态：本文已无 `OPEN` 条目；MK-KI-011 记为「当前路径无可观测影响，暂不修改」。

---

## MK-KI-011（已记录，暂不修改）宿主未释放 EAGLE draft runner 的 graph backend

宿主只在 decode runner 的释放路径调用 `MegaGraphBackend.cleanup()`
（`release_decode_cuda_graph()`），而 nextn 的 backend 由 `Binding.graph_backend()` 单独新建，
所以 EAGLE draft runner 的 Session 只能落到循环 GC。

**为什么不是现行缺陷**：上游的 draft runner 只在启动时 capture 一次
（`eagle_worker_v2.py:556-559`，上游 `cde5a6e30f`，2025-10-17），worker 活到进程结束。
本条目原先列的影响场景——模型重载 / elastic reshard / runner 替换——在当前 fork 里没有实现路径；
唯一的重入点（adaptive 建状态，`:2121`）是**故意保留旧 runner** 的
（`_override_worker_state` 会把它还原回在用状态），在那里清理会打挂正在服务的 runner。

**2026-12-15 实测**（BS8/MTP5，1K+16K；基线 vs 增加 `release()` + registry + `atexit` 的构建）：
两轮退出码均为 0，teardown 期异常全为 0（`Traceback`、`cannot schedule new futures after shutdown`、
`Fatal Python error`、`PK_ASSERT`、段错误），HBM 归还耗时 594 s / 595 s，capture 计数 32，
accept 与 TPOT 一致。进程退出本身就会归还设备内存，因此"未释放"**当前没有可观测后果**。

**处理**：暂不合入。分支 `fix/backend-release-atexit`（`sgl-npu-mega`，`a02ca20`）保留了一个幂等的
`release()`、`WeakSet` 注册表和一个 `atexit` 回调，将来真出现 runner 替换路径时可直接用。
runner 反向引用**故意保持强引用**：这个环同时也是"backend 在用期间 runner 一定活着"的保证。

---

## 附：基准测试必须用 greedy

`integration/binding.py` 的 `target_route` 用 `is_plain_greedy(batch)` 做门控（`binding.py:230`；`replicated_target_decline` 另有 `:64`）。
temperature > 0 时 target 直接走 HOST，**测到的不是 MK**。

现行入口是 `benchmark/bench`（`benchlib.cli`），greedy 由
`benchmark/configs/defaults.yml` 的 `workload.extra_inputs` 固定 `temperature: 0` + `seed: 42`（`top_k: 1` 在 quality 配置的 `generation_kwargs`）；
旧的 `bench_perf.sh`、`PERF_EXTRA_INPUTS` 与 `PERF_SCENARIOS_ALL_BS_MTP3.md` 均已删除。

---

## 附：上机验证记录（2026-12-08 / 2026-12-09）

| 项 | 结果 |
| --- | --- |
| CI forward（2026-12-08，4.9 容器，TP=2，真实权重 `GLM-5.3-W4A8C8-from-MXFP8`） | `ci.sh forward` exit 0；`test_glm52_forward.py` PASS（15 层 / 100 iters，`min=3.92 ms`、`steady_avg=3.95 ms`）；`test_glm52_mtp.py` PASS（两 rank 各 100 次 replay）。修复了离线 MTP 测试向 `unit.update` 多传 `num_spec_steps` 的问题（`363aebe`） |
| CI 复验（2026-12-09，重建后的 blade 0.3.2 + 插件 0.3.2，synthetic 权重） | `ci.sh ops forward weights=synthetic` exit 0：`tests/unit` 236 passed（1 skipped）、`tests/operators` 8 tests OK（857 s）、forward PASS（TP=2 / 15 层，279.6 s） |
| 分步 MK draft 服务路径（本机 8 卡，`mega_spec_no_fuse_draft`，MTP=5，ctx 16384） | `role=nextn mode=native` 8/8；`capture_draft_decode_step` 8/8；`replay_draft_decode_step` 8/8；`MK capture shape=… host=True generic=True short=True` 16 行；四类回退标记 0 命中 |
| 精度与 perf（2026-12-09，bs2 / MTP=5 / GSM8K 100 题，ctx 16384，4-shot，greedy） | `sglang_spec` 99/100、`mega_spec_fused_draft` 98/100、`mega_spec_no_fuse_draft` 99/100；fused 唯一差异是第 87 题算术分歧（10080 vs 9360，McNemar p=1.0），no_fuse 与基线逐题一致。TPOT p50 依次 9.02 / 7.59 / 8.84 ms，accept length 4.39 / 4.38 / 4.39；`unparsed=0`，mega 服务日志有 `Ascend MK dispatch` 标记 |
| 已知限制 | ① GLM-5.3 的 `SUPPORTED_MODELS` 条目要求 `tp_size=8`（约 391 GB 权重，TP<8 单卡放不下）；这是模型约束，不是插件对所有模型的硬门禁，新模型可在表里声明别的 `tp_size` ② 只有 batch size 本身等于某个 graph bucket（`_pad_to_bucket(size) == size`）时才走分步 Session，需要 padding 的 batch 回宿主 eager（`_prepare_stepwise` 返回 `False`） ③ 宿主只在 decode runner 的释放路径调 `backend.cleanup()`，EAGLE draft runner 的 backend 未释放，step Session 生命周期等于进程（见 `known_issues.zh.md` MK-KI-011） |
| 未完成 | 全量 1319 题只有 `mega_spec_fused_draft` 的历史记录（已从仓库移除，见 git）；分步模式与 bs≥4 的 1319 题数字未跑。KV-B 重复占用（原 KI-010）已实测并写入统一设计 §6.1；原 MK-KI-009 已关闭（capture 阶段预热，历史见 git） |
