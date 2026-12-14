# 已知问题

> **📌 现行（2026-12-14 更新）。** 本文只保留**未解决**条目；已解决与已关闭条目已删除，历史记录见 git 历史（`git log --follow docs/known_issues.md`）。
>
> 与统一设计的对应关系见 [megakernel-plugin-design.md](megakernel-plugin-design.zh.md) §9.2（保留的扩展点）。设备侧未验证的条目只在本文件跟踪，统一设计不重复登记。

面向 `sgl-npu-mega` 的 megakernel（MK）插件。每条记录包含现象、证据、影响范围、
已排除的原因和后续处理。

状态：本文剩余条目均为 `OPEN`（未修复）。

---

## MK-KI-011（OPEN）宿主未释放 EAGLE draft runner 的 graph backend

`MegaGraphBackend.cleanup()` 会关掉三张 Session 表（`graph_backend.py:451-463`，含分步
draft 的 `_step_sessions`），但宿主只在 decode runner 的释放路径调用它：

- `sglang/.../model_runner_components/cuda_graph_setup.py:390-398` 的
  `release_decode_cuda_graph()` 只对 `decode_runner.backend` 调 `cleanup()`；
- nextn 的 backend 由 `Binding.graph_backend()` 单独新建
  （`sgl_npu_mega/integration/binding.py:205-216`，每次返回一个独立的
  `MegaGraphBackend`），decode 的 `cleanup()` 碰不到它；
- EAGLE draft runner 及其 backend 互相引用，宿主不显式清理时由循环 GC 兜底，
  而 GC 不保证释放其中的设备内存。

**影响**：正常服务期间 Session 数量受 `capture_bs` × variant 限制，不会持续增长；
但**模型重载 / elastic reshard / runner 替换**时，旧 draft runner 的 `_step_sessions`
不会关闭，HBM 要等进程退出才归还。

**处理**：宿主在释放路径里对 draft runner 的 backend 也调 `cleanup()`（与 decode 同一处，
sglang fork 的 2 行改动）；或让 runner/backend 不再互相持有。修好前部署侧应避免在同一进程
里反复替换 draft runner。

---

## MK-KI-012（OPEN）sglang bs2 长上下文的 accept length 确定性待验证

**现象**：2026-12-07 的 accept 稳定性对比里，sglang bs2 64K/4K 的 id0 相对 bs1 出现 −1.90 的 accept
偏差，且两次运行生成相同 token 数但 verify 次数与 correct drafts 不同（真实 token 序列不同）。
mega 侧没有这种按 id 的分层，任何 ISL、任何请求都可能偏 0.3–1.3，说明 fused draft 对 batch 形状更敏感。

**待验证**（需要 8 张空卡）：

1. sglang bs2 64K/4K 重复跑两次，确认 id0 的 −1.90 是否逐位复现：复现 → 批次形状的确定性差异；
   不复现 → sglang 侧存在非确定性。
2. 同 bs2 配置只发 2 个请求（单批），验证“第一请求对受影响、第二请求对与 bs1 相同”的假设。

**影响**：只影响长上下文、小样本下 accept 的逐请求比较；点均值结论仍按 2 倍标准误判断。

---

## 附：基准测试必须用 greedy

`integration/binding.py` 的 `target_route` 用 `greedy(batch)` 做门控（`binding.py:230`；`replicated_target_decline` 另有 `:64`）。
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
| 已知限制 | ① GLM-5.3 的 `SUPPORTED_MODELS` 条目要求 `tp_size=8`（约 391 GB 权重，TP<8 单卡放不下）；这是模型约束，不是插件对所有模型的硬门禁，新模型可在表里声明别的 `tp_size` ② 只有 batch size 本身等于某个 graph bucket（`_pad_to_bucket(size) == size`）时才走分步 Session，需要 padding 的 batch 回宿主 eager（`draft_step.recorded_step` 返回 `None`） ③ 宿主只在 decode runner 的释放路径调 `backend.cleanup()`，EAGLE draft runner 的 backend 未释放，step Session 生命周期等于进程（见 `known_issues.zh.md` MK-KI-011） |
| 未完成 | 全量 1319 题只有 `mega_spec_fused_draft` 的历史记录（已从仓库移除，见 git）；分步模式与 bs≥4 的 1319 题数字未跑。KV-B 重复占用（原 KI-010）已实测并写入统一设计 §6.1；原 MK-KI-009 已关闭（capture 阶段预热，历史见 git） |
