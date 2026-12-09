# 已知问题

> **📌 现行（2026-12-09 更新）。** 本文只保留**未解决**条目；已解决与已关闭条目已删除，历史记录见 git 历史（`git log --follow docs/known_issues.md`）。
>
> 与统一设计的对应关系见 [megakernel-plugin-design.md](megakernel-plugin-design.md) §11.1（技术债）与 §11.3（保留的扩展点）。设备侧未验证的条目只在本文件跟踪，统一设计不重复登记。

面向 `sgl-npu-mega` 的 megakernel（MK）插件。每条记录包含现象、证据、影响范围、
已排除的原因和后续处理。

状态：本文剩余条目均为 `OPEN`（未修复）。

---

## MK-KI-007（OPEN）BS≥4 的图捕获/显存边界：capture abort 与运行期 OOM

**现象**（2026-12-03 矩阵，MEM 0.75/0.80，TP=8，greedy）：

| 配置 | 结果 |
| --- | --- |
| ctx=65536 / BS=4 / MTP=3 | capture 推进中 `[PK_ASSERT]`（`buffer_manager.h:49`/`:52`）→ `Fatal Python error: Aborted`，scheduler exit=-6，3 次重试全失败 |
| ctx=32768 / BS=8 / MTP=3 | 同上（捕获 56 条后 abort，两次重试同样失败） |
| ctx=32768 / BS=8 / MTP=5 | 启动 2020 s 成功，ISL=4096 点 NPU OOM（需 758 MiB，剩 218 MiB） |
| ctx=32768 / BS=8 / MTP=7 | 启动 1021 s 成功，ISL=1024 点 NPU OOM（需 74 MiB，剩 37.8 MiB） |

同配置 sglang 基线全部正常。BS=1（256K）与 BS=2（128K）三档 MTP 均完整跑通。

**影响范围**：历史配置里 BS=8 / MTP=3 不可用、BS=8 / MTP=5 会 OOM；**2026-12-10 的 BS=16 / MTP=5 / ctx 32768 五个标准点已跑通**（warmup=32，见下），MTP=3 仍未复测。
启动时间随 BS 线性增长（冷缓存：bs1 ≈ 11–14 min，bs4 ≈ 19–26 min，bs8 ≈ 17–34 min，bs16 ≈ 35 min；内核缓存已热时 BS16 约 4 min）。

**当前状态（2026-12-08）**

- 现行 run 配置已按实测 OOM 收窄：`benchmark/configs/runs/mega_perf_mtp5.yml` 把 BS=8 的
  ctx 降到 65536、BS=16 降到 32768，注释里记录了首请求 OOM 的显存数值；
  `benchmark/configs/runs/mega_quality_gsm8k_mtp5.yml` 的 bs16 也把 `mem` 降到 0.65。
- `c14cbad` 增加了“NPU 显存释放后重试启动”，缓解的是启动重试，不是 capture abort 本身。
- capture abort（`buffer_manager.h:49`/`:52` 的 `PK_ASSERT`）仍未定位。

**2026-12-09 复测（MTP=5）**

按要求改用 **MTP=5**（此前 abort 是 MTP=3 的配置），`ctx=65536 / BS=4 / MEM=0.75 / TP=8 /
graph_bs=1,2,3,4`：

- **未复现** `[PK_ASSERT]`（`buffer_manager.h:49`/`:52`）/ `Fatal Python error: Aborted`：4 个 capture
  batch（bs=4/3/2/1）全部 `4/4` 完成，服务 ready，4/4 请求完成、0 失败。
- 启动到 health 200 用了 **7m49s**（server_args→Uvicorn 7m01s）。
- 峰值 HBM **85,044 MB（83.05 GiB）**，峰值时每卡剩约 13.3 GB。
- 证据：`benchmark/results/20261209_224010_mk_ki007_bs4_ctx65536_mtp5/`（仅存在于实验机，`results/` 被 gitignore；server.log 的
  `Capturing batches ... 100%`、`GET /health 200`；`hbm_sampler.log` 每 5 s 采样）。
- 编译缓存 `/root/.cache/megakernel`（121 MB / 1778 文件）在启动前后都在，未清理。

**结论**：BS=4 + MTP=5 + ctx 65536 这一档可以正常启动与 capture；**MTP=3 的历史 abort
本次未复测**（按要求改跑 MTP=5），BS=8 的历史 OOM 也未复测，因此本条保持 OPEN，
但可交付范围至少覆盖到 BS=4 / MTP=5。

**2026-12-10 复测（BS=16 / MTP=5 / 五个标准点 / warmup=32）**

配置：`mega_spec_fused_draft`，MTP=5，TP=8，BS=16，ctx=32768，mem=0.75，
`requests: 16`，`warmup_requests: 32`（两整波）；ISL/OSL 按 1K/1K、1K/4K、4K/2K、8K/1K、
16K/1K 依次执行。产物：`benchmark/results/20261210_004134_bs16_mtp5_fused_w32/`。

| ISL/OSL | TTFT ms | TPOT ms | ITL p50 | ITL p99 | out tok/s | 单用户 tok/s | 请求延迟 s | accept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1K/1K | 1642 | 16.8 | 52.5 | 58.6 | 630.3 | 59.5 | 18.8 | 3.42 |
| 1K/4K | 1565 | 13.7 | 58.3 | 60.0 | 954.0 | 73.0 | 57.6 | 4.04 |
| 4K/2K | 4192 | 16.0 | 57.5 | 60.0 | 742.9 | 62.5 | 37.0 | 3.68 |
| 8K/1K | 7191 | 21.1 | 56.8 | 60.2 | 524.0 | 47.4 | 28.7 | 3.33 |
| 16K/1K | 13369 | 26.5 | 57.1 | 60.1 | 369.6 | 37.7 | 40.4 | 3.34 |

- **五个点全部成功**：16/16 请求完成、0 失败，无 `PK_ASSERT` / abort / OOM。
- 启动到 health 约 **4m11s**（内核缓存已热；`run` 00:41:34 → health 00:45:45）。
- 本次共 **248 行 `[static_tune]`（31 个 graph × 8 卡）**，全部落在 warmup 内；五点 ITL p99
  都在 58.6–60.2 ms，说明 `warmup_requests: 32` 足够覆盖 BS=16 的 graph 集合，本批数据没有
  调优污染。
- 早先 `warmup_requests: 8` 的单点（1K/1K，p99 4637 ms）已被本轮回测取代，不再作为数据引用。

**后续**：仍按「裁剪 `CUDA_GRAPH_BS` 子集、复用 capture buffer、或捕获前做显存预算检查」
推进；在 MTP=3 与 BS=8 复测前，容量表不要把这两档算作可交付配置。BS=16 / MTP=5 的五个
标准点已跑通（warmup=32），但默认矩阵的 warmup 仍是 2/8，部署时要显式按 bucket 预热。

---

## MK-KI-009（OPEN）A 类：首点被 blade 静态调优污染（需预热后复测）

2026-12-03 Plan D 矩阵（159 点）里，BS=4 / BS=8 的首个测量点落在 `static_tune` 时间窗内，
数据不可直接用于性能结论：

| 组 | 点 | 基线 avg/p50 ms | MK avg/p50 ms | TTFT p50 基线/MK | 证据 |
| --- | --- | --- | --- | --- | --- |
| BS=4 mtp5 | ISL 512 | 18.3 / 18.0 | 42.3 / 36.6 | 995 / 5511 | 7 组 `static_tune` 落在该点时间窗内 |
| BS=4 mtp7 | ISL 512 | 12.2 / 12.6 | 45.8 / 39.1 | 1047 / 3005 | 4 组 `static_tune`（graph 10/2/6/8）落在该点窗口内 |
| BS=4 mtp5 | ISL 4096 | 12.4 / 11.8 | 53.6 / 66.5 | 2662 / 2054 | 6 组 `static_tune`（graph 9/1/11/3/5/7）落在窗口内 |
| BS=4 mtp7 | ISL 4096 | 13.0 / 12.6 | 57.0 / 56.5 | 1897 / 2057 | 6 组 `static_tune`（graph 9/1/11/3/5/7）落在窗口内 |
| BS=8 mtp5 | ISL 512 | 24.8 / 27.0 | 92.1 / 101.6 | 2141 / 4598 | 7 组 `static_tune` 落在窗口内 |
| BS=8 mtp7 | ISL 512 | 22.1 / 23.6 | 71.5 / 67.2 | 1915 / 4927 | 6 组 `static_tune`（graph 6/8/12/16 等）落在窗口内 |

判读：BS=4 的 12 组调优全部发生在启动后首两个测量点内；BS=8 的 13 组调优同样集中在
第一个点。紧随其后的 ISL=1024 就恢复到 +1.6%~+2.4%，与“调优完成后干净”一致。

**2026-12-09 预热 A/B（bs4 / MTP=5 / ctx 16384）**

同一矩阵只改 `warmup_requests`：`requests: 8`、`concurrency: 4`（两整波），点序
512-64 → 4096-64 → 512-80 → 4096-80。产物在
`benchmark/results/20261209_215906_mk_ki009_warmup_ab/`（仅存在于实验机）；两组 raw 都保留，但同一个 run 内
point id 相同，后跑的 warmup=2 组覆盖了 `summary.csv` 与 `metrics.json`（表中 warmup=8 的
数字取自其 raw `synthetic.csv`）。

| warmup | 点 | TTFT avg / p99 (ms) | TPOT avg (ms) | 测量波内 static_tune |
| ---: | --- | ---: | ---: | ---: |
| 2 | 512/64 | 10714 / 27579 | 253.5 | **2 组（graph 2,10；4,12）** |
| 2 | 4096/64 | 10069 / 27280 | 245.3 | **2 组（graph 1,9；3,11）** |
| 2 | 512/80 | 627 / 647 | 8.6 | 0 |
| 2 | 4096/80 | 902 / 1483 | 18.0 | 0 |
| 8 | 512/64 | 525 / 606 | 12.3 | 0（3 组落在 warmup 内） |
| 8 | 4096/64 | 1004 / 1492 | 18.5 | 0（3 组落在 warmup 内） |
| 8 | 512/80 | 658 / 691 | 8.7 | 0 |
| 8 | 4096/80 | 905 / 1486 | 18.2 | 0（1 组落在 warmup 内） |

**根因**：`static_tune` 不是进程启动开销，而是**每个 graph session 第一次
`run_with_static_tuning()` 时执行一次**（`megakernel/blade/graph/compile/runtime.py:475-485`；
`static_tuning.py:11` 写明 once-per-graph）。本次服务共 16 个 graph session（4 个 capture
shape × target/draft/verify/decode 角色），每个 graph 每张卡 1 行，所以每份 `server.log`
正好 128 行 `[static_tune]`。

**结论**：`warmup_requests: 2` 不足——前两个新 shape 的测量波内各命中 2 组调优，TTFT p99
达 27.3–27.6 s；`warmup_requests: 8` 在本矩阵足够，测量波内命中 0 组。但 8 不是通用常量：
**每个新 shape 必须在进入测量波前单独完整预热一轮**，否则该 shape 首次出现在测量波时仍会调优。

**协议（待落实到 benchmark）**：按 bucket 预热（每个新 shape 先跑一轮丢弃请求）后再计时；
落实到 `benchlib` 后本条可关闭。

**当前状态（2026-12-09 复测后）**

- `static_tune` 仍在 blade 侧，污染机制没有消失；`warmup_requests` 只覆盖当前 bucket，
  2026-12-09 的 A/B 见上表。
- 原始矩阵产物与报告随 `benchmark/agentx/` 移除，§上文的历史表只能作为参考。

**处理**：复测时先按 shape 预热（或让 `static_tune` 结果落盘复用），再开始正式测量；
满足该条件后本条可关闭。

---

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

## 附：基准测试必须用 greedy

`integration/binding.py` 的 `target_route` 用 `greedy(batch)` 做门控（`binding.py:230`；`replicated_target_decline` 另有 `:64`）。
temperature > 0 时 target 直接走 HOST，**测到的不是 MK**。

现行入口是 `benchmark/bench`（`benchlib.cli`），greedy 由
`benchmark/configs/defaults.yml` 的 `workload.extra_inputs` 固定 `temperature: 0` + `seed: 42`（`top_k: 1` 在 quality 配置的 `generation_kwargs`）；
旧的 `bench_perf.sh` 与 `PERF_EXTRA_INPUTS` 已不存在（只有旧文档
`benchmark/PERF_SCENARIOS_ALL_BS_MTP3.md` 还在引用）。

---

## 附：上机验证记录（2026-12-08 / 2026-12-09）

| 项 | 结果 |
| --- | --- |
| CI forward（2026-12-08，4.9 容器，TP=2，真实权重 `GLM-5.3-W4A8C8-from-MXFP8`） | `ci.sh forward` exit 0；`test_glm52_forward.py` PASS（15 层 / 100 iters，`min=3.92 ms`、`steady_avg=3.95 ms`）；`test_glm52_mtp.py` PASS（两 rank 各 100 次 replay）。修复了离线 MTP 测试向 `unit.update` 多传 `num_spec_steps` 的问题（`363aebe`） |
| CI 复验（2026-12-09，重建后的 blade 0.3.2 + 插件 0.3.2，synthetic 权重） | `ci.sh ops forward weights=synthetic` exit 0：`tests/unit` 236 passed（1 skipped）、`tests/operators` 8 tests OK（857 s）、forward PASS（TP=2 / 15 层，279.6 s） |
| 分步 MK draft 服务路径（本机 8 卡，`mega_spec_no_fuse_draft`，MTP=5，ctx 16384） | `role=nextn mode=native` 8/8；`capture_draft_decode_step` 8/8；`replay_draft_decode_step` 8/8；`MK capture shape=… host=True generic=True short=True` 16 行；四类回退标记 0 命中 |
| 精度与 perf（2026-12-09，bs2 / MTP=5 / GSM8K 100 题，ctx 16384，4-shot，greedy） | `sglang_spec` 99/100、`mega_spec_fused_draft` 98/100、`mega_spec_no_fuse_draft` 99/100；fused 唯一差异是第 87 题算术分歧（10080 vs 9360，McNemar p=1.0），no_fuse 与基线逐题一致。TPOT p50 依次 9.02 / 7.59 / 8.84 ms，accept length 4.39 / 4.38 / 4.39；`unparsed=0`，mega 服务日志有 `Ascend MK dispatch` 标记 |
| 已知限制 | ① GLM-5.3 的 `SUPPORTED_MODELS` 条目要求 `tp_size=8`（约 391 GB 权重，TP<8 单卡放不下）；这是模型约束，不是插件对所有模型的硬门禁，新模型可在表里声明别的 `tp_size` ② 只有 batch size 本身等于某个 graph bucket（`_pad_to_bucket(size) == size`）时才走分步 Session，需要 padding 的 batch 回宿主 eager（`draft_step.recorded_step` 返回 `None`） ③ 宿主只在 decode runner 的释放路径调 `backend.cleanup()`，EAGLE draft runner 的 backend 未释放，step Session 生命周期等于进程（见 `known_issues.md` MK-KI-011） |
| 未完成 | 全量 1319 题只有 `mega_spec_fused_draft` 的历史报告（`benchmark/reports/2026-12-08-quality-gsm8k-mtp5.md`）；分步模式与 bs≥4 的 1319 题数字未跑。KI-009 A 与 KV-B 重复占用（原 KI-010）已实测并写入文档；KI-007 的 MTP=5 未复现 abort，MTP=3 与 BS≥8 未复测 |
