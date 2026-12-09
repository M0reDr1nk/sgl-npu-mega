# 已知问题

> **📌 现行（2026-12-09 更新）。** 本文只保留**未解决**条目；已解决与已关闭条目已删除，历史记录见 git 历史（`git log --follow docs/known_issues.md`）。
>
> 与统一设计的对应关系见 [megakernel-plugin-design.md](megakernel-plugin-design.md) §11.1（技术债）；设计 vs 实现差异的待办清单见 [megakernel-plugin-design-todo.md](megakernel-plugin-design-todo.md)。设备侧未验证的条目只在本文件跟踪，统一设计不重复登记。

面向 `sgl-npu-mega` 的 megakernel（MK）插件。每条记录包含现象、证据、影响范围、
已排除的原因和后续处理。

状态：本文剩余条目均为 `OPEN`（未修复）。

---

## MK-KI-007（OPEN）BS≥4 的图捕获/显存边界：capture abort 与运行期 OOM

**现象**（2026-12-03 矩阵，MEM 0.75/0.80，TP=8，greedy）：

| 配置 | 结果 |
| --- | --- |
| ctx=65536 / BS=4 / MTP=3 | capture 推进中 `[PK_ASSERT] blade/builder/include/memory/buffer_manager.h:44` → `Fatal Python error: Aborted`，scheduler exit=-6，3 次重试全失败 |
| ctx=32768 / BS=8 / MTP=3 | 同上（捕获 56 条后 abort，两次重试同样失败） |
| ctx=32768 / BS=8 / MTP=5 | 启动 2020 s 成功，ISL=4096 点 NPU OOM（需 758 MiB，剩 218 MiB） |
| ctx=32768 / BS=8 / MTP=7 | 启动 1021 s 成功，ISL=1024 点 NPU OOM（需 74 MiB，剩 37.8 MiB） |

同配置 sglang 基线全部正常。BS=1（256K）与 BS=2（128K）三档 MTP 均完整跑通。

**影响范围**：MK 在 BS≥8 时不可用；BS=4 能否启动取决于 MTP 与运行点，mtp3 不可用。
启动时间随 BS 线性增长（bs1 ≈ 11–14 min，bs4 ≈ 19–26 min，bs8 ≈ 17–34 min）。

**当前状态（2026-12-08）**

- 现行 run 配置已按实测 OOM 收窄：`benchmark/configs/runs/mega_perf_mtp5.yml` 把 BS=8 的
  ctx 降到 65536、BS=16 降到 32768，注释里记录了首请求 OOM 的显存数值；
  `benchmark/configs/runs/mega_quality_gsm8k_mtp5.yml` 的 bs16 也把 `mem` 降到 0.65。
- `c14cbad` 增加了“NPU 显存释放后重试启动”，缓解的是启动重试，不是 capture abort 本身。
- capture abort（`buffer_manager.h:44`）仍未定位。

**后续**：裁剪 `CUDA_GRAPH_BS` 子集、复用 capture buffer、或在捕获前做显存预算检查；
在此之前容量表不能把 BS≥4 的 MK 算作可交付配置。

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

**2026-12-09 预热复测（bs4 / MTP=5 / ctx 16384）**

配置：`benchmark/tmp/mk_ki009_warmup_ab.yml`，TP=8、`mega_spec_fused_draft`、bs4、
ctx 16384、mem 0.74、`requests: 8`、`warmup_requests: 8`；产物在
`benchmark/results/20261209_215906_mk_ki009_warmup_ab/`（`summary.csv` + 每点
`metrics.json`）；点按 512-64 → 4096-64 → 512-80 → 4096-80 执行。

| 点 | TTFT ms | TPOT ms | accept len | 判读 |
| --- | ---: | ---: | ---: | --- |
| ISL 512 / OSL 64 | 10714 | 253.5 | 3.030 | 该 bucket 首次使用，落在调优窗 |
| ISL 4096 / OSL 64 | 10069 | 245.3 | 3.030 | 换 ISL 引入新 bucket，再次调优 |
| ISL 512 / OSL 80 | 627 | 8.6 | 3.137 | 同 bucket 已热，干净 |
| ISL 4096 / OSL 80 | 902 | 18.0 | 2.936 | 同 bucket 已热，干净 |

证据：每份 `servers/*/server.log` 各 128 行 `[static_tune]`（**16 个 graph 组 × 8 device**），
两个 server（mem 0.75 / 0.74）合计 256 行；graph id 覆盖 1–16。调优发生在该 graph
首次使用时：ISL 512 与 ISL 4096 各引入一批新 graph，因此各自的首次测量被污染；
OSL 64→80 不引入新 graph，不再调优。
（两行 accept 同为 3.029585798816568 是因为 `completion_tokens=512 / verify_ct=169` 相同，
不是聚合错误。）

判读：`static_tune` 是**按 graph bucket** 触发的一次性开销，不是进程启动开销；
`warmup_requests: 8` 只预热当前 bucket，换 ISL 引入新 bucket 后首点仍会被污染。

**协议（待落实到 benchmark）**：每个新 bucket 先发一轮丢弃请求（或按点预热后再计时，
并丢掉首点），再统计性能；落实到 `benchlib` 后本条可关闭。

**当前状态（2026-12-09 复测后）**

- `static_tune` 仍在 blade 侧（`blade/graph/compile/static_tuning.py`；
  `blade/graph/compile/runtime.py` 打印 `[static_tune]`），污染机制没有消失。
- 现行 benchmark 已支持预热：`benchmark/benchlib` 的 `warmup_requests`
  （`benchmark/configs/runs/mega_perf_mtp5.yml` 等已设 2，loadgen 传 `--num-warmups`），
  2026-12-09 复测确认它只覆盖当前 bucket，见上表。
- 原始矩阵产物与报告随 `benchmark/agentx/` 移除，上表数字只能作为历史记录。

**处理**：复测时先跑一次同 shape 预热（或让 `static_tune` 结果落盘复用），再开始正式
测量，并至少带上 16384 作为对照；满足该条件后本条可关闭。

---

## MK-KI-010（OPEN）KV-B 与宿主 `kv_b` 并存的 HBM 重复占用（待上机量测）

统一设计 §9.2 的 B19 原判断是「KV-B 预处理释放了原存储」。2026-12-08 复核的结论是
**部分成立、因果说反**：生产路径上 `resize_(0)` 根本不执行；真正的问题是两份权重同时
驻留。

**证据**

- `models/glm52/build.py:14-19` 的 `host_owned` 由 `model.state_dict(keep_vars=True)`
  的 `.detach()` 逐张量收集 storage 首地址，因此所有 live 权重必然在 `host_owned` 内。
- `models/glm52/glm5_2_attention.py:398-399` 的 `source.data_ptr() not in kept` 因此
  恒假，`resize_(0)` 不执行；`build.py:20-49` 的重建分支当前不可达。
- `UntypedStorage.resize_(0)` 不看引用计数（CPU 实测：持有者一起变 `data_ptr()==0`）。
  所以 `kept` / `host_owned_storages` 是**防 use-after-free 的安全护栏**，不是「持有者
  阻止释放」的活性护栏。

**影响**：TP=8 时每 rank 约 286 MB（`w_kc + w_vc` 与宿主 `kv_b_proj.weight` 并存），
按 `model_args.py` 默认值估算，尚未计入容量表。

**处理**：上机量一层 attention 构造前后的 `torch.npu.memory_allocated()` 差值，并记录
`w_kc` / `w_vc` / `kv_b_proj.weight` 的 `data_ptr` 与 `nbytes`；用实测值替换 286 MB 的
估算并写进容量表。确认 `resize_(0)` 确实不执行后本条关闭。

---

## 附：基准测试必须用 greedy

`integration/binding.py` 的 `target_route` 用 `greedy(batch)` 做门控（`binding.py:64`、`:233`）。
temperature > 0 时 target 直接走 HOST，**测到的不是 MK**。

现行入口是 `benchmark/bench`（`benchlib.cli`），greedy 由
`benchmark/configs/defaults.yml` 的 `extra_inputs: {temperature: 0, top_k: 1}` 固定；
旧的 `bench_perf.sh` 与 `PERF_EXTRA_INPUTS` 已不存在（只有旧文档
`benchmark/PERF_SCENARIOS_ALL_BS_MTP3.md` 还在引用）。
