# 已知问题

> **📌 现行（2026-12-08）。** 本文只保留**未解决**条目。已解决条目（MK-KI-001 / 002 / 003 / 005 / 006 / 008 / 010 / 011，以及 MK-KI-009 的 B/C 类与两次复测结论）已删除，历史记录见 git 历史（`git log --follow docs/known_issues.md`）。
>
> 与统一设计的对应关系见 [megakernel-plugin-design.md](megakernel-plugin-design.md) §11.2；设计 vs 实现差异的待办清单见 [megakernel-plugin-design-todo.md](megakernel-plugin-design-todo.md)。
>
> **实验产物**：`benchmark/agentx/`（25 条 accuracy prompt、Plan D 矩阵原始产物与报告）已随 `develop` 的 `5d997c5` 整目录移除，本文不再引用其路径。仓内现存的报告在 `benchmark/reports/`；质量口径走 AISBench GSM8K（`benchmark/configs/aisbench/`、`benchmark/benchlib/evaluators/ais_bench.py`）。

面向 `sgl-npu-mega` 的 megakernel（MK）插件。每条记录包含现象、证据、影响范围、
已排除的原因和后续处理。

状态：除 MK-KI-013（已修，保留记录）外，本文其余条目均为 `OPEN`（未修复）。

---

## MK-KI-004（OPEN）L2 数值等价门禁失败：greedy 回放与基线不能逐 token 对齐

**现象**

2026-12-02 用 25 条固定 prompt 做 greedy 回放（`temperature=0, top_k=1`，每条 160 token）：

| 指标 | 结果 | 原门禁（已随 `benchmark/agentx` 移除） |
| --- | --- | --- |
| exact match | 1/25（0.04） | 25/25 |
| 平均 token match | 0.2008 | 100% |
| 平均共同前缀 | 30.3 token | – |
| 共同前缀 `\|Δlogprob\|` 均值 / 最大 | 0.078 / 0.344（个别 0.86） | ≤1e-6 |

输出文本连贯、无 EOS 或截断，accept 3.664（基线 3.484），所以不是 logits 塌陷，
而是“logits 接近但不相同，在近邻 token 上翻转后轨迹整体分叉”。

**关键证据**

- 多数 prompt 的共同前缀上 `|Δlogprob|` 只有 0.02–0.03（如 `code_cpp_reverse`
  87 token 前缀 0.0287），属正常 kernel 数值差；
- 少数 prompt 第 0–1 个 token 就分叉且语义完全不同：`translate`、`code_rust_lifetime`、
  `debug_python`，`|Δlogprob|` 到 0.86。首 token 的 logprob 说明这是“两个高概率
  token 互换”，不是崩坏：`translate` 基线 -0.631 / MK -0.696；`code_rust_lifetime`
  -0.594 / -1.072；`debug_python` -1.965 / -2.063。即 MK 与原生相差 1e-2 量级，
  足够翻转 greedy 的近邻选择。
- 2026-12-01 的“8 条 exact 全一致”来自 native migration 合入前的树；当前树不再满足。

**影响**

- “改动不得改变输出”这条硬门禁当前无法宣称满足。
- 不改变“MK 短上下文更快”的性能结论（accept 与吞吐都正常）。

**当前状态（2026-12-08）**

- **门禁与套件都已不在仓内**：25 条 prompt 与对比报告随 `benchmark/agentx/` 移除；
  仓内现行质量口径是 AISBench GSM8K（`benchmark/configs/aisbench/quality_gsm8k*.py`、
  `benchmark/benchlib/evaluators/ais_bench.py`，最近一次结果见
  `benchmark/reports/2026-12-08-quality-gsm8k-mtp5.md`），**没有逐 token 数值等价门禁**。
- 当前树（`develop@dcac073` + 本分支）**没有新的 L2 数据**；要复测必须先恢复或重建
  一套固定 prompt 与对比脚本。

**下一步**

1. 重建固定 prompt 套件与对比脚本，建议落到 `benchmark/benchlib/`，避免再次随目录删除。
2. 跑 `sglang_nospec` vs `mega_nospec`（无投机）的同一组 prompt：若同样分叉，问题在
   target 的 attention/indexer 数值；若一致，问题在 spec（draft/verify）拼装。
3. 对第 0–1 token 就分叉的 prompt dump 首 token 的 top-5 logits 与 `kv_seq_len`，
   确认是否落在 SHORT 路由里、logits 差距有多大。
4. 判定标准需要重新定义：要求 greedy 逐 token 相同等于要求两套 kernel **逐位相同**，
   对重写的 attention/MoE 不现实。建议改成“共同前缀 `|Δlogprob|` ≤ 1e-2”+
   “模型质量（GSM8K 等）与基线同分”，token 一致率只作诊断指标；改门禁前先跑第 2 步
   确认差异来自 target 数值而不是拼装 bug。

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

**当前状态（2026-12-08）**

- `static_tune` 仍在 blade 侧（`blade/graph/compile/static_tuning.py`；
  `blade/graph/compile/runtime.py` 打印 `[static_tune]`），污染机制没有消失。
- 现行 benchmark 已支持预热：`benchmark/benchlib` 的 `warmup_requests`
  （`benchmark/configs/runs/mega_perf_mtp5.yml` 等已设 2，loadgen 传 `--num-warmups`），
  但还没有“同 shape 预热 + 16384 对照”的复测结论。
- 原始矩阵产物与报告随 `benchmark/agentx/` 移除，上表数字只能作为历史记录。

**处理**：复测时先跑一次同 shape 预热（或让 `static_tune` 结果落盘复用），再开始正式
测量，并至少带上 16384 作为对照；满足该条件后本条可关闭。

---

## MK-KI-012（OPEN）短 ISL 下 MK TTFT 高于同口径基线

**现象**：2026-12-04 一波请求复测（BS=2 / MTP=3，`requests=concurrency=2`）中，
MK 的 ITL 全面不慢于基线，但短 ISL 的 TTFT p50 明显更高：

| ISL | MK TTFT p50 | 基线 TTFT p50 | 变化 |
| --- | --- | --- | --- |
| 512 | 652 ms | 468 ms | **+39.3%** |
| 1024 | 637 ms | 440 ms | **+44.8%** |
| 4096 | 1422 ms | 1148 ms | **+23.9%** |
| 16384 | 3220 ms | 3049 ms | +5.6% |
| 32768 | 5320 ms | 5153 ms | +3.2% |
| 65536 | 9633 ms | 9441 ms | +2.0% |
| 130048 | 17845 ms | 17748 ms | +0.5% |

**影响**：短 prompt 的端到端首 token 延迟落后基线约 24–45%；长上下文收敛到 2% 以内。
ITL/accept 正常，因此不是 decode 路径回退。

**已排除**：输入数据与基线同 hash；服务端 `requests=concurrency=2`，没有下一波
prefill 插入 decode；`static_tune` 已预热完成。

**当前状态（2026-12-08）**：`benchmark/reports/2026-12-07-perf-compare-sglang-vs-mega.md`
仍记录 BS=8 档 TTFT 明显变差（4K/2K 3564 vs 2423 ms、8K/1K 7297 vs 4336 ms、
16K/1K 13250 vs 7430 ms），与本条同向；该档 mega 的 ctx=65536 而 sglang 为 262144，
需结合配置差异解读。

**待查**：首波调度/MK 初始化或 capture 路径、prefill 侧 host 开销、以及 TTFT 统计是否
只被第一条请求拉高。需要带 host 时间线的 profile 或逐请求 TTFT 分布，而不是只看 p50。

---

## MK-KI-013（RESOLVED）`_Glm52ModelCore.forward` 类型注解与实际返回不一致

**已修（2026-12-08，`42a1276`）**：`glm5_2_model.py:134` 的注解改为 `-> Tensor`，`typing` 的 `Tuple` import 同步去掉（该文件仅此一处使用）。纯编码问题：实现与唯一调用方都按单值，设计上也没有返回 `(hidden, residual)` 的依据（准入要求 `pp_size == 1`，`intermediate_tensors` 只是形参兼容）。

**现象**：`sgl_npu_mega/models/glm52/glm5_2_model.py` 的 `_Glm52ModelCore.forward`
标注返回 `Tuple[Tensor, Tensor]`，实际只返回 final norm 后的 `hidden_states`
（单个 `Tensor`）。唯一调用方 `Glm52MegaModel.forward` 也按单值接收。

**证据**（2026-12-08 复核，行号未变）：

- `glm5_2_model.py:134`：`-> Tuple[Tensor, Tensor]`
- `glm5_2_model.py:158`：`return hidden_states`
- `glm5_2_model.py:228`：`hidden_states = self.model(...)`

**影响**：无运行时影响；但类型检查器和读者会误以为需要解包两个值。这类注解偏差
不在 pylint 现有规则覆盖范围内，是 2026-12-06 补 docstring 时人工核对的副产物。

**扫描范围**：同日对 `sgl_npu_mega` 做 AST 扫描，检查两类偏差：

1. 标注 `Tuple[...]` / `tuple[...]`，但所有 `return` 都不是元组；
2. 标注非 `Optional`，却存在裸 `return` / `return None`。

仅确认本条目为真实偏差；`policy._server_geometry` 返回的是元组变量，
`Glm52MTPModel.forward` 转发的是元组返回值，均属扫描误报。

**后续**：将注解改为 `-> Tensor`（行为与调用方都按单值）；若设计上本应返回
`(hidden_states, residual)`，则需先改实现和调用方。修改时同步检查 `Tuple`
import 是否变为未使用。

---

## 附：基准测试必须用 greedy

`integration/binding.py` 的 `target_route` 用 `greedy(batch)` 做门控（`binding.py:64`、`:233`）。
temperature > 0 时 target 直接走 HOST，**测到的不是 MK**。

现行入口是 `benchmark/bench`（`benchlib.cli`），greedy 由
`benchmark/configs/defaults.yml` 的 `extra_inputs: {temperature: 0, top_k: 1}` 固定；
旧的 `bench_perf.sh` 与 `PERF_EXTRA_INPUTS` 已不存在（只有旧文档
`benchmark/PERF_SCENARIOS_ALL_BS_MTP3.md` 还在引用）。
