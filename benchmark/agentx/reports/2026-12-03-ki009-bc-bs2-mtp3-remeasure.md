# KI-009 B/C 类 BS=2 MTP=3 异常点复测与 profile（2026-12-03）

## 1. 背景

`MK-KI-009` 的 B 类记录 BS=2 / MTP=3 在 ISL 32768、65536 上相对基线变慢，
C 类记录 ISL 130048 分布异常但平均吞吐相同。此前一次复测受
`SGLANG_NPU_MK_IDENTITY_HADAMARD=1` 影响，长上下文 accept len 掉到 ~1.0，
数据不可用。插件 `015ad80` 已移除该半接线开关，本次用新版本重测 B/C 三个点。

版本：

| 仓库 | Commit |
| --- | --- |
| sgl-npu-mega | `83131e278d4e20cc2e625e646837e1dbe46db098` |
| megakernel (blade) | `0629d8df6ca177b070020c9cdfd01594083ec5fd` |
| sglang | `c418de9d766d2ea89573a68af3a833f59fad6127` |

## 2. 配置与方法

服务：

```text
mode=mega_spec_fused_draft
STEPS=3 MEM=0.80 CONTEXT_LENGTH=131072
MAX_RUNNING_REQUESTS=2 CUDA_GRAPH_BS=1,2
EXTRA_LAUNCH_ARGS="--enable-metrics --admin-api-key ki009prof"
```

未设置 `SGLANG_NPU_MK_IDENTITY_HADAMARD`；`SGLANG_NPU_MK_PAGE_SLOTS` 未设置，
按 ctx=131072 自动取 1024 页。

客户端：

```text
aiperf synthetic, chat + streaming
concurrency=2, request-count=4, warmup=2
PERF_EXTRA_INPUTS="temperature:0 top_k:1"
ignore_eos=true, return_spec_tokens_details=true, seed=42
```

先对 32768 / 65536 / 130048 各跑一次 OSL=16 的同 ISL 预热，让对应 graph 的
`static_tune` 先完成。预热后 tune 日志从 16 行增到 48 行，后续 65536/130048
预热和三个正式点期间都保持 48 行，正式测点未再落入调优窗口。

## 3. 复测结果

| 点 | 本次 ITL avg/p50/p99 | 本次 accept | 基线 ITL | 本次 vs 基线 | Plan D MK | 本次 vs Plan D MK |
| --- | --- | --- | --- | --- | --- | --- |
| BS=2 MTP3 ISL 32768 | 18.13 / 18.16 / 26.22 | 2.789 | 17.99 / 18.19 / 24.85 | **+0.8%** | 28.30 / 32.19 / 38.47 | **-35.9%** |
| BS=2 MTP3 ISL 65536 | 44.71 / 35.41 / 97.49 | 2.936 | 31.21 / 29.92 / 53.21 | **+43.3%** | 45.16 / 35.73 / 98.45 | -1.0% |
| BS=2 MTP3 ISL 130048 | 54.67 / 55.59 / 96.20 | 3.045 | 78.15 / 57.68 / 184.02 | **-30.1%** | 77.37 / 98.26 / 102.40 | -29.3% |

TTFT p50 对比基线：

| 点 | 本次 | 基线 | 变化 |
| --- | --- | --- | --- |
| ISL 32768 | 5334 ms | 5128 ms | +4.0% |
| ISL 65536 | 6845 ms | 9095 ms | -24.7% |
| ISL 130048 | 17617 ms | 11969 ms | **+47.2%** |

结论：

- **ISL 32768 的 B 类回退已消失**，当前与基线持平（+0.8%）。
- **ISL 130048 的 decode 已明显优于基线**（-30.1%），但 TTFT 比基线高 47.2%，
  是另一个 prefill/TTFT 现象，需要单独看。
- **ISL 65536 在 4 请求测量下仍然异常**：accept 已恢复正常（2.936 vs 基线 2.878），
  但 ITL +43.3%，p99 97.49 vs 基线 53.21。后续 2 请求控制实验显示这部分主要来自
  chunked prefill 与 decode 交错，不是纯 decode kernel 回退，见第 6 节。

短 OSL=16 验证同一现象仍存在：

| 点 | ITL avg/p50/p99 | accept |
| --- | --- | --- |
| ISL 32768 OSL16, 4 req | 77.80 / 78.78 / 147.36 | 2.833 |
| ISL 65536 OSL16, 4 req | 175.77 / 175.78 / 341.13 | 2.708 |

65536/32768 的 ITL 比为 2.26x，与 OSL=128 的 2.47x 一致，说明短输出可以复现问题。

## 4. Profile 采集

对 ISL 65536 / OSL=16 / 4 请求 / concurrency=2 开 `/start_profile` 窗口。
窗口内 SGLang torch profiler 与 MK 跟随同时打开，`MK_PROFILE_MAX_STEPS=2`。

注意：profile 窗口本身开销很大，该点 aiperf ITL 为 961.9 ms，不能用于性能结论；
trace 只用于看各图内部时间构成。

profile 结束时根分区（50 G）被 8 个 rank 的 `FRAMEWORK/` torch trace（每 rank
约 3.8 G）写满，host flush 失败，自动转换没有写出 trace。清理 `FRAMEWORK/` 后，
用 `blade.graph.profiling.convert_profile_dir` 对 8 个 rank 的 device 数据做离线转换。
因此这批 trace 只有 device 时间线，没有 host 时间线。

分析时 8 个 rank 的 device trace 位于 `/tmp/A5-10_<pid>_<ts>_ascend_pt/bladert/`。
分析完成后已清理这 8 个原始 capture 目录（约 3.6 GB，含 `PROF_*`、`device_*` 和
metadata），只保留 rank0 的压缩 trace：

```text
benchmark/agentx/results/20261203_ki009bc_mtp3_bs2/profile/rank0_bladert_trace_view.json.gz
```

trace 里的 opId 到算子名可用原始 capture 中 metadata 的 `static_ops_*.txt` 按行号映射；
原始 metadata 已随 capture 清理，本次映射结果记录如下。例如本次 window 中：

- target verify 图（graph 1）opId=36 → `mk_sdk_allreduce_twoshot_bfloat16`
- draft decode 图（graph 5）opId=41 → `mk_sdk_allreduce_oneshot_bfloat16`

## 5. Profile 观察

rank0 每个图有 2 次 capture（`MK_PROFILE_MAX_STEPS=2`）：

| capture | graph | wall | 最大时间项 |
| --- | --- | --- | --- |
| target verify #1 | 1 | 24.06 ms | 计算 kernel span 0.10 ms，无单点大头 |
| target verify #2 | 1 | 29.80 ms | allreduce (twoshot) span **6.12 ms** |
| draft decode #1 | 5 | 10.58 ms | allreduce (oneshot) span **9.46 ms** |
| draft decode #2 | 5 | 12.86 ms | allreduce (oneshot) span **11.76 ms** |

draft decode 图几乎完全由一次 HCCL allreduce 组占据：graph wall 10.58/12.86 ms，
allreduce span 9.46/11.76 ms；其余计算 kernel 的 span 都在 0.1 ms 以下。
target verify 图没有单一计算热点，第二次 capture 的 allreduce span 为 6.12 ms，
但图 wall 仍为 29.80 ms，说明时间主要消耗在 collective 等待或图内空隙。

跨 8 个 rank：

| 指标 | rank0 | 8 rank 范围 |
| --- | --- | --- |
| graph1 wall | 24.06 / 29.80 ms | 23.70 – 295.39 ms |
| graph1 allreduce span | 0.02 / 6.12 ms | 0.62 – 271.35 ms |
| graph5 wall | 10.58 / 12.86 ms | 1.12 – 18.58 ms |
| graph5 allreduce span | 9.46 / 11.76 ms | 1.02 – 17.47 ms |

同一 allreduce 在不同 rank 上的 span 相差几十到上百倍，且 compute kernel 始终很小，
说明时间花在 collective 进入/等待和 rank 间偏斜，而不是某个计算 kernel 本身。
271 ms 这类极值是 profile 窗口内的偏斜/等待，稳态未 profile 的 65536 测点是
44.71 ms ITL，不能直接拿 271 ms 当稳态。

## 6. 2 请求控制实验与 64K 定位（2026-12-03 后续）

前面的 4 请求结果会叠加后续请求的 chunked prefill：每个 65536 prompt 切成 8 个
8192 chunk，前两个请求 decode 时，后两个请求仍在 prefill。为排除这一项，同一服务、
同一 ISL=65536 / OSL=128，只把请求数从 4 改成 2：

| 条件 | ITL avg/p50/p99 | accept |
| --- | --- | --- |
| 4 请求 | 44.71 / 35.41 / 97.49 | 2.936 |
| 2 请求 rep1 | 29.55 / 29.55 / 48.34 | 2.854 |
| 2 请求 rep2 | 29.59 / 29.59 / 48.39 | 2.854 |
| 2 请求 rep3 | 29.67 / 29.67 / 48.57 | 2.844 |
| 基线 | 31.21 / 29.92 / 53.21 | 2.878 |

- 三次重复高度一致，ITL 从 44.71 降到 ~29.6，p99 从 97.49 降到 ~48.4。
- 2 请求的前两个 payload hash 与 4 请求完全相同（`db1d…, e464…`），排除输入变化。
- `static_tune` 在实验期间保持 48 行，未再进入调优窗口。

结论：**65536 的 4 请求异常主要来自 chunked prefill 与 decode 交错，是测量放大，
不是纯 decode kernel 在 64K 变慢。**

### 32768 两请求 profile

为确认 AllReduce 等待是否 64K 特有，在纯 2 请求 / OSL=16 下补采了 32768 profile。
rank0 各图的 wall 和最大 allreduce span：

| graph | wall | allreduce span |
| --- | --- | --- |
| graph 1 | 61.21 / 23.83 ms | 38.21 / 1.13 ms |
| graph 3 | 94.44 / 22.05 ms | 72.36 / 0.08 ms |
| graph 5 | 17.04 / 5.02 ms | 15.97 / 3.96 ms |
| graph 7 | 9.05 / 11.34 ms | 8.03 / 10.33 ms |

32768 上同样出现几十毫秒的 AllReduce 等待，**AllReduce 的 6–12 ms 甚至更大 span
不是 65536 特有**；它包含 profile 自身开销和 rank 间等待，不能直接当作 64K 的根因。

65536 的两请求 profile 未采到：32768 的 `stop_profile` 卡在 8 rank 的
`msprof export timeline`，服务 health 超时，65536 的 profile 启动失败。由于 2 请求
性能已经回到基线，没有再重启补采。

profile trace（32768，2 请求）：

```text
/home/l00586294/profile_runs/ki009/A5-10_3613234_20261203204410097_ascend_pt/bladert/bladert_trace_view.json.gz
```

## 7. 下一步

1. 65536 的 B 类条目按“测试口径放大”处理，不再作为纯 decode kernel 回退跟踪。
   如果后续仍要用 4 请求测 BS=2，应在报告里明确 ITL 包含 prefill/decode 交错，
   或统一改为 2 请求/串行请求后再比较。
2. 检查 scheduler 的 chunked prefill 调度：当前 `disable_overlap_schedule=False`、
   `enable_mixed_chunk=False`、`chunked-prefill-size=8192`，后续请求的 prefill 会
   插入 decode。若要降低真实服务的 ITL 长尾，再单独评估关 overlap 或调 chunk 大小。
3. 32768 的 2 请求 profile 显示 AllReduce 等待普遍存在，若还要继续追 collective，
   需要带 host 时间线的 profile，并区分 profile 开销、rank skew 和真实 kernel 时间。
4. ISL 130048 的 TTFT +47.2% 单独建一个 prefill/TTFT 观察项，不与 ITL 结论混在一起。

## 8. 产物

```text
benchmark/agentx/results/20261203_ki009bc_mtp3_bs2/
  server.json
  logs/server.log
  points/warmup_isl{32768,65536,130048}_osl16/
  points/real_isl{32768,65536,130048}_osl128/
  points/short_isl{32768,65536}_osl16/
  points/profile_isl65536_osl16/
  profile/rank0_bladert_trace_view.json.gz
  profile/rank_trace_paths.txt

benchmark/agentx/results/20261203_ki009_64k_localize/
  logs/server.log
  points/warmup_isl{32768,65536}_osl16/
  points/r2_isl65536_osl128_rep{1,2,3}/
  points/profile_r2_isl32768_osl16/
```

profile 原始数据：`/home/l00586294/profile_runs/ki009/`。已按需只保留各 rank 的
`bladert` 和 SGLang rank0 的完整 capture，其他 rank 的 `FRAMEWORK` / `PROF_*`
已删除（162 GB → 29 GB）。
