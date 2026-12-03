# 对比测试报告模板

复制到 `reports/<date>-<topic>.md` 后填写；单次运行的原始记录用
`templates/TEST-RECORD.md`。

## 1. 结论摘要

- 数值：exact / token match / logprob / accept 是否符合门禁；
- 性能：MK 活跃区间 ITL / 吞吐相对基线的变化；
- 长上下文 / 容量：是否达到目标长度、显存余量；
- 明确写出本次是否触及已知问题（MK-KI-001/002/003）。

## 2. 范围与方法

| 项 | 值 |
| --- | --- |
| 模式 | `<baseline>` vs `<candidate>` |
| 层级 | L1–L6 中实际执行的 |
| 负载 | sweep 点 / decode / accuracy / quality |
| 采样 | greedy（`temperature=0, top_k=1`） |
| 基线 | `sglang_spec`（或说明） |
| 每模式重启 | 是/否 |

## 3. 环境

- NPU/TP、模型、MEM/CONTEXT_LENGTH、page/prefill、MTP；
- 分支/提交、wheel 构建时间；
- KV 池与空闲 HBM；
- 是否与其他作业共享机器。

## 4. 结果

### 4.1 性能

| ISL/OSL | 模式 | TTFT p50 | ITL p50 | tok/s/user | accept len | errors |
| --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |

### 4.2 精度（greedy）

| 指标 | 基线 | 候选 | 判定 |
| --- | --- | --- | --- |
| exact match |  |  |  |
| token match |  |  |  |
| max \|Δlogprob\| |  |  |  |
| accept length |  |  |  |

### 4.3 BS × MTP 矩阵（`sweep_matrix.sh` 跑时填）

先写覆盖情况，再写结论——矩阵很容易因为卡被占、OOM、设备 coredump 只跑完一部分，
**没跑完的组合不能省略**，否则表格看起来比实际完整。

| mode | MTP | ok | 失败/跳过 | 备注 |
| --- | --- | --- | --- | --- |
| `sglang_spec` | 3–7 |  |  | `launch_failed` / `unhealthy` / `server_down` / `failed` |
| `mega_spec_fused_draft` | 3–7 |  |  | 同上 |

MTP 透视（固定 mode/上下文/BS，横向比 MTP；数据来自 `summary/pivot.md`）：

| ISL | MTP=3 | MTP=4 | MTP=5 | MTP=6 | MTP=7 |
| --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |

（单元格填 `ITL p50 / accept len`；曲线引用 `matrix_itl_<mode>_ctx<ctx>_bs<bs>.png`。）

### 4.4 容量 / 质量（如适用）

| 项 | 结果 |
| --- | --- |
| 目标上下文 / 实际请求 |  |
| 峰值 HBM / 剩余 |  |
| quality delta / p 值 |  |

## 5. 判读与注意事项

- 哪些点真正走了 MK，哪些是 host fallback（引用 `mk_dispatch.txt`）；
- 与阈值的偏差，是否在噪声范围；
- 混杂因素（启动开销、温度、共享机器）；
- 与历史报告/已知问题的关系。

## 6. 已知问题

- MK-KI-001：索引器 Hadamard/量化错配（develop `f03dec1` 修复；本次是否触及）；
- MK-KI-002：`no_fuse` 语义；
- MK-KI-003：TP 投票（已修复）；
- MK-KI-004：L2 逐 token 一致率（greedy 近邻翻转，是否作为门禁）；
- MK-KI-005：Hadamard 真正实现（由 f03dec1 关闭）。

## 7. 复现

```bash
cd <repo>/benchmark/agentx
export PERF_EXTRA_INPUTS="temperature:0 top_k:1"
./run_suite.sh --modes <m1>,<m2> --tests perf,accuracy \
    --scenarios sweep,decode --baseline-mode sglang_spec \
    --run-dir results/<date>_<topic>
```

## 8. 产物

`run_suite.sh`：

- `results/<date>_<topic>/report.md`、`summary.csv`、`sweep_ttft_itl.png`
- 各模式 `server.json`、`logs/server.log`、`perf/`、`accuracy.json`、`mk_dispatch.txt`
- 归档 CSV（如需要）：`reports/<date>-<topic>-summary.csv`

`sweep_matrix.sh`：

- `manifest.csv`（含失败类型）、`summary.csv`、`summary.md`（覆盖情况 + 明细）、
  `pivot.md`（MTP 透视）、`matrix_itl_<mode>_ctx<ctx>_bs<bs>.png`
- 每个点：`<mode>/bs<BS>/mtp<MTP>/sweep_isl<ISL>_osl<OSL>/{profile_export_aiperf.json,status.txt}`
- 汇总可随时补跑：`python3 summarize_matrix.py --run-root results/<id>_bs_matrix`
