# 性能报告模板

以后性能数据统一按本模板输出。表格可以直接用命令生成，不手抄：

```bash
# 单 run
./bench table results/<model>/<run-dir>

# 两栈/两版本对比（baseline 在左，candidate 在右）
./bench table results/<model>/<candidate-run> --baseline results/<model>/<baseline-run>

# 只要其中一张表
./bench table results/<model>/<candidate-run> --baseline results/<model>/<baseline-run> --perf-only
./bench table results/<model>/<candidate-run> --baseline results/<model>/<baseline-run> --itl-only
```

## 1. 报告头（必需）

写清口径，缺一项结论就不能复现：

```markdown
- 日期：
- run：`<baseline-run-dir>` / `<candidate-run-dir>`
- 工具：AISBench `<version>`（`npu_external`）或 aiperf `<version>`（internal）
- 模型 / 形态：GLM-5.3，MTP=<n>，ctx=<n>，mem=<n>
- 采样：greedy（temperature=0，top_k=1），prompt seed=42
- 每点请求数：4（如需更稳的 accept/尾延迟，说明调到了多少）
- 质量口径（如适用）：GSM8K 4-shot，limit=<n>，客户端并发=BS（bs>1 时 TTFT/TPOT/TPS 为并发场景）；质量表默认同时输出 TTFT、TPOT、Decode TPS（逐用户 decode token/s 中位数，剔除 prefill）
```

## 2. 性能表

由 `./bench table` 的 `### Performance` 段生成，列固定为：

```markdown
| BS | ISL/OSL | TTFT <base> | TPOT <base> | ITL p50 <base> | ITL p99 <base> | out tok/s <base> | accept <base> | TTFT <cand> | TPOT <cand> | ITL p50 <cand> | ITL p99 <cand> | out tok/s <cand> | accept <cand> |
```

单位：TTFT/TPOT/ITL 为 ms，吞吐为 tok/s。`ITL` 是 **chunk 级**间隔（一个 verify step 一次），不是每 token。TPOT 取 `decode_tpot_ms.avg`；报告表格默认同时输出 TTFT、TPOT、Decode TPS（`decode_tok_s_user.avg = 1000 / decode_tpot_ms.avg`，剔除 prefill；质量表为 TPOT p50/p99 加 TTFT、Decode TPS）。

表格按 run 目录里的 `plan.json` 展开：计划里有、本次没跑的点，所有指标列写 **`pending`**；有结果但 `status` 不是 `ok`（如 `server_down`、`missing_metrics`）写 **`failed`**。这样部分完成的 run 也能直接贴进报告，不用手工补行。

## 3. ITL 分布表

由 `### ITL distribution (chunk level)` 段生成：

```markdown
| BS | ISL/OSL | p50 <base> | p90 <base> | p99 <base> | max <base> | p50 <cand> | p90 <cand> | p99 <cand> | max <cand> | Δp50 | Δp99 |
```

## 4. 结论写法（固定几条）

1. 只比**同 BS、同 OSL** 的点；跨 OSL 的 accept length 不可比（1K 与 4K 差约 0.8）。
2. 时延用 **p50/p99** 下结论，不要用 avg：bs2 长 ISL 的 ITL avg 会被 5–11 s 的抢占停顿拉高。
3. 每点默认 4 个请求，点均值标准误约 0.1–0.3；TTFT/TPOT/吞吐差 <2% 视为持平，accept 差 <0.3 不下栈间结论。
4. accept length 与 ITL 一起解读：`ITL / accept ≈ TPOT`，三者对不上说明口径混用。
5. 质量数据单独成节，写明 shot 数、limit、评测器版本，不与历史 aiperf 0-shot 混比。

## 5. 数据落盘约定

逐点原始数据（`points/`、`servers/`、`raw/`）只留在本地 `benchmark/results/<model>/`，不要提交到仓；`benchmark/reports/<model>/` 只放 Markdown 报告和必要的汇总表。

## 6. 可选：容量/稳定性附表

- capacity 点：只列 `ctx`、`bs`、是否成功、失败时的 `server.log` 关键行；
- 稳定性复现：`./bench table` 对比同一配置的两次 run，逐请求 accept 与 `input_tokens` 应完全一致。
