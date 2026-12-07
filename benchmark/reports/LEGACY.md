# Legacy reports (agentx harness)

这些报告来自已删除的 `benchmark/agentx/` 旧 harness，仅作为历史问题定位记录保留。
文件名统一以 `legacy-` 开头，口径说明集中在本文。

**口径不统一，不要和新报告直接比较：**

- 旧报告的 TTFT/ITL/tok/s 来自 aiperf 的旧版字段和旧脚本拼装，未经过新的 `bench.metrics.v1` 映射。
- 旧报告的 `accuracy_results.csv` 存在 `unparsed=True` 时“取最后数字”的提取问题；82/80 不能当真实 GSM8K 分数。同一批输出按 `</think>` 前答案重评为 95/93，详见 `reports/2026-12-07-planD-mtp7-bs12-external.md`。
- 旧报告默认 0-shot、旧 prompt、旧服务启动参数；新报告默认 AISBench 4-shot，且使用新的 server/loadgen 契约。
- 旧 run 结果目录（`agentx/results/`）已随 agentx 删除；报告中的路径只保留历史含义。

保留这些文件的目的是记录 TTFT 长 ISL、MTP、mix gate 等问题的定位过程，不作为当前基线或验收依据。
