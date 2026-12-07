# Experiments

一次性验证脚本，不承诺稳定接口，也不被 `benchlib/` 依赖。

旧的 `benchmark/agentx/tools/` 已随 agentx harness 一起删除。需要复现历史一次性验证时，
从 `docs/legacy/` 和 `reports/legacy-*` 的记录中恢复；新的验证脚本直接放在本目录。

- `validate_aisbench_seed.sh`：等卡空闲后起一个服务，用固定 seed 跑同一个 AISBench
  perf 点两次，比较 prompt hash、input_tokens 和 accept length。
- `compare_aisbench_seed.py`：上面脚本的两份 run 对比器，也可单独使用。
