# Benchmark

性能、投机接收长度与数据集质量测试。新入口是 `bench`：

```bash
cd benchmark
./bench plan -c configs/runs/sglang_perf_mtp5.yml
./bench plan -c configs/runs/mega_perf_mtp5.yml
./bench run  -c configs/runs/sglang_perf_mtp5.yml --dry-run
./bench run  -c configs/runs/sglang_perf_mtp5.yml
./bench report results/<run-dir>
```

- 设计和工具分工：`docs/design.md`
- 命令手册：`docs/runbook.md`
- 产物契约：`docs/artifacts.md`
- accept length 口径与差异分析：`docs/accept-length.md`
- 服务启动/编译耗时与缓存现状：`docs/compile-startup.md`
- 性能报告模板：`docs/perf-report-template.md`（`./bench table` 可直接生成表格）
- 重构长版分析：`REFACTOR_DESIGN.md`
- 历史实现：已删除（原 `benchmark/agentx/`）
- 历史问题/设计记录：`docs/legacy/`（legacy 口径，不与新报告比较；`reports/` 只保留当前报告）
- 一次性验证脚本：`experiments/`
