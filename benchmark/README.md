# Benchmark

性能、投机接收长度与数据集质量测试。入口是 `bench`：

```bash
cd benchmark
./bench plan -c configs/runs/sglang_perf_mtp5.yml
./bench plan -c configs/runs/mega_perf_mtp5.yml
./bench run  -c configs/runs/sglang_perf_mtp5.yml --dry-run
./bench run  -c configs/runs/sglang_perf_mtp5.yml
./bench report results/<run-dir>
```

## 设计概览

目标是“一份配置描述模型 × 栈 × 负载 × 场景，一套编排产出可比较的 `metrics.json` 与报告”。模型、引擎、压测工具、评分工具的差异分别落在配置或独立模块里，编排、生命周期、指标和报告只有一份实现。

**分层**

| 目录 | 职责 | 不放什么 |
| --- | --- | --- |
| `configs/` | 模型、栈、workload、run 组合；AISBench 的 Python 配置 | 业务流程 |
| `benchlib/` | 配置合并、计划、执行、指标、报告、CLI | 模型路径、GSM8K 默认值 |
| `experiments/` | 一次性验证脚本 | 被主流程依赖的代码 |
| `docs/` | 方案、手册、产物契约 | 自动生成结果 |
| `reports/` | 人写结论 | 原始日志 |
| `results/` | 机器产物（gitignore） | 源码 |

**四个扩展点**

- `benchlib/loadgen/`：压测工具（`aiperf` / `ais_bench` / `openai`，`evalscope` 预留）；
- `benchlib/evaluators/`：数据集评分（`ais_bench`，`evalscope` 预留）；
- `benchlib/stacks/`：推理栈（`sglang.py` 包装 `scripts/launch.sh`）；
- `benchlib/suites/`：测试场景（`perf.py`、`quality.py`；capacity 由 plan 展开）。

**工具分工**

| 场景 | 默认工具 | scope |
| --- | --- | --- |
| 内部性能回归 | `aiperf` | `internal` |
| NPU 对外性能 | `ais_bench` | `npu_external` |
| 数据集 quality | `ais_bench` | 与 perf 相同 |
| spec 接收长度 | AISBench 明细 + 外部 `SGLangAPIChat` | 与 perf 相同 |

`run.perf_scope` 决定默认 loadgen（`internal` → `aiperf`，`npu_external` → `ais_bench`），`--loadgen` 可覆盖。AISBench 原生 `--spec-decode` 只认 vLLM 的 Counter，本工程不改上游：`SGLangAPIChat` 把 `sglext.spec_tokens_details` 留在 sidecar，运行结束后按 verify/proposed 加权聚合出 `accept_length` / `accept_rate`。

**配置分层**（后加载覆盖先加载，`bench config show` 打印字段来源）

```text
defaults.yml < models/<model>.yml < stacks/<stack>.yml
             < workloads/<workload>.yml < runs/<run>.yml < 环境变量
```

模型专用（路径、MTP/ctx/mem 默认、quality 默认、capacity 表）只出现在配置；栈专用只在 `stacks/sglang.py`；工具专用只在对应 loadgen/evaluator 文件。

**计划与产物**

- group 身份 = `mode + steps + context_length + mem + concurrency + graph_bs`，一个 group 只起一次服务；
- perf 点按 `isl × osl` 展开，quality 每个 group 一次；`isl + osl + context_reserve > context_length` 的点跳过；
- 单点失败写 `status.json`，服务起不来整组记 `server_down`；卡被占用时置 `waiting_cards` 并等待，不消耗重试；
- 产物在 `results/<run-dir>/`，指标契约见 `docs/artifacts.md`。

**范围**

包含 aiperf 内部性能、AISBench 对外性能与 GSM8K quality、SGLang spec 接收长度、capacity 展开。不包含 AgentX 真实轨迹迁移与 L2 greedy 逐 token/logprob 数值门禁；quality 不能替代后者。

## 文档

- 设计（实施版）与指标映射：`docs/design.md`
- 命令手册：`docs/runbook.md`
- 产物契约：`docs/artifacts.md`
- accept length 口径与差异分析：`docs/accept-length.md`
- 服务启动/编译耗时与缓存现状：`docs/compile-startup.md`
- 性能报告模板：`docs/perf-report-template.md`（`./bench table` 可直接生成表格）
- 一次性验证脚本：`experiments/`
