# Benchmark 设计（实施版）

- 状态：已实施
- 日期：2026-12-07
- 入口：`benchmark/bench`
- 长版分析：`benchmark/REFACTOR_DESIGN.md`

## 1. 分层

| 目录 | 职责 | 不放什么 |
| --- | --- | --- |
| `configs/` | 模型、栈、workload、run 组合；AISBench 的 Python 配置 | 业务流程 |
| `benchlib/` | 配置合并、计划、执行、指标、报告、CLI | 模型路径、GSM8K 默认值 |
| `experiments/` | 一次性验证脚本 | 被主流程依赖的代码 |
| `docs/` | 方案、手册、产物契约 | 自动生成结果 |
| `reports/` | 人写结论 | 原始日志 |
| `results/` | 机器产物（gitignore） | 源码 |

四个扩展点：

- `benchlib/loadgen/`：性能压测工具（`aiperf` / `ais_bench` / `openai`）。
- `benchlib/evaluators/`：数据集评分工具（`ais_bench`；`evalscope` 预留）。
- `benchlib/stacks/`：推理栈（`sglang.py` 包装 `scripts/launch.sh`）。
- `benchlib/suites/`：测试场景（`perf.py`、`quality.py`；capacity 由 plan 展开）。

## 2. 工具分工

| 场景 | 默认工具 | scope |
| --- | --- | --- |
| 内部性能回归 | `aiperf` | `internal` |
| NPU 对外性能 | `ais_bench` | `npu_external` |
| 数据集 quality | `ais_bench` | 与 perf 相同 |
| spec 接收长度 | AISBench 明细 + 外部 `SGLangAPIChat` | 与 perf 相同 |
| AgentX 真实轨迹 | 首版不迁移 | - |
| L2 数值精度 | 首版不做 | - |

`run.perf_scope` 决定默认 loadgen：`internal` → `aiperf`，`npu_external` → `ais_bench`。`--loadgen` 可覆盖。

### 2.1 指标映射

标准 `metrics.json` 只暴露语义明确的字段：

| 字段 | aiperf | AISBench | 说明 |
| --- | --- | --- | --- |
| `ttft_ms` | `time_to_first_token` | `TTFT` | 首 token 时延 |
| `decode_tpot_ms` | `inter_token_latency` | `TPOT` | 每 token decode 时间 |
| `chunk_itl_ms` | `inter_chunk_latency` | `ITL` | 真实 chunk 间隔 |
| `out_tok_s` | `output_token_throughput` | `Output Token Throughput` | 总输出吞吐 |
| `decode_tok_s_user` | `1000 / inter_token_latency` | `1000 / TPOT` | 单用户 decode 速度 |
| `accept_length` | `spec_decode_token_weighted_acceptance_length` | 明细聚合 | `Σ completion_tokens / Σ verify_ct` |
| `accept_rate` | `spec_decode_overall_draft_acceptance_rate` | 明细聚合 | `Σ correct_drafts / Σ proposed_drafts` |

不把 AISBench `OutputTokenThroughput` 当作单用户 decode 速度：它把 TTFT 算进了完整时延。

### 2.2 AISBench 接收长度

AISBench 原生 `--spec-decode` 只认 vLLM 的 `vllm:spec_decode_*` Counter，SGLang 不匹配。本工程不修改 AISBench/SGLang：

1. `configs/aisbench/perf_sglang.py` 使用外部 `benchlib.loadgen.ais_bench_model.SGLangAPIChat`；
2. 该类在流式/非流式响应中保留 `sglext.spec_tokens_details` 到 `extra_details_data`；
3. 运行结束后从 `performances/sglang-perf/synthetic_details.jsonl` 按 verify/proposed 加权聚合。

因此 `accept_length` 出现在标准 `metrics.json` 和侧车 `raw.spec` 中，不需要打开 AISBench 的 `--spec-decode`。

## 3. 配置层

```text
built-in paths
  < defaults.yml
  < models/<model>.yml
  < stacks/<stack>.yml
  < workloads/<workload>.yml
  < runs/<run>.yml
  < 环境变量
```

`include` 相对 benchmark 根目录解析；后加载覆盖先加载；`bench config show` 打印每个字段来源。

模型专用只允许出现在配置：模型路径、MTP/ctx/mem 默认、quality 默认、capacity 表。栈专用只在 `stacks/sglang.py`。工具专用只在对应 loadgen/evaluator 文件。

## 4. 计划与执行

`bench plan` 把 run 展开为 server group：

- group 身份：`mode + steps + context_length + mem + concurrency + graph_bs`；
- 一个 group 只起一次服务；
- 组内 perf 点按 `isl × osl` 展开；
- quality 点每个 group 一次；
- `isl + osl + context_reserve > context_length` 的点跳过；
- 失败隔离：单点失败写 `status.json`，服务起不来则整组记 `server_down`；卡被其他作业占用时整组置 `waiting_cards` 并一直等卡，不消耗重试次数；
- `--resume` 跳过已有且 `status=ok` 的点。

## 5. 首版范围

包含：aiperf 内部性能、AISBench 对外性能、AISBench GSM8K quality、SGLang spec 接收长度、capacity 展开。

不包含：AgentX 迁移、L2 greedy 逐 token/logprob 门禁、EvalScope 默认流程。

去掉 L2 后，本工程不能证明 MK 与基线逐 token/logprob 数值等价；quality 也不能替代该门禁。

## 6. 已知边界

- AISBench token-id 合成数据 decode 后由服务端重新编码，实际 ISL 可能漂移；以服务端 `InputTokens` 为准。
- AISBench 流式解析把末尾 `sglext` chunk 也记为一个时间点，会轻微影响 `ITL`；报告里 `chunk_itl_ms` 只作参考。
- 不同工具不承诺原始数值逐项一致；同一 scope 内比较，跨工具只做首次校准。
- accept length 的稳定性：perf 默认口径是 greedy（`run.extra_inputs.temperature: 0`、`top_k: 1`，`configs/runs/*_perf_*.yml`），并额外传 `seed` 兜底；greedy 下相同 prompt 的 token 由 argmax 决定，采样 RNG 不再引入方差。剩余差异来自三处：(1) 每点只有 4 个请求，点均值标准误约 0.3；(2) OSL 长短不同（1K 与 4K 相差约 0.8，decode 前段接受率偏低）；(3) 不同 batch 形状走不同 kernel，MK 与 SGLang 都不保证逐位一致。因此 `metrics.accept_length` 额外输出逐请求 `n/min/max/std`，比较时只看同 OSL、并把 `std` 一并报出。`configs/runs/accept_stability.yml` 用于同点重复运行的复现性检查。
- AISBench 内置 token-id 合成数据不带 seed；本仓 `SeededSyntheticDataset` 在生成前用 `torch/numpy/random` 固定 `loadgen.ais_bench.seed`（默认 42），后续同一 ISL 的 prompt 可复现。本报告的历史 accept length 数据生成于该修复前，仍包含 prompt 方差。即使固定 prompt，MK 与 SGLang 的 kernel/draft 执行不同，也不保证 accept length 逐位一致。
- quality 跑批同时采集时延与接收长度：AISBench accuracy 模式本身不记录时间戳，我们的 `SGLangAPIChat` 子类在流式响应里给每个 chunk 打时间点并写 sidecar，evaluator 按 predictions 的 uuid 过滤 warmup 后聚合出 TTFT/TPOT/ITL/accept，不改 AISBench 源码；quality 配置因此固定 `stream=True`、`return_spec_tokens_details=True`。
- 首次使用 AISBench quality 需要固定数据版本、prompt、few-shot 和评分器；历史 aiperf 分数不能直接混比。历史 `accuracy_export.jsonl` 为 `unparsed=True`，其 82/80 是“取最后一个数字”提取器的产物；同一批输出按 `</think>` 前答案重评为 95/93，不能作为 82/80 的真实基线。
- AISBench 自带 GSM8K 只有 0-shot 和 4-shot，没有 5-shot；`gsm8k_gen` 默认 4-shot CoT。`configs/aisbench/quality_gsm8k_4shot.py` 是默认 quality 配置，`quality_gsm8k.py` 仅用于对齐历史 aiperf 0-shot 基线。切换后 baseline/candidate 必须同时重跑。
