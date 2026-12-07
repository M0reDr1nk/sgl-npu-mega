# Benchmark 工程重构设计

- 状态：已实施（新入口 `benchmark/bench`）
- 日期：2026-12-07
- 范围：`sgl-npu-mega/benchmark`。新实现位于 `benchlib/` 与 `configs/`；旧 `benchmark/agentx/` 已删除，历史设计与报告移至 `docs/legacy/`、`reports/legacy-*`。
- 实施说明：`benchmark/docs/design.md`、`benchmark/docs/runbook.md`、`benchmark/docs/artifacts.md`

本文保留重构前的现状分析、开源工程调研与完整设计推导；其中对 `benchmark/agentx/` 的描述是历史状态，
旧实现和结果已删除，记录见 `docs/legacy/` 与 `reports/legacy-*`。实际落地结构以 `docs/` 和
`configs/`、`benchlib/` 为准。首版已实现 aiperf 内部性能、AISBench 对外性能、
AISBench GSM8K quality，以及基于 `sglext.spec_tokens_details` 的接收长度聚合。

---

## 1. 现状分析

### 1.1 当前目录实际承担的角色

`benchmark/agentx/` 目前不是单一 AgentX 场景，而是一个单体 benchmark 工程：

| 类别 | 文件 | 说明 |
| --- | --- | --- |
| 服务生命周期 | `serve.sh`、`lib/common.sh` | 起停、健康检查、进程组、pidfile、`server.json`、等卡、杀残留 |
| 编排 | `run_suite.sh`、`sweep_matrix.sh`、`wait_and_run.sh` | 模式矩阵、BS×MTP×ctx 矩阵、等空卡 |
| 压测执行 | `bench_perf.sh`、`bench_quality.sh` | 直接拼 aiperf/agentx 命令 |
| 精度 | `bench_accuracy.py`、`compare_accuracy.py` | SGLang `/generate` 字段 + 逐 token 对比 |
| 质量 | `compare_quality.py` | 依赖 aiperf 的 `accuracy_export.jsonl` |
| 报告 | `report.py`、`summarize_matrix.py` | 直接读 `profile_export_aiperf.json`，用目录名正则还原参数 |
| 数据集 | `gen_agentic_dataset.py`、`prompts/` | 轨迹生成、精度 prompt |
| 一次性实验 | `tools/ki_relax.sh`、`validate_mix_gate.sh`、`needle_probe.py` 等 | 接口不稳定，却和主流程混在一起 |
| 文档/产物 | `README/DESIGN/RUNBOOK/templates/reports/results` | 约 1.1G 结果和源码同目录 |

`agentx` 只是其中一个场景，却成了整个工程的名字，这是需要拆分的第一个信号。

### 1.2 主要耦合点

| 耦合类型 | 位置 | 问题 |
| --- | --- | --- |
| 压测工具耦合 | `bench_perf.sh:53-104` | synthetic / agentx / agentic 三种 CLI 写死在一个分支结构里 |
| 质量工具耦合 | `bench_quality.sh:48` | 只能走 aiperf accuracy |
| 报告耦合 | `report.py:49`、`summarize_matrix.py:32` | 写死 `profile_export_aiperf.json`，并用 `sweep_isl(\d+)_osl(\d+)` 路径正则反推参数 |
| 模型耦合 | `config.env:21` | 写死 GLM-5.3 权重路径；`QUALITY_BENCHMARK=gsm8k`、`QUALITY_COT=1` 是 GLM reasoning 模型专属默认 |
| 引擎/模式耦合 | `run_suite.sh:30`、`sweep_matrix.sh:87`、`serve.sh:99` | 三处各写一份六模式列表；`mega*` 判断散落在编排和报告里 |
| 硬件耦合 | `lib/common.sh:41`、`wait_and_run.sh:30` | 用 `98304`（96 GiB）识别空闲卡，且检测逻辑重复 |
| 编排重复 | `run_suite.sh`、`sweep_matrix.sh` | 各自实现启动、健康等待、失败隔离、EXIT 汇总，语义不完全一致 |

### 1.3 需要保留的资产

重构不是推翻现有测试方法，以下内容应保留：

- L0–L7 测试分层与阈值（`DESIGN.md`）。
- 六模式定义与 MK 门控语义（`scripts/launch.sh`）。
- greedy 回放、逐 token/logprob 对比、逐题配对与 sign-test。
- 矩阵的“按 server 配置分组、组内切 BS 不重启”语义。
- 中断后汇总、断点续跑、失败隔离。
- 历史 `results/` 与 `reports/` 的可读性。

---

## 2. 开源工程调研

### 2.1 各工程做法

| 工程 | 组织方式 | 对本设计的启示 |
| --- | --- | --- |
| vLLM | `benchmarks/` 放 feature/回归脚本；`vllm/benchmarks/` 放 CLI；`--backend` 从 `ASYNC_REQUEST_FUNCS` 选择请求实现；`vllm/benchmarks/sweep/server.py` 用 `ServerProcess` 管服务生命周期；`param_sweep.py` 读 JSON 参数扫描 | 工具适配用 registry，不建工具目录；服务生命周期是一个类，不是多份脚本 |
| GuideLLM | `src/guidellm/{backends,data,scheduler,benchmark,collectors,schemas}`；backends 只有 openai/vllm_python；CLI + scenario 文件 + 环境变量三层配置；输出 console/JSON/CSV/HTML/plot | 核心模块化，backend 是插件点；报告 schema 单独一层 |
| inference-perf | 一个 `config.yml` 分 `api / data / load / server / metrics / reporting` 等轴；引擎无关，靠 `server.type`、`api.type`、`data.type` 切换 | 配置驱动，按“测试轴”组织，不按目录组织 |
| OpenCompass | `configs/models/<model>.py`、`configs/datasets/<dataset>.py`，用 `read_base()` 在 eval 脚本里组合；模型实现和数据集实现分别在 `opencompass/models`、`opencompass/datasets` | 模型专用 = 一个配置文件，不是一棵代码目录 |
| lm-evaluation-harness | 每个数据集一个 `lm_eval/tasks/<task>/`，里面是 YAML + README；模型只是 CLI 参数 | 测试定义数据化；模型不进目录 |
| MLPerf Inference | `loadgen/` 是稳定核心，各 benchmark 提供 SUT 实现；结果和合规性外置 | 稳定契约 + 可替换实现；不把结果塞进代码树 |
| aiperf | plugin 系统按 endpoint/transport/timing/dataset/exporter 分类，`plugins.yaml` 声明 | 分类思想可借；本工程只有少量 adapter，不需要这么重的插件系统 |
| SGLang | 按主题分目录（`kernels/`、`hicache/`、`agentic-rollout/`），每个目录有 README；但顶层也有很多一次性 `bench_*.py` | 借“主题目录 + 目录内 README”，不借扁平脚本堆 |

### 2.2 共同模式

1. 执行核心只有一个：调度、生命周期、指标、报告是一套，不按工具复制。
2. 可变点用 registry 或 type 字段：`--backend`、`server.type`、`backend kind=`。
3. 配置是数据：YAML/Python 配置组合，而不是每个模型/负载一套 env 文件。
4. 产物 schema 是一等公民：报告器只读标准结果，不读某个工具的原始 JSON。
5. 测试和文档跟随核心：`tests/benchmarks/`、`docs/`，一次性脚本单独放。

### 2.3 不照搬的部分

- 不照搬 aiperf 的 `plugins.yaml` 插件清单系统；少量 loadgen 用 dict registry 足够。
- 不照搬 OpenCompass 的 Python 配置继承 DSL；YAML + include 足够。
- 不照搬 MLPerf 的 compliance/results 体系；只需要标准 `metrics.json`。
- 不照搬 SGLang 的顶层平铺脚本；那适合 feature 微基准，不适合有服务生命周期和长跑恢复的 e2e harness。
- 不为每个模型建代码目录；模型差异先进配置，确实需要代码时再加。

---

## 2.4 压测与评测工具选型

本节回答“默认测试工具能否从 aiperf/agentx 调整为 ais_bench 或 evalscope”。结论不是选出一个工具覆盖全部场景，而是明确每个工具的可用边界。

### 2.4.1 评估环境

| 工具 | 本次核对版本 | 说明 |
| --- | --- | --- |
| 当前 aiperf/agentx | `agentx-harness==1.0.14`，内置 aiperf `0.14.0` | 当前结果 `profile_export_aiperf.json` 的 schema 为 `1.7` |
| AISBench | `ais-bench-benchmark==3.1.20261125` | 本机 editable 安装，源码 `/home/l00586294/benchmark`，核对提交 `4aa5cc8` |
| EvalScope | `evalscope==1.15.0` | 已安装在当前 Python 环境；另参考源码 `modelscope/evalscope` |

部署侧只依赖安装后的 Python 包和命令；自定义配置/适配器从本仓加载，不要求目标环境存在上述源码目录。

### 2.4.2 性能、投机指标与 AgentX 对比

| 能力 | 当前 aiperf / agentx | AISBench | EvalScope |
| --- | --- | --- | --- |
| SGLang 服务接入 | Chat Completions + `/generate`，已验证 | 可通过通用 OpenAI Chat 配置接入；没有独立 SGLang model 类型 | `--api openai`；另可用 Completions 的 token-ID 输入 |
| 基础性能指标 | TTFT、ITL、吞吐、延迟、错误数、spec 指标 | TTFT、TPOT、ITL、E2EL、吞吐、并发、错误数及分位值 | 同类指标，另有 percentile JSON、逐请求 SQLite、PD/多轮指标 |
| 固定 ISL | `--isl` + `--isl-stddev 0`，口径明确 | `string` 的输入参数不是 token 数；`tokenid` 也会 decode 成字符串再由服务端重新编码，长度可能漂移 | `--tokenize-prompt` 可直接把 token-ID 列表发给 `/v1/completions`，可做到精确长度 |
| 固定 OSL | `osl` + `ignore_eos` | `max_out_len` + `ignore_eos` | `max_tokens` + `extra_args.ignore_eos` |
| 采样与随机种子 | greedy、top_k、`--random-seed` 可配 | `generation_kwargs` 可传 greedy/top_k；合成数据实现未见统一 seed 入口 | `--temperature/--top-k/--seed/--extra-args` 可配 |
| 并发、请求率、warmup | 均支持 | `batch_size`、`request_rate`、`--num-warmups` | `--parallel`、`--rate`、`--warmup-num`，并支持开环/闭环 |
| SGLang 原生接收长度 | 通过 `return_spec_tokens_details` 获得逐请求 accept length/rate 及原始计数 | **当前上游版本 + 当前 SGLang 指标命名下不可用**。`--spec-decode` 只解析 `vllm:spec_decode_*` Counter；其他环境的差异见下文 | **只有近似值**。由流式 chunk 数推算 `Avg Decoded Tok/Iter` 和 `Spec. Accept Rate` |
| AgentX 是否内置回放 | 当前直接调用 agentx-harness | **不是内置**，AISBench 负责拼命令、溯源和汇总，实际回放由独立 AgentX 子进程完成 | **不是内置**，实际回放由外部 AIPerf 子进程完成 |
| AgentX 版本约束 | 当前 harness 1.0.14 可直接运行 | 固定 `agentx-harness==1.0.13`，结果 schema 只接受 `1.4` | 固定上游 `aiperf==0.12.0`，scenario 为 `inferencex-agentx-mvp` |
| 当前环境 AgentX 实测 | 当前链路可用 | dry-run 即失败：`found 1.0.14`；现有 schema 1.7 也不兼容 | 环境探测失败：`requires aiperf==0.12.0, found 0.14.0` |

接收长度的关键结论：

- AISBench 的 `--spec-decode` 是内置的“Prometheus 前后快照差分”，不是通过 SGLang 请求明细采集。其解析器只接受 `vllm:spec_decode_*`，本机用 SGLang 样本调用解析函数返回 `None`。
- 版本复核：本地 AISBench 为 `4aa5cc8`（2026-12-01），GitHub 最新 master 为 `6af9601`（2026-12-04）；两侧 `ais_bench/benchmark/spec_decode/snapshot.py` 的 SHA256 完全一致，均为 `ce72bef7...a428ae859`，所以“本地代码偏旧”不能解释该差异。
- 如果其他环境使用 AISBench + SGLang 得到了 accept length，需要继续核对其实际数据源，不能直接据此认定上游已支持。可能情况包括：SGLang 分支额外导出了 vLLM 同名 Counter、使用了自定义 model/calculator 插件、或使用了本仓之外的补丁。当前 SGLang 源码只发现 `sglang:spec_accept_length` 等 Gauge 和 `spec_verify_calls_total` Counter，没有发现 vLLM 同名导出。
- 最直接的判定证据是对方 `spec_decode_*.json` 中 `raw.before/after` 的指标名、AISBench 版本和 SGLang `/metrics` 原文。若原始指标以 `vllm:` 开头，说明服务端做了兼容命名；若以 `sglang:` 开头，则说明存在上游之外的解析/采集实现。

快速补齐方式（推荐）：不改 SGLang、不 fork AISBench，在本仓实现一个 `SGLangAPIChat(VLLMCustomAPIChat)` 响应解析扩展，设置 `return_spec_tokens_details=True`，把每个响应中的 `sglext.spec_tokens_details` 保存到 `extra_details_data`，运行后从 AISBench 的逐请求明细聚合：

- `accept_length = sum(completion_tokens) / sum(spec_verify_ct)`；
- `accept_rate = sum(spec_num_correct_drafts) / sum(spec_num_proposed_drafts)`；
- 原始计数和逐请求值全部保留，可另写与 AISBench 相同形状的 `spec_decode_<host>_<port>.json`。

该实现只依赖本仓配置和已安装的 AISBench 包，部署环境不需要 AISBench 源码。与之相比，原生 Prometheus 路线需要同时给 SGLang 增加 accepted/proposed drafts 的累计 Counter、再修改 AISBench 解析器，成本更高；直接读取窗口 Gauge 或简单前后相减则口径错误，不采用。

工作量评估（严格不改 AISBench/SGLang 代码）：

| 交付物 | 实现内容 | 估算 |
| --- | --- | --- |
| 外部 model 扩展 | 继承 `VLLMCustomAPIChat`，捕获流式/非流式 `sglext.spec_tokens_details`，写入 `extra_details_data`；自定义配置直接引用该类 | 约 80–150 行，0.5 人日 |
| 聚合与侧车产物 | 读取 AISBench `*_details.jsonl`，按 verify/proposed 加权聚合，输出 `spec_decode_sglang.json` 和标准指标 | 约 100–180 行，0.5 人日 |
| 单元测试 | stream/non-stream、dict/list、无 spec、失败请求、空响应、加权公式、插件加载 fixture | 约 150–250 行，0.5–1 人日 |
| 真机对照 | 同一服务、同一 prompt 下与当前 aiperf 对照 accept length/rate，并检查 warmup/失败请求边界 | 0.5–1 人日，取决于卡和服务可用性 |
| 可选：AISBench 原生表格行 | 再提供外部 `PERF_METRIC_CALCULATORS` 扩展，把 AcceptLength/AcceptRate 加进 CSV/控制台 | 额外约 100–200 行，0.5–1 人日 |

合计：

- **最小可用（侧车 JSON，不改原生表格）**：约 250–400 行，**1.5–2.5 人日**。
- **包含 AISBench 原生 CSV/控制台展示**：约 400–600 行，**2–4 人日**。
- 若要覆盖多个 AISBench 版本的兼容、长时间矩阵和异常恢复，另需回归成本；第一版建议固定当前已验证版本。

可行性依据：AISBench 官方插件示例支持外部 `type=ExampleModel`；`build_model_from_cfg` 最终走 `MODELS.build`；性能模式通过 `RequestOutput.get_metrics()` 保存包含 `extra_details_data` 的完整字典。SGLang 流式末尾会发送独立 `sglext` chunk，非流式响应也带同一字段，因此两种模式都有采集入口。

约束边界：不修改 AISBench 时，不能改变其内置 `--spec-decode` 的行为；本方案不使用该开关。若只做侧车 JSON，接收长度不会自动出现在 AISBench 原生表格里，需要上面的外部 calculator 扩展。真机数值对齐尚未验证，不能仅凭代码路径承诺与 aiperf 完全一致。

社区未支持的原因没有官方明确说明。能确认的是：该功能从引入起就按 vLLM Counter 硬编码，测试也只覆盖 vLLM；SGLang 同时提供窗口 Gauge 和逐请求扩展字段，采集模型不同。公开 issue [#583](https://github.com/AISBench/benchmark/issues/583) 仍是 SGLang metrics 适配的开放需求，说明更可能是适配和真机测试覆盖尚未完成，而不是技术上无法支持。
- SGLang 虽有 `sglang:spec_accept_length`，但它是按日志窗口更新的 Gauge，不能用于前后相减；累计 Counter 只有 `spec_verify_calls_total`，缺少 accepted/proposed drafts 的累计量。
- SGLang 的 Chat 流式/非流式响应均可返回 `sglext.spec_tokens_details`，其中有 `spec_accept_length`、`spec_accept_rate`、`spec_verify_ct`、`spec_num_correct_drafts`、`spec_num_proposed_drafts`。AISBench 和 EvalScope 的默认响应解析都没有保留这些字段。
- EvalScope 的近似公式是 `L=(completion_tokens-1)/(n_chunks-1)`，再推导 `p=1-1/L`。它受空 delta、heartbeat、SSE 聚合方式影响，不能等同于 SGLang 的 `completion_tokens / verify_ct`，不应作为 L4 门禁。
- 正确做法是把接收长度采集放到 `benchlib/stacks/sglang.py`：读取逐请求 `sglext.spec_tokens_details`，按 verify 次数加权计算 accept length，按 proposed drafts 加权计算 accept rate；不要依赖 ais_bench/evalscope 的 spec 开关。

### 2.4.3 数据集精度与结果处理对比

| 能力 | 当前 aiperf accuracy + compare_quality | AISBench | EvalScope |
| --- | --- | --- | --- |
| 数据集精度 | 已支持 GSM8K/MMLU 等 accuracy 模式 | 内置 GSM8K、MMLU、MATH、GPQA、AIME 等大量配置，支持自定义 MCQ/QA | 内置 GSM8K、MMLU、MATH-500、GPQA 等 benchmark adapter，支持自定义扩展 |
| 服务化 API 精度 | 已验证 | OpenAI Chat 模型配置可复用 | `--eval-type openai_api` 可对接 SGLang |
| 控制样本数/生成参数 | 请求数、n-shot、CoT、greedy 可配 | `--num-prompts`、`generation_kwargs` 可配 | `--limit`、`--generation-config`、`--seed` 可配 |
| 逐样本产物 | `accuracy_export.jsonl`，可按 `conversation_id` 配对 | `predictions/`、`results/`，支持 `--dump-eval-details` | prediction/review 缓存，可按 `sample_id` 复用 |
| 续跑/重评估 | 由现有脚本自行处理 | `--reuse` 续跑；`--mode eval --reuse` 重评估 | `--use-cache` 复用；`--rerun-review` 重评分 |
| 逐题配对 + sign-test | **当前已有** | 未发现内置实现 | 未发现内置实现 |
| 默认 prompt 是否同口径 | 当前默认 GSM8K 200、0-shot CoT | 有 0-shot 配置，但 prompt 格式不同；也有默认 4-shot 配置 | 默认 4-shot、boxed 答案；需显式改成目标口径 |

精度能力本身两者都满足，但**不能把两边 accuracy 数字直接当作同口径结果**。切换前必须固定数据集版本、样本顺序、prompt、few-shot、max tokens、采样参数和答案提取器；现有 `compare.py` 继续负责逐题配对和 sign-test。

### 2.4.4 工程化差异

| 项目 | 当前 aiperf / agentx | AISBench | EvalScope |
| --- | --- | --- | --- |
| 主要性能产物 | `profile_export_aiperf.json/csv` + 逐请求记录 | `performances/**.json/csv/html` | `benchmark_summary.json`、`benchmark_percentile.json`、`benchmark_args.json`、`benchmark_data.db` |
| dry-run | 当前脚本支持 | AgentX dry-run 仍做环境探测；本版本 perf dry-run 实测仍进入 warmup，不能当纯离线计划 | eval 有 `--dry-run`；perf 无统一 dry-run 入口 |
| 对部署源码的依赖 | 无 | 无；自定义配置只 import 安装包 | 无；自定义配置只 import 安装包 |
| 当前环境依赖冲突 | 无 | AgentX 与 AISBench 要隔离 Python 环境，且当前 harness/schema 版本不匹配 | AgentX 要隔离或更换为上游 aiperf 0.12.0，与当前环境不匹配 |

### 2.4.5 默认工具建议

**不建议现在把 ais_bench 或 evalscope 直接设为覆盖全部场景的全局默认。**

分场景建议：

| 场景 | 建议 |
| --- | --- |
| 当前 MK 性能 + L4 回归 | 暂保留 aiperf；新增工具必须先通过同服务、同 prompt 的对照验收 |
| 新增长度扫描/通用性能候选 | 优先评估 **EvalScope**：精确 token-ID 输入比 AISBench 更贴合现有 ISL 扫描；但不采用它的近似 spec 指标 |
| 数据集 accuracy | AISBench 和 EvalScope 均可作为候选；若希望减少工具数量，可让 EvalScope 同时承担 perf + accuracy |
| SGLang spec 行为 | 由 SGLang stack 独立采集 `sglext.spec_tokens_details`，不绑定任何 loadgen |
| AgentX 真实轨迹 | 首版不迁移；现有 harness 和历史结果仅归档 |

如果只看通用能力，可以评估 EvalScope 作为 perf + accuracy 候选；但本仓还存在 NPU 对外使用 AISBench 的约束，因此最终不追求统一为一个工具，而采用第 2.4.8 节的 aiperf + AISBench 共存方案。任何默认切换都必须先通过下面的验收：

1. 同一服务、同一批固定 prompt 下，与 aiperf 对照 TTFT/ITL/吞吐、请求成功率和服务端实际 ISL/OSL。
2. 逐请求 accept length/rate 与当前 aiperf 结果按同一公式对齐，验证 MK 活跃区间的 L4 判定不变。
3. GSM8K 小样本（如 8/200 题）固定相同数据版本、顺序、prompt 和采样参数，逐题配对并复核差异。
4. 将工具原始产物转换成标准 `metrics.json` / `quality.json` 后，报告结果与现有报告一致。
5. dry-run 由我们自己的 `plan.py` 保证，不依赖外部工具的 dry-run 行为。

对应到目标结构，**性能压测与数据集评分使用不同协议**：新增 `benchlib/evaluators/{ais_bench,evalscope}.py`；默认 `loadgen` 在验收通过前仍为 `aiperf`。AgentX 和 L2 按第 2.4.9 节不进入首版。

### 2.4.6 推荐分工：aiperf 做性能，专用评测框架做 quality

推荐最终采用以下分工，而不是寻找一个工具覆盖所有测试：

| 测试类型 | 推荐实现 | 原因 |
| --- | --- | --- |
| L3 基础性能（sweep/decode/short/long） | **aiperf**，由 `loadgen/aiperf.py` 封装 | 当前 TTFT/ITL/吞吐、ISL/OSL、warmup、并发和结果口径已经验证，没有必要随 quality 一起迁移 |
| L2 数值精度门禁 | **首版暂不做** | 不迁移 greedy 回放；后续需要严格数值验收时再启用 |
| L4 spec 接收行为 | **当前 aiperf 明细采集**，后续可补 AISBench 外部扩展 | 不采用 AISBench/EvalScope 当前的不兼容或近似指标 |
| L5 数据集得分（当前 quality） | **优先 AISBench**，EvalScope 作为备选 evaluator | 与 NPU 评测栈统一，负责数据集、prompt、评分器、逐样本结果、续跑与重评估 |
| AgentX 真实轨迹 | **首版不保留** | 不新增 adapter，不迁移 harness 环境；历史结果仅归档 |

这样处理的核心收益：

- 性能对照链路不变，避免为了更换评分工具而重新回归全部性能矩阵。
- 质量评测获得更完整的数据集、prompt、评分器和缓存能力，不再受 aiperf accuracy 模式限制。
- L2/L5 不再混淆：首版不启用 L2，报告只声明数据集质量，不把 quality 当作逐 token/logprob 数值等价证据。
- spec 与 AgentX 的特殊约束被隔离，不会阻塞常规 perf/quality 的工具选择。

#### quality evaluator 如何选择

- 本仓已有 NPU 对外 AISBench 口径时，优先 AISBench，避免再维护一套 EvalScope 评分口径。
- 两者都支持 OpenAI 服务化精度、固定样本数、生成参数、续跑和重评估；核心流程不依赖具体 evaluator。
- 如果目标数据集或评分器只有 EvalScope 已支持，再启用 EvalScope，不为“可能用到”而同时接入两套默认流程。

#### 切换 quality 时必须重新建立基线

不能把 aiperf accuracy 的历史分数与 EvalScope/AISBench 的分数直接混比。模型配置需要固定：

```yaml
quality:
  evaluator: ais_bench
  benchmark: gsm8k
  dataset_revision: <固定版本或本地数据哈希>
  limit: 200
  few_shot_num: 0
  prompt_template: <本仓固定模板>
  generation_config:
    temperature: 0
    top_k: 1
    max_tokens: 256
    batch_size: 1
  seed: 42
```

首次接入时，**baseline 和 candidate 都要用同一 evaluator 重跑**，逐题配对并检查 unparsed、答案提取和样本 ID。历史 aiperf quality 仅作参考。

#### 对接构调整的影响

`loadgen` 只负责性能请求；质量评测使用独立 `Evaluator` 协议：

```python
class Evaluator(Protocol):
    name: str
    def validate(self, spec: QualitySpec) -> None: ...
    def run(self, spec: QualitySpec, out: Path) -> QualityResult: ...
```

目标结构增加 `benchlib/evaluators/{base,evalscope,ais_bench}.py`，`suites/quality.py` 通过 registry 选择 evaluator，并统一输出 `quality.json`。这是一处子目录调整，不新增顶层目录。

### 2.4.7 NPU 对外性能口径：AISBench 与 aiperf 能否对上

**不能承诺原始数值逐项一致。** 在同一服务、同一批 prompt、同一采样和并发条件下，请求数、token 数、总吞吐和总体趋势应当接近，但 TTFT、ITL、单用户吞吐存在明确的公式差异。必须按语义映射并做实测校准，不能只按字段名合并。

#### 指标公式差异

| 指标 | aiperf 当前实现 | AISBench 当前实现 | 能否直接比较 |
| --- | --- | --- | --- |
| 请求数 / 错误数 / 输入输出 token 数 | 请求与 usage 统计 | 请求与 usage 统计 | 同负载下应一致，可作为校准前提 |
| 请求端到端时延 | 最后一个**有效内容响应**时间 − 请求开始 | 最后一个 chunk 时间 − 请求开始 | 通常接近，但末尾 usage-only chunk 会造成小差异 |
| TTFT | 第一个**有效内容响应**时间 − 请求开始 | 第一个 chunk 时间 − 请求开始 | 空 chunk/role-only chunk 会造成差异，需要实测确认 |
| 每 token decode 时间 | `inter_token_latency = (request_latency - TTFT) / (OSL - 首内容 chunk token 数)` | `TPOT = (latency - TTFT) / (output_tokens - 1)` | **应映射 AISBench TPOT ↔ aiperf ITL**；首 chunk 为 1 token 时公式基本一致 |
| ITL | 实际是每请求的平均每 token decode 时间 | `np.diff(time_points[1:])`，即真实 SSE chunk 间隔 | **不能直接比**。投机解码一个 chunk 可含多个 token，二者语义不同 |
| 单用户输出吞吐 | `1 / aiperf ITL` | `output_tokens / 完整请求 latency`，包含 TTFT | **不能直接比**；标准化时应从 AISBench TPOT 重新计算 `1 / TPOT` |
| 总输出吞吐 | 总输出 token / benchmark duration | 总输出 token / infer_time | 公式一致，前提是测量窗口和请求集合一致 |
| 分位值 | 对每请求聚合指标计算分位值 | AISBench ITL 会把各请求的 chunk 间隔展开后计算 | 小样本及 ITL 不可直接比；优先比较 avg/p50 和重复运行区间 |

因此，标准 `metrics.json` 不应把工具同名字段直接塞入同一个 `itl_ms`。建议调整为：

- `decode_tpot_ms`：每 token decode 时间；aiperf 的 `inter_token_latency` 与 AISBench 的 `TPOT` 映射到这里。
- `chunk_itl_ms`：真实 chunk 间隔；AISBench 的 `ITL` 映射到这里，aiperf 没有时保持 `null`。
- `decode_tok_s_user`：由 `decode_tpot_ms` 求倒数，不直接采用 AISBench 包含 TTFT 的 `OutputTokenThroughput`。
- 工具原始字段仍全部保存在 `raw/`，外部报告可以保留 AISBench 原生字段名。

#### 双口径处理

NPU 平台惯用 AISBench 时，AISBench 应成为一等 perf adapter，而不是只承担 quality：

```yaml
run:
  reporting_scopes: [internal, npu_external]

perf:
  internal:
    loadgen: aiperf
  npu_external:
    loadgen: ais_bench

quality:
  evaluator: ais_bench
```

- `internal`：沿用当前 aiperf 历史基线和 L3/L4 回归阈值。
- `npu_external`：使用 AISBench 原生报告和原始产物，满足平台出口格式与口径。
- `quality`：独立 evaluator，不受 perf 双口径影响。
- 报告中必须带 `tool`、`tool_version`、`reporting_scope`；不同 scope 不共用历史基线。

如果后续连续多轮校准证明 AISBench 已覆盖内部回归所需负载和指标，可以再评估是否把内部默认也切到 AISBench；切换意味着重建性能基线，不是简单换命令。

#### 两边数据对齐的必要条件

1. **同一批固定 prompt**：由本仓生成并落盘，两个工具都读取该文件；不要让两边各自的 synthetic 生成器各生成一份。
2. 服务端实际 ISL/OSL 必须与计划一致；以服务端 usage 为准，不能只信客户端配置。
3. 相同 greedy/top_k、`ignore_eos`、请求数、并发、请求率和 warmup。
4. 尽量在同一服务实例上交替执行，固定 radix/cache 设置，排除首次 capture/JIT 和卡占用影响。
5. 至少重复 3 次，比较均值与波动区间；不要用单次 p99 判断是否对齐。
6. 请求数、错误数、总 token 数先做到一致，再比较时延和吞吐。

首轮校准不承诺“数值完全相等”。若同指标重复均值持续偏差超过约 5%，或偏差方向不稳定，应判定为口径/负载未对齐并继续定位，而不是通过调阈值掩盖。

当前只有源码公式核对和 CLI/环境探测，尚无同服务下的 aiperf/AISBench 实测对照；因此“能否对上”的最终结论必须由该校准运行给出。

### 2.4.8 最终推荐：aiperf + AISBench 按用途共存

结合“当前回归已用 aiperf”和“NPU 对外惯用 AISBench”两个约束，推荐共存，但**不是默认双跑全部性能矩阵**，而是按报告口径分工：

| 场景 | 默认工具 | 运行时机 | 产物用途 |
| --- | --- | --- | --- |
| 内部 L3 性能回归 | aiperf | 日常改动、历史矩阵复测 | 与现有 aiperf 基线比较 |
| NPU 对外性能 | AISBench | 发布、平台验收、指定性能点 | AISBench 原生表格/JSON/CSV，满足平台口径 |
| L4 spec 接收行为 | 当前 aiperf 明细采集；后续可补 AISBench 外部扩展 | 随内部回归；对外需要时再启用扩展 | 与当前 accept length/rate 口径一致 |
| L5 数据集 quality | **优先 AISBench** | 按模型/权重/量化改动或发布执行 | 与 NPU 评测栈统一；逐题配对仍由本仓完成 |
| L2 数值等价 | 首版暂不做 | 不迁移 greedy 回放；报告不得据此声称逐 token/logprob 等价 |
| AgentX | 首版不迁移 | 不新增 adapter；现有 harness 与历史结果仅归档 |
| 跨工具校准 | aiperf + AISBench | **仅首次接入或口径变化时选点执行** | 确认指标映射和负载一致，不作为日常全量任务 |

这样共存的价值：

- 保留现有性能历史、接受长度和排障经验，不因对外口径变化重建全部基线。
- NPU 对外结果直接使用 AISBench，不需要把 aiperf 数值“换算成 AISBench 数值”。
- quality 也优先使用 AISBench，避免再引入 EvalScope 形成第三套数据集评分口径；EvalScope 只在出现 AISBench 不支持的数据集/评分器时作为备选。
- AISBench 接收长度扩展（外部 model/calculator）是独立增量，不阻塞共存方案落地。

#### 成本控制

双工具的最大风险不是依赖，而是重复压测。默认策略必须是：

- 日常内部回归只跑 aiperf。
- NPU 发布只跑 AISBench 要求的性能点。
- 跨工具校准只选 short/decode/长上下文等少量代表点，不跑完整 BS×MTP×ISL 矩阵。
- 只有报告明确要求时才在同一 run 中产生两个 scope 的结果。

#### 配置与报告

```yaml
run:
  perf_scopes:
    internal:
      loadgen: aiperf
    npu_external:
      loadgen: ais_bench
      enabled: false  # 发布/验收时打开

quality:
  evaluator: ais_bench
```

产物按 scope 隔离：

```text
results/<run-id>/
├── internal/       # aiperf 原始产物 + 标准 metrics.json
├── npu_external/   # AISBench 原生报告 + 原始明细
├── quality/        # AISBench quality 原始产物 + 标准 quality.json
├── compare/        # 同工具基线对比；跨工具校准单独标注
└── reports/
```

所有指标带 `tool`、`tool_version`、`reporting_scope`。内部回归只能与同 scope 的 aiperf 基线比较；NPU 对外只使用 AISBench 原生结果。跨工具校准报告不能作为任一工具的回归基线。

#### 落地顺序

1. 先接入 AISBench perf adapter，跑通 NPU 需要的少量代表点，不改当前 aiperf 默认。
2. 按第 2.4.7 节完成 TTFT/TPOT/吞吐映射校准，确认服务端实际 ISL/OSL 和请求数一致。
3. 接入 AISBench quality evaluator，固定 GSM8K 数据、prompt、样本顺序和评分器，baseline/candidate 同工具重跑。
4. 保留当前 aiperf spec 采集；如果 NPU 对外报告也要求 accept length，再实施前面评估的外部 model/calculator 扩展。
5. EvalScope 不进入默认依赖，仅保留为未来备选 evaluator。

### 2.4.9 首版范围进一步收敛

首版只保留当前真正需要的能力：

- **包含**：aiperf 内部性能、AISBench NPU 对外性能、AISBench 数据集 quality、SGLang spec 接收行为、必要的容量点。
- **不包含 AgentX**：不新增 `loadgen/agentx.py`，不迁移真实轨迹回放和相关环境适配；现有历史结果与报告只归档保留。
- **暂不做 L2 数值精度门禁**：不迁移 `bench_accuracy.py`/`compare_accuracy.py` 到新架构，不预设 `suites/accuracy.py` 和 accuracy prompt 配置。
- 现有旧脚本在迁移期仍可手工使用，但不属于新工程的默认能力；后续确有需求时再按扩展点接入。

需要明确：去掉 L2 后，本工程只能回答性能、spec 行为和数据集质量，**不能据此证明 MK 与基线逐 token/logprob 数值等价**。quality 不能替代该门禁；若后续要做算子/注意力/draft 的严格数值验收，应重新启用 L2。

---

## 3. 设计原则

1. **模型专用是配置，不是代码目录**  
   模型路径、默认 MTP/上下文、质量评测默认、容量表，都进 `configs/models/<model>.yml`。只有请求格式/字段映射真的不同，才加代码。

2. **引擎专用 = 一个栈配置 + 一个栈模块**  
   `configs/stacks/sglang-megakernel.yml` 放模式、门控、MK 属性；`benchlib/stacks/sglang.py` 放启动解析、endpoint 字段映射、dispatch 解析。

3. **压测工具专用 = 一个 loadgen 模块**  
   `benchlib/loadgen/{aiperf,ais_bench,evalscope,openai}.py`。换工具只加一个文件，不动编排和报告。AISBench 可同时承担 NPU 对外性能口径。

4. **数据集评分工具专用 = 一个 evaluator 模块**
   `benchlib/evaluators/{evalscope,ais_bench}.py`。quality 与性能压测使用不同协议，不强行复用 loadgen 接口。

5. **编排、生命周期、指标、报告只有一份**
   `run_suite.sh` 和 `sweep_matrix.sh` 的重复逻辑合并成 `plan.py + executor.py`。

6. **测试跟随代码，产物与报告分离**
   `benchlib/tests/` 测公共库；`results/` 放生成产物；`reports/` 放人写结论。

### 3.1 命名决策

| 名称 | 决策 | 理由 |
| --- | --- | --- |
| `harness/` | 不使用 | 与外部 `agentx-harness` 撞名；在 agent 评测语境中 harness 通常指 Claude Code/Codex 这类 agent 执行框架；语义也偏“执行外壳”，覆盖不了配置/报告 |
| `benchlib/` | 使用 | 与 CLI `bench` 配对，明确表示 benchmark 公共库 |
| `tools/` | 不使用 | 泛化容器，容易同时混入一次性实验和稳定运维脚本 |
| `experiments/` | 使用 | 明确表示一次性验证、不承诺接口 |
| 顶层 `tests/` | 不使用 | 与“benchmark 测试用例”及仓库根目录 `tests/` 均有歧义 |
| `benchlib/tests/` | 使用 | 测试跟随被测代码 |
| `runs/` | 不使用 | 与 `bench run` 动词重复；现有 `RESULTS_ROOT` 和 `benchmark/agentx/results` 已用 results |
| `results/` | 使用 | 机器生成产物；与 `reports/`（人写结论）区分 |

---

## 4. 目标目录结构

```text
benchmark/
├── bench                       # 唯一 CLI 入口
│
├── configs/                    # 所有“会变的选择”
│   ├── defaults.yml
│   ├── models/glm-5.3.yml
│   ├── stacks/sglang-megakernel.yml
│   ├── workloads/
│   │   ├── sweep.yml
│   │   ├── decode.yml
│   │   ├── short.yml
│   │   ├── long.yml
│   └── runs/
│       ├── quick.yml
│       ├── planD.yml
│       └── smoke.yml
│
├── benchlib/                   # 公共实现
│   ├── cli.py                  # bench 分发
│   ├── config.py               # 配置合并、覆盖、追踪
│   ├── schemas.py              # Run / Point / Metrics / Quality
│   ├── server.py               # ServerProcess：起停、健康、进程组
│   ├── devices.py              # NPU 空闲检测、残留清理
│   ├── plan.py                 # 矩阵展开成 point 列表
│   ├── executor.py             # 按 server 分组执行、断点续跑
│   ├── metrics.py              # 指标归一化
│   ├── compare.py              # quality 逐题配对与统计
│   ├── report.py               # report.md / summary.csv / plot
│   ├── ops.py                  # bench wait / bench watch
│   ├── loadgen/
│   │   ├── base.py             # LoadGenerator 协议
│   │   ├── aiperf.py
│   │   ├── ais_bench.py
│   │   ├── evalscope.py
│   │   └── openai.py           # 无外部依赖兜底
│   ├── evaluators/             # 数据集评分后端（quality）
│   │   ├── base.py
│   │   ├── evalscope.py
│   │   └── ais_bench.py
│   ├── stacks/
│   │   ├── base.py
│   │   └── sglang.py
│   ├── suites/
│   │   ├── perf.py
│   │   ├── quality.py
│   │   └── capacity.py
│   └── tests/
│       ├── unit/
│       ├── e2e/
│       └── fixtures/
│
├── experiments/                # 一次性验证，不承诺接口
│   ├── ki_relax.sh
│   ├── validate_mix_gate.sh
│   ├── needle_probe.py
│   └── long_probe.py
│
├── docs/
│   ├── design.md               # 测试方案与阈值
│   ├── runbook.md
│   ├── artifacts.md            # 产物契约
│   └── templates/
│
├── reports/                    # 人写结论，入仓
└── results/                    # 所有生成产物，gitignore
```

目录边界：

| 目录 | 放什么 | 不放什么 |
| --- | --- | --- |
| `configs/` | 模型、栈、负载、运行组合、prompt | Python 业务逻辑 |
| `benchlib/` | 公共实现 + 四个扩展点 | GLM 路径、GSM8K 默认、六模式硬编码 |
| `experiments/` | 一次性验证脚本 | 稳定接口、被其他模块依赖的代码 |
| `docs/` | 方案、手册、模板 | 自动生成的报告 |
| `reports/` | 人写的结论 | 原始日志、profile JSON |
| `results/` | 机器生成的全部产物 | 源码、文档 |

---

## 5. 四个扩展点

### 5.1 loadgen：换压测工具

```python
# benchlib/loadgen/base.py
class LoadGenerator(Protocol):
    name: str
    def validate(self, point: Point) -> None: ...
    def run(self, point: Point, out: Path) -> Metrics: ...
```

```python
# benchlib/loadgen/__init__.py
LOADGENS = {
    "aiperf": AiPerfLoadGen,
    "ais_bench": AISBenchLoadGen,
    "evalscope": EvalScopeLoadGen,
    "openai": OpenAILoadGen,
}
```

职责划分：

- `aiperf.py`：合成负载、内部性能回归与当前 spec 明细采集。
- `ais_bench.py`：NPU 对外口径的服务化性能适配。
- `evalscope.py`：可选的通用性能与精确 token-ID 输入适配。
- `openai.py`：不依赖外部 benchmark 框架的 OpenAI 兼容客户端，同时作为契约参考实现。

质量评测使用独立 evaluator，不塞进 loadgen；见下一节。

### 5.2 evaluators：换数据集评分框架

```python
# benchlib/evaluators/base.py
class Evaluator(Protocol):
    name: str
    def validate(self, spec: QualitySpec) -> None: ...
    def run(self, spec: QualitySpec, out: Path) -> QualityResult: ...
```

```python
EVALUATORS = {
    "evalscope": EvalScopeEvaluator,
    "ais_bench": AISBenchEvaluator,
}
```

- `ais_bench.py`：推荐的质量评分后端，与 NPU 对外评测栈一致，负责数据集、prompt、评分器和结果归一化。
- `evalscope.py`：备选质量评分后端；目标数据集或评分器只有 EvalScope 支持时启用。
- 两者都输出标准 `quality.json`；历史 aiperf quality 只作参考，不与新 evaluator 的分数直接混比。

### 5.3 stacks：换推理栈或端点映射

```python
# benchlib/stacks/base.py
class Stack(Protocol):
    def resolve_mode(self, mode: str) -> ServerSpec: ...
    def start(self, spec: ServerSpec, run_dir: Path) -> ServerProcess: ...
    def dispatch_summary(self, server_log: Path) -> dict: ...
```

`sglang.py` 包装 `scripts/launch.sh --print-config`，负责 `/generate` 与 `/v1/chat` 的字段映射，以及 MK dispatch 日志解析。

### 5.4 suites：加测试场景

suite 只负责把配置展开成 point，不碰进程管理：

```python
class Suite(Protocol):
    name: str
    def plan(self, cfg: RunConfig) -> list[Point]: ...
    def summarize(self, run_dir: Path) -> None: ...
```

- `perf.py`：sweep/decode/short/long 等性能点。
- `quality.py`：数据集质量 + 逐题配对。
- `capacity.py`：容量表驱动的长上下文点。

概念区分：

- **workload**：输入形状/数据集，例如 ISL/OSL/请求数/数据集路径。
- **suite**：测试流程与产物类型，例如 perf/quality/capacity。
- **run**：一次具体组合，包含模型、栈、suite、矩阵和 loadgen。

---

## 6. 配置模型

加载顺序固定：

```text
defaults.yml
  < models/<model>.yml
  < stacks/<stack>.yml
  < workloads/<workload>.yml
  < runs/<run>.yml
  < CLI / 环境变量
```

要求：

- 后加载覆盖先加载。
- `bench config show` 打印合并结果及每个字段来源。
- 保留现有环境变量名（`MODEL`、`STEPS`、`MEM`、`CONTEXT_LENGTH`、`PERF_SWEEP_ISL` 等）作为最高优先级覆盖。

### 6.1 模型配置

```yaml
# configs/models/glm-5.3.yml
model:
  name: glm-5.3
  path: /data/x00983868/weights/GLM-5.3-W4A8C8-from-MXFP8
  served_name: ${model.path}
  tokenizer: ${model.path}
  defaults:
    steps: 7
    context_length: 262144
    mem_fraction: 0.75
  reasoning: true

quality:
  evaluator: ais_bench
  benchmark: gsm8k
  cot: true
  max_problems: 200

capacity:
  # 只放 plan 真正会用的最小表，完整推导仍放 docs/design.md
  - {context_length: 262144, mem: 0.75, concurrency: 1}
  - {context_length: 131072, mem: 0.80, concurrency: 2}
  - {context_length: 65536,  mem: 0.80, concurrency: 4}
  - {context_length: 32768,  mem: 0.80, concurrency: 8}
  - {context_length: 16384,  mem: 0.75, concurrency: 16}
```

### 6.2 栈配置

```yaml
# configs/stacks/sglang-megakernel.yml
stack:
  name: sglang-megakernel
  launcher: scripts/launch.sh
  baseline_mode: sglang_spec
  modes:
    sglang_spec:
      family: sglang
    mega_spec_fused_draft:
      family: mega
      mk: true
      greedy_required: true
  mk:
    active_max_isl: 16384
    dispatch_marker: "Ascend MK dispatch"
```

### 6.3 负载配置

```yaml
# configs/workloads/sweep.yml
workload:
  name: sweep
  scenario: synthetic
  isl: [1024, 4096, 16384, 32768, 65536, 131072, 260096]
  osl: 1024
  requests: 4
  concurrency: 1
  warmup_requests: 2
  extra_inputs:
    temperature: 0
    top_k: 1
```

### 6.4 运行配置

```yaml
# configs/runs/planD.yml
include:
  - configs/defaults.yml
  - configs/models/glm-5.3.yml
  - configs/stacks/sglang-megakernel.yml
  - configs/workloads/sweep.yml

run:
  id: planD_mtp7
  suites: [perf]
  loadgen: aiperf
  modes: [sglang_spec, mega_spec_fused_draft]
  baseline: sglang_spec
  matrix:
    steps: [7]
    concurrency: [1, 2, 4, 8]

quality:
  evaluator: ais_bench
```

这样：

- 默认全量模式、baseline、MK 活跃区间、greedy 门控都在栈配置里；
- GSM8K/CoT、模型路径、容量表都在模型配置里；
- ISL/OSL/请求数在 workload 配置里；
- 一次具体实验只写 `configs/runs/*.yml`。

---

## 7. 执行与产物契约

### 7.1 plan / execute

`plan.py` 输出：

```json
{
  "schema": "bench.plan.v1",
  "run_id": "planD_mtp7",
  "groups": [
    {
      "server": {
        "mode": "mega_spec_fused_draft",
        "steps": 7,
        "context_length": 262144,
        "mem": 0.75,
        "max_running_requests": 1,
        "graph_bs": "1"
      },
      "points": [
        {
          "id": "perf__sweep__isl1024_osl1024__c1",
          "suite": "perf",
          "scenario": "sweep",
          "workload": {"isl": 1024, "osl": 1024, "requests": 4, "concurrency": 1}
        }
      ]
    }
  ]
}
```

`executor.py` 只负责：

- 相同 `server` 只启动一次；
- 点失败写状态，继续下一个；
- 服务挂了，该组剩余点记 `server_down`；
- 重跑跳过已完成点；
- `EXIT/INT/TERM` 自动汇总。

这同时覆盖当前 `run_suite.sh` 的“按模式全量/quick”和 `sweep_matrix.sh` 的“按 ctx 分组、组内切 BS 不重启”。

### 7.2 产物目录

```text
results/<run-id>/
├── run.yml                  # 解析后的完整配置
├── run.json                 # 整体状态
├── servers/<server-key>/
│   ├── server.json
│   ├── server.log
│   └── dispatch.json        # MK 才有
├── points/<point-id>/
│   ├── point.json
│   ├── metrics.json
│   ├── status.json
│   ├── cmd.txt
│   ├── run.log
│   └── raw/                 # 工具原始输出，只归档
├── quality/<mode>/quality.json
├── compare/
├── report.md
├── summary.csv
└── plots/
```

### 7.3 标准指标

`metrics.json` 是 loadgen 与报告之间的唯一接口：

```json
{
  "schema": "bench.metrics.v1",
  "tool": {"name": "aiperf", "version": "0.14.0"},
  "status": "ok",
  "metrics": {
    "ttft_ms": {"avg": null, "p50": null, "p99": null, "n": 0},
    "decode_tpot_ms": {"avg": null, "p50": null, "p99": null, "n": 0},
    "chunk_itl_ms": {"avg": null, "p50": null, "p99": null, "n": 0},
    "out_tok_s": {"avg": null},
    "decode_tok_s_user": {"avg": null},
    "req_latency_ms": {"avg": null, "p50": null},
    "accept_length": {"avg": null},
    "accept_rate": {"avg": null},
    "input_tokens": null,
    "output_tokens": null,
    "requests_completed": 0,
    "requests_failed": 0
  },
  "raw": {"profile": "raw/profile_export_aiperf.json"}
}
```

约定：

- 缺失写 `null`，不隐藏；
- 单位统一 ms、tok/s、ratio；accept rate 统一为 0–1；
- 报告只读 `metrics.json`，不读 `raw/`；
- 旧 `results/` 由报告器做兼容回退。

首版不定义 `accuracy.json` 产物；L2 数值精度门禁暂缓。quality 统一输出标准 `quality.json`，每道题包含 `id`、`task`、`passed`、`unparsed`、`answer`、`gold`、`raw_ref`。

`compare.py` 只负责 quality 的逐题配对与统计，不直接解析 AISBench 原始字段。

---

## 8. CLI 与兼容

### 8.1 命令

```bash
bench config show -c configs/runs/planD.yml
bench plan       -c configs/runs/planD.yml --dry-run
bench run        -c configs/runs/planD.yml [--loadgen openai] [--evaluator ais_bench] [--resume]
bench point      --workload sweep --isl 8192 --osl 1024 --requests 4
bench serve      start|stop|status|chat|modes
bench wait       [--check]
bench watch      results/<run-id>
bench report     results/<run-id>
bench compare    quality --baseline ... --candidate ...
```

`bench` 是薄 shell wrapper：

```bash
#!/usr/bin/env bash
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" \
  exec "${PYTHON:-python3}" -m benchlib.cli "$@"
```

### 8.2 旧命令映射

| 现有命令 | 新命令 |
| --- | --- |
| `serve.sh start/stop/status/chat/modes` | `bench serve ...` |
| `run_suite.sh` | `bench run -c configs/runs/<run>.yml` |
| `sweep_matrix.sh` | 同上，矩阵写在 run 配置里 |
| `bench_perf.sh` 单点 | `bench point --workload ... --isl ... --osl ...` |
| `bench_accuracy.py` | 首版不迁移，保留旧脚本手工使用 |
| `bench_quality.sh` | `bench run --suite quality --evaluator ais_bench` |
| `compare_accuracy.py` | 首版不迁移，保留旧脚本手工使用 |
| `compare_quality.py` | `bench compare quality ...` |
| `report.py` / `summarize_matrix.py` | `bench report results/<run-id>` |
| `wait_and_run.sh` | `bench wait` |
| `watch_matrix.sh` | `bench watch results/<run-id>` |

---

## 9. 迁移路线

### Phase 0：配置层先行

- 新增 `configs/` 和 `benchlib/config.py`。
- 把 `config.env` 拆成 defaults + model + stack + workload。
- 保留旧脚本和环境变量覆盖。
- 验收：`bench config show` 与旧 `config.env` 的有效值一致。

### Phase 1：先验证“可换压测工具”

- 实现 `schemas.py`、`metrics.py`、`loadgen/aiperf.py`、`loadgen/openai.py`。
- 根据第 2.4 节的对照验收结果，再实现 `loadgen/ais_bench.py`（NPU 对外性能）与 `evaluators/ais_bench.py`（quality）；默认内部回归工具在验收前不变。
- `report.py` 优先读标准 `metrics.json`，旧产物回退。
- 验收：
  - 同一个点分别用 aiperf/openai 跑出完整指标；
  - 用现有 `20261202_matrix_planD`、`20261204_planD_bs2_mtp7_full` 等目录做报告回归，数值一致。

### Phase 2：合并编排

- 实现 `plan.py + executor.py`。
- `run_suite.sh`、`sweep_matrix.sh` 先保留为薄壳，内部生成 plan 后调用 executor。
- 验收：
  - 新旧 `--dry-run` 展开的 `(mode, ctx, steps, bs, isl, osl, requests)` 集合一致；
  - 中断后重跑能跳过已完成点；
  - 服务失败隔离语义不变。

### Phase 3：清理

- `serve.sh`/`wait_and_run.sh`/`watch_matrix.sh` 收进 CLI。
- 一次性脚本进 `experiments/`，文档进 `docs/`。
- 删除 `benchmark/agentx/` 薄壳。
- 补 `benchlib/tests/`：配置合并、plan 展开、metrics 解析、报告回归。

### 9.1 验证清单

静态检查：

```bash
bash -n benchmark/experiments/*.sh
python -m compileall benchmark/benchlib
pytest benchmark/benchlib/tests
```

职责边界检查：

```bash
# aiperf/agentx 不应进入首版 benchlib 的通用实现；AgentX 只保留在历史分析中
grep -R "aiperf\|agentx" benchmark/benchlib \
  --exclude-dir=loadgen --exclude-dir=tests

# GLM 路径/GSM8K/CoT 只应出现在模型配置和文档中
grep -R "GLM-5.3\|gsm8k\|QUALITY_COT" benchmark/benchlib
```

行为一致性：

- 用现有结果目录跑新旧报告器，`summary.csv` 行数和数值一致。
- 旧 `sweep_matrix.sh --dry-run` 与新 plan 的点集合一致。
- 中途 Ctrl-C 后重跑，已完成点被跳过。

Live smoke：

- 起一个服务，跑一个 short 点，aiperf 与 openai 各一次，两个 loadgen 都产出合法 `metrics.json`，错误数为 0。
- 首版不跑 L2 accuracy；数值等价不得由 quality 结果推断。
- 不需要为重构重跑完整矩阵；用已有产物做报告回归，加一次短服务验证即可。

---

## 10. 非目标与风险

### 10.1 非目标

- 首版不包含 AgentX 真实轨迹回放，不新增 agentx adapter。
- 首版不包含 L2 greedy 逐 token/logprob 数值等价门禁；旧实现只作手工备用。
- 不改训练、量化算法、多机/PD 分离的测试范围。
- 不把 `scripts/launch.sh` 的部署参数复制到 benchmark；它仍是启动参数唯一来源。
- 不一次性重写所有 shell；`server.py` 初期可以包装 `serve.sh`/`launch.sh`。
- 不把约 1.1G 历史结果迁入 git；旧目录通过 `RESULTS_ROOT` 或报告回退继续可读。

### 10.2 风险与处理

| 风险 | 处理 |
| --- | --- |
| 矩阵分组语义变化导致启动次数/结果口径变化 | plan 的 server 身份必须包含 `mode + ctx + mem + steps + max_running + graph_bs`；用 dry-run 集合对比验收 |
| 大量文档和报告引用 `benchmark/agentx` | 迁移期保留薄壳和重定向 README，Phase 3 再删除 |
| 不同 loadgen 的 TTFT/ITL 定义不完全一致 | `metrics.json` 记录 tool/version；报告标注工具，跨工具只看趋势 |
| 配置分层后难以定位默认值来源 | `bench config show` 必须打印字段来源 |
| Python 重写引入新 bug | 先包装旧脚本，再逐模块替换；每阶段保留旧命令可用 |

---

## 11. 附录：旧文件映射

| 现有 | 新位置 | 处理方式 |
| --- | --- | --- |
| `serve.sh` + `lib/common.sh` | `benchlib/server.py`、`devices.py` | 初期包装，后续替换 |
| `run_suite.sh` | `benchlib/plan.py` + `executor.py` + `configs/runs/` | 编排通用化 |
| `sweep_matrix.sh` | 同上 | 矩阵展开进 plan |
| `bench_perf.sh` | `benchlib/loadgen/{aiperf,ais_bench}.py` | 按内部/对外口径拆分 adapter |
| `bench_quality.sh` | `benchlib/evaluators/{evalscope,ais_bench}.py` + `suites/quality.py` | 输出标准 `quality.json`；默认 evaluator 经校准后确定 |
| `bench_accuracy.py` | 首版不迁移 | L2 暂缓，旧脚本保留 |
| `compare_accuracy.py` | 首版不迁移 | L2 暂缓，旧脚本保留 |
| `compare_quality.py` | `benchlib/compare.py` | 输入标准化 |
| `report.py` | `benchlib/report.py` | 优先读 `metrics.json`，旧目录回退 |
| `summarize_matrix.py` | `benchlib/report.py` | 按 `point.json` 分组，路径正则仅回退 |
| `gen_agentic_dataset.py` | 首版不迁移 | AgentX/agentic 轨迹不进入首版 |
| `prompts/accuracy_prompts.jsonl` | 首版不迁移 | L2 暂缓，旧数据保留 |
| `tools/ki_relax.sh` 等一次性脚本 | `experiments/` | 不承诺稳定接口 |
| `wait_and_run.sh`、`watch_matrix.sh` | `benchlib/ops.py` | 收进 CLI |
| `config.env` | `configs/defaults.yml` + model/stack/workload | 保留环境变量覆盖 |
| `README/DESIGN/RUNBOOK` | `docs/` | 重写入口 |
| `templates/` | `docs/templates/` | 减少顶层目录 |
| `reports/` | `reports/` | 不动 |
| `results/` | `results/` | 保持 gitignore；历史目录原地保留 |

---

## 12. 总结

最终形态：

- `configs/` 管选择；
- `benchlib/` 管执行；
- `experiments/` 管一次性验证；
- `results/` 管产物；
- `reports/` 管结论。

模型、引擎、压测工具、数据集评分工具各自只有一个明确的替换点，编排、生命周期、指标、报告只有一份实现。
