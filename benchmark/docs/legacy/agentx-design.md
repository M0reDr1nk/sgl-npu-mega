# Megakernel基准测试设计

本文是长期维护的测试方案：测什么、怎么测、怎么判、结果怎么记。命令细节见
`RUNBOOK.md`，机制背景见 `README.md`，已知问题见 `../docs/known_issues.md`。

---

## 1. 目的与范围

**目标**：对 `sgl-npu-mega` 接入 megakernel（MK）后的 GLM 服务给出可复现的
功能、数值、性能、容量结论，并保证每次改动用同一套口径评审。

**覆盖**

- SGLang 原生（有/无 MTP）与 MK 各接入方式的对照；
- target decode/verify、draft decode（逐步/融合）的数值与性能；
- 单请求短/长上下文、spec 接受行为、容量上限；
- 可选的模型质量（MMLU 等）与真实 agentic 负载（AgentX）。

**不覆盖**：训练、量化算法本身、多机/多实例、PD 分离的容量规划。

**读者**：执行测试的人（按第 6 节流程）、评审结果的人（按第 5 节判读）、
后续维护者（按第 8 节模板记录）。

---

## 2. 被测对象与模式矩阵

`scripts/launch.sh` 的六个模式，两个独立维度：谁跑 target/draft，draft step 是否融合。

| 模式 | target | draft | 融合 | 说明 |
| --- | --- | --- | --- | --- |
| `sglang_nospec` | SGLang | 无 | - | 纯 SGLang 基线（无 MTP） |
| `sglang_spec` | SGLang | SGLang NEXTN | - | **基线**（SGLang + MTP） |
| `mega_nospec` | MK | 无 | - | 仅 MK target |
| `mega_spec_sglang_draft` | MK | SGLang | - | MK target + 原生 draft |
| `mega_spec_no_fuse_draft` | MK | MK | 否 | 当前会拒绝 MK draft（MK-KI-002） |
| `mega_spec_fused_draft` | MK | MK | 是 | MK target + 融合 draft step |

代码路径：

- 安装：`model_runner.init_attention_backends` → `install_megakernels`；
- 路由：`integration/binding.target_route`，prefill 一律 HOST；
- draft：`integration/draft.py`，`decode_loop`（融合）或 native；
- 图：`integration/graph_backend.py`，capture/replay 走 Blade。

**关键门控**

- `target_route` 用 `greedy(batch)` 判断：**非 greedy 直接走 host**。测 MK 必须
  `temperature=0`、`top_k=1`，否则测到的是 host fallback。
- `window_fits` 限制 MK 的上下文长度（当前 128 页 = 16384），超过回落 host。
- `linear_config_failures` 要求 `tp=8`、page 128、fp8 KV、NEXTN/EAGLE topk=1、
  `draft_tokens=steps+1`。**它不检查 `max_running_requests`**（2026-12-02 复核，
  旧文档写的"要求 1、BS>1 不可用"已过期）。MK 按 batch shape 逐张建图，所以 BS>1
  也可以跑，前提是 `--max-running-requests` 和 `--cuda-graph-config` 的 bs 列表
  一起放开，否则 SGLang 会为 bs>1 走 eager（慢一个量级，且不是同一路径）。
  bs 列表要够密：并发随请求完成下降，batch 会落在 1..max 任意值，SGLang 补齐到下一个
  已录尺寸。默认用 `hybrid`（1..8 逐个 + 10/12/14/16），9 补到 10；2 的幂阶梯会补到
  16（+78%），只录 `{1,max}` 更差。`--graph-bs-mode dense` 可以做到逐尺寸精确。

---

## 3. 测试分层

按“先正确、再性能、再容量/质量”的顺序。L0–L2 是必过项，L3–L6 按改动类型选跑。

| 层 | 目标 | 方法 | 通过标准 | 典型耗时 |
| --- | --- | --- | --- | --- |
| L0 构建/导入 | wheel 可用 | 安装后 import、entry point、graph backend | 无异常 | 1 min |
| L1 启动冒烟 | 服务可用 | `serve.sh start` + `/health` + `chat` | 200 且能生成 | 6–8 min/mode |
| L2 数值等价 | 输出一致 | 25 prompt× 160 token greedy 差分 | exact 全一致、token 100%、logprob 0、accept 相同 | 1–3 min/mode |
| L3 性能 | 延迟/吞吐 | sweep + decode 点 | 见 5.2 阈值 | 7–9 min/mode |
| L4 spec 行为 | 接受长度 | 性能点的 accept / 逐请求 spec 指标 | 与基线偏差 ≤3%（MK 活跃区间） | 随 L3 |
| L5 质量（可选） | 答题正确率 | aiperf accuracy（默认 GSM8K 200）+ 逐题配对 | delta 在 CI 内且 p>0.05，或人工评审 | 8–10 min/mode |
| L6 长上下文/容量 | 能跑到目标长度 | 单请求 + HBM 采样 | 成功且峰值余量 ≥3 GiB | 1–2 min + 启动 |
| L7 稳定性（可选） | 不崩/不泄漏 | 3 次重启、重复请求、错误注入 | 无泄漏、无异常退出 | 30–60 min |

### 3.1 L0–L2

- **L0**：`python -c "import sgl_npu_mega; from sgl_npu_mega.integration.graph_backend import MegaGraphBackend"`；
  确认 `sglang.srt.plugins` 有 `npu_megakernel` 入口。
- **L1**：每个模式独立重启，记录启动耗时和 `KV Cache is allocated`。
- **L2**：`bench_accuracy.py`（greedy）+ `compare_accuracy.py`；基线固定
  `sglang_spec`。任一 token 不同、或 `max |Δlogprob| > 1e-6`、或 accept 不同即失败。
  当前精度 prompt 都在 4K 以内；>4096 的用例属于 L6，且受 MK-KI-001 阻塞。

### 3.2 L3–L4

- **L3**：`PERF_EXTRA_INPUTS="temperature:0 top_k:1"`，跑 `sweep` + `decode`；
  每个模式独立重启；比较 TTFT、ITL、单用户吞吐。
- **L4**：同一批性能点里的 `spec_decode_*`；MK 活跃区间要求 accept 与基线
  基本一致；host fallback 区间（>16K）只记录、不做结论。

### 3.3 L5–L7

- **L5**：`bench_quality.sh`，默认 GSM8K 200（0-shot，CoT）；reasoning 模型改用
  MMLU 时必须 `QUALITY_COT=1`，否则 non-CoT 会全部 unparsed。结果用
  `compare_quality.py` 做逐题配对和 sign-test。
- **L6**：按第 7 节容量表选长度；单请求 + `npu-smi` 采样；成功标准是请求返回、
  无 OOM、峰值剩余 ≥3 GiB。
- **L7**：只对稳定性敏感改动（调度、生命周期、缓存）做；连续 3 次启停，检查
  HBM 回落和日志无残留。

---

## 4. 工作负载设计

下表是总览，4.1–4.8 分别说明每一项“测什么、怎么测、怎么判”。

| 负载 | 层级 | 核心参数 | 单模式耗时 |
| --- | --- | --- | --- |
| 长度扫描 | L3 | ISL 1024…260096，OSL 1024，4 请求 | 7–9 min |
| decode 重点 | L3 | ISL 512 / OSL 1024，8 请求 | ~2.5 min |
| 数值等价 | L2 | 25 prompt× 160 token，greedy | 2–3 min |
| spec 行为 | L4 | 随 L3 的 accept 指标 | 随 L3 |
| 长上下文/容量 | L6 | 目标 ISL、单请求、HBM 采样 | 1–2 min + 启动 |
| AgentX / 代理 | L5 | 真实轨迹 / agentic-code / 代理 | 10–60 min |
| 模型质量 | L5 | GSM8K 200（默认） | 8–10 min |
| 稳定性 | L7 | 3 次重启/重复请求 | 30–60 min |

### 4.1 长度扫描（sweep，L3）

- **测什么**：TTFT、ITL、单用户吞吐随输入长度的变化；判断 prefill 是否受
  MK 影响、decode 在哪些长度进入 MK、哪里回落 host。
- **怎么测**：每个模式独立重启，`PERF_EXTRA_INPUTS="temperature:0 top_k:1"`，
  `PERF_SWEEP_ISL` 默认 `1024,4096,16384,32768,65536,131072,260096`（末点为 254K：
  单请求 ISL 必须小于 `context_length`，留出 OSL 与模板开销），
  OSL 1024，`SWEEP_REQUESTS=4` + 1 条 warmup；ISL=1024 额外跑一个 OSL=128 点。
- **判读**：TTFT ±5%；MK 活跃区间的 ITL 与基线比 ≤5% 回归；记录每个点的
  accept length 和实际路由（host/ MK）。
- **产物**：`perf/sweep_isl*/profile_export_aiperf.json`、
  `sweep_ttft_itl.png`。

### 4.2 decode 重点（L3）

- **测什么**：固定短 ISL、放大 OSL，突出 decode 路径（MK 的主要收益区）。
- **怎么测**：ISL 512 / OSL 1024，8 请求，greedy；与 sweep 同一服务实例。
- **判读**：ITL / tok/s/user；accept length 与基线偏差 ≤3%。
- **产物**：`perf/decode_isl512_osl1024/`。

### 4.3 数值等价回放（L2）

- **测什么**：MK 与基线在同一 prompt 上的输出是否逐 token 一致；这是精度门禁。
- **怎么测**：`bench_accuracy.py`，默认**标准集 25 条**
  （`ACC_PROMPTS=prompts/accuracy_prompts.jsonl`），
  `temperature=0, top_k=1`，160 token；`compare_accuracy.py` 以 `sglang_spec` 为基线。
- **覆盖面**（25 条）：Python/C++/JS/Rust/Go/SQL 代码、概率/组合/几何/数列、
  中英文解释与 review、JSON/工具调用、严格格式指令、重复模式、翻译与摘要。
- **为什么是 25 条**：8 条太少，覆盖不了代码/JSON/格式/重复等常见模式；
  25 条在 2–3 min 内覆盖这些类别，成本可接受。剩余缺口是长上下文和长 decode：
  25 条都是短 prompt（33–187 token）、160 token 生成，2K 以上的等价性由 L6 的
  跨边界用例覆盖（受 MK-KI-001 限制，目前只能测原生路径）。
- **判读**：exact 全部一致、token match 100%、`max |Δlogprob| ≤1e-6`、accept
  length 逐条相同。任一不过先查是否 >4096（MK-KI-001）或非 greedy。
- **耗时**：约 2–3 min/模式。
- **产物**：`<mode>/accuracy.json`、`accuracy/<mode>_vs_<base>.{md,json}`。

### 4.4 spec 接受行为（L4）

- **测什么**：draft 的提案质量是否因 MK 改变；接受长度/接受率是否和基线一致。
- **怎么测**：用 L3 的性能点（`return_spec_tokens_details: true`），或
  `bench_accuracy.py` 的逐请求 `spec_accept_length`；必须在 greedy 下对比。
- **判读**：MK 活跃区间 accept 偏差 ≤3%；host 区间只记录，不作为结论。
- **产物**：`spec_decode_*` 指标、`mk_dispatch.txt`。

### 4.5 长上下文与容量（L6）

- **测什么**：目标上下文（32K/64K/128K/256K）能否成功、峰值显存和池内余量。
- **怎么测**：按第 7 节选 `MEM`/`CONTEXT_LENGTH`；单请求（`input_ids` 或长
  prompt），`npu-smi` 2 s 采样；记录 `KV Cache is allocated`。
- **判读**：请求成功（finish=length/stop）、无 OOM、峰值剩余 ≥3 GiB；
  超过 4K 的 MK 数值结论受 MK-KI-001 限制，只能作为原生路径容量。
- **产物**：`logs/server.log`、HBM 采样、请求 wall time。

### 4.6 AgentX 真实轨迹与短上下文替代

- **真实 AgentX 的适用范围**：`semianalysis_cc_traces_weka_062126` 及
  no-subagents 变体的 ISL p50 约 **181k**、p90 约 526k，16K/128K 部署无法回放；
  `--max-context-length` 过滤后基本没有 trace 剩下。**只在 ≥256K 部署上跑真实回放。**
- **短上下文替代（推荐）**：

  1. **aiperf Agentic Code Generator**（首选）：生成多轮 coding-agent 轨迹，
     保留 KV 复用结构，长度可控。
     ```bash
     aiperf synthesize agentic-code \
       --config /usr/local/python3.12.15/lib/python3.12/site-packages/aiperf/dataset/agentic_code_gen/datasets/1k_sessions_200k_ctx/manifest.json \
       --max-isl 16000 --num-sessions 100 --output data/agentic_16k
     AGENTIC_DATASET=data/agentic_16k/*/dataset.jsonl \
       ./bench_perf.sh --mode <mode> --scenario agentic --out results/agentic
     # 或 ./run_suite.sh --scenarios agentic（需先 export AGENTIC_DATASET）
     ```
     产物是 Mooncake 格式 `dataset.jsonl`；`--max-isl` 可按 16K/128K 裁剪。
  2. **前缀合成**：`--prefix-prompt-length` / `--synthesis-prefix-len-multiplier`
     在任意 ISL 上构造 KV-cache 压力，不依赖长轨迹。
  3. **`gen_agentic_dataset.py`**：轻量多轮代理（长 prefill、短 decode、think time），
     当前上限 15.5K，可放宽到 128K 作为兜底。
  4. **其他公开 trace**：BurstGPT / Bailian（短对话）、Mooncake（混合长度）；
     不是 coding-agent 形状，只作参考，不与 AgentX 数值混比。
- **判读**：TTFT/ITL/请求吞吐、context overflow；与合成点分开报告。
- **耗时**：agentic-code 100 会话约 5–15 min；真实 AgentX 10–60 min。

### 4.7 模型质量（L5）

**测什么**：MK 与基线的答题正确率是否有统计显著差异。推理类模型（GLM-5.3）
默认带 thinking，MMLU non-CoT 只有 5 token 预算且遇换行即停，会全部 unparsed，
所以默认用 GSM8K，而不是 MMLU。

| 数据集 | 题量 | 格式 | 单题成本 | 95% CI（n） | 建议 |
| --- | --- | --- | --- | --- | --- |
| GSM8K | 1,319 | 0-shot，CoT 256 token | 中 | ±5.5pp @200 | **默认**，子集 200 |
| MATH-500 | 500 | CoT | 高 | ±4pp @200 | 标准档，子集 100 |
| MMLU | 14,042 | 5-shot 选项字母 | 低（5 token） | ±2.5pp @1k | 需 CoT，子集 3 学科 |
| MMLU-Pro | 12,032 | CoT | 高 | ±3pp @200 | 可选 |
| GPQA-Diamond | 198 | CoT | 高 | ±7pp @200 | 可选 |
| AIME24/25 | 30 | CoT 长 | 很高 | ±9–14pp | 仅大版本 |
| HellaSwag | 10,070 | 10-shot 选项 | 低 | ±3pp @500 | 可选 |

默认分成三档：

- **Q1 快速（默认）**：GSM8K 200，0-shot，约 8–10 min/模式；
  `QUALITY_MAX_PROBLEMS=200`。判读：`delta` 落在 95% CI 内且 sign-test `p>0.05`。
- **Q2 标准**：GSM8K 200 + MATH-500 100 + MMLU 3 学科 150（`QUALITY_COT=1`），
  约 30–40 min/模式。
- **Q3 全量**：MMLU 全量 + GSM8K 1319 + MATH-500 500 + GPQA 198 + AIME 30，
  数小时，只在发版/大改时跑。

命令：

```bash
# 默认 GSM8K 200
./bench_quality.sh --mode <mode> --out results/q
# MMLU 子集（reasoning 模型必须开 CoT）
QUALITY_BENCHMARK=mmlu QUALITY_TASKS=anatomy,formal_logic QUALITY_N_SHOTS=5 QUALITY_COT=1 QUALITY_MAX_PROBLEMS=150   ./bench_quality.sh --mode <mode> --out results/q
./compare_quality.py --baseline results/q_base/accuracy_export.jsonl   --candidate results/q_cand/accuracy_export.jsonl
```

注意：配对比较用 `conversation_id`，必须用同一 `--random-seed`；n=200 时
±5.5pp 以内都算噪声，不要据此判断小回退。

### 4.8 稳定性（L7）

- **测什么**：多次启停、重复请求、异常退出后 HBM 是否回落、图缓存是否泄漏。
- **怎么测**：同一模式连续 3 次 `serve.sh start/stop`；每次记录启动耗时、
  `/health`、HBM；可选 `SGLANG_ASCEND_AUDIT_DIR` 或错误注入。
- **判读**：无残留 scheduler、HBM 回落到基线、日志无未处理异常。
- **产物**：`logs/server.log`、`npu-smi` 快照。

## 5. 指标与判读

### 5.1 指标定义

| 指标 | 含义 | 来源 |
| --- | --- | --- |
| TTFT | 首 token 延迟（含排队/prefill） | aiperf |
| ITL | 相邻 token 间隔（decode） | aiperf |
| tok/s/user | 单用户输出吞吐 | aiperf |
| request latency | 端到端 | aiperf |
| accept length | 每 verify 步接受 token 数 | `spec_decode_*` |
| accept rate | 接受草稿 / 提出草稿 | 同上 |
| exact / token match | 与基线的逐 token 一致性 | `compare_accuracy.py` |
| logprob delta | 共同前缀上的 \|Δlogprob\| | 同上 |
| quality accuracy | 答题正确率 | aiperf accuracy |

### 5.2 判读阈值

| 检查 | 通过标准 | 说明 |
| --- | --- | --- |
| L2 exact match | 8/8 | 任一不同先查是否 >4096 或非 greedy |
| L2 token match | 100% | 99% 也视为失败，先定位 |
| L2 logprob delta | ≤1e-6（实测 0） | 同模式重复应为 0 |
| L2 accept length | 逐条相同 | 在 MK 正常工作区间 |
| L3 ITL 回归 | MK 活跃区间 ≤5% | 与 `sglang_spec` 比；host fallback 单独看 |
| L3 TTFT | ±5% | prefill 不受 MK 影响 |
| L4 accept 偏差 | ≤3% | MK 活跃区间；host 区间仅记录 |
| L5 quality | delta 在 95% CI 内且 p>0.05 | 否则人工评审 |
| L6 容量 | 请求成功、峰值余量 ≥3 GiB | 记录 KV 池与 npu-smi |

必须同时看 `error_request_count`、`<mode>/FAILED`、`mk_dispatch.txt`；
mega 模式没有 `Ascend MK dispatch` 就说明回落到 host，结果不能算 MK。

### 5.3 混杂因素

首次 capture/JIT、权重加载、服务重启、频率/温度、TP 投票、host fallback、
采样温度、radix cache。处理方式：每模式重启、warmup、固定顺序、greedy、
记录 `MEM/CONTEXT_LENGTH`，并在报告里写明哪些点实际走了 host。

---

## 6. 执行流程

### 6.1 前置检查

- 8 卡空闲（`npu-smi` HBM ≈ 4.8 GB 残留）、18333 端口空闲、无残留 scheduler；
- wheel 已按当前分支构建并安装；
- `MODEL`、`PYTHON`、`CANN_ENV` 正确；
- 需要 agentx/quality 时设置 `HF_ENDPOINT=https://hf-mirror.com`。

### 6.2 按改动类型选测试

| 改动类型 | 必跑 | 建议 |
| --- | --- | --- |
| operator / attention / draft | L1 L2 L3 L4 | 触及长上下文时加 L6 |
| 调度 / 投票 / 生命周期 | L1 L3 L4 | L7 |
| 打包 / entry point | L0 L1 L2 | - |
| 模型 / 权重 / 量化 | L1 L2 L5 | L3 |
| 长上下文 / KV | L1 L6 L2（短） | L3 `long` |

### 6.3 模式策略与推荐矩阵

**默认只全测两个核心模式**：`sglang_spec` + `mega_spec_fused_draft`
（`CORE_MODES`）。其他模式默认只做快速子集：1 个 short 性能点 + 数值等价。

| 调用方式 | 行为 |
| --- | --- |
| 不传 `--modes` | 只跑 `CORE_MODES`，按所选 `tests/scenarios` 全量 |
| `--modes <非核心模式>` | 该模式默认 quick（short perf + accuracy）；加 `--full` 强制全量 |
| `--modes all` | 六个模式全部全量（“all 即全测”） |
| `--full` | 对所有列出的模式强制全量 |

推荐矩阵：

- **快速（约 25 min）**：`CORE_MODES`，`--tests perf,accuracy --scenarios short`。
- **标准（约 45–50 min）**：`CORE_MODES`，默认 `sweep,decode`，L1–L4。
- **其他模式快速过**：`--modes mega_spec_sglang_draft,mega_spec_no_fuse_draft`
  （自动 quick，约 12 min/模式）。
- **全量（约 2 h 10 min–2 h 30 min）**：`--modes all --scenarios sweep,decode`，
  含 L2；L5 每模式另加 8–12 min。
- **容量**：单个核心模式 + 第 7 节的 `MEM/CONTEXT_LENGTH`，只做 L6，约 10 min。

### 6.4 运行与收尾

```bash
cd <repo>/benchmark/agentx
export PERF_EXTRA_INPUTS="temperature:0 top_k:1"

./run_suite.sh --modes sglang_spec,mega_spec_fused_draft \
    --tests perf,accuracy --scenarios sweep,decode \
    --baseline-mode sglang_spec --run-dir results/<date>_<topic>
```

跑完自动生成 `report.md`、`summary.csv`、`sweep_ttft_itl.png`；按第 8 节模板
补一份可读报告。停止服务并确认 `/health` 失败、`npu-smi` 回落。

---

## 7. 环境与容量参考

### 7.1 容量表的 NPU / TP 配置（实测锚点）

容量表**只依赖模型结构、硬件、TP 和量化配置，与软件版本无关**。

| 配置项 | 值 |
| --- | --- |
| NPU | Ascend950DT（A5），8 张，每卡 **96 GiB HBM**（98,304 MB） |
| TP / PP | `--device npu --tp-size 8 --pp-size 1`；每个 TP rank 存一份完整 KV |
| 模型 | GLM-5.3 W4A8C8，78 层，`kv_lora_rank=512`、`qk_rope=64`、indexer 128 |
| 量化 | `--quantization modelslim`（W4A8），`--kv-cache-dtype fp8_e4m3` |
| 注意力后端 | `--attention-backend ascend` |
| 页与分块 | `--page-size 128`、`--chunked-prefill-size 8192` |
| 上下文 | `--context-length 262144`（256K） |
| 并发 | `--max-running-requests 1`（MK 门控强制） |
| 投机 | NEXTN，steps=7，draft tokens=8，eagle topk=1 |
| 其他 | `--disable-radix-cache`、`--cuda-graph-config {"decode":{"backend":"full","bs":[1]}}` |
| 权重（每卡） | 50.95 GiB |
| KV 池（MEM=0.75） | **316,800 tokens / 15.92 GiB**，**53,997 B/token** |
| 空闲显存（0.75） | 82.6 GiB 已用 / 13.4 GiB 空闲；256K 峰值剩 10.6 GiB |

约束：改 TP 只改权重分片，不改每 token KV；改 page size、KV dtype 或模型结构
都要按 7.2 重算。

### 7.2 计算公式与 fraction 参考

- `pool_tokens(mem) ≈ (mem × 96 − 50.95 − 5.13) GiB ÷ 53,997 B`，锚点 0.75 →
  316,800 tokens；5.13 GiB 是 mem-fraction 预算里权重与 KV 之外的部分。
- 最大上下文：`floor((pool_tokens − Batchsize × (MTP + 1)) / Batchsize)`。
- 所需 fraction：`fraction = (50.95 + 5.13 + Batchsize × (L + MTP + 1) × 53997 / 2^30) / 96`。
- HBM 估算用实测锚点 82.6 GiB（0.75、316,800 tokens）加池变化量。

| MEM | KV tokens | KV GiB | Used / Free (GiB) | Batchsize=1 最大上下文（MTP=7） |
| --- | --- | --- | --- | --- |
| 0.70 | 221,351 | 11.13 | 77.8 / 18.2 | 221,343 |
| 0.75 | 316,800 | 15.93 | 82.6 / 13.4 | 316,792 |
| 0.80 | 412,249 | 20.73 | 87.4 / 8.6 | 412,241 |
| 0.85 | 507,698 | 25.53 | 92.2 / 3.8 | 507,690 |

### 7.3 容量表

单元格 = `0.80 可测上下文 / 0.80 剩余显存 / 0.75 可测上下文 / 0.75 剩余显存`。

| Batchsize | MTP=3 | MTP=4 | MTP=5 | MTP=6 | MTP=7 |
| --- | --- | --- | --- | --- | --- |
| 1 | 412245 / 8.6 / 316796 / 13.4 | 412244 / 8.6 / 316795 / 13.4 | 412243 / 8.6 / 316794 / 13.4 | 412242 / 8.6 / 316793 / 13.4 | 412241 / 8.6 / 316792 / 13.4 |
| 2 | 206120 / 8.6 / 158396 / 13.4 | 206119 / 8.6 / 158395 / 13.4 | 206118 / 8.6 / 158394 / 13.4 | 206117 / 8.6 / 158393 / 13.4 | 206116 / 8.6 / 158392 / 13.4 |
| 3 | 137412 / 8.6 / 105596 / 13.4 | 137411 / 8.6 / 105595 / 13.4 | 137410 / 8.6 / 105594 / 13.4 | 137409 / 8.6 / 105593 / 13.4 | 137408 / 8.6 / 105592 / 13.4 |
| 4 | 103058 / 8.6 / 79196 / 13.4 | 103057 / 8.6 / 79195 / 13.4 | 103056 / 8.6 / 79194 / 13.4 | 103055 / 8.6 / 79193 / 13.4 | 103054 / 8.6 / 79192 / 13.4 |
| 5 | 82445 / 8.6 / 63356 / 13.4 | 82444 / 8.6 / 63355 / 13.4 | 82443 / 8.6 / 63354 / 13.4 | 82442 / 8.6 / 63353 / 13.4 | 82441 / 8.6 / 63352 / 13.4 |
| 6 | 68704 / 8.6 / 52796 / 13.4 | 68703 / 8.6 / 52795 / 13.4 | 68702 / 8.6 / 52794 / 13.4 | 68701 / 8.6 / 52793 / 13.4 | 68700 / 8.6 / 52792 / 13.4 |
| 7 | 58888 / 8.6 / 45253 / 13.4 | 58887 / 8.6 / 45252 / 13.4 | 58886 / 8.6 / 45251 / 13.4 | 58885 / 8.6 / 45250 / 13.4 | 58884 / 8.6 / 45249 / 13.4 |
| 8 | 51527 / 8.6 / 39596 / 13.4 | 51526 / 8.6 / 39595 / 13.4 | 51525 / 8.6 / 39594 / 13.4 | 51524 / 8.6 / 39593 / 13.4 | 51523 / 8.6 / 39592 / 13.4 |
| 9 | 45801 / 8.6 / 35196 / 13.4 | 45800 / 8.6 / 35195 / 13.4 | 45799 / 8.6 / 35194 / 13.4 | 45798 / 8.6 / 35193 / 13.4 | 45797 / 8.6 / 35192 / 13.4 |
| 10 | 41220 / 8.6 / 31676 / 13.4 | 41219 / 8.6 / 31675 / 13.4 | 41218 / 8.6 / 31674 / 13.4 | 41217 / 8.6 / 31673 / 13.4 | 41216 / 8.6 / 31672 / 13.4 |
| 11 | 37473 / 8.6 / 28796 / 13.4 | 37472 / 8.6 / 28795 / 13.4 | 37471 / 8.6 / 28794 / 13.4 | 37470 / 8.6 / 28793 / 13.4 | 37469 / 8.6 / 28792 / 13.4 |
| 12 | 34350 / 8.6 / 26396 / 13.4 | 34349 / 8.6 / 26395 / 13.4 | 34348 / 8.6 / 26394 / 13.4 | 34347 / 8.6 / 26393 / 13.4 | 34346 / 8.6 / 26392 / 13.4 |
| 13 | 31707 / 8.6 / 24365 / 13.4 | 31706 / 8.6 / 24364 / 13.4 | 31705 / 8.6 / 24363 / 13.4 | 31704 / 8.6 / 24362 / 13.4 | 31703 / 8.6 / 24361 / 13.4 |
| 14 | 29442 / 8.6 / 22624 / 13.4 | 29441 / 8.6 / 22623 / 13.4 | 29440 / 8.6 / 22622 / 13.4 | 29439 / 8.6 / 22621 / 13.4 | 29438 / 8.6 / 22620 / 13.4 |
| 15 | 27479 / 8.6 / 21116 / 13.4 | 27478 / 8.6 / 21115 / 13.4 | 27477 / 8.6 / 21114 / 13.4 | 27476 / 8.6 / 21113 / 13.4 | 27475 / 8.6 / 21112 / 13.4 |
| 16 | 25761 / 8.6 / 19796 / 13.4 | 25760 / 8.6 / 19795 / 13.4 | 25759 / 8.6 / 19794 / 13.4 | 25758 / 8.6 / 19793 / 13.4 | 25757 / 8.6 / 19792 / 13.4 |

- 表按“所有并发请求都满长”的悲观口径；混合长度时单请求可以更长。
- Batchsize>1 需要同时放开 `MAX_RUNNING_REQUESTS` 与 `CUDA_GRAPH_BS`；>16K 已不限
  （页表跟随上下文）；>4096 的 MK 正确性问题
  （MK-KI-001）未修前，本表是 SGLang 原生路径容量。

### 7.4 对应的实际测试上下文长度与 fraction

单元格 = `测试上下文长度 / 所需 mem-fraction`，长度按 2 的幂向下取整，fraction
向上取到 0.01。

| Batchsize | MTP=3 | MTP=4 | MTP=5 | MTP=6 | MTP=7 |
| --- | --- | --- | --- | --- | --- |
| 1 | 262,144 / 0.73 | 262,144 / 0.73 | 262,144 / 0.73 | 262,144 / 0.73 | 262,144 / 0.73 |
| 2 | 131,072 / 0.73 | 131,072 / 0.73 | 131,072 / 0.73 | 131,072 / 0.73 | 131,072 / 0.73 |
| 3 | 131,072 / 0.80 | 131,072 / 0.80 | 131,072 / 0.80 | 131,072 / 0.80 | 131,072 / 0.80 |
| 4 | 65,536 / 0.73 | 65,536 / 0.73 | 65,536 / 0.73 | 65,536 / 0.73 | 65,536 / 0.73 |
| 5 | 65,536 / 0.76 | 65,536 / 0.76 | 65,536 / 0.76 | 65,536 / 0.76 | 65,536 / 0.76 |
| 6 | 65,536 / 0.80 | 65,536 / 0.80 | 65,536 / 0.80 | 65,536 / 0.80 | 65,536 / 0.80 |
| 7 | 32,768 / 0.71 | 32,768 / 0.71 | 32,768 / 0.71 | 32,768 / 0.71 | 32,768 / 0.71 |
| 8 | 32,768 / 0.73 | 32,768 / 0.73 | 32,768 / 0.73 | 32,768 / 0.73 | 32,768 / 0.73 |
| 9 | 32,768 / 0.74 | 32,768 / 0.74 | 32,768 / 0.74 | 32,768 / 0.74 | 32,768 / 0.74 |
| 10 | 32,768 / 0.76 | 32,768 / 0.76 | 32,768 / 0.76 | 32,768 / 0.76 | 32,768 / 0.76 |
| 11 | 32,768 / 0.78 | 32,768 / 0.78 | 32,768 / 0.78 | 32,768 / 0.78 | 32,768 / 0.78 |
| 12 | 32,768 / 0.80 | 32,768 / 0.80 | 32,768 / 0.80 | 32,768 / 0.80 | 32,768 / 0.80 |
| 13 | 16,384 / 0.70 | 16,384 / 0.70 | 16,384 / 0.70 | 16,384 / 0.70 | 16,384 / 0.70 |
| 14 | 16,384 / 0.71 | 16,384 / 0.71 | 16,384 / 0.71 | 16,384 / 0.71 | 16,384 / 0.71 |
| 15 | 16,384 / 0.72 | 16,384 / 0.72 | 16,384 / 0.72 | 16,384 / 0.72 | 16,384 / 0.72 |
| 16 | 16,384 / 0.73 | 16,384 / 0.73 | 16,384 / 0.73 | 16,384 / 0.73 | 16,384 / 0.73 |

例：Batchsize=1、MTP=7 → 测 262,144，`MEM=0.73`；Batchsize=3、MTP=7 →
测 131,072，需要 `MEM=0.80`。fraction 是最小值，留余量时用 0.75/0.80。

---

## 8. 结果记录与报告模板

每次测试建一个目录 `results/<date>_<topic>/`，并复制模板：

- 单次运行/单个模式的记录：`templates/TEST-RECORD.md`
- 多模式对比报告：`templates/TEST-REPORT.md`

模板要求填写：run id、日期、执行人、分支/提交、环境（NPU/TP/MEM/CONTEXT_LENGTH/
steps/模型）、模式、负载、判读结论、产物路径、已知问题豁免。
产物目录约定见 `RUNBOOK.md`。

报告命名：`reports/<date>-<topic>.md`；容量类结论进本文第 7 节，不另起日期文档。

---

## 9. 准入门禁

| 场景 | 必须通过 |
| --- | --- |
| operator / attention / draft 改动 | L0 L1 L2（exact 8/8）L3（活跃区间 ITL ≤5%）L4（accept ≤3% 偏差） |
| 调度 / 投票 / 生命周期 | L0 L1 L3 L4；L7 建议 |
| 打包 / entry point | L0 L1 L2 |
| 模型 / 权重 / 量化 | L1 L2 L5 |
| 长上下文 / KV | L1 L6（成功且余量 ≥3 GiB）+ L2（短） |

已知问题豁免：MK-KI-001 未修前，>4096 的 MK 数值/性能结论标注“host fallback
或已知问题”，不能作为通过依据；MK-KI-002 的 `no_fuse` 与
`mega_spec_sglang_draft` 视为同一组。

---

## 10. 已知问题与风险

- MK-KI-001：MK target verify 在 >4096 token 时输出错误（OPEN）；
- MK-KI-002：`mega_spec_no_fuse_draft` 实际拒绝 MK draft，等同
  `mega_spec_sglang_draft`（OPEN）；
- MK-KI-003：每步 TP 投票开销（已修复，默认 `replicated`，PD 强制 `always`）。

详见 `../docs/known_issues.md`。测试报告必须写明本次是否触及这些区间。

---

## 11. 附录

### 11.1 AgentX / AIPerf 背景

- `agentx-harness` 是 aiperf 的封装：包内带一份 aiperf fork，`agentx profile`
  在未指定 `--scenario/--config` 时自动加 `--scenario agentx`；`aiperf profile`
  不锁场景。两者产物相同（`profile_export_aiperf.json/csv`）。
- AIPerf 的负载模型：数据源（合成 ISL/OSL、public dataset、trace 回放）、
  并发或 request-rate、streaming（TTFT/ITL 必需）、server metrics、逐请求 spec。
- AgentX 场景锁定：streaming、`ignore_eos`、禁止截断、AGENTIC_REPLAY 计时、
  最短 900 s/默认 3600 s、轨迹 25%–75% 切入、首轮 prefix cache bust、
  服务端 token 计数、关闭 GPU telemetry。
- 语料规模：393 条会话、56,798 轮、约 216 亿输入 token；ISL p50 约 181k
  （no-subagents 变体），1M 上限。**只有 ≥256K 部署能跑真实回放**；16K/128K
  用 4.6 的 agentic-code 生成器替代。
- AgentX 适合回答“真实长上下文负载下值不值”；单步 decode 的差异仍要看
  合成负载（4.1/4.2）。

### 11.2 命令与产物

- 命令与排障：`RUNBOOK.md`
- 环境/配置/快速开始：`README.md`
- 历史报告：`reports/`
- 记录与报告模板：`templates/`

### 11.3 术语

TTFT、ITL、accept length、host fallback、MK 活跃区间、greedy 门控。
