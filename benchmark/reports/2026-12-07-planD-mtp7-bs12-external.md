# PlanD MTP=7、BS=1/2 对外性能与 quality 对比

- 日期：2026-12-07
- 性能运行目录：`benchmark/results/20261207_014910_planD_mtp7_bs12_external/`
- Quality（4-shot）运行目录：`benchmark/results/20261207_092932_planD_mtp7_bs12_4shot/`
- 配置（历史）：`benchmark/configs/runs/planD_mtp7_bs12.yml`；该文件后续多次重命名并扩大范围，当前拆分为 `sglang_perf_mtp5.yml` 和 `mega_perf_mtp5.yml`；本报告仍是旧 BS=1/2、MTP=7 范围
- 状态：`ok`（26 个 perf 点、4 个 4-shot quality 点全部成功）

## 1. 测试设置

| 项目 | 值 |
| --- | --- |
| 硬件 | 8 × Ascend950DT，TP8 |
| 模型 | GLM-5.3 W4A8C8（ModelSlim） |
| 投机 | MTP steps=7，draft tokens=8，EAGLE top-1 |
| 模式 | `sglang_spec`（基线）、`mega_spec_fused_draft`（MK） |
| BS=1 | ctx 262144，mem 0.75，max-running-requests 1，graph bs [1] |
| BS=2 | ctx 131072，mem 0.80，max-running-requests 2，graph bs [1,2] |
| 性能工具 | AISBench `3.1.20261125`，`-m perf`，OpenAI Chat |
| 性能负载 | token-id 合成数据，4 请求，warmup 2，OSL 1024，greedy（temperature 0 / top_k 1） |
| Quality | AISBench `-m all`，GSM8K 4-shot CoT（AISBench 默认），100 题，max_out_len 1024，greedy |
| 报告 scope | `npu_external` |

接收长度由外部 `SGLangAPIChat` 从 `sglext.spec_tokens_details` 采集，按
`Σ completion_tokens / Σ spec_verify_ct` 和
`Σ correct_drafts / Σ proposed_drafts` 聚合，没有使用 AISBench 的 `--spec-decode`。

## 2. 性能结果

### BS=1，ctx=262144

| ISL | 基线 TPOT ms | MK TPOT ms | TPOT 加速 | 基线 out tok/s | MK out tok/s | 吞吐加速 | accept len 基线 → MK |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 9.8 | 7.2 | 1.36× | 99.2 | 133.5 | 1.35× | 3.32 → 3.62 |
| 4096 | 8.7 | 7.9 | 1.10× | 110.2 | 120.6 | 1.09× | 3.72 → 3.32 |
| 16384 | 9.4 | 6.8 | 1.38× | 90.4 | 117.9 | 1.30× | 3.45 → 3.89 |
| 32768 | 9.3 | 7.5 | 1.24× | 81.2 | 94.6 | 1.17× | 3.55 → 3.57 |
| 65536 | 8.1 | 7.8 | 1.04× | 72.0 | 73.7 | 1.02× | 4.24 → 3.60 |
| 131072 | 8.7 | 8.9 | 0.98× | 49.1 | 48.7 | 0.99× | 4.22 → 3.41 |
| 245760 | 10.8 | 9.7 | 1.11× | 30.0 | 30.7 | 1.03× | 3.79 → 3.53 |

TPOT 加速区间 0.98–1.38×，中位数 1.11×；吞吐加速区间 0.99–1.35×，中位数 1.09×。
131072 是唯一略低于基线的点（-2% TPOT），与 MK 活跃区间的预期边界一致。

### BS=2，ctx=131072

| ISL | 基线 TPOT ms | MK TPOT ms | TPOT 加速 | 基线 out tok/s | MK out tok/s | 吞吐加速 | accept len 基线 → MK |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 10.6 | 8.7 | 1.22× | 172.0 | 199.0 | 1.16× | 3.43 → 3.39 |
| 4096 | 9.6 | 8.0 | 1.20× | 185.3 | 220.9 | 1.19× | 3.80 → 3.70 |
| 16384 | 11.4 | 8.5 | 1.34× | 129.1 | 168.7 | 1.31× | 3.36 → 3.78 |
| 32768 | 12.1 | 10.9 | 1.11× | 122.7 | 127.0 | 1.04× | 3.60 → 3.28 |
| 65536 | 13.7 | 10.7 | 1.28× | 93.7 | 98.6 | 1.05× | 3.88 → 3.68 |
| 122880 | 17.2 | 16.5 | 1.04× | 64.0 | 63.3 | 0.99× | 4.26 → 3.85 |

TPOT 加速区间 1.04–1.34×，中位数 1.21×；吞吐加速区间 0.99–1.31×，中位数 1.11×。
最长点 122880 的吞吐与基线基本持平。

### 观察

1. MK 的收益主要来自 decode：TPOT 在 13 个点中 12 个优于基线，最大 1.38×。
2. 长上下文收益收窄：BS=1 的 131072 出现 -2%，BS=2 的 122880 只有 1.04×。这与 MK 的 `active_max_isl=16384` 设计边界一致，长 prefill/attention 仍主要走 SGLang 路径。
3. 接收长度不是 TPOT 的唯一解释：65536/131072 的 MK accept length 低于基线，但 TPOT 仍接近或更好，说明 MK 的收益来自算子/dispatch 路径，而不是单纯更高的草稿接受率。
4. BS=2 的 TTFT 在 65536 点比基线高 22%，其余点差异在 -5.7%…+2.1%。该点重复运行前不宜当作稳定回归。

## 3. Quality 结果

| 模式 | BS | ctx | accuracy | correct/total | unparsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sglang_spec` | 1 | 262144 | 99.0% | 99/100 | 0 |
| `mega_spec_fused_draft` | 1 | 262144 | 99.0% | 99/100 | 0 |
| `sglang_spec` | 2 | 131072 | 99.0% | 99/100 | 0 |
| `mega_spec_fused_draft` | 2 | 131072 | 99.0% | 99/100 | 0 |

逐题配对：两组比较均为 100/100 完全一致，wins=0、losses=0，McNemar 无定义（无 discordant pair）。
在固定数据、prompt、greedy 和解码参数下，MK 没有改变 GSM8K 的答题结果。

本表使用 AISBench 默认的 4-shot。作为对照，0-shot 也跑了同一批 100 题，四种组合同样都是
99/100；也就是说，换 4-shot 没有改变结论，当前数据上两者没有差异。

### 完整 GSM8K（1319 题，4-shot）

为与外部数据对齐，MK 另外跑了一次 GSM8K test 全量 **1319 题**（AISBench 4-shot，greedy）：

| 模式 | correct/total | accuracy | unparsed |
| --- | ---: | ---: | ---: |
| `mega_spec_fused_draft` | **1283 / 1319** | **97.27%** | 0 |

完整结果和错题列表见 `2026-12-07-quality-full-mk-gsm8k.md`。全量 97.27% 是与别人数据
对比时应使用的口径；前 100 题的 99% 只代表前缀子集。

关于 few-shot：AISBench 自带的 GSM8K 配置只有 0-shot 和 4-shot，**没有 5-shot**；
`gsm8k_gen` 默认解析到 4-shot CoT。本报告已按 AISBench 默认切换到
`configs/aisbench/quality_gsm8k_4shot.py`。`quality_gsm8k.py`（0-shot）只保留给需要
对齐历史 aiperf `QUALITY_N_SHOTS=0` 的场景；5-shot 需要自定义配置，AISBench 不提供。

### 为什么和历史 aiperf 的 82/80 不一致

历史 `accuracy_results.csv` 显示 aiperf 为 82/100（MK 80/100），但 `accuracy_export.jsonl`
里 **100 条全部 `unparsed=True`**：模型输出没有 `####` 标记，aiperf 退化为“取文本中最后一个数字”，
而这个数字经常来自最终答案之后的复述或中间步骤。

同一批 aiperf 输出用“取 `</think>` 之前最后一个数字”重新评分：

| 模式 | aiperf 原始 passed | 重新评分（`</think>` 前） | AISBench |
| --- | ---: | ---: | ---: |
| `sglang_spec` | 82 | 95 | 99 |
| `mega_spec_fused_draft` | 80 | 93 | 99 |

典型例子：

- id 2：gold `70000`；aiperf 取到 `130`（来自 “200,000 − 130,000 = 70,000” 之前的 130,000），
  模型实际最后写的是 `$70,000`。
- id 5：gold `64`；aiperf 取到 `8`（来自中间步骤 “8 × $3”），模型最后写的是 `$64`。
- id 36：gold `75`；aiperf 取到 `30`（来自 “30 days”），模型最后写的是 `$75.00`。

因此 82/80 是提取器问题，不是模型真实水平；重评后的 95/93 与“90+、最高 96”的印象一致。
AISBench 的 prompt 明确要求最后一行是 `answer:$ANSWER`，模型输出几乎都以该字段结束，
严格只取 `answer:` 字段也是 **99/100**，与 AISBench 自带 evaluator 的 99.0 一致。
唯一错题是 id 12：官方答案 13，模型答 12；这是 GSM8K 中典型的“第 12 年回本、第 13 年开始赚钱”
歧义题。

AISBench 的 99 与重评后的 95 仍有 4 题差异，来自 prompt/输出格式不同，而不是评分放宽；
两套数字不能直接混比。

## 4. 本次修复

### 4.1 MK 权重加载失败

首次 MK 启动在 `Glm52MegaModel` 权重校验阶段失败：

```text
RuntimeError: SGLang ModelSlim-processed weights are not compatible with
Glm52MegaModel after adaptation: missing=156, shape_mismatch=0, dtype_mismatch=0
```

缺失项是每层 `q_a_proj.weight_scale` 和 `kv_a_proj_with_mqa.weight_scale`，共
78 层 × 2 = 156 个。根因是 SGLang 把两者融合为
`fused_qkv_a_proj_with_mqa.weight_scale_inv`，而
`expand_sglang_fused_qkv_a_weights` 只处理 `weight_scale`，跳过了
`weight_scale_inv`；后续 `normalize_scale_inv_names` 只能重命名已存在的 q/kv
键，无法补出缺失的拆分。

修复：

- `sgl_npu_mega/models/glm52/glm5_2_weights.py`：拆分时同时接受
  `weight_scale` 和 `weight_scale_inv`，用 `weight_scale` 做 target 校验，
  原后缀写回后由现有 normalize 统一改名；
- `tests/unit/test_glm52_weights.py`：新增 fused `weight_scale_inv` 拆分用例。

修复后 MK 在 BS=1（256K）和 BS=2（128K）均可启动并完成全部点。

### 4.2 AISBench 适配问题

- AISBench 的 token-id 合成数据会 decode 成字符串再由服务端重新编码，实测 ISL
  比请求值高约 4%。因此 256K 档最后一点从 260096 调整为 245760，128K 档从
  129024 调整为 122880；否则请求会被服务端以超长拒绝。
- AISBench `-m all` 在子任务失败时仍可能返回 0。quality evaluator 现在以
  `results/<model>/<dataset>.json` 和 `predictions/<model>/<dataset>.jsonl`
  是否存在作为成功条件，缺失即标为 `missing_result`。
- AISBench 结果 JSON 只有 accuracy，不保存逐题 `details`。逐题配对改为读取
  `predictions/*.jsonl`，复用 AISBench 的 `gsm8k_postprocess` /
  `gsm8k_dataset_postprocess` / `Gsm8kEvaluator` 计算 `passed`。

## 5. 为什么两边的 accept length 不一致

这次 AISBench 的 accept length **不是同一批 prompt 的对照**，主要原因有两层。

### 5.1 本次运行两边的 prompt 本来就不同

AISBench 内置的 token-id 合成数据集用 `torch.randint` 生成随机 token id，配置里没有
seed 入口；`--generation-kwargs` 里的 `seed` 只影响采样，不影响数据集生成。本报告的数据
生成于 seed 修复之前，因此同一个“ISL=1024、BS=1”的点，两边实际输入文本不同：

| 模式 | 每请求 input_tokens | prompt SHA1 前缀 |
| --- | --- | --- |
| `sglang_spec` | 1091 / 1072 / 1078 / 1080 | `a8b48eeb50c2` |
| `mega_spec_fused_draft` | 1077 / 1063 / 1077 / 1074 | `f77709f15c7a` |

输入 token 数和文本都不同，`accept_length = completion_tokens / verify_ct` 自然不同。
这不是 MK 与 SGLang 的差异，首先是比较对象不一致。

**已修复**：本仓新增 `benchlib/loadgen/ais_bench_dataset.SeededSyntheticDataset`，
在生成前用 `torch/numpy/random` 统一 seed；`loadgen.ais_bench.seed`（默认 42）通过
`BENCH_SYNTHETIC_SEED` 传给 AISBench。之后同一 run 的同一个 ISL 会得到同一批 prompt。
AISBench 本身支持固定自定义数据集，也支持 mooncake_trace 的 `random_seed`，但内置
synthetic token-id 没有 seed 参数，所以这里用外部子类实现，不修改 AISBench。

### 5.2 即使固定 prompt，accept length 也不是严格不变量

历史 aiperf 运行使用了 `--random-seed 42`，两边 prompt 固定，accept length 仍然不同：

| ISL（BS=1，aiperf，固定 seed） | `sglang_spec` | `mega_spec_fused_draft` |
| ---: | ---: | ---: |
| 1024 | 3.09 | 2.88 |
| 16384 | 3.39 | 3.37 |
| 65536 | 3.87 | 3.15 |

原因是 accept length 是逐 token 的接受/拒绝统计：

- `sglang_spec` 的目标模型和 draft 都走 SGLang kernel，draft 是 host EAGLE stepwise；
- `mega_spec_fused_draft` 的目标和 draft 都走 MK，7 个 draft step 融合成一张图；
- 两套 kernel 的 MXFP8/MoE 归约顺序、融合方式和数值结果不同，greedy 下也可能翻转 token；
- 一次 flip 会改变后续 draft/verify 序列，accept 数级联变化。

因此 accept length 只能用于趋势和同路径回归，不能要求跨实现完全一致。要严格比较，
至少需要固定 prompt 文件/seed，并接受“同 kernel、同 batch 形状”才可能 bit-identical。
Quality 不同：GSM8K prompt 固定，所以 99/99 说明最终答案一致，但这不意味着底层
accept length 必须一致。

## 6. 口径与限制

1. 本次全部性能数据来自 AISBench，没有同服务下的 aiperf 对照。跨工具校准仍需单独执行，不能把 AISBench 数值直接套到 aiperf 历史基线。
2. `chunk_itl_ms` 是真实 SSE chunk 间隔；AISBench 流式解析会把末尾 `sglext` chunk 也记为一个时间点，因此它只作参考，门禁应看 `decode_tpot_ms` 和总吞吐。
3. AISBench 的 `OutputTokenThroughput` 包含 TTFT；单用户 decode 速度使用 `1000 / TPOT`。
4. 每个点 4 请求、单次运行，没有重复 3 次。65536 的 TTFT 异常和 131072 的轻微回退需要在稳定环境下复测后再下结论。
5. Quality 的 99% 只代表本次固定的 GSM8K 100 题、4-shot CoT、greedy 口径；0-shot 对照也是 99/100。历史 aiperf accuracy 不能直接混比；AISBench 不提供 5-shot 配置。

## 7. 复现

> 注意：本报告是历史 BS=1/2、MTP=7 范围；其中的 `planD_mtp7_bs12.yml` 已拆分/重命名。
> 下列命令只保留历史流程，当前新范围请使用 `docs/runbook.md` 中的 `sglang_perf_mtp5.yml` /
> `mega_perf_mtp5.yml`。

```bash
cd benchmark

./bench wait --check -c configs/runs/planD_mtp7_bs12.yml
# 性能 + 默认 4-shot quality
./bench run -c configs/runs/planD_mtp7_bs12.yml --resume
# 只重跑 quality（4-shot）
./bench run -c configs/runs/planD_mtp7_bs12.yml --suite quality \
  --run-id planD_mtp7_bs12_4shot --resume
./bench report results/20261207_014910_planD_mtp7_bs12_external
./bench report results/20261207_092932_planD_mtp7_bs12_4shot
```

产物：

- `report.md` / `summary.csv`
- `compare/perf_compare.csv` / `compare/quality_compare.csv`
- `points/<point-id>/metrics.json`、`raw/`
- `quality/<quality-id>/quality.json`、`raw/`
- `servers/<server-key>/server.log`、`dispatch.json`
