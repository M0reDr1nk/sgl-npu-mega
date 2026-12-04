# 性能测试方案：六场景 × 各 Batchsize / MTP 3–7 长度扫描

依据 `benchmark/agentx/DESIGN.md` §7.4 的“实测上下文长度 / 所需 mem-fraction”表，本文给出
**BS=1..16 全部行、MTP 3–7 下的性能测试方案**，并补充长度按 2 的幂、从 128 起的扫描点。
命令以 `benchmark/agentx` 下的脚本为准；机制背景见 `DESIGN.md`，操作细节见
`RUNBOOK.md`。

本文只是测试方案（未执行），结果写入 `results/<run-id>/`。

---

## 1. 目的与范围

- **测什么**：按 §7.4 的每一行固定 BS 与 `CONTEXT_LENGTH` / `MEM`，ISL 从 256 起按 2 的
  幂增长到该行容量末端，观察 TTFT / ITL / 单用户吞吐 / accept length 随长度的变化，
  并在六个场景、各 BS 之间横向对比。
- **覆盖**：BS=1 全六模式（BS=1 是 MK 唯一可用并发）；BS=2..16 只测 `sglang_nospec` 与
  `sglang_spec`——MK 门控要求 `--max-running-requests 1`，BS≥2 时 MK 模式不可用。
- **为什么这样扫**：§7.4 只给“可测上下文 + 最小 fraction”，没规定扫描点；BS=1 做
  MK 收益/回退曲线，BS≥2 做原生路径的容量-延迟曲线，两者合起来才是完整的
  “长度 × 并发”面。
- **不覆盖**：多机、PD 分离；L2 数值等价与 L5 模型质量按 DESIGN 单独执行。

---

## 2. 场景（模式）清单

六个模式由 `serve.sh` 解析，`run_suite.sh` 的 `--modes all` 即全选：

| 模式 | target | draft | 融合 | 可用 BS | 组内角色 |
| --- | --- | --- | --- | --- | --- |
| `sglang_nospec` | SGLang | 无 | - | 1–16 | 无投机基线 |
| `sglang_spec` | SGLang | SGLang NEXTN | - | 1–16 | **性能基线** |
| `mega_nospec` | MK | 无 | - | 仅 1 | 只换 target |
| `mega_spec_sglang_draft` | MK | SGLang | - | 仅 1 | MK target + 原生 draft |
| `mega_spec_no_fuse_draft` | MK | MK | 否 | 仅 1 | 已知等同上一行（MK-KI-002） |
| `mega_spec_fused_draft` | MK | MK | 是 | 仅 1 | **MK 主结论模式** |

必须带 `PERF_EXTRA_INPUTS="temperature:0 top_k:1"`（greedy），否则 `target_route`
走 host，测到的不是 MK 路径。

---

## 3. 参数矩阵

### 3.1 公共参数

| 参数 | 值 | 说明 |
| --- | --- | --- |
| MTP | 3–7 | `STEPS=N`（draft tokens = N+1）。MTP 属于**服务端**配置，每个 MTP 值都要单独起一次服务；`sweep_matrix.sh` 默认 `--steps-list 3,4,5,6,7`，五个 MTP 档（3/4/5/6/7）× 全部 BS 组 |
| OSL | 128 | `PERF_SWEEP_OSL` 默认 |
| kv-cache / page-size | fp8_e4m3 / 128 | 不变 |
| 采样 | greedy | `temperature=0 top_k=1` |
| warmup | 2 | `WARMUP_REQUESTS`（DESIGN §4.1 写作“+1 条”，以 config.env 为准） |

### 3.2 全 Batchsize 扫描表（§7.4 逐行）

`CONTEXT_LENGTH` / 最小 `MEM` 直接取 §7.4；建议 `MEM = max(0.75, 最小 MEM)`，给图捕获与
碎片留余量。ISL 扫描点 = 从 **128** 起 2 的幂（到最大的 < `CONTEXT_LENGTH` 的幂），再加一个
容量末点 `CONTEXT_LENGTH - 1024`（ISL 必须小于上下文，否则 400）。

| BS | CONTEXT_LENGTH | §7.4 最小 MEM | 建议 MEM | 扫描点 | 点数 | 末点 | CONCURRENCY | SWEEP_REQUESTS | 可测模式 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 262,144 | 0.73 | **0.75** | 128…131072 | 12 | 261,120 | 1 | 4 | 全部六模式 |
| 2 | 131,072 | 0.73 | **0.75** | 128…65536 | 11 | 130,048 | 2 | 2 | 2 个 sglang |
| 3 | 131,072 | 0.80 | **0.80** | 128…65536 | 11 | 130,048 | 3 | 3 | 2 个 sglang |
| 4 | 65,536 | 0.73 | **0.75** | 128…32768 | 10 | 64,512 | 4 | 4 | 2 个 sglang |
| 5 | 65,536 | 0.76 | **0.76** | 128…32768 | 10 | 64,512 | 5 | 5 | 2 个 sglang |
| 6 | 65,536 | 0.80 | **0.80** | 128…32768 | 10 | 64,512 | 6 | 6 | 2 个 sglang |
| 7 | 32,768 | 0.71 | **0.75** | 128…16384 | 9 | 31,744 | 7 | 7 | 2 个 sglang |
| 8 | 32,768 | 0.73 | **0.75** | 128…16384 | 9 | 31,744 | 8 | 8 | 2 个 sglang |
| 9 | 32,768 | 0.74 | **0.75** | 128…16384 | 9 | 31,744 | 9 | 9 | 2 个 sglang |
| 10 | 32,768 | 0.76 | **0.76** | 128…16384 | 9 | 31,744 | 10 | 10 | 2 个 sglang |
| 11 | 32,768 | 0.78 | **0.78** | 128…16384 | 9 | 31,744 | 11 | 11 | 2 个 sglang |
| 12 | 32,768 | 0.80 | **0.80** | 128…16384 | 9 | 31,744 | 12 | 12 | 2 个 sglang |
| 13 | 16,384 | 0.70 | **0.75** | 128…8192 | 8 | 15,360 | 13 | 13 | 2 个 sglang |
| 14 | 16,384 | 0.71 | **0.75** | 128…8192 | 8 | 15,360 | 14 | 14 | 2 个 sglang |
| 15 | 16,384 | 0.72 | **0.75** | 128…8192 | 8 | 15,360 | 15 | 15 | 2 个 sglang |
| 16 | 16,384 | 0.73 | **0.75** | 128…8192 | 8 | 15,360 | 16 | 16 | 2 个 sglang |

- `SWEEP_REQUESTS = BS`，BS=1 仍为 4。请求数等于并发时只有一波在飞；spec 下
  mixed chunk 关闭且 prefill 优先，多出来的下一波 prefill 会插入仍在 decode 的请求，
  ITL 和后到请求的 TTFT 不再是纯指标。BS=1 串行，4 条请求不会重叠。样本不够就加长
  OSL 或把这一波重跑，不要把请求数加到大于并发。warmup 另计。
- 每个 BS 的完整 ISL 串见 §4.7 的循环脚本，不需要手抄。
- 表里“254K/130048”等末点均为 `CONTEXT_LENGTH - 1024`，给 OSL 1024 与模板留足余量。

### 3.3 BS=1 明细（MK 结论区）

BS=1 行单独展开，其余行直接按 §3.2 执行：

| 参数 | 值 |
| --- | --- |
| Batchsize | 1（`CONCURRENCY=1` → `--max-running-requests 1`） |
| MTP | 3（`STEPS=3`） |
| `CONTEXT_LENGTH` | 262,144 【§7.4 BS=1 / MTP=3】 |
| `MEM` | 0.75（最小 0.73；KV 池 ≈316,796 token，见 §7.3） |
| ISL 点 | 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 260096 |
| 请求数 | `SWEEP_REQUESTS=4` + `WARMUP_REQUESTS=2` |

**MK 活跃区间与 host 区间必须分段报告**：

- ISL ≤ 16384（128 页 = 16384 token）：MK 实际接管，可作为 MK 性能结论；
- ISL > 16384：mega 模式回落 host，只能作为“容量/原生路径”参考，不能算 MK 收益；
- ISL > 4096：受 MK-KI-001 限制，性能可测但需在报告中标注。

BS≥2 全部属于 host/原生路径，没有 MK 分区问题；但要注意 §3.2 的 `MEM` 是“所有并发请求
都满长”的悲观口径，混长时单请求可以更长。

---

## 4. 执行步骤

工作目录：`/home/l30075062/sgl-npu-mega/benchmark/agentx`

### 4.1 前置检查

```bash
npu-smi info                                # 8 卡空闲
curl -s -m2 http://127.0.0.1:18333/health   # 预期失败（无残留服务）
./serve.sh modes                            # 6 个模式都能解析
./run_suite.sh --modes all --tests perf --scenarios sweep --dry-run   # 只看计划
```

### 4.2 BS=1 核心两模式（先跑，约 45–50 min）

```bash
cd /home/l30075062/sgl-npu-mega/benchmark/agentx
export STEPS=3 MEM=0.75 CONTEXT_LENGTH=262144 CONCURRENCY=1
export PERF_EXTRA_INPUTS="temperature:0 top_k:1"
export PERF_SWEEP_ISL=128,256,512,1024,2048,4096,8192,16384,32768,65536,131072,260096
export PERF_SWEEP_OSL=1024

./run_suite.sh \
  --modes sglang_spec,mega_spec_fused_draft \
  --tests perf --scenarios sweep --full \
  --baseline-mode sglang_spec \
  --run-dir results/2026-12-02_bs1_mtp3
```

### 4.3 BS=1 六场景全量

```bash
STEPS=3 MEM=0.75 CONTEXT_LENGTH=262144 CONCURRENCY=1 \
PERF_EXTRA_INPUTS="temperature:0 top_k:1" \
PERF_SWEEP_ISL=128,256,512,1024,2048,4096,8192,16384,32768,65536,131072,260096 \
./run_suite.sh --modes all --tests perf --scenarios sweep --full \
    --run-dir results/2026-12-02_bs1_mtp3
```

`--modes all` 已强制全量（等价于 `--full`）。

### 4.4 单个 BS（BS≥2，两模式，MK 需放开并发与图 bs）

以 BS=4 为例：

```bash
STEPS=3 MEM=0.75 CONTEXT_LENGTH=65536 CONCURRENCY=4 SWEEP_REQUESTS=4 \
PERF_EXTRA_INPUTS="temperature:0 top_k:1" \
PERF_SWEEP_ISL=256,512,1024,2048,4096,8192,16384,32768,64512 \
./run_suite.sh --modes sglang_nospec,sglang_spec --tests perf --scenarios sweep --full \
    --baseline-mode sglang_spec \
    --run-dir results/2026-12-02_bs4_mtp3
```

### 4.5 长点降请求数（可选）

254K/130K 这类单点耗时高时，把末几个点拆到独立 run-dir（`run_suite.sh` 每个 run-dir
只保留一份 `suite.json`，不要复用同一目录）：

```bash
STEPS=3 MEM=0.75 CONTEXT_LENGTH=262144 CONCURRENCY=1 \
PERF_EXTRA_INPUTS="temperature:0 top_k:1" \
PERF_SWEEP_ISL=65536,131072,260096 SWEEP_REQUESTS=2 \
./run_suite.sh --modes all --tests perf --scenarios sweep --full \
    --run-dir results/2026-12-02_bs1_mtp3_long
```

### 4.6 单点复测（服务已在跑）

```bash
./bench_perf.sh --mode mega_spec_fused_draft --scenario synthetic \
    --isl 16384 --osl 1024 --requests 2 \
    --out results/2026-12-02_bs1_mtp3/probe_16k
```

### 4.7 全 BS 批量循环

把 §3.2 的表直接写成 `case`，一次跑完 2..16（BS=1 建议单独按 §4.2/§4.3 跑）：

```bash
#!/usr/bin/env bash
# 用法: bash sweep_all_bs.sh [起始BS] [结束BS]
set -u
cd /home/l30075062/sgl-npu-mega/benchmark/agentx

sweep_points() {  # <CONTEXT_LENGTH>
    local ctx=$1 p=256 pts=() last=$((ctx - 1024))
    while (( p < ctx && p <= last )); do pts+=("$p"); p=$((p * 2)); done
    (( last > ${pts[-1]} )) && pts+=("$last")
    local IFS=,
    echo "${pts[*]}"
}

for bs in $(seq "${1:-2}" "${2:-16}"); do
    case $bs in
    2|3) ctx=131072 ;;
    4|5|6) ctx=65536 ;;
    7|8|9|10|11|12) ctx=32768 ;;
    *) ctx=16384 ;;
    esac
    case $bs in
    1|2|4|7|8|9|13|14|15|16) mem=0.75 ;;
    3|6|12) mem=0.80 ;;
    5|10) mem=0.76 ;;
    11) mem=0.78 ;;
    esac
    req=$bs
    # BS=1 串行，保留 4 条样本；BS>1 请求数等于并发，避免下一波 prefill 插入 decode。
    (( bs <= 1 )) && req=4
    isl=$(sweep_points "$ctx")
    echo "=== BS=$bs ctx=$ctx mem=$mem req=$req isl=$isl"
    STEPS=3 MEM=$mem CONTEXT_LENGTH=$ctx CONCURRENCY=$bs SWEEP_REQUESTS=$req \
    PERF_EXTRA_INPUTS="temperature:0 top_k:1" PERF_SWEEP_ISL="$isl" \
    ./run_suite.sh --modes sglang_nospec,sglang_spec --tests perf \
        --scenarios sweep --full --baseline-mode sglang_spec \
        --run-dir "results/2026-12-02_bs${bs}_mtp3" || echo "BS=$bs FAILED"
done
```

脚本只做计划打印时可加 `--dry-run`（`run_suite.sh` 上限支持）。

> **推荐用 `sweep_matrix.sh` 跑全量**（`agentx/` 下）：它按 `CONTEXT_LENGTH` 把 16 个 BS 归成
> 5 组、`MEM` 取组内最大值（131072/65536/32768 组用 0.80，16384 组用 0.75），BS 只改客户端
> 并发。默认 `--bs 1,2,4,8,16` 取每组的代表点（1→262K、2→128K、4→64K、8→32K、16→16K），
> 需要更密的并发曲线时再传 `--bs 1,2,3,4,...`。MTP 是服务端参数，所以每个
> `(ctx, MTP, 模式)` 起一次服务：
> **启动次数 = MTP 档数 × 14**。支持 `--dry-run / --bs / --modes / --steps-list / --force`
> 和断点续跑，产物为 `<run-root>/<mode>/bs<BS>/mtp<MTP>/sweep_isl<ISL>_osl128/`，汇总在
> `manifest.csv`（含 `steps` 列）。
>
> | 组合 | 启动 | 测点 | 备注 |
> | --- | --- | --- | --- |
> | `--steps-list 3,4,5,6,7`（默认，BS 1/2/4/8/16） | 30 | 310 | 约 8h+ |
> | `--steps-list 3`（BS 1/2/4/8/16） | 6 | 62 | 约 1.5h |
> | `--steps-list 3 --modes all`（BS 1/2/4/8/16） | 14 | 148 | 六模式，约 3.5h |
> | `--steps-list 3` 全 16 个 BS | 6 | 162 | 每组只多测一个 BS |
> | `--modes all`（MTP 3–7，完整矩阵） | 70 | 740 | 约 20h+ |
>
> 默认模式是 `sglang_spec + mega_spec_fused_draft`（与 `CORE_MODES` 一致）；`--modes all`
> 打开六模式。BS≥2 组只允许 sglang 两模式，所以默认在那里只跑 `sglang_spec`——需要
> nospec 基线时传 `--modes sglang_nospec,sglang_spec`。

### 4.7.1 长度扫描点（`--isl-profile`）

默认 `standard`，只保留有判读价值的点，其余用 `full` 才跑：

| profile | 每档取点 | 262144 档 | 总点数（MTP 3–7） |
| --- | --- | --- | --- |
| `lean` | 128, 512, 4096 + `ctx-OSL-1024` | 4 | 200 |
| **`standard`（默认）** | 128, 512, 1024, 4096, 16384, 32768, 65536, 131072, 262144（按容量裁剪）+ `ctx-OSL-1024` | 9 | 350 |
| `full` | 128 起每个 2 的幂 + `ctx-OSL-1024` | 12 | 500 |

`standard` 的点：128（MK 最优区间）、512（短上下文）、1024、4096（中等长度）、
16384、32768、65536、131072（长上下文形状，2 倍递增）、`ctx-OSL-1024`（容量末点，
256K 档即 260096，预留 OSL 与模板开销）。

注意：这套阶梯**不再包含 2048（`index_topk` / SHORT-GENERIC 分界）和 8192
（chunked-prefill 边界）**；若要看这两个边界的行为，用 `--isl-profile full`
或临时传自定义点。`lean` = 128/512/4096 + 末点，每档固定 4 点。

时间主要由**启动次数**决定，而启动次数 = 组数 × 模式数 × MTP 档数，所以真正的大头是
MTP 档数：

| 组合 | 启动 | 测点 | 预计 |
| --- | --- | --- | --- |
| `standard` + MTP 3–7（默认） | 50 | 350 | ~12 h |
| `standard` + MTP 3,5,7 | 30 | 210 | ~8 h |
| `lean` + MTP 3–7 | 50 | 200 | ~8 h |
| `lean` + MTP 3,5,7 | 30 | 120 | ~5.5 h |
| `lean` + MTP 3,7 | 20 | 80 | ~4 h |

### 4.8 矩阵的拓展维度

默认矩阵只做"合成定长 + OSL 1024 + 单 MEM"的性能扫描。以下维度按需打开，**都不进默认**：

| 维度 | 开关 | 位置 | 成本（MTP 3–7 全量） | 备注 |
| --- | --- | --- | --- | --- |
| OSL 维度 | `--osl-list 128,1024,4096,16384` | 默认每个 ISL 都跑完整 OSL；`--osl-scope longest` 把额外 OSL 只放在每组"能跑得下的最长 ISL"上 | 全量 +910 点；longest 模式每档只多 1 点 | `isl + osl + 128 > ctx` 的组合自动跳过 |
| decode 重点 | `--extra decode` | 每个 (mode, MTP, 组)，组内 BS 即并发 | 30 点 × ~2.5 min ≈ 75 min | 512/1024，看长生成下的 ITL |
| 模型质量 | `--extra quality` | 默认每个 (mode, MTP) 跑**一次**，固定在 `--quality-ctx`（默认最大档 262144）；`--quality-scope group` 才逐组跑 | 默认 ≈ 50 min（10 次）；group ≈ 4 h（50 次） | 默认 **100 题**（`--quality-requests`），全量 200 更慢 |
| 真实轨迹 | `--extra agentx` | 仅 ctx ≥ 262144 的组，且 mega 模式只跑 BS=1 | 2 × ~12 min | 数据集 ISL p50 ≈181k，小上下文过滤后无 trace |
| 合成轨迹 | `--extra agentic` | 每个 (mode, MTP, 组)，按档生成数据集 | 30 × ~5 min ≈ 2.5 h | `--max-isl ctx-2048`，`--agentic-sessions/-duration` 可调 |
| MEM 维度 | `--mem-check --mem-list 0.75,0.80` | 5 ctx × 2 MEM × MTP 3,7 | 20 次启动 ≈ 3.5 h | 已实现，未实测；默认关 |
| MK 三种变体 | `--modes mk-all` | BS=1 组，六模式 | +15 次启动 ≈ 5 h | 已实现，未实测；默认关 |

约定：

- `--extra` 的项复用各组已起的服务，不额外启动；`decode`/`agentx` 每组各跑一次；
  `quality` 默认只在 `--quality-ctx`（默认 262144，即最大档）跑一次：模型输出与客户端
  并发、KV 池大小无关，`greedy` 下同参数必同分，逐组跑只是重复。确实要逐组排除
  MEM/上下文差异时用 `--quality-scope group`，产物按 `ctx` 分目录；
- **不提供 accuracy（25 条 greedy diff）**：它是数值门禁，放在 `run_suite.sh` 里按
  L2 执行，不在性能矩阵里重复；
- `--mem-check` 每个组合只打**容量末点**（`ctx-OSL-1024`），验证 §7.4 的 fraction 建议；
- 每个组都跑默认两模式（`sglang_spec` + `mega_spec_fused_draft`）：MK 按 batch shape
  建图，为此每组以 `MAX_RUNNING_REQUESTS=<组 BS>` 起服务。`CUDA_GRAPH_BS` 默认用
  **`--graph-bs-mode hybrid`**：`1..8` 逐个 + `10,12,14,16`（BS=16 组共 12 个尺寸）。
  原因是服务端 batch 会落在 `1..max` 的任意值（并发随请求完成下降），SGLang 会补齐
  到下一个已录尺寸：2 的幂阶梯里 9 会被补齐成 16（+78%），hybrid 只补到 10（+11%）；
  `dense`（1..max 全录）最准但图最多，`ceil`（只录 1,max）最省；
  跑完会把 `mk_dispatch.txt` 落盘，没有 `replay_*` 就打印 host fallback 警告；
- `--modes mk-all` 等价于 `--modes all`（六个），所有组都适用；
- **真实 AgentX 只在 256K 档可用**：`semianalysis_cc_traces_weka_062126_256k` 的 ISL
  p50 ≈ 181k、p90 ≈ 526k，131072 及更小的档位 `--max-context-length` 过滤后基本没有
  trace；这些档位用 `--extra agentic`（`aiperf synthesize agentic-code --max-isl`）。
- agentx 的 BS 维度：256K 档本来就只服务 BS=1（BS×ctx ≈ 262K 的容量约束），所以
  "真实轨迹跑多 BS"在物理上不成立；要覆盖多 BS 只能用 agentic 合成轨迹。
- MK 在 BS>1 没有捕获图，会静默回落 host，所以 mega 模式的 agentx/agentic 只跑 BS=1。
- 混合长度、radix 复用、多机/PD 暂不覆盖。

### 4.9 加测 decode 重点（可选）

在 `--scenarios` 里加 `decode`（ISL 512 / OSL 1024 / 8 请求），MK 的 decode 收益更明显：

```bash
./run_suite.sh --modes sglang_spec,mega_spec_fused_draft \
    --tests perf --scenarios sweep,decode --full \
    --run-dir results/2026-12-02_bs1_mtp3
```

---

## 5. 判读

| 指标 | 来源 | 判读 |
| --- | --- | --- |
| TTFT | `profile_export_aiperf.json` | 同 BS 各模式应接近，±5%；MK 不改变 prefill |
| ITL | 同上 | BS=1 的 MK 活跃区间与 `sglang_spec` 比 ≤5%；>16K 只记录 |
| tok/s/user | 同上 | decode 收益的主要指标；BS≥2 同时看总吞吐 |
| accept length | `spec_decode_*` | MK 活跃区间偏差 ≤3% |
| MK 是否生效 | `<mode>/mk_dispatch.txt` | 无 `Ascend MK dispatch` 即回落 host（BS≥2 本来就没有） |
| 错误 | `error_request_count` / `FAILED` | 必须为 0；`Input length exceeds` 说明超出池容量 |

曲线形状预期：TTFT 随 ISL 单调上升；ITL 在短 ISL 段平稳，长 ISL 因 host 路径波动；
同一波内 TTFT 是并发 prefill，ITL 是这一波的 decode；请求数大于并发时后补 prefill 会插入 decode，ITL 不能再当 decode 比较；`mega_spec_fused_draft` 在 ≤16K
段 ITL 应低于 `sglang_spec`，超过 16K 后趋同。跨 BS 对比时只比**相同 ISL** 的点。

---

## 6. 产物与记录

```
results/2026-12-02_bs<BS>_mtp3/
├── suite.json
├── report.md
├── summary.csv
├── sweep_ttft_itl.png
└── <mode>/
    ├── server.json            # 记录 STEPS / MEM / CONTEXT_LENGTH / CONCURRENCY
    ├── logs/server.log
    ├── perf/sweep_isl<ISL>_osl128/profile_export_aiperf.json
    └── mk_dispatch.txt
```

报告中必须写明：本组为 `BS / STEPS=3 / MEM / CONTEXT_LENGTH / CONCURRENCY`；每个点标注
实际路由（MK / host）；BS=1 的 >4096 点标注 MK-KI-001；>16K 的点不作为 MK 结论；
BS≥2 明确写“MK 不适用”。

---

## 7. 耗时估算

| 场景 | 估算 |
| --- | --- |
| BS=1 单模式（11 点） | 约 20–25 min（见下） |
| 启动（256K 配置，首次 JIT 偏慢） | 6–8 min |
| sweep 11 点（末点最久） | 12–15 min |
| 停止 | 0.5–1.5 min |
| BS=1 六模式 | 2–2.5 h |
| BS≥2 单 BS（2 模式、7–10 点） | 约 40–70 min，随 BS 与 ISL 增长 |
| 全部 16 个 BS | 数小时量级（≥6 h） |

建议分两步：先 BS=1（六模式，MK 结论）+ BS=2/4/8/16 四个代表点（看趋势），确认无异常
后再补齐中间 BS。

---

## 8. 风险与已知问题

1. **MK-KI-001**：>4096 token 的 MK verify 输出错误（OPEN）。BS=1 的 4096 以上精度不可用；
   性能可测，但结论必须标注。
2. **MK-KI-002**：`mega_spec_no_fuse_draft` 实际等同 `mega_spec_sglang_draft`（OPEN），
   BS=1 可只跑一个。
3. **host fallback**：BS=1 时 >16384（128 页）MK 不接管，该段与 `sglang_*` 接近属预期。
4. **长度末点**：ISL 必须 ≤ `CONTEXT_LENGTH - 1024`，直接发等于上下文会 400。
5. **MEM 取值**：§7.4 的 fraction 是“全部并发请求满长”的悲观下限；本方案取
   `max(0.75, 下限)`。若 BS≥3 起 OOM 或 KV 不足，先把 `MEM` 提到该行值或去掉最长点。
6. **sweep 请求数不可分点配置**：`run_suite.sh` 用全局 `SWEEP_REQUESTS`，长点降请求数
   只能按 §4.5 拆 run-dir，不要在同一 run-dir 里混跑。
7. **BS≥2 无 MK**：不要用 `--modes all` 跑 BS≥2，会启动 MK 模式并在 `--max-running-requests`
   门控处失败；请显式列 `sglang_nospec,sglang_spec`。
