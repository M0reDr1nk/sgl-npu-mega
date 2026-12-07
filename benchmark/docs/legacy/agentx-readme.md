# Megakernel 基准测试（benchmark/agentx）

本目录是 `sgl-npu-mega` 的端到端测试入口。本文只讲**环境、配置、怎么跑、产物在哪**；
测试方案与判读阈值看 `DESIGN.md`，完整命令与排障看 `RUNBOOK.md`。

## 文档地图

| 文档 | 内容 | 什么时候看 |
| --- | --- | --- |
| `DESIGN.md` | 测试方案：分层 L0–L7、工作负载、指标与阈值、模式策略、容量表 | 决定测什么、怎么判 |
| `RUNBOOK.md` | 操作手册：启停、常用命令、耗时、故障排查 | 执行测试 |
| `README.md` | 环境、配置、快速开始、产物路径（本页） | 第一次上手 |
| `templates/TEST-RECORD.md` | 单次运行记录模板 | 每次跑完记录 |
| `templates/TEST-REPORT.md` | 多模式对比报告模板 | 出报告 |
| `reports/` | 当前矩阵与 MIX 门控实测（2026-12-03） | 查结论 |
| `../../docs/known_issues.md` | 已知问题（MK-KI-001..011） | 判读和排障 |

## 1. 依赖与安装

### 1.1 依赖清单（验证环境）

| 组件 | 版本 | 用途 | 安装/检查 |
| --- | --- | --- | --- |
| CANN | 9.2.0 | NPU 运行时/编译器 | 系统镜像；`source /usr/local/Ascend/cann-9.2.0/set_env.sh` |
| torch / torch-npu | 2.13.0 / 2.13.0 | NPU 张量 | 镜像自带；`pip show torch torch-npu` |
| sglang | 0.5.24.dev0+gc418de9d | 推理服务 | 配套 SGLang wheel，不要从 PyPI 装 |
| blade | 0.3.1 | MK 运行时/节点内编译 | A5 blade wheel；`pip show blade` |
| sgl-npu-mega | 0.3.1 | 插件（本仓） | 见 1.2 第 3 步 |
| transformers | 5.19.0 | 本地 tokenizer | 随 sglang/agentx 安装 |
| agentx-harness | 1.0.14 | 压测客户端（内含 aiperf 0.14.0） | `pip install agentx-harness==1.0.14` |
| matplotlib | 3.11.2 | `report.py` 画长度曲线（可选） | `pip install matplotlib` |
| datasets / huggingface-hub | 5.2.0 / - | agentx、quality 公共数据集 | 随 agentx-harness 安装 |

模型与网络：`MODEL` 指向 GLM-5.3 W4A8C8 目录；agentx/quality 首次下载公共数据集时
设 `HF_ENDPOINT=https://hf-mirror.com`（缓存到 `HF_HOME`，默认本目录 `.hf_cache`）。

### 1.2 安装顺序

1. **系统环境**：CANN 9.2.0，`source /usr/local/Ascend/cann-9.2.0/set_env.sh`。
2. **Python 运行时**：torch/torch-npu、sglang、blade 由镜像或配套 wheel 提供
   （sglang 必须是配套构建，不能用 PyPI 的通用版本）。确认同一解释器下都能 import：
   ```bash
   PY=/usr/local/python3.12.15/bin/python3
   $PY -c "import torch, torch_npu, sglang, blade; print(sglang.__version__)"
   ```
3. **插件 wheel**（纯 Python；原生算子由 Blade 在服务机编译）：
   ```bash
   cd /home/l00586294/mega_oss/sgl-npu-mega
   $PY -m pip wheel --no-deps -w dist .
   $PY -m pip install --force-reinstall --no-deps dist/sgl_npu_mega-*.whl
   ```
4. **压测客户端**：只需要 `agentx-harness`，它自带 aiperf fork：
   ```bash
   $PY -m pip install agentx-harness==1.0.14
   # Linux ARM64 上 crick 只有 sdist，需要先装编译器：
   # sudo apt install build-essential  或  sudo yum groupinstall "Development Tools"
   ```
   **不要同时安装上游 `aiperf`**：agentx-harness 已包含一份 aiperf fork，
   混装会互相覆盖。如果只跑合成负载、不需要 AgentX 场景，也可以只用
   `aiperf==0.14.0`；但 `agentx profile` 和真实轨迹回放需要 agentx-harness。
5. **画图（可选）**：`$PY -m pip install matplotlib`；没有它 `report.py`
   仍生成表格和 CSV，只是不生成 `sweep_ttft_itl.png`。

`config.env` 的 `PYTHON` 应指向装了以上全部包的同一个解释器（默认
`/usr/local/python3.12.15/bin/python3`）。

### 1.3 验证

```bash
$PY -c "import sgl_npu_mega, blade, sglang; print('plugin ok')"
aiperf --version    # 0.14.0
agentx --version    # 1.0.14（仅装了 agentx-harness 时有）
```

### 1.4 启动前检查

```bash
npu-smi info | grep "No running processes"     # 8 卡都应空闲
netstat -ltnp | grep 18333                     # 端口空闲
curl -s -m2 http://127.0.0.1:18333/health      # 应失败
```

## 2. 配置

所有默认值在 `config.env`，可用同名环境变量覆盖：

| 变量 | 作用 |
| --- | --- |
| `MODEL` / `PYTHON` | 模型目录、解释器 |
| `MEM` / `CONTEXT_LENGTH` | 显存 fraction、单请求上下文上限（默认 0.75 / 262144） |
| `CORE_MODES` | 默认全测的模式（默认 `sglang_spec,mega_spec_fused_draft`） |
| `STEPS` | MTP steps（默认 7） |
| `PERF_SWEEP_ISL` | 长度扫描点（默认 1024…260096，2 的幂 + 254K） |
| `ACC_PROMPTS` | 精度 prompt 集（默认 `prompts/accuracy_prompts.jsonl`，25 条） |
| `QUALITY_*` | 质量评测（默认 GSM8K 200，0-shot） |
| `AGENTX_*` / `AGENTIC_DATASET` | 真实 AgentX / agentic-code 数据集与时长 |
| `RESULTS_ROOT` / `PORT` | 产物根目录、服务端口 |

## 3. 怎么跑

单模式：

```bash
cd <repo>/benchmark/agentx
./serve.sh modes                        # 看 6 个模式的解析
./serve.sh start mega_spec_fused_draft  # 起服务（约 5–8 min）
./serve.sh chat "用一句话解释投机解码"
./serve.sh stop
```

套件（推荐）：

```bash
# 默认：只全测核心两模式（sglang_spec + mega_spec_fused_draft）
./run_suite.sh

# 全量六模式（all 即全测）
./run_suite.sh --modes all --scenarios sweep,decode

# 其他模式快速过（自动 quick：1 个 short 性能点 + 精度）
./run_suite.sh --modes mega_spec_sglang_draft,mega_spec_no_fuse_draft

# 强制全量
./run_suite.sh --modes <mode> --full

# 对着已有服务测（不重启）
./run_suite.sh --attach http://127.0.0.1:18333 --mode-label <name>

# 等 8 卡空出后自动跑默认套件（2 min 轮询，默认 6 h 超时）
./wait_and_run.sh
./wait_and_run.sh --check        # 只看当前是否空闲
```

单点与精度/质量：

```bash
./bench_perf.sh --mode <mode> --scenario synthetic \
    --isl 8192 --osl 1024 --requests 4 --out results/probe
./bench_accuracy.py --url http://127.0.0.1:18333 --tag <mode> \
    --prompts prompts/accuracy_prompts.jsonl --out results/<mode>/accuracy.json
./bench_quality.sh --mode <mode> --out results/q
```

更多参数见 `RUNBOOK.md` 第 4 节。跑 MK 相关性能点必须
`PERF_EXTRA_INPUTS="temperature:0 top_k:1"`（非 greedy 会走 host fallback）。

## 4. 产物与路径

```text
results/<date>_<topic>/
├── suite.json                  # 模式、tests/scenarios、core/all/full
├── report.md                   # 自动汇总
├── summary.csv
├── sweep_ttft_itl.png
├── <mode>/
│   ├── server.json             # 模式、参数、git revs
│   ├── logs/server.log
│   ├── perf/<tag>/profile_export_aiperf.json
│   ├── accuracy.json
│   ├── mk_dispatch.txt         # mega 模式：实际命中的 MK 路由
│   └── quality/                # 如跑了质量评测
├── accuracy/<mode>_vs_<base>.md
└── quality/
```

- `sweep_matrix.sh` 的产物是 `manifest.csv` + `summary.csv` + `summary.md`（后者由
  `summarize_matrix.py` 从磁盘上已有的点生成，中断/报错后也能重新跑一次补齐）；
- `results/` 不入仓；报告复制到 `reports/<date>-<topic>.md`；
- 单次记录用 `templates/TEST-RECORD.md`，对比报告用 `templates/TEST-REPORT.md`；
- 数据集缓存：`HF_HOME`（默认本目录 `.hf_cache`）；
- 生成的数据集放 `data/`。

## 5. 常见问题与参考

| 问题 | 看哪里 |
| --- | --- |
| 选哪些测试、阈值、模式策略 | `DESIGN.md` 第 3、5、6 节 |
| 容量/长度上限 | `DESIGN.md` 第 7 节 |
| 启动失败、端口占用、无 MK dispatch | `RUNBOOK.md` 第 7 节 |
| 结果是否受已知问题影响 | `../../docs/known_issues.md` |
| 历史结论 | `reports/` |

## 6. 文件清单

| 文件 | 作用 |
| --- | --- |
| `config.env` | 默认参数 |
| `serve.sh` | start/stop/status/chat/modes |
| `run_suite.sh` | 模式矩阵编排（默认核心两模式，`--modes all` 全测） |
| `wait_and_run.sh` | 轮询空卡，空闲后自动跑一次默认套件 |
| `bench_perf.sh` | 一个性能点（synthetic / agentx / agentic） |
| `bench_accuracy.py` | greedy 回放，记录 token/logprob/spec |
| `compare_accuracy.py` | 逐 token、logprob 对比 |
| `bench_quality.sh` | aiperf accuracy（默认 GSM8K） |
| `compare_quality.py` | 逐题配对 + sign-test |
| `gen_agentic_dataset.py` | 轻量多轮 agentic 代理数据集 |
| `report.py` | 生成 report.md / summary.csv / sweep 曲线 |
| `lib/common.sh` | 共享函数 |
| `prompts/accuracy_prompts.jsonl` | 25 条精度 prompt |
