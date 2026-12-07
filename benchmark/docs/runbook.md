# Runbook

所有命令在 `benchmark/` 下执行。

## 1. 查看配置与计划

```bash
./bench config show -c configs/runs/sglang_perf_mtp5.yml
./bench plan       -c configs/runs/sglang_perf_mtp5.yml
./bench plan       -c configs/runs/mega_perf_mtp5.yml
./bench run        -c configs/runs/sglang_perf_mtp5.yml --dry-run
```

`config show` 末尾列出字段来源；`plan` 按 server group 展开点；`--dry-run` 只打印外部命令，不起服务。

## 2. 服务生命周期

```bash
./bench serve modes -c configs/runs/smoke.yml
./bench serve start sglang_spec -c configs/runs/smoke.yml
./bench serve status -c configs/runs/smoke.yml
./bench serve stop --run-dir results/serve/sglang_spec -c configs/runs/smoke.yml
./bench wait --check -c configs/runs/smoke.yml
```

`serve start` 复用 `scripts/launch.sh`，会先清理本 workspace 的残留服务并等待空闲卡。`serve stop` 会等 HBM 真正释放后再返回；启动遇到 `memory capacity is unbalanced` 时会等待空卡并重试（默认 2 次）。`bench wait` 在卡被其他容器占用时阻塞。

## 3. 跑一个 run

```bash
# 主性能 run（按栈分开）
./bench run -c configs/runs/sglang_perf_mtp5.yml
./bench run -c configs/runs/mega_perf_mtp5.yml

# 全量 quality run（分开跑）
./bench run -c configs/runs/sglang_quality_gsm8k_mtp5.yml
./bench run -c configs/runs/mega_quality_gsm8k_mtp5.yml

# 覆盖工具
./bench run -c configs/runs/sglang_perf_mtp5.yml --loadgen aiperf

# 续跑、只跑匹配点、保留最后一个服务
./bench run -c configs/runs/sglang_perf_mtp5.yml --resume
./bench run -c configs/runs/sglang_perf_mtp5.yml --only isl1024
./bench run -c configs/runs/sglang_perf_mtp5.yml --no-stop
```

run 目录打印在命令最后，形如 `results/20261207_101500_sglang_perf_mtp5/`。

## 4. 报告

```bash
./bench report results/<run-dir>
```

生成：

- `summary.csv`：所有 perf 点；
- `report.md`：perf 表、baseline 对比、quality 表、逐题配对；
- `compare/perf_compare.csv`、`compare/quality_compare.csv`。

## 5. 单独比较两个 quality 结果

```bash
./bench compare quality \
  --baseline results/<run>/quality/quality__sglang_spec__mtp5__ctx262144__bs1/quality.json \
  --candidate results/<run>/quality/quality__mega_spec_fused_draft__mtp5__ctx262144__bs1/quality.json
```

输出逐题配对、wins/losses/ties 和 exact McNemar p 值。

## 6. 环境变量

保留常用旧变量作为最高优先级覆盖：`MODEL`、`SERVED_MODEL_NAME`、`STEPS`、`MEM`、`CONTEXT_LENGTH`、`HOST`、`PORT`、`RESULTS_ROOT`、`ASCEND_RT_VISIBLE_DEVICES`、`EXTRA_LAUNCH_ARGS`。

通用覆盖：`BENCH__server__port=18334`（双下划线表示层级）。

## 7. Quality 数据

AISBench GSM8K 需要目录下同时有 `test.jsonl` 和 `train.jsonl`。`configs/aisbench/quality_gsm8k_4shot.py`
（以及旧口径 `quality_gsm8k.py`）固定读取 `data/gsm8k`，评测时会把 `AIS_BENCH_DATASETS_CACHE` 指向 benchmark 根目录：

```bash
mkdir -p data/gsm8k
cp /path/to/GSM8K.jsonl data/gsm8k/test.jsonl
: > data/gsm8k/train.jsonl
```

`data/` 已在 `benchmark/.gitignore` 中。

性能侧 AISBench 的 token-id 合成数据默认固定 `loadgen.ais_bench.seed=42`；由
`SeededSyntheticDataset` 在生成前统一 seed。要换 seed，改 run 的
`loadgen.ais_bench.seed`，或设置 `BENCH_SYNTHETIC_SEED`。

AISBench 自带的 GSM8K 只有 0-shot 和 4-shot，没有 5-shot。默认
`configs/aisbench/quality_gsm8k_4shot.py` 是 **AISBench 原生默认的 4-shot**；
需要对齐历史 aiperf `QUALITY_N_SHOTS=0` 时才把 `quality.model_config` 改为
`configs/aisbench/quality_gsm8k.py`，并重跑 baseline 和 candidate 两边。
