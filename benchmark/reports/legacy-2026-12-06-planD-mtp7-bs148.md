# Plan D：MTP=7、BS=1/4/8 与 100 题 quality（2026-12-06）

## 1. 范围

- 模式：`sglang_spec`（基线）、`mega_spec_fused_draft`（MK fused）
- MTP：7（step-list 只含 7）
- BS：1 / 4 / 8，对应 `ctx/MEM = 262144/0.75、65536/0.80、32768/0.80`
- 性能点：OSL=128 的 ISL standard 扫描；每档额外跑一次最长可容纳 ISL 的 OSL=4096
- Quality：GSM8K 100 题，greedy；aiperf 工具口径为 0-shot、256 token 生成（详见第 6 节，修正口径 93–95）
- 客户端：aiperf 0.14.0，`PERF_EXTRA_INPUTS="temperature:0 top_k:1"`，seed=42

命令：

```bash
./sweep_matrix.sh --steps-list 7 --bs 1,4,8 --extra quality --quality-requests 100 \
  --osl-list 128,4096 --osl-scope longest \
  --run-root results/20261206_planD_mtp7_bs148
```

## 2. 环境

| 项 | 值 |
| --- | --- |
| 硬件 | 8× Ascend950DT，TP=8，单卡 96 GiB |
| CANN | 9.2.0 |
| sglang | 0.5.24.dev0+gc418de9d766d |
| blade | 0.3.1，megakernel `56aa93d83` |
| sgl-npu-mega | 0.3.1，`6ccf7c1` |
| 客户端 | aiperf 0.14.0 |

## 3. 覆盖情况

| 组 | sglang_spec | mega_spec_fused_draft |
| --- | --- | --- |
| BS=1 / ctx=262144 | 8 点 + quality | 8 点 + quality |
| BS=4 / ctx=65536 | 6 点 | 全量 captured 启动失败；salvage 3 短上下文点 |
| BS=8 / ctx=32768 | 5 点 | 全量 captured 启动失败；salvage 3 短上下文点 |

MK BS=4/8 的完整捕获（`CUDA_GRAPH_BS=1..4/1..8`）在 graph capture 阶段 Rank0 exit=-6（SIGABRT），重试各一次仍失败。按“大 BS 先跳过长上下文”的处理原则，salvage 只跑 ISL 1024/4096/16384，且 `CUDA_GRAPH_BS=1`（batch>1 走 eager，**不能与主表 captured 数据直接对比**）。

## 4. 主测试结果（captured graph）

## 明细


### mega_spec_fused_draft · ctx=262144 · MEM=0.75 · MTP=7 · BS=1

| ISL | OSL | TTFT p50 ms | ITL p50 ms | tok/s/user | accept len | accept rate | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 128 | 330 | 8.86 | 117.3 | 2.88 | 26.806 | ok |
| 4096 | 128 | 420 | 7.83 | 130.7 | 3.43 | 34.721 | ok |
| 16384 | 128 | 1685 | 7.39 | 129.6 | 3.37 | 33.800 | ok |
| 32768 | 128 | 3060 | 8.32 | 147.1 | 3.63 | 37.525 | ok |
| 65536 | 128 | 5860 | 8.79 | 112.8 | 3.15 | 30.688 | ok |
| 131072 | 128 | 11647 | 8.21 | 130.8 | 3.82 | 40.299 | ok |
| 131072 | 4096 | 11653 | 9.41 | 117.2 | 3.42 | 34.573 | ok |
| 260096 | 128 | 23456 | 9.04 | 110.0 | 3.78 | 39.706 | ok |

### sglang_spec · ctx=262144 · MEM=0.75 · MTP=7 · BS=1

| ISL | OSL | TTFT p50 ms | ITL p50 ms | tok/s/user | accept len | accept rate | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 128 | 322 | 10.22 | 98.9 | 3.09 | 29.847 | ok |
| 4096 | 128 | 404 | 8.95 | 109.8 | 3.52 | 36.059 | ok |
| 16384 | 128 | 1680 | 9.82 | 103.2 | 3.39 | 34.211 | ok |
| 32768 | 128 | 3081 | 10.87 | 93.8 | 3.05 | 29.341 | ok |
| 65536 | 128 | 5900 | 9.25 | 110.5 | 3.87 | 40.938 | ok |
| 131072 | 128 | 11639 | 9.13 | 111.1 | 4.07 | 43.870 | ok |
| 131072 | 4096 | 11626 | 11.21 | 97.2 | 3.35 | 33.573 | ok |
| 260096 | 128 | 23508 | 8.05 | 118.9 | 4.87 | 55.256 | ok |

### sglang_spec · ctx=65536 · MEM=0.80 · MTP=7 · BS=4

| ISL | OSL | TTFT p50 ms | ITL p50 ms | tok/s/user | accept len | accept rate | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 128 | 775 | 12.27 | 83.1 | 3.13 | 30.401 | ok |
| 4096 | 128 | 1501 | 12.36 | 78.6 | 3.32 | 33.180 | ok |
| 16384 | 128 | 4895 | 20.61 | 53.9 | 3.17 | 31.056 | ok |
| 32768 | 128 | 8342 | 36.79 | 41.3 | 3.28 | 32.550 | ok |
| 60416 | 128 | 13980 | 65.19 | 32.1 | 3.39 | 34.190 | ok |
| 60416 | 4096 | 13952 | 13.84 | 81.1 | 3.73 | 39.029 | ok |

### sglang_spec · ctx=32768 · MEM=0.80 · MTP=7 · BS=8

| ISL | OSL | TTFT p50 ms | ITL p50 ms | tok/s/user | accept len | accept rate | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 128 | 1021 | 15.66 | 66.2 | 3.05 | 29.292 | ok |
| 4096 | 128 | 2675 | 16.52 | 57.7 | 3.41 | 34.484 | ok |
| 16384 | 128 | 7582 | 44.32 | 32.6 | 3.33 | 33.272 | ok |
| 27648 | 128 | 11412 | 73.30 | 23.6 | 3.61 | 37.332 | ok |
| 27648 | 4096 | 11374 | 15.83 | 67.9 | 3.78 | 39.778 | ok |

## 5. BS=4/8 MK salvage（短上下文、capture bs1）

### BS=4 · ctx=65536 · MEM=0.70 · CUDA_GRAPH_BS=1

| ISL | OSL | TTFT p50 ms | ITL avg/p50 ms | tok/s/user | accept len | accept rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 128 | 826 | 89.30 / 90.39 | 11.4 | 3.175 | 31.07 |
| 4096 | 128 | 1632 | 85.37 / 86.39 | 11.7 | 3.356 | 33.66 |
| 16384 | 128 | 4867 | 94.48 / 95.67 | 10.7 | 3.306 | 32.94 |

### BS=8 · ctx=32768 · MEM=0.65 · CUDA_GRAPH_BS=1

| ISL | OSL | TTFT p50 ms | ITL avg/p50 ms | tok/s/user | accept len | accept rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 128 | 1323 | 99.16 / 98.49 | 10.2 | 3.028 | 28.97 |
| 4096 | 128 | 2679 | 91.33 / 95.57 | 11.0 | 3.413 | 34.47 |
| 16384 | 128 | 7606 | 120.64 / 118.44 | 8.6 | 3.201 | 31.44 |

> 这两组数据只用于确认 BS>1 在短上下文下的功能与数量级；eager 路径的 ITL 明显高于同 BS 的 captured 基线，不能用于性能结论。

## 6. Quality（GSM8K 100 题）：工具口径与修正口径

### 6.1 aiperf 工具口径

aiperf 0.14.0 的 GSM8K 实现固定为 lighteval 的 0-shot recipe：

- `aiperf/accuracy/benchmarks/gsm8k.py`：`DEFAULT_GENERATION_SIZE = 256`，
  且 `n_shots` / `enable_cot` 对该 benchmark 均被忽略；
- `accuracy_dataset_loader.py` 把 `generation_size` 写进请求的
  `max_completion_tokens`。实际落盘请求为 `max_completion_tokens: 256`；
- prompt 是 `Question: ...\nAnswer:`，不要求 `####`，也没有 stop sequence；
- grader 是 lighteval quasi-exact-match：找不到 `####` 时回退到“取最后一个数字”。

因此工具 CSV 的结果是：

| mode | correct | total | accuracy |
| --- | ---: | ---: | ---: |
| sglang_spec | 82 | 100 | 0.8200 |
| mega_spec_fused_draft | 80 | 100 | 0.8000 |

`run.log` 同时给出警告：`every accuracy response was unparsed`。原因是模型不输出
`####`，而 256 token 的预算在推理完成前就截断，`</think` 之后继续生成的第二段
解答也被截断，grader 取到的“最后一个数字”经常不是最终答案。例如第 24 题 gold=26，
模型在 `</think` 前已算出 `P=26`，但截断后的最后数字是 `19.50`；第 2 题 gold=70000，
最后数字被取成 `3`。

### 6.2 用 `</think` 前最后一个数字重新判分

对同一批 100 条 `model_output`，按 `</think` 之前的最后一个数字重新抽取答案：

| run | mode | 工具口径 | 修正口径 |
| --- | --- | ---: | ---: |
| 20261202 旧 Plan D | sglang_spec | 82 | **95** |
| 20261202 旧 Plan D | mega_spec_fused_draft | 82 | **94** |
| 20261206 本次 | sglang_spec | 82 | **95** |
| 20261206 本次 | mega_spec_fused_draft | 80 | **93** |

逐题结果、期望答案、工具解析值、修正解析值见
`reports/2026-12-06-planD-mtp7-bs148-quality-regrade.csv`（400 行）。

结论：
- 80/82 是**工具截断 + 解析兜底**造成的口径问题，不是模型真实 GSM8K 准确率；
- 修正口径下四个组合都在 93–95，和其他工具 90+ 的结果一致；
- 旧 82 与新 80 的 2 题差异也来自同一口径，不构成精度回归；
- 其他工具通常使用 4/8-shot、`####` 格式和更大的 generation budget，所以能稳定
  抽出最终答案；aiperf 的 GSM8K 固定 0-shot/256 token，不适合直接作为推理模型
  的精度门禁。若要正式门禁，应改用 5/8-shot harness，或给 aiperf 打补丁提高
  generation size 并正确抽取 `</think` 后的答案。

## 7. 失败与处理

1. **MK BS=4/8 full capture 启动失败**：Rank0 scheduler 在 graph capture 阶段 exit=-6；BS=4 ctx65536 和 BS=8 ctx32768 均复现。按容量边界记录，未继续跑长上下文。
2. **BS=8 salvage**：`MEM=0.80` 首次失败；改用 `MEM=0.65 + CUDA_GRAPH_BS=1` 后启动成功，完成 3 个短上下文点。
3. **CI forward 误杀**：sgl-npu-mega forward 首次在 180s 无输出时被 stall 超时杀掉；确认是 bisheng 冷编译，改为 `FORWARD_STALL_SEC=900` 后 forward/MTP 通过。
4. **CI 测试/路径问题**（megakernel，逐项提交）：
   - `65e67ca8e` install：AICPU 注册日志不再污染 stdout
   - `6a8dc7e49` session：`aicpuBlockDim` 断言按调度模式区分
   - `3a1670e2f` capture：删除已移除的 `MegaCapture.alias()` 调用
   - `818834969` examples：`SHMEM_HOME_PATH` 同时支持源码树和 install prefix
   - `56aa93d83` examples：all_gather 运行期 RPATH 加入 SHMEM lib 目录

## 8. 产物

```text
benchmark/agentx/results/20261206_planD_mtp7_bs148/
  manifest.csv
  summary.md
  sglang_spec/bs1|bs4|bs8/mtp7/...
  mega_spec_fused_draft/bs1/mtp7/...
  sglang_spec/mtp7/quality/
  mega_spec_fused_draft/mtp7/quality/
benchmark/agentx/results/20261206_planD_mtp7_bs148_salvage/
  bs4_ctx65536/sweep_isl{1024,4096,16384}_osl128/
  bs8_ctx32768/sweep_isl{1024,4096,16384}_osl128/
```
