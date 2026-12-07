# Megakernel 压测操作手册

面向 `sgl-npu-mega` + GLM-5.3 W4A8C8 的性能 / 精度 / 准确率测试。设计与原理见
`README.md`；本文只讲**怎么操作、怎么判读、出问题怎么查**。

工作目录：`<repo>/benchmark/agentx`（本机 staging 副本：`/home/l00586294/agentx`）

---

## 0. 一页速查

```bash
cd <repo>/benchmark/agentx

./serve.sh modes                    # 6 个模式的开关解析
./serve.sh start mega_spec_fused_draft   # 起服务（约 5.5 min）
./serve.sh chat "用一句话解释投机解码"    # 冒烟
./run_suite.sh --modes sglang_spec,mega_spec_fused_draft   # 默认：sweep+decode+精度
./serve.sh stop                     # 停服务
```

默认配置：`MEM=0.75`、`CONTEXT_LENGTH=131072`、8 卡 TP、端口 18333、
`--max-running-requests 1`、`--disable-radix-cache`。

---

## 1. 前置检查

| 检查项 | 命令 | 期望 |
| --- | --- | --- |
| 卡空闲 | `npu-smi info` | 8 张 A5 HBM 基本为 0（约 4.8 GB 驱动残留） |
| 无残留服务 | `curl -s -m2 http://127.0.0.1:18333/health` | 失败（rc≠0） |
| 端口 | `netstat -ltnp \| grep 18333` | 无输出 |
| 权重 | `ls /data/x00983868/weights/GLM-5.3-W4A8C8-from-MXFP8/config.json` | 存在 |
| 插件 | `./serve.sh modes` | 6 行都能解析 |
| aiperf | `aiperf --version` / `agentx --version` | 0.14.0 / 1.0.14 |
| 数据集（仅 agentx/quality 首次） | `export HF_ENDPOINT=https://hf-mirror.com` | 可下载 |

卡被占用时**不要**起服务；`serve.sh start` 检测到端口有服务会拒绝。

每次启动前 `serve.sh` 会先做两件事（`config.env` 的 card hygiene 段）：

1. **杀掉本工作区的残留服务**：只匹配 cwd 在 `SGL_NPU_MEGA` 下、且 `--port` 等于
   我们的 `PORT` 的 `sglang.launch_server`，先 SIGTERM、`KILL_GRACE` 秒后 SIGKILL；
   别的容器/别的端口不碰。
2. **等卡空**：8 张卡的 `npu-smi` HBM 都低于 `IDLE_HBM_MB`、且设备上没有进程，
   连续 `IDLE_SAMPLES` 次采样成立才启动；超过 `WAIT_CARDS_TIMEOUT` 就放弃这一组
   （记 `launch_failed`），不会硬起。

上一台服务刚停时显存要几秒到几十秒才释放，这两步就是为避免"看起来空了、其实还在
占 57 GB"导致的 NPU OOM。

---

## 2. 文件

| 文件 | 作用 |
| --- | --- |
| `config.env` | 所有默认参数（端口、模型、长度、负载、质量评测） |
| `serve.sh` | `start / stop / status / chat / modes` |
| `bench_perf.sh` | 一个性能点（aiperf；`--scenario synthetic|agentx`） |
| `bench_accuracy.py` | greedy 固定 prompt 回放，记录 token/logprob/spec |
| `compare_accuracy.py` | 两次回放的逐 token、logprob 对比 |
| `bench_quality.sh` | 可选：aiperf accuracy（MMLU 等） |
| `compare_quality.py` | 两次准确率逐题配对 + sign-test |
| `gen_agentic_dataset.py` | 16k/128k 内可用的多轮代理负载 |
| `run_suite.sh` | 编排：逐模式启动→测试→停止→汇总 |
| `report.py` | 生成 `report.md`、`summary.csv`、`sweep_ttft_itl.png` |
| `results/` | 所有产物；`results/quick_run/` 是一次已验证的样例 |

---

## 3. 标准流程

### 3.1 起服务

```bash
./serve.sh start <mode> [--run-dir DIR]
```

- 模式：`sglang_nospec` `sglang_spec` `mega_nospec`
  `mega_spec_sglang_draft` `mega_spec_fused_draft` `mega_spec_no_fuse_draft`
- 默认日志 `<run-dir>/logs/server.log`，`server.json` 记录 git rev、
  `mem_fraction_static`、`context_length`；
- 预计 5–6 min（权重 ~200 s + 图捕获；MK fused 在 128k 下实测 335 s）；
- 起完会写 `results/serve/current`，后续 `stop/status` 可以不带路径。

### 3.2 冒烟

```bash
./serve.sh chat "用一句话解释投机解码"
```

能返回文本、`usage` 正常即可。失败先看日志尾部。

### 3.3 性能

```bash
# 长度扫描 1024 -> 260096（254K）
./run_suite.sh --modes <m1>,<m2> --scenarios sweep

# 单个点
./bench_perf.sh --mode <模式> --scenario synthetic \
    --isl 8192 --osl 1024 --requests 4 --out results/probe
```

### 3.4 精度（门禁，必跑）

默认 25 条 prompt，约 2–3 min/模式；`ACC_PROMPTS` 可指向其他 prompt 文件。

```bash
./run_suite.sh --modes <m1>,<m2> --tests accuracy
# 或单跑
./bench_accuracy.py --url http://127.0.0.1:18333 --tag <模式> \
    --prompts prompts/accuracy_prompts.jsonl --out results/<模式>/accuracy.json
./compare_accuracy.py --baseline results/<基线>/accuracy.json \
    --candidate results/<模式>/accuracy.json --out results/acc_cmp
```

### 3.5 模型准确率（可选，发版前）

```bash
# 默认 GSM8K 200（0-shot，CoT），约 8–10 min
./bench_quality.sh --mode <模式> --out results/q
# MMLU 子集（reasoning 模型必须开 CoT）
QUALITY_BENCHMARK=mmlu QUALITY_TASKS=anatomy,formal_logic \
QUALITY_N_SHOTS=5 QUALITY_COT=1 QUALITY_MAX_PROBLEMS=150 \
    ./bench_quality.sh --mode <模式> --out results/q
./compare_quality.py --baseline results/q_base/accuracy_export.jsonl \
    --candidate results/q_cand/accuracy_export.jsonl
```

性能点默认用服务端采样（temperature 1.0），accept length 会波动；
需要可复现的接受率时加：

```bash
PERF_EXTRA_INPUTS="temperature:0 top_k:1" ./run_suite.sh --scenarios sweep
```

### 3.6 停服务

```bash
./serve.sh stop [--run-dir DIR]
```

按进程组杀，通常 20 s；偶尔要等 60 s 的 coredump 等待。停完再确认
`curl .../health` 失败、`npu-smi` 的 HBM 回落。

### 3.7 汇总

`run_suite.sh` 结束会自动跑 `report.py`；也可以手动：

```bash
python3 report.py --run-dir results/<run-id> --baseline-mode sglang_spec
```

### 3.8 Profile 采集（只留 bladert）

默认顺序：**一次服务内先把该配置的全部性能点跑完，再在同一个服务上开 profile
窗口**。不要为 profile 单独重启服务。多组配置（例如不同 ctx）时按组顺序处理：
第 1 组性能点 → 第 1 组 profile → 第 2 组性能点 → 第 2 组 profile。

这版 SGLang 把 `/start_profile`、`/stop_profile` 定为 `admin_force`：服务必须带
`--admin-api-key`，curl 必须带 Bearer，否则返回 403（`curl` 退出码 22）。只设 admin
key 不影响普通推理接口。

blade 需要包含 `4dd050f`（AIV 检查挂在独立 `_aiv_group` 上）。旧 wheel 会打印
`MK SDK collectives: ... aiv_allreduce=False`，随后所有 MK 图退到
`uses the original graph: A5 static AllReduce requires a supported tensor and HCCL AIV policy`，
此时 profile 会成功开窗但 `captures=0`。正常日志应出现
`MK SDK AIV AllReduce enabled: ranks=8, aiv_mode=1`。

```bash
export SGLANG_TORCH_PROFILER_DIR=/path/to/profile_raw   # SGLang 与 bladert 的根目录
KEY=mkprofile
./serve.sh start mega_spec_fused_draft --admin-api-key "$KEY"

curl -sf -X POST http://127.0.0.1:18333/start_profile \
  -H 'Content-Type: application/json' -H "Authorization: Bearer $KEY" \
  -d '{"activities":["CPU","GPU"]}'
# aiperf 的 warmup_request_count 必须 > 0。服务启动前 export
# MK_PROFILE_MAX_STEPS=16，放大每个图的采集额度，让窗口内正式 launch 仍能被采到。
MK_PROFILE_MAX_STEPS=16 WARMUP_REQUESTS=1 ./bench_perf.sh --mode mega_spec_fused_draft \
  --isl 24 --osl 16 --requests 2 --concurrency 2 --tag profile_isl24_osl16 \
  --out results/<run-id>/points/profile_isl24_osl16
curl -sf -m 1800 -X POST http://127.0.0.1:18333/stop_profile \
  -H 'Content-Type: application/json' -H "Authorization: Bearer $KEY" -d '{}'

./serve.sh stop
```

每个 rank 的 MK 数据在
`$SGLANG_TORCH_PROFILER_DIR/<capture>_ascend_pt/bladert/`：`bladert_status.json`、
`bladert_trace_view.json.gz`、`graph_registry_*.jsonl`、`device_*/`、`host/`。
只要 MK 时间线时，保留每个 `bladert/`，同级的 `FRAMEWORK/`、`PROF_*` 是 SGLang
torch trace，可以直接删。

---

## 4. 常用命令

| 目的 | 命令 |
| --- | --- |
| 默认矩阵（核心两模式） | `./run_suite.sh`（默认 `CORE_MODES=sglang_spec,mega_spec_fused_draft`，全量） |
| 其他模式快速过 | `./run_suite.sh --modes mega_spec_sglang_draft,mega_spec_no_fuse_draft`（自动 quick：short+accuracy） |
| 全量六模式 | `./run_suite.sh --modes all --scenarios sweep,decode`（all 即全测） |
| 强制全量 | `./run_suite.sh --modes <mode> --full` |
| 只性能 | `--tests perf` |
| 加准确率 | `--tests perf,accuracy,quality` |
| 自定义扫描点 | `PERF_SWEEP_ISL=1024,4096,16384,65536 ./run_suite.sh --scenarios sweep` |
| 对着已有服务测 | `./run_suite.sh --attach http://IP:PORT --mode-label <名字> --tests perf,accuracy` |
| 只看计划不执行 | 任意命令加 `--dry-run` |
| 等空卡自动跑 | `./wait_and_run.sh [--modes ...]`（`--check` 只看状态） |
| 换端口/显存 | `PORT=18334 MEM=0.75 ./serve.sh start ...` |
| agentx 回放 | `./run_suite.sh --scenarios agentx`（需 ≥256K 上下文，先下载语料） |
| 短上下文 agentic | `aiperf synthesize agentic-code --max-isl 16000 ...` 后 `AGENTIC_DATASET=... ./run_suite.sh --scenarios agentic` |

---

## 5. 测试矩阵与耗时

单模式：

| 阶段 | 内容 | 耗时 |
| --- | --- | --- |
| 启动 | 权重 + 图捕获 | 5.5–8 min（256K/首次 JIT 偏慢） |
| `sweep` | 7 个 ISL 点（1024…260096，OSL 1024，4 请求+2 warmup）+ 1024/128 补充点 | 9–11 min（254K 点约 3 min） |
| `decode` | 512 / 1024，8 请求 | 2–3 min |
| `short` | 2048 / 256 × 32 | ~2 min |
| `long` | 260096 / 1024 × 2 | ~2 min |
| `accuracy` | 25 prompt × 160 token | 1.5–2 min |
| `quality` | GSM8K 200（默认，0-shot） | 8–12 min |
| 停止 | 进程组回收 | 20–80 s |

单模式（启动 + sweep + decode + accuracy + 停止）约 **20–25 min**；默认核心两模式约
**45–50 min**。只跑 `short` 的快速模式约 12 min/模式；`--modes all` 六模式全量约
**2 h 10 min–2 h 30 min**。质量评测每模式再加 8–12 min。

`agentx` 真实回放另算：首次下载 1.85 GB，按时长跑（默认 `AGENTX_DURATION=600` s）。

---

## 6. 产物与判读

```
results/<run-id>/
├── suite.json                 # 本次模式/场景/基线
├── report.md                  # 人看的总表
├── summary.csv                # 机读
├── sweep_ttft_itl.png         # 长度曲线（有 sweep 时）
├── <mode>/
│   ├── server.json            # 模式、参数、git、npu-smi
│   ├── logs/server.log
│   ├── perf/<tag>/profile_export_aiperf.json
│   ├── accuracy.json
│   ├── quality/accuracy_results.csv, accuracy_export.jsonl
│   └── mk_dispatch.txt        # mega 模式：MK 实际接管的 route 计数
│                              # （仅 suite 自己拉起服务时生成）
├── accuracy/<mode>_vs_<base>.md
└── quality/<mode>_vs_<base>.md
```

`sweep_matrix.sh` 的目录不同（它是 BS × MTP 矩阵）：

```
results/<id>_bs_matrix/
├── manifest.csv               # 每点一行的即时记录（含 launch_failed/server_down/failed）
├── summary.csv                # summarize_matrix.py 汇总（宽表）
├── summary.md                 # 覆盖情况 + 按 (mode,ctx,MTP,BS) 分组的明细
├── pivot.md                   # MTP 透视：ISL 为行、MTP 为列，单元格 ITL/accept
├── <mode>/mtp<MTP>/           # --extra 产物：perf/decode_*（每组一次）、
│   ├── quality/               #   quality/（默认只在 --quality-ctx 档跑一次，100 题）
│   ├── ctx<ctx>/quality/      #   --quality-scope group 时每组一份
│   └── bs<BS>/agentx/         #   agentx（每个 BS 一次）
├── matrix_itl_<mode>_ctx<ctx>_bs<bs>.png   # ITL-ISL 曲线，每条线一个 MTP
├── <mode>/bs<BS>/mtp<MTP>/sweep_isl<ISL>_osl<OSL>/
│   ├── profile_export_aiperf.json
│   └── status.txt             # 该点的 exit / elapsed
└── serve/<ctx>_mtp<MTP>_<mode>/logs/server.log
```

**中断也能出汇总**：`run_suite.sh` 与 `sweep_matrix.sh` 都在 `EXIT`/`INT`/`TERM` 上挂了
汇总钩子，Ctrl-C 或某个组报错退出时会用磁盘上已有的点生成 `report.md` /
`summary.md`；`summarize_matrix.py` 对缺失、损坏的 json 一律按 `missing` / `bad_json`
记一行，不会抛异常。

判读顺序：

1. **MK 是否生效**：`<mode>/mk_dispatch.txt`。mega 模式没有 `Ascend MK dispatch`
   就说明回落 host，性能数据无效。
2. **性能**：先看 sweep 表/图的 TTFT 曲线（应随 ISL 单调上升、各模式接近），
   再看 ITL 和单用户吞吐（MK 的收益/回退都在这里）。
3. **精度**：`exact_match_rate`、`mean_token_match_rate`、
   `max_logprob_abs_delta`、accept length 偏差。判读阈值见 README 3.4。
4. **准确率**：`delta pp` + 95% CI + sign-test p。p 大且 delta 落在 CI 内视为无差异。
5. **错误**：`error_request_count`、`<mode>/FAILED`、各 `run.log`。

---

## 7. 故障排查

| 现象 | 可能原因 | 处理 |
| --- | --- | --- |
| `start` 返回 2 / 端口有服务 | 已有实例 | `./serve.sh stop` 或换 `PORT` |
| 启动超时，日志停在加载 | 权重路径错 / HBM 被占 | 查 `npu-smi`，确认没有别的作业 |
| 启动即退出 | 参数被 MK 门禁拒绝 | 看日志里的 `linear_config_failures` 字段 |
| 请求 400 `Input length ... exceeds` | ISL 超过 `CONTEXT_LENGTH`/KV 池 | 调小 ISL 或加 `CONTEXT_LENGTH`/`MEM` |
| aiperf 全失败 | 服务未就绪 / chat 模板 | 先 `serve.sh chat`，再看 `run.log` |
| `no MK dispatch marker` | 该模式不含 MK，或安装失败 | 确认模式；看日志 `install_megakernels` |
| 精度对不上 | 数值差异或采样非 greedy | 确认 `temperature=0 top_k=1`；看首次分歧位置 |
| quality 全部 unparsed / accuracy≈0 | reasoning 模型的输出格式与 non-CoT MMLU 不匹配 | 加 `QUALITY_COT=1`，并用小 tasks 控制时长 |
| quality 无 CSV | benchmark/tasks 名错或全部失败 | `--accuracy-verbose`，看 `quality/run.log` |
| HF 下载失败 | 没设镜像 | `export HF_ENDPOINT=https://hf-mirror.com` |
| 停止后 HBM 未回落 | 进程组还在退出 | 等几秒；`kill -9 -- -<pid>` 前先确认 |

---

## 8. 注意事项

- `launch.sh` 新增 `CONTEXT_LENGTH` 环境变量，**默认仍是 16384**；本套件通过
  `config.env` 传 131072。手工起服务时记得显式传。
- `MEM=0.75` 下每卡 KV 池实测 **316,928 token / 15.93 GB**，128k 请求有约 2.4 倍余量；
  1M 上下文在 8×96 GiB 上放不下（约 54 GB KV + 51 GB 权重）。
- 端口默认 18333；`results/serve/current` 指向最近一次 `serve.sh start` 的目录。
- `--enable-metrics` 由 `EXTRA_LAUNCH_ARGS` 统一加，所有模式一致。
- `agentx` 与 `quality` 首次运行会下载数据到 `~/.cache/huggingface` /
  `.hf_cache`，之后可离线。
- 运行产物在 `results/`，已加 `.gitignore`；需要入仓时只提交脚本和本文档。

---

## 9. 当前状态与待办

已验证：6 模式解析、启停、真实服务上的 perf/accuracy、128k 配置（KV/120k 请求）、
quality 链路（mock）、报表与曲线（构造数据）。

已完成：Plan D 矩阵（greedy）与 MIX 门控真机验证。当前报告见
`reports/2026-12-03-planD-matrix-paused.md`、
`reports/2026-12-03-mix-gate-device-validation.md`。已知问题见
`../../docs/known_issues.md`。

待办：

1. KI-009 A：预热后复测 BS=4/8 短 ISL（含 MIX 修好后的 4096+16384），不要用首点下结论；
2. KI-009 B：BS=2 mtp3/mtp5 在 32K/64K 真实变慢；
3. `--scenarios agentx`（需先下载语料）做 agentic 回放；
4. reasoning 模型的 MMLU 用 `QUALITY_COT=1` + 小 tasks 重跑。

KI-008 / KI-011 已关闭：`host_verify` 即 KI-010；MIX 后同点仍慢并回 KI-009 A。
