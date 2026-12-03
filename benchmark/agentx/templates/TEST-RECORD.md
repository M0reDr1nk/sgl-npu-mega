# 测试记录模板

复制到 `results/<date>_<topic>/TEST-RECORD.md` 后填写；每个模式/每次运行一份。

## 1. 基本信息

| 项 | 值 |
| --- | --- |
| Run id | `<date>_<topic>` |
| 日期 / 执行人 |  |
| 分支 / 提交 |  |
| 插件 wheel | `sgl_npu_mega-<version>-*.whl`（构建时间） |
| 测试层级 | L0 / L1 / L2 / L3 / L4 / L5 / L6 / L7 |
| 启动模式 | `sglang_spec` / `mega_spec_fused_draft` / … |
| 矩阵维度 | BS=`1,2,4,8,16`；MTP=`3,4,5,6,7`；ctx=`262144…16384`（`sweep_matrix.sh` 时填） |
| 结论 | PASS / FAIL / BLOCKED |

## 2. 环境

| 项 | 值 |
| --- | --- |
| NPU / 卡数 | Ascend950DT × 8，96 GiB/卡 |
| TP / PP | 8 / 1 |
| 模型 | GLM-5.3 W4A8C8（78 层，fp8 KV） |
| MEM / CONTEXT_LENGTH |  |
| page / chunked prefill | 128 / 8192 |
| MTP（steps / draft tokens） |  /  （矩阵运行时每个 MTP 各起一次服务） |
| 其他启动参数 |  |
| KV 池（日志） | `<tokens> / <GiB>` |
| 空闲 HBM / 峰值 HBM |  |

## 3. 负载

| 场景 | ISL / OSL | 请求数 | 并发 | extra inputs | 备注 |
| --- | --- | --- | --- | --- | --- |
|  |  |  |  | `temperature:0 top_k:1` |  |

## 4. 结果

### 4.0 覆盖与失败（矩阵运行必填）

- `manifest.csv` 里 `launch_failed / unhealthy / server_down / failed` 各多少行；
- 哪些 `(ctx, MTP, mode, BS)` 没跑成，原因（卡被占 / OOM / coredump / 超时）；
- 被跳过的是否会影响结论（例如某个 MTP 档全缺）。

### 4.1 冒烟

- `/health`：
- `serve.sh chat`：
- 启动耗时 / 是否 capture 成功：

### 4.2 性能（p50）

| 场景 | TTFT ms | ITL ms | tok/s/user | request lat ms | accept len | errors |
| --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |

### 4.3 精度（greedy，对比 `<baseline>`）

| 指标 | 值 | 阈值 | 结果 |
| --- | --- | --- | --- |
| exact match |  | 8/8 |  |
| token match |  | 100% |  |
| max \|Δlogprob\| |  | ≤1e-6 |  |
| accept length |  | 逐条相同 |  |

### 4.4 MK 路由

`mk_dispatch.txt` 摘要（无 `Ascend MK dispatch` 说明回落 host）：

```
<粘贴计数>
```

### 4.5 容量（L6，如适用）

| 项 | 值 |
| --- | --- |
| 请求长度 / 生成 |  |
| wall time |  |
| 成功 / finish_reason |  |
| KV 池占用 |  |
| 峰值 HBM / 剩余 |  |

## 5. 判读

- [ ] 对照 DESIGN 第 5.2 节阈值逐项确认；
- [ ] 标注哪些点实际走 host fallback；
- [ ] 已知问题是否触及（MK-KI-001/002/003）。

结论与理由：

## 6. 产物

- `results/<date>_<topic>/<mode>/perf/…`
- `report.md` / `summary.csv` / `sweep_ttft_itl.png`
- 服务日志、`server.json`、`mk_dispatch.txt`

## 7. 备注 / 后续

-
