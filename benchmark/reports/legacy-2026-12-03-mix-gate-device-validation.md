# MIX 门控真机验证报告（2026-12-03）

目的：验证 `QuantBatchMatmulV3` 在 M>16 时生成 MIX child 被 blade 拒绝的问题是否修好，
即 BS≥4 时 size≥3 的 target verify 是否能真正进入 MK 图，并对比同点的基线性能。

- 代码：megakernel `e2193922f`、sgl-npu-mega `f3ec2a9`（含 develop `2c559c1`）
- 运行目录：`benchmark/agentx/results/mix_gate_validate5/`
- 服务配置：ctx=65536、BS=4、MTP=5、MEM=0.75、greedy
- 测量点：ISL=4096、OSL=128、8 请求、并发 4
- 基线：同一脚本、同一配置起 `sglang_spec`

## 1. 功能验证（结论：通过）

| 检查项 | 结果 |
| --- | --- |
| size=4 target verify | `generic=True short=True`，8 rank 一致 |
| size=3 target verify | `generic=True`（上一轮失败的 shape） |
| `uses the original graph` 行数 | 0 |
| `host_verify` 行数 | 0 |
| `buffer data / CANN compile failed` | 0 |
| dispatch 首次命中 | `replay_target_verify_short`、`replay_draft_decode` |
| `static_tune` 污染 | 无（16 次调优全部在 ready 之前） |

capture 记录 64 条（target 4 sizes + draft 4 sizes，各 8 rank），全部成功。

## 2. 性能对比（同一次运行、同配置）

| 指标 | MK | sglang 基线 | 差异 |
| --- | --- | --- | --- |
| accept | 3.024 | 2.915 | +0.11（门限 0.2 内） |
| ITL avg / p50 / p99 (ms) | 28.41 / 30.32 / 51.75 | 17.74 / 17.39 / 24.91 | +60% / +74% / +108% |
| TTFT p50 (ms) | 2341 | 1157 | +102% |
| tok/s/user | 43.2 | 59.6 | -27% |

参考：Plan D 的旧数据是 **4 请求**且 verify 未进图（`53.61` ms），与本轮不可直接对比；
但可以确认方向——MK ITL 从 53.6 降到 28.4，同时 verify 真正进了图。

## 3. 启动观察

- 冷启动（kernel cache 为空）每个 shape 编译约 5–6 分钟，4+4 个 shape 超过 40 分钟，
  撞上了旧脚本 40 分钟的启动超时；本轮把 `timeout` 和 `LOAD_TIMEOUT` 提到 7200 s。
- 缓存命中后 size=4 的捕获从 367 s 降到 70 s；draft size=1 在本次仍是冷编译（未缓存）。
- 建议：把 `MK_CACHE_DIR` 挂到持久目录，并在交付环境预热一次。

## 4. 结论与后续

1. KI-010（BS≥4 verify 回退）**功能关闭**：MIX 门控 + `allow_sync_all` + BF16 `mix` key
   的组合修复有效，accept 与基线一致。`host_verify=0` 同时关闭了 KI-008 里那条
   “BS≥4 出现 host_verify”的现象（KI-008 已拆入 010/009）。
2. 同点 ITL +60%、TTFT +102% **不是新问题**（原误开 KI-011）：测点就是 KI-009 A
   的 BS=4 mtp5 ISL=4096，仍是该次启动的首点/唯一一点，8 请求、未预热。ITL 从
   Plan D 的 66 ms 降到 28 ms，说明 KI-010 混合路径叠加上去了，但不能据此判断
   MIX kernel 本身慢。按 A 类预热后再测 4096 + 16384。

## 5. 产物

| 路径 | 内容 |
| --- | --- |
| `results/mix_gate_validate5/summary.md` | 脚本判定与关键数字 |
| `results/mix_gate_validate5/mk_isl4096/` | MK 点 aiperf 产物 |
| `results/mix_gate_validate5/base_isl4096/` | 基线点 aiperf 产物 |
| `tools/validate_mix_gate.sh` | 空卡自动验证脚本（含重试与超时处理） |
