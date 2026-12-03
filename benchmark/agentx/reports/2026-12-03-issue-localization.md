# 问题定位记录：回退 SGLang 与显著数据异常（2026-12-03）

范围：排除显存类问题（KI-007），聚焦"MK 回退 SGLang"与矩阵里的异常点。
数据来源：`benchmark/agentx/results/20261202_matrix_planD/`（159 个 ok 点、6 次 quality）。
问题台账：`docs/known_issues.md` 的 KI-009 / KI-010（KI-006 已由 `c0a5eb1` + 移除单位阵开关关闭；
KI-008 / KI-011 已关闭：`host_verify` 就是 KI-010；MIX 后同点仍慢并回 KI-009 A）。

## 1. 结论先行

1. **BS≥4 时 MK 的 target verify 根本没有进图**：size≥3 的捕获失败后没有重试，
   这些 shape 的 verify 全程走 SGLang NPU 图。BS=4/8 的 `mega_spec_fused_draft`
   数据实际是 **MK draft + SGLang verify** 的混合路径，不能代表全路径 MK。
2. 失败原因是 kv_a 的 `QuantBatchMatmulV3`：M（= batch × (steps+1)）>16 时 CANN 改生成
   MIX（cube+vector）kernel，blade 以"未验证的 MIX 同步/引擎几何"拒绝，该 shape 就没有
   MK session。M≤16 用独立 Cube kernel，验证通过（KI-010）。
3. BS=4/8 首点的 ITL/TTFT 暴涨是另一件事：blade `static_tune` 的 12~13 组内核调优
   全部落在测量窗口内（KI-009 A 类），这些点应作无效数据复测。
4. BS=1/BS=2 才是全路径 MK：BS=1 全档位 -16.5% avg ITL；BS=2 中位数 -1.6%，
   长上下文段按 MTP 有分化（KI-009 B 类）。

## 2. "回退 SGLang"的三条路径

| 路径 | 触发点 | 表现 | 可观测性 |
| --- | --- | --- | --- |
| capture 期不可表示 | `MegaGraphBackend._capture_unit` 捕获 `UnsupportedNativeCapture` | 该 shape 没有 MK session；`replay` 走 `super().replay`（SGLang 图） | 只有一条 `warning`，容易被忽略 |
| 运行时路由 | `binding.target_route` 返回 `HOST` | 单步/整段走 SGLang 图 | `dispatch=host_*` 只在**首次命中**时打印一次 |
| 回放异常（未证实） | `_replay_target` 内异常 | 目前没有捕获到，需 profile 时确认 | 无 |

本轮的实际情况是第 1 条路径在 BS≥4 时对 size≥3 全部成立。

## 3. 证据链（BS=4 mtp5，ctx=65536）

1. target 捕获阶段（05:05:31–05:18:31，`Capture target verify NPU graph`）：
   - size=4：05:10:03 `target_verify uses the original graph: QuantBatchMatmulV3 has no
     matching compiled tile contract`，05:10:25 `target_verify_short` 同样失败，
     该 shape 记录 `generic=False short=False`；
   - size=3：05:14:45 / 05:15:08 同样失败；
   - size=2：05:16:18 `capture_target_verify` 首次命中（成功），size=1 紧随其后。
2. 05:18:32 起的下一段是 `Capture draft decode`；日志里 05:19:46 / 05:24:37 的成功
   capture 前面紧挨着 `dispatch=capture_draft_decode`，是 **draft 角色**，不是 target 重试。
3. 运行期 `replay_target_verify` 首次命中在 05:29:06，同一秒的
   `Decode batch, #running-req: 2`——只有批次缩到 2 个请求（size≤2）才第一次进 MK verify。
4. 因此 BS=4 的 ISL 512/4096 回退（KI-009 A 类）之外，其余点与基线持平（+2%），
   与"verify 走 SGLang、draft 走 MK"的混合路径一致。

BS=8 的日志形态相同（size 3..8 全部 target 捕获失败），BS=2 则 size 1..2 全部成功。

## 4. 根因（已确认）

verify 的 M = `batch_size * (steps + 1)`：

| 配置 | 成功过的 M | 失败过的 M |
| --- | --- | --- |
| mtp5 | 6, 8, 12 | 18, 24, 32+ |
| mtp7 | 8, 16（size2×8） | 24, 32+ |

阈值在 16 附近。代码位置：

- `sgl_npu_mega/operators/native/quant_batch_matmul_v3.py`：`_NZ_MATMUL` 没有 row 变体，
  依赖 SDK/CANN 的 tiling；`_ND_MATMUL` 虽有 `row=range(1,33)` 的变体，但实际权重是 NZ；
- `megakernel/blade/graph/compile/native_child.py:70`：`_prepare` 返回 None 时报
  "no matching compiled tile contract"。

host 侧用正确的属性格式（`group_size` 为标量，生成掩码
`(1<<32)|(1<<16)|32`）调 `_NZ_MATMUL._prepare` 已经稳定复现阈值，见 4.1。

### 4.1 算子实现分析：M>16 时 SDK 生成未被验证的 MIX kernel

host 侧直接调用 `_prepare`（与 capture 时同一入口）复现了阈值，失败的是
**kv_a_proj_with_mqa**（K=6144，N=576，FP32 输出，命中 `_NZ_MATMUL`）：

| 调用 | M=6/8/12/16 | M=18/24/32/48 |
| --- | --- | --- |
| `_NZ_MATMUL`（默认） | OK，tiling_key=131088，blocks=18，独立 Cube child | `UnsupportedCANNChild: Unverified MIX child synchronization or engine geometry` |
| 同上，`core_num=16` | — | 仍失败 |
| 同上，`core_num=8` | — | **OK**（M=18/24/32 已确认） |

机制：M≤16 时 CANN 生成独立的 Cube child（blade 已验证）；M>16 时改为
MIX（cube+vector，`taskRation=1:2`）child，blade 在
`blade/graph/compile/cann_compiler.py` 的 MIX 校验分支以"未验证的 MIX 同步/引擎几何"拒绝，
`_prepare` 返回 None，上层回退 SGLang 图。注意这不是 `_emit_coarse_plan` 的 block 白名单
问题——M=6..32 时 blocks 都是 18。

`core_num=8` 会改变 SDK 的引擎分配，使其回到独立 Cube child，从而通过验证。
同样的 M 阈值与三档 MTP 的观测完全吻合（M = bs × (steps+1)，见 4.0 的表）。

### 4.2 修复路径

**已定主线：补齐 MIX child 校验**（详见 `2026-12-03-mix-child-verification-plan.md`）。
MIX 的链接链路已存在，缺的是"满核几何"假设；改为与 tiling 一致、且不超过物理资源的校验，
保留 sync/key/commands 约束。

1. **备选（性能对照）：按 row 分组的 core_num 变体**
   - 在 `sgl_npu_mega/operators/native/quant_batch_matmul_v3.py` 给 `_NZ_MATMUL` /
     `_NZ_MATMUL_BF16` 增加 `row>16` 的变体，`core_num=8`；
   - 变体机制已有现成用法（`_ND_MATMUL.variants`），改动小，不影响 M≤16；
   - 需要覆盖到 M=128（BS=16 + MTP=7），探针确认中。
2. **通用修复：补齐 blade 的 MIX child 校验**
   - 先 dump 失败 child 的 `info`（intercoreSync / localMemorySize / blockDim / commands），
     看是哪一项不满足；若只是几何断言，可安全放开；
   - 工作量与风险都更大，作为 8 核性能不足时的备选。
3. **兜底：拆分 M**
   - kv_a 是逐行独立的投影，拆成 ≤16 行的多次调用数学等价；但每层多一次 launch，
     78 层 × 每步，性能代价需要实测。
4. **回归验证**
   - 数值：BS=4/8 的 size≥3 批次 accept len 与基线对齐，GSM8K 100 题无掉分；
   - 性能：预热后重测 512/4096/16384，对比 SGLang；关注 8 核是否拖慢。
5. **配套：启动自检**（防止再次静默回退）
   - 逐 shape 打印 target/draft session 是否建成，测试报告强制校验。

## 5. 显著数据异常点（KI-009）

| 类别 | 点 | 处理 |
| --- | --- | --- |
| A：首点被 `static_tune` 污染 | BS=4 mtp5/mtp7 的 ISL 512/4096；BS=8 mtp5/mtp7 的 ISL 512 | 标记无效，预热后复测 |
| B：真实变慢，未定位 | BS=2 mtp3 的 32K/64K（avg +57%/+45%）、mtp5 的 32K（+51%） | 待 kernel 级 profile；mtp7 同点为对照 |
| C：分布异常、avg 相同 | BS=2 mtp3/mtp7 的 130048（p50 高、avg 相同） | 记录，按业务尾延迟要求决定是否处理 |

## 6. 复现与验证命令（卡空后）

```bash
cd /home/l00586294/mega_oss/sgl-npu-mega/benchmark/agentx

# 1) BS=4 复测：先预热同 shape，再测 512/4096；观察 dispatch 占比
SGLANG_ASCEND_DISPATCH_LOG_EVERY=100 ./serve.sh start mega_spec_fused_draft   # 按需带 ctx/MEM 环境
# 手工跑一轮 isl=512、osl=128（预热），再用 bench_perf.sh 测同点

# 2) 启动自检（修复后）：读服务日志，确认每个 size 的 target session
grep -E "MK capture shape=|uses the original graph" logs/server.log

# 3) profile BS=2 的 32K/64K（mtp3 与 mtp7 对照）
```

## 7. 与既有文档的关系

- `reports/2026-12-03-planD-matrix-paused.md`：本轮矩阵数据与覆盖情况；
- `docs/known_issues.md`：KI-006（已关闭：Hadamard capture 由 `c0a5eb1` 修复并移除单位阵开关）、
  KI-008（已拆入 010/009）、KI-009（异常点目录；A 含 MIX 后 4096 首点复测）、
  KI-010（verify 捕获失败 → `host_verify`）、KI-011（并入 009 A）。
