# MIX child 校验补充方案（2026-12-03）

目标：让 blade 接受 **合法的 MIX（cube+vector，taskRation=1:2）child**，使 MK 在
BS≥4 时 size≥3 的 target verify 不再静默回退 SGLang。方案以"补齐校验"为主，不做盲放开。

## 1. 现状

MIX child 的完整链路其实已经存在：

- `compile_child`：SDK 编译时会分别产生 cube/vec 两个 unit，并识别 `coreType=MIX`；
- `_link_mixed_child`：校验 workspace、cube/vec 的 tiling key 一致，编译 adapter 和
  dispatch（`if ASCEND_IS_AIC cube else vec`），最后链接成一个 object；
- `_compile_adapter`：检查 helper 签名、GM 指针槽位、workspace 槽位等。

唯一的门槛是 `compile_child` 里的 5 项校验（`blade/graph/compile/cann_compiler.py:225-235`）：

```python
if core_type == "MIX" and info.get("taskRation") == "1:2" and mix_sync in ("none", "full"):
    if (info.get("intercoreSync", 0) != 1
            or info.get("localMemorySize")
            or has_sync_all != (mix_sync == "full")
            or sorted(unit[0] for unit in commands) != ["cube", "vec"]
            or info["blockDim"] != min(cubes, vectors // 2)):
        raise UnsupportedCANNChild("Unverified MIX child synchronization or engine geometry")
    return "mix", *_link_mixed_child(request, work, cann, commands, info), None
```

我们的 kv_a（K=6144，N=576，M>16）就是在这里被拒：`cached_child` 子进程把
`unsupported.txt` 的内容带回父进程，最终表现为 `_prepare` 返回 None。

## 2. 逐项分析

| 校验 | 含义 | 我们的情况 / 风险 |
| --- | --- | --- |
| `intercoreSync == 1` | MIX 需要 AIC/AIV 之间的核间同步 | 需要实测确认；若为 0，说明 SDk 走了另一套同步，不能简单放开 |
| `localMemorySize == 0` | child 不额外申请 UB/local memory | 需要实测；若 >0，应在 `_link_mixed_child` 里按 UB 容量校验，而不是直接拒 |
| `has_sync_all == (mix_sync == "full")` | contract 的 `allow_sync_all` 必须与 SDK 实际使用的 sync-all 一致 | 我们的 contract 是 `allow_sync_all: False` → `mix_sync="none"`；若 SDK 实际用了 sync-all，需要讨论 contract 是否该改成允许 |
| `commands == ["cube", "vec"]` | 恰好一次 cube + 一次 vec 编译单元 | 一般成立，保守但合理 |
| `blockDim == min(cubes, vectors // 2)` | 假设 MIX 用满物理核（A5 上 cube/vector 按 1:2） | **最可疑**：N=576 时 SDK 的 blockDim 由 tiling 决定（576/32 = 18），不可能等于满核值（如 32）；这条几乎必然失败 |

结论：问题很可能不是"SDK 给了不合法的 MIX"，而是**blade 用"满核几何"去校验一个
按 tiling 缩放的 MIX child**。这也解释了为什么 M≤16（独立 Cube）能过、M>16（MIX）全挂。

## 3. 方案：把几何校验从"满核"改成"与 tiling 一致"

核心改动（只改 `compile_child` 的 MIX 分支）：

1. `blockDim` 不再与物理满核比较，改为：
   - 必须 `> 0`；
   - 必须等于 SDK tiling 产生的 block 数（`read_child_tiling` 里的 key/tiling，
     或 `info["blockDim"]` 与 cube/vec 两个 unit 的 tiling 一致）；
   - 必须 `<= min(cubes, vectors // 2)`（不能超过物理资源）。
2. `cubes/vectors` 用"实际参与核数"计算（request 的 `max_cube_cores` /
   `max_vector_cores` 已经传入），而不是物理总数。
3. 保留 `intercoreSync == 1`、`commands == ["cube","vec"]`、
   `has_sync_all == (mix_sync == "full")`。
4. `localMemorySize`：若实测非 0，改为"与 `_link_mixed_child` 的 workspace 校验一致"，
   即检查 workspace sizes 合法、且不超过 UB 容量；不要无条件拒绝。

这样改的语义是：只要 SDK 的 MIX child 在**几何上自洽、资源不超限、同步模式与 contract
一致**，就接受；不再要求它必须铺满所有物理核。

## 4. 分阶段实施

### Stage 0：诊断（不改行为）

- 在 MIX 分支的异常消息里带上关键字段：
  `intercoreSync / localMemorySize / blockDim / cubes / vectors / taskRation /
  commands / has_sync_all / mix_sync`；
  该消息会经 `unsupported.txt` 原样回到父进程，下一次探针/启动即可看到真实值；
- 用 host 探针（kv_a：K=6144/N=576，M=18）确认是哪一项不满足；
- 把真实 `info` 存成测试 fixture。

### Stage 1：改校验 + 单测

- 按第 3 节实现；
- 新增单测：
  - 合法 MIX（fixture）：通过；
  - `intercoreSync=0`、`commands=[cube,cube,vec]`、`localMemorySize>UB`：仍拒绝；
  - `blockDim` 超过物理资源：拒绝；
- 注意：`cached_child` 的缓存指纹包含 `cann_compiler.py` 的字节，改文件会让内核缓存
  失效、首次启动重新编译（预期内）。

### Stage 2：真机验证

- 启动 BS=4/BS=8 的 MK，确认日志不再出现
  `target_verify uses the original graph`，且每个 size 的 target session 都是 ready；
- 数值：size≥3 批次的 accept len 与基线一致；GSM8K 100 题 82/100 不掉分；
- 性能：预热后重测 ISL 512/4096/16384，确认 MIX 路径相对独立 Cube/SGLang 的差异。

### Stage 3：性能与灰度

- 若 MIX 路径性能不理想，再评估"按 shape 选 core_num 强制 Cube"的备选（已知
  kv_a f32 在 `core_num=8` 时 M=18..128 都能生成独立 Cube child）；
- 增加启动自检，禁止静默回退（逐 shape 打印 target/draft session）。

## 5. 风险与缓解

| 风险 | 缓解 |
| --- | --- |
| 错误接受 MIX 导致数值错误 | 严格保留 sync/key/commands 校验；数值门禁（accept len + GSM8K + 长上下文 needle） |
| MIX 的核间同步语义未完全理解，可能死锁 | Stage 0 先拿到 `intercoreSync`/`has_sync_all` 实际值；只在"与 contract 一致"时接受 |
| `localMemorySize` 非 0 时 workspace 计算错误 | 复用 `_link_mixed_child` 的 workspace 校验，并对 UB 上限做检查 |
| 改动影响既有 MIX 用例（如 MoE） | 新增的是"放宽几何"，不改变原有路径；单测覆盖旧行为 |
| 首次启动变慢（缓存失效） | 预期内，可在发布说明中注明 |

## 6. 验收标准

1. host 探针：kv_a（f32）与 q_a（bf16）在 M=18/24/32/48/64/96/128 上 `_prepare` 全部 OK；
2. 真机：BS=4/8 的 size≥3 target session ready，日志无回退 warning；
3. 数值：accept len 与基线对齐、GSM8K 82/100；
4. 性能：不低于 SGLang 基线，且 MIX 路径的 ITL 与独立 Cube 差异可解释。

## 7. 代码位置

| 文件 | 作用 |
| --- | --- |
| `megakernel/blade/graph/compile/cann_compiler.py:200-250` | MIX 校验分支（改这里） |
| 同上 `:303-337` | `_link_mixed_child`（workspace/key/adapter 链接） |
| 同上 `:672-690` | 子进程入口，`unsupported.txt` 回传异常 |
| `sgl_npu_mega/operators/native/quant_batch_matmul_v3.py` | contract 的 `mix_sync` 来源（`allow_sync_all`） |
| `sgl_npu_mega/integration/graph_backend.py` | capture 失败告警 / session 自检 |

## 8. 附：已确认的事实（host 探针）

- kv_a（K=6144，N=576，FP32）默认：M≤16 OK（tiling_key=131088，blocks=18，独立 Cube），
  M≥18 报 `Unverified MIX child synchronization or engine geometry`；
- 同一 contract 设 `core_num=8`：M=18/24/32/48/64/96/128 全部 OK（走独立 Cube）；
- `core_num=16` 仍失败；
- q_a 的 BF16 输出变体（`_NZ_MATMUL_BF16`）设 `core_num=8` 仍失败（M=18..48），
  说明"8 核强制 Cube"不是通用解，MIX 校验补齐才是正路；
- 之前怀疑的 `_emit_coarse_plan` block 白名单可排除：M=6..32 时 blocks 都是 18。


## 9. 实现记录（2026-12-03）

### 9.1 代码改动

`megakernel`（本地提交，待验证后推送）：

- `blade/graph/compile/cann_compiler.py`
  - 新增 `_check_mixed_child()`：把 MIX 门控从内联判断抽出来，拒绝原因带上
    `intercoreSync / localMemorySize / blockDim / taskRation / cubes / vectors /
    sync_all / mix_sync / engines`；
  - `blockDim` 从"必须等于满核 1:2 预算"改为 `0 < blockDim <= min(cubes, vectors//2)`，
    允许 SDK 按 tiling 缩放的 MIX child；
  - `localMemorySize` 非 0 时仍拒绝，但提示"未接入 mixed linker 的 dynamic UB"。
- `tests/operators/host/test_mixed_child_gate.py`：8 个 unittest 用例，覆盖
  tiling-scaled 通过、超预算拒绝、intercoreSync/sync-all/引擎组合/dynamic UB 拒绝。
  本地 `pytest -q` 全部通过。

`sgl-npu-mega`：

- `sgl_npu_mega/operators/native/quant_batch_matmul_v3.py`：`_NZ_MATMUL` 的
  `allow_sync_all` 由 `False` 改为 `True`（BF16 变体继承）。原因：M>16 的 MIX child
  实际使用 sync-all（`info.sync_all=True`），旧 contract 声明 `none` 会在门控处
  直接冲突；改为 `full` 后同时让 runtime 把 kernel 标记为 `sync_all`，
  整块输出在所有 block 完成后发布，语义一致。

### 9.2 探针复核（host，无需 NPU）

按新代码重跑 `_prepare`（kv_a：K=6144、N=576）：

| M | 结果 |
| --- | --- |
| kv_a f32 16..128 | 全 OK（≤16 走 Cube，>16 走 MIX） |
| q_a bf16 16..128 | 全 OK（补回 `mix` coarse key 后） |
| q_b f32 16..128 | 全 OK |
| ND（o_proj 维度）12..32 | 全 OK（host 探针；真机 M=18 仍需复核） |

覆盖了 BS=16 + MTP=7 需要的 M=128。

另一个被诊断消息抓到的坑：`_NZ_MATMUL_BF16` 覆盖 `coarse_keys` 时丢掉了 `'mix'`
条目，导致 `request["mix_sync"]` 没有被设置，MIX child 走到 "Expected an ordinary
Vector or independent Cube child" 分支。已补回 `{'mix': {'133904': 32}}`。

拒绝原因的调试路径也验证了：第一次跑出来的详情是
`sync_all=True mix_sync=none`，正是 `allow_sync_all` 那处冲突；改 contract 后通过。

### 9.3 真机验证（空卡自动）

`benchmark/agentx/tools/validate_mix_gate.sh`：

- 轮询 `npu-smi`，连续 3 次平均 util < 10% 才开始；
- `pip install --force-reinstall --no-deps` 安装新 blade wheel；
- 起 `mega_spec_fused_draft`（ctx=65536 / BS=4 / MTP=5 / MEM=0.75），
  跑 ISL=4096、OSL=128、并发 4、8 请求；
- 判定：日志无 `uses the original graph`、dispatch 计数出现
  `replay_target_verify`、accept 与 sglang 基线差 ≤0.2；
- 结果写 `results/mix_gate_validate_*/summary.md`。

---

## 10. 复核结论与后续扩展方案（2026-12-03）

### 10.1 根因更正：本次真正撞的是 `sync_all` 冲突与 BF16 漏 key，而非 `blockDim`

- 早期诊断时由于 5 个条件合并在一条异常里，误按 M≤16 独立 Cube 的 `blocks=18` 推测
  是 `blockDim != min(cubes, vectors // 2)` 导致失败；
- 拆分报错后实测确认：
  1. `kv_a` f32 实际报的是 `sync_all=True mix_sync=none`，将 `_NZ_MATMUL` 的
     `allow_sync_all` 改为 `True` 后即通过；
  2. `q_a` bf16 是因 `_NZ_MATMUL_BF16` 覆盖 `coarse_keys` 时丢了 `'mix'` 条目，
     导致 `request["mix_sync"]` 未设置，补回 `'mix': {'133904': 32}` 后通过；
- 两者命中的 MIX child `tiling_key=133904` 实际 `blockDim` 本身就是满核 **32**
  （非 18；若是 18 会被 `coarse_keys['mix']` 白名单直接拒绝）。

### 10.2 死锁分析与门控收紧

1. **为什么 `sync_all=True` 时不能放宽 `blockDim < 物理满核`**
   - Megakernel 以整卡满核（如 `blockDim=32`）一次性启动常驻内核，CANN MIX child
     调用的硬件 `AscendC::SyncAll`（经 `fftsAddr`）等待的是**整个 launch 的全部物理核组**，
     而非 child 自己的 `info["blockDim"]`。
   - 若仅派发 `blockDim < 满核` 个 tile，未分到 tile 的空闲核不会进入 child、永远不会
     向硬件屏障报到——哪怕拦住后续所有算子让空核发呆，**该算子自身就会硬死锁**。
   - 静态调度器 `blade/runtime/src/host/static_schedule.cpp:83-88` 已强约束
     `NATIVE_FULL_BARRIER_FLAG` 必须占满全部物理核（`totalTiles == blockDim`）。
   - 因此已将 `blade/graph/compile/cann_compiler.py` 的 `_check_mixed_child()` 收紧：
     - `mix_sync == "full"`：必须占满物理 1:2 全核（`blocks == min(physical_cubes, physical_vectors // 2)`）；
     - `mix_sync == "none"`：允许按 tiling 缩放（`0 < blocks <= min(cubes, vectors // 2)`）。
2. **满核 MIX + `sync_all=True`（本次实际路径）的死锁防线与待确认点**
   - 跨队列成环：`static_schedule.cpp` 的 `canReachNativeBarriers()` 将全核屏障缩点判环，
     带权调优（`static_tune`）成环时自动回退基线；
   - 同组 AIC/2×AIV 错位：`static_counter_layout.h` 自动插入 `MixGroupRendezvous`；
   - **真机必测项**：`static_cohort.h:203-206` 的 `vectorFlagReserved` 仅检查了 `VEC`
     未检查 `MIX`（虽有 `eventUsers` 禁止交叠）。真机验证通过后，需在**开启 `static_tune`
     + 持续多轮并发**下压测，确认 MIX 硬件 `SyncAll` 与前后硬件 cohort 无 event/flag 串扰。
   - 后续若接入 `mix_sync == "none"` 的非满核 MIX 算子，需注意 `_link_mixed_child`
     目前未做 `_link_child` 那样的 `llvm-objdump` 跨核同步审计，完全依赖 SDK 上报的
     `ascendc_op_with_syncall`。

### 10.3 后续扩展方案：若未来出现“非满核 MIX + `SyncAll`”算子

如果后续遇到 SDK 编译出 `blockDim < 物理满核` 且带 `SyncAll` 的 MIX child，调度器单纯
“拦住后续算子”无法解死锁，可选以下两条路线：

| 维度 | Plan A（优先）：wrapper 空 tile 假跑补 `SyncAll` | Plan B（通用）：接入 `native_sync.h` 软件 epoch 屏障 |
| --- | --- | --- |
| 实现方式 | 在 `_link_mixed_child` 的 `dispatch.cpp` / adapter 里对 `blockIdx >= sdk_blocks` 插入空核分支，跳过 SDK helper 仅补发 `K` 次 `AscendC::SyncAll`，对外注册为满核 32-tile | 在 `_compile_adapter` 源码重编译时注入 `native_sync.h`（通过 `AscendC::SyncAll<bool>` 模板全特化替换为 GM epoch 屏障 `NativeSyncAll`），配合 `SCOPED_SYNC_NATIVE_FLAG` |
| 适用范围 | 仅限**编译期可确定固定次数 `K`** 且不在循环/条件分支内的 `SyncAll` | 支持循环/分支内任意次 `SyncAll`，前提是 SDK 调的是可特化的 `AscendC::SyncAll` |
| 空核利用率 | 空核被空 tile 占用，不能并发跑其他算子 | 空核完全释放，可并行执行图中其他算子 |
| 风险与复杂度 | **风险更低**：不改算子内部同步语义、调度层零改动（直接复用现有满核 `NATIVE_FULL_BARRIER_FLAG` 路径） | 需引入 `SCOPED_SYNC_NATIVE_FLAG`、GM epoch 槽位分配与 `dcci` 缓存一致性验证 |
| 必备门禁 | 1. 区分组内 MIX 同步与全核 `SyncAll`（含 `<true>`/`<false>`）；2. 静态/反汇编确认无循环/分支内 `SyncAll` 且次数 `K` 确定；3. 空核绝不进入 SDK helper | 编译出 `.o` 后用 `llvm-objdump -d` 审计，确认无绕过模板的残留硬件全核同步指令（`SET_CROSS_CORE`/`WAIT_FLAG_DEV` 等） |

**推荐演进策略**：
- 短期保持 `mix_sync == "full"` 仅放行满核；
- 未来真遇到非满核 + `SyncAll` 算子时，先反汇编看 `SyncAll` 调用形态：固定次数（无循环/分支）优先上 **Plan A**；若在循环/分支内，再上 **Plan B**。

### 10.4 其余待补项（非死锁）

- **28 核规格适配**：`quant_batch_matmul_v3.py` 的 `'mix': {'133904': 32}` 写死了 32 核，
  如需覆盖 28 核卡，参考 `mla_prolog_v3.py` 扩展为 `(28, 32)` 并探针核验；
- **启动期 session 自检**：在 `graph_backend.py` 增加逐 shape 的 target/draft session
  汇总日志或告警门禁，避免 `UnsupportedNativeCapture` 再次静默回退 SGLang 图。



### 9.4 验证环境的一个坑

`serve.sh` 的 `wait_cards_idle` 用 HBM 阈值（默认 12 GB）判断空闲，而邻居容器常驻占着
~78 GB，导致它在 util=0 时也一直等。`validate_mix_gate.sh` 现在给 serve.sh 传
`IDLE_HBM_MB=90000 WAIT_CARDS_TIMEOUT=600`，真正的准入判据是脚本自己的
"连续 3 次平均 util < 10%"。


### 9.5 验证时的一次环境碰撞

第 3 轮验证在 14:29 等到空闲后启动，14:32:59 launcher 被 **SIGKILL**（`Killed`，日志无
异常、无 OOM 文案），失败时 NPU0 HBM 57 GB、其余卡 ~5 GB，判断是邻居任务在启动窗口内
抢卡/抢内存导致（之前 Plan D 也记录过同类）。验证脚本已加 3 次重试，并在每次启动前
重新做 2 次 util 采样。
