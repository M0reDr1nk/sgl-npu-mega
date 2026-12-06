# 已知问题

面向 `sgl-npu-mega` 的 megakernel（MK）插件。每条记录包含现象、证据、影响范围、
已排除的原因和后续处理；实验数据在 `benchmark/agentx/reports/`，原始产物在
`benchmark/agentx/results/`（不入仓）。

状态：`OPEN` 未修复 / `RESOLVED` 已修复并注明分支与提交。

---

## MK-KI-001（RESOLVED）MK 稀疏路径输出错误 logits：索引器漏掉 Hadamard 旋转 + 非对称量化

**现象**

上下文（`kv_len`，不只是 prompt 长度）超过约 4096 token 后，MK target verify 的
输出与 SGLang 原生不一致，spec draft 几乎全部被拒：

- accept length 从健康值 ~3.0–3.6 掉到 **~1.03–1.10**（accept rate 0.5%–2%）；
- ITL p50 从 ~8.5 ms 升到 **35–48 ms**（步数变多 + 第二条慢路径）；
- 输出文本仍通顺、无 EOS/异常，因此**只看响应内容不会发现**；只有逐 token 对比或
  接受长度会暴露。

**触发条件（实测）**

| prompt / 场景 | 是否触发 | accept | 备注 |
| --- | --- | --- | --- |
| ISL 2048（prompt 2060） | 否 | 3.08 | MK 活跃 |
| ISL 4096（prompt 4108） | 是（从第一步就坏） | 1.21 | 4108 = 4096+12，跨过 32 页 |
| ISL 6144 / 8000 / 8192 / 8256 | 是 | 1.03–1.10 | 饱和，不随长度单调 |
| ISL 32768 / 122880 | 否 | 2.88 / 3.65 | 走 host fallback（`window_fits` 16k 上界），没进 MK |
| prompt 128 + 生成长文本 | 是 | 整体 2.15 | 生成到 token 3072–4095 已降到 1.52，≥4096 降到 1.06 |
| prompt 2048 + 生成 3072 | 是 | 整体 2.00 | 同上，说明是运行位置而非 prompt 长度 |

基线 `sglang_spec` 在所有长度上 accept 正常（2.4–3.6），所以是 MK 侧的问题。

**影响范围**

- `mega_spec_fused_draft`、`mega_spec_no_fuse_draft`、`mega_spec_sglang_draft`
  三种组合都复现（accept 均为 ~1.09），说明问题在 **target verify**，不是 fused
  draft；
- 任何 `kv_len > ~4096` 的 MK target 批次都可能返回错误 logits；当前部署
  （`CONTEXT_LENGTH=131072`、`window_fits=128*128`）默认会进入这个区间；
- 32k/120k 之所以“正常”，是因为 `window_fits` 把它们退回 host，并不是 MK 修好了。

**已排除**

- prefill 分块：ISL 4096（4108）和 8000（8012）都是单 chunk（< 8192），同样失败；
- `window_fits` / `steps-1` / block table 128 列：4108 时 block table 有 33 个有效页、
  95 个 -1，2048 时是 17/111，两种都大量走 -1 路径，不构成 32 页 cliff；
- TP 投票：去掉投票（`SGLANG_ASCEND_TP_VOTE=replicated`）后 accept 不变；
- fused draft graph：`mega_spec_no_fuse_draft` / `mega_spec_sglang_draft` 同样失败。

**根因假设（按优先级）**

1. `quant_lightning_indexer` / `kv_quant_sparse_flash_attention` 的 score/selection
   workspace 按页 stride（`Align(kSeqSize, s2BaseSize=128)`）组织，在 32 页（4096）
   边界之后 score 混叠，top-k 选到错误子集；扫描本身仍覆盖全部 KV（ITL 随长度继续
   上升可证），所以不是循环截断。capture 时 `kv_seq_len=8`、block table 清零，
   C++ tiling 由捕获几何固定，运行期 staging 的几何差异可能没有校验。
2. `quant_lightning_indexer_service_vector.h` 的 `TRUNK_LEN_6K=6144` 合并路径
   （`SCORE_T == uint32_t` 时选 6144）在 6144 处出现第二个 ITL 台阶和 accept 下限，
   是叠加在 1 之上的第二个问题。
3. top-k 预算 2048 在 >50% 上下文被丢弃时的选择质量下降——单独不足以解释，
   因为原生路径同样用 2048 预算，在 32768 上正常。

**为什么不能靠缩小支持范围解决**

把 `window_fits` 收到 32 页（4096）能立刻恢复正确性（前 4096 走 MK，之后 host
fallback），但 MK 在长上下文完全失效，与“megakernel 覆盖 decode/verify”的目标
冲突。用户已明确：**不接受仅缩小支持范围，需要重写修复算子/运行时**。

**后续（待较大改动）**

1. 在 `DSAIndexer.forward` 的 `quant_lightning_indexer` 之后 dump `topk_indices`
   与 score buffer（ISL 2048/4096/8192），与原生 `ascend_dsa_backend` 同 prompt
   对比：索引是否 ≥4096、与原生重合率；
2. 用 `optimized_tile_graph.dot`（capture 输出）确认 indexer/attention 的
   `tiles: 1` 是否意味着单核串行扫描 16k KV，以及 tiling 是否 kv_len 不变；
3. 按索引器 workspace 的实际 stride 重写（或增加 kv_len 依赖的 tiling），修掉
   4096 边界和 6144 trunk 合并；
4. 修复后用 `benchmark/agentx` 的 sweep（128…122880）和 2048+3072、128+4300
   两个跨边界用例回归，accept 必须在所有长度上接近原生。

**为什么有 16K 上下文限制（代码证据）**

`window_fits` 的 `128 * 128` 不是随手写的常量，而是当前 MK 图/算子契约的几何：

- `handoff.py` 的 `block_table_width=128`（432、538 行），`target_metadata.py`
  的 `pages = tl.arange(0, 128)`：block table 只预留 128 页；
- `operators/native/quant_lightning_indexer.py` 的 `key_stride0 = 128 * 128`
  （另有 `key_dequant_scale_stride0 = 128`）：注——这是单页 KV 的 stride（128 token
  × 128 维），不是 128 页上限，扩页表不需要改该常量；
- `docs/审核遗留.md` B29 已记录：历史 16K 上界是当时算子窗口，不是服务器上下文长度。

**2026-12-02 / 12-03 更正**：页表已通过 `policy.page_slots()` 按
`ceil(context_length / page_size)`（向上取 2 的幂，下限 128 页）参数化，对齐
SGLang 原生图捕获的页表宽度。12-02 KI-001 修复（`f03dec1`）后，12-03 Plan D 矩阵
已实测跑通 BS=1 256K（2048 页，ISL 16K–261120 均快于基线）与 BS=2 128K（1024 页，
全程 `replay_*`），且页表显存开销极小（256K×BS=8×8 步约 512 KB）。

**2026-12-02 更新**

develop 的 native migration 合并对 attention/handoff/indexer 有大改动，
4096 阈值行为需要重测确认。默认 `sweep` 的 ISL 8192 点即可判定：
accept 应回到 ~3.5。（历史上曾临时加过 `SGLANG_ASCEND_DUMP_TOPK_DIR` 抓 top-k，
因回放期图内 `topk_indices` 不可用且 KI-001 已靠 Hadamard 定位修复，该 hook 已移除。）

**2026-12-02 复测（默认套件，greedy）**

在同一棵树上重跑默认套件，**问题仍在**，而且门槛比 4096 更低：

| ISL（OSL 128） | 基线 accept | MK accept | MK ITL | 基线 ITL | MK 路由 |
| --- | --- | --- | --- | --- | --- |
| 128 | 3.08 | 3.34 | 7.49 | 10.05 | SHORT |
| 512 | 3.19 | 3.38 | 7.76 | 9.91 | SHORT |
| 2048 | 3.24 | **2.79** | 10.84 | 10.73 | GENERIC |
| 8192 | 3.40 | **1.03** | **30.37** | 10.01 | GENERIC |

- 分界线不是 4096，而是 `index_topk = 2048`：`target_route` 的 SHORT 条件要求
  `max(seq_len) + steps + 1 <= 2048`，超过就切到 GENERIC verify
  （`binding.py:243-247`）。2048 点已经切到 GENERIC，accept 2.79、ITL 与基线持平
  （没有任何收益），8192 点则彻底坏掉。
- `server.log` 同时出现 `dispatch=replay_target_verify_short` 和
  `dispatch=replay_target_verify`，与上述路由判断一致。
- 因此 **MK 当前真正可用的区间是 `kv_len ≤ 2032`**，不是 16K。

**2026-12-02 窗口参数化实验（已得出结论：无助于正确性）**

`block_table_width` 的三处硬编码（`sglang_bridge.py` 两个调用点、
`target_metadata.py` 的 `tl.arange(0, 128)`）改成读
`SGLANG_NPU_MK_PAGE_SLOTS`（默认 128，必须是 2 的幂），
`policy.window_fits` 的上界改为 `page_slots()*128`。分支
`codex/mk-page-slots-param`，rebase 到 develop `89481aa`（含
`FIXED_PREFIX_WINDOW` 与 `sglang_bridge` 改名）。

结果（rebase 后 greedy 复测，KI-001 修复前）：

| ISL | MK 页表窗口 | MK ITL | MK accept | 路由 |
| --- | --- | --- | --- | --- |
| 8192 | 128 页 | 30.76 | **1.03** | GENERIC |
| 32000 | 256 页（32K） | 32.20 | **1.03** | GENERIC |
| 32768 | 256 页（32K） | 10.80 | 3.37 | host 回退 |

- 页表参数化在机制上有效：slots=256 时服务能起、能跑 32000，说明窗口不是
  瓶颈；**错误出在 GENERIC verify 的数值/算子层**。
- 32000 与 32768 是同一台服务、几乎同长度的 A/B，唯一差别是 32768 越界退回
  host：GENERIC 32.20 ms/1.03 vs host 10.80 ms/3.37。同一长度差 3 倍，直接
  锁定路由。
- 所以当时（KI-001 未修前）16K 上界必须保留到 GENERIC verify 修好；**注（12-03）**：
  KI-001 已由 `f03dec1` 修复，`page_slots()` 默认跟随 `context_length` 对齐 SGLang
  并在 Plan D 矩阵中验证到 256K（BS=1）/ 128K（BS=2）。
- rebase 后短上下文结论不变：≤2032 token 时 ITL 7.71/8.06 vs 基线 10.05/9.91。
- 另有一次默认窗口运行在 2048→8192 过渡处设备级 coredump（TP7，Python 侧只有
  gloo 断连），未复现，先记为偶发。

**2026-12-02 根因与修复（RESOLVED）**

根因：MK 的 `DSAIndexer._quantize_indexer` 与原生 `dsa_npu_indexer.py` 有两处不一致：

1. **漏掉 Hadamard-128 旋转**。原生在量化 q/k 之前都做
   `x @ pool.indexer_hadamard_128`（`_quantize_npu_indexer_activation`，L51–65，
   调用点 L558/L720），所以 prefill 写进 `index_k_buffer` 的 K 是旋转后的；
   MK 不旋转，decode 就变成"未旋转的 Q 点积旋转过的 K"，打分退化成噪声。
2. **量化模式不一致**。原生用对称 `npu_dynamic_quant`；MK 用
   `npu_dynamic_quant_asymmetric` 且丢弃 offset，而消费端是
   `query_quant_mode=0 / key_quant_mode=0`（对称、零偏移）。

这解释了全部现象：≤2048 走 SHORT（稠密索引，不经过索引器）故正常；超过
`index_topk` 后 top-2048 近似随机抽样，退化程度与 `1-2048/kv_len` 一致；合成
探针没复现是因为探针里 q/k 都未旋转、彼此自洽。

修复：develop `f03dec1` 在 MK 里实现旋转而不是绕开它——`DSAIndexer` 注册
归一化 BF16 `_hadamard_128`，在对称量化前做 `F.linear(flat, H)`，并把
`_quantize_indexer` 换成对称 `npu_dynamic_quant`；配套给 `MatMulV3` 增加
`inner=128 / column=128` 变体，使 128 维旋转能进捕获图。

本分支先做过"把 `pool.indexer_hadamard_128` 置单位阵 + 对称量化"的中间实验，
用来确认根因（同样的 8192 恢复曲线），已被上述实现取代并删除。

验证：ISL 8192 从 ITL 30.87/accept 1.03 恢复到 **8.89/3.23**（基线 10.01/3.40）；
2048 从 10.29/2.92 到 8.93/3.37；3391、512 均正常；needle start/middle 的 accept
与原生完全一致（6.4 / 8.0）。

**2026-12-02 定位记录**

- **不是断崖，是连续退化**：2048:2.92 → 2560:2.40 → 3072:2.03 → 3584:1.32 →
  4096:1.15 → 6144:1.03 → 8192:1.03，和 `index_topk/kv_len` 同构。
- **3391 token 起输出就乱码**：needle 探针（start/middle/end 三个深度埋口令）
  MK 三条全乱码、只在 middle 偶然吐出码；原生三条全部命中且通顺（accept 6.4–8.0）。
- **是 decode 本身**：`mega_nospec` 在 20401 token 下从第一个 token 乱码，原生正常。
- **排除**：页表窗口（128→2048 页无变化）、录图 `kv_len`（8191 无变化）、fused
  draft（原生 draft 仍 1.03）、staging（离线验证 20400 token 写出 160 页且
  `kv_seq_len` 正确）、indexer 的页映射/长上下文/scale 布局（三个合成探针全对）。
- **剩余嫌疑**：交给 sparse attention 的那 2048 个索引的**值**（真实输入下），
  或 attention 用索引读 paged KV 的路径。SHORT 路由用稠密索引，从不走这条链路。
- **验证开关（已实现未跑）**：`SGLANG_NPU_MK_DENSE_WINDOW=1` 把索引换成每行最近
  2048 个位置；恢复则锅在索引器，不恢复则锅在 attention。
- 回放期 top-k dump 不可用：图内 `topk_indices` 在 capture 时为空指针。

**证据**

- `benchmark/agentx/results/20261202_round2/`（四模式对照）
- `benchmark/agentx/results/20261202_novote/`（bisect：4096/6144/8000/8256）
- `benchmark/agentx/results/20261202_pos_repro2/`（2048+3072、128+4300）
- `docs/审核遗留.md` B29（16384 是当时的算子窗口，不是服务器上下文）

---

## MK-KI-002（RESOLVED in code，待运行时确认）`mega_spec_no_fuse_draft` 的逐步 draft

**现象**

当前 develop 上 `open_role` 对 `role == "nextn" and draft_mode() == "native"`
直接 `Decline`，而 `SGLANG_NPU_FUSE_DRAFT_DECODE=0` 就是 `native`。因此
`mega_spec_no_fuse_draft` 与 `mega_spec_sglang_draft` 的行为相同（实测 8192 的
accept 都是 1.095、ITL 42.31/42.59），并不存在“MK draft 逐步执行”的路径。

**影响**

launch 模式矩阵里的“逐步 MK draft”名不副实；用它做 A/B 会误判。真正的逐步
MK draft（`install_draft_step`）在 develop 的 `plugin.py` 里已经不再安装。

**后续 / 状态（2026-12-02）**

develop 合并后已恢复：`sgl_npu_mega/__init__.py` 的 `register()` 重新安装
`install_draft_step`；`binding.open_role` 只在 `not mk_draft_enabled()` 时拒绝
nextn；`graph_backend` 对 `nextn` 且非 `decode_loop` 返回 None，由
`integration/draft_step.py` 逐步替换一个 draft step。代码路径已具备，待一轮
`mega_spec_no_fuse_draft` quick run 确认 `replay_draft_decode_step` 命中。

---

## MK-KI-003（RESOLVED）每步 TP 投票的 host 开销

**现象**

每个 decode/verify step 在选图之前做两次 TP 组 gloo `all_reduce(MIN)`（target
route + draft admit），即使结论是回退 host 也照做。profile 显示 16 次 / 65 ms
（8 个 verify step，约 4 ms/次）；实测 2048 的 ITL 从 12.19 降到 8.46 ms，
32768 从 15.17 降到 11.54 ms（基线 11.82）。

**修复**

分支 `codex/npu-mk-tp-vote`，提交 `97ac484`，已合入 `codex/agentx-benchmark`
（`9e614d7`）。`SGLANG_ASCEND_TP_VOTE`：`replicated`（非 PD 默认，跳过全部
逐步投票）、`auto`（只跳过 replicated 的 HOST/拒绝决定）、`always`（旧行为，
PD decode 强制）。draft 侧对应 `replicated_draft_decline`。

**注意**

`auto` 只消除 host fallback 路径的投票；MK 活跃路径要跳过投票需
`replicated`，前提是单机非 PD、所有路由输入 replicated。PD/多实例场景保持
`always`。

---

## MK-KI-004（OPEN）L2 数值等价门禁失败：greedy 回放与基线不能逐 token 对齐

**现象**

2026-12-02 默认套件用 25 条固定 prompt（`benchmark/agentx/prompts/accuracy_prompts.jsonl`）
做 greedy 回放（`temperature=0, top_k=1`，每个 prompt 160 token）：

| 指标 | 结果 | 门禁（DESIGN 5.2） |
| --- | --- | --- |
| exact match | 1/25（0.04） | 25/25 |
| 平均 token match | 0.2008 | 100% |
| 平均共同前缀 | 30.3 token | – |
| 共同前缀 `\|Δlogprob\|` 均值 / 最大 | 0.078 / 0.344（个别 0.86） | ≤1e-6 |

输出文本连贯、无 EOS 或截断，accept 3.664（基线 3.484），所以**不是** KI-001
那种塌陷，而是“logits 接近但不相同，在近邻 token 上翻转后轨迹整体分叉”。

**关键证据**

- 多数 prompt 的共同前缀上 `\|Δlogprob\|` 只有 0.02–0.03（如
  `code_cpp_reverse` 87 token 前缀 0.0287），属正常 kernel 数值差；
- 少数 prompt 第 0–1 个 token 就分叉且语义完全不同：
  `translate`（基线先复述任务、MK 直接给译文）、`code_rust_lifetime`、
  `debug_python`，`\|Δlogprob\|` 到 0.86。首 token 的 logprob 说明这是“两个
  高概率 token 互换”，不是崩坏：`translate` 基线 -0.631 / MK -0.696；
  `code_rust_lifetime` -0.594 / -1.072；`debug_python` -1.965 / -2.063。
  即 MK 的 logits 与原生相差 1e-2 量级，足够翻转 greedy 的近邻选择。
- 2026-12-01 的“8 条 exact 全一致”来自 native migration 合入前的树；当前树
  不再满足 L2。

**影响**

- L2 是“改动不得改变输出”的硬门禁；当前树不能宣称数值等价。
- 不改变“MK 短上下文更快”的性能结论（accept 与吞吐都正常）。

**下一步**

1. 跑 `sglang_nospec` vs `mega_nospec`（无投机）的同一组 25 prompt：若同样分叉，
   问题在 target 的 attention/indexer 数值；若一致，问题在 spec（draft/verify）
   拼装。这是最快的二分。
2. 对第 0–1 token 就分叉的 prompt dump 首 token 的 top-5 logits 与
   `kv_seq_len`，确认是否落在 SHORT 路由里、logits 差距有多大。
3. 判定标准需要重新定义：要求 greedy 逐 token 相同等于要求两套 kernel
   **逐位相同**，对重写的 attention/MoE 不现实。建议 L2 改成
   “共同前缀 `\|Δlogprob\|` ≤ 1e-2” + “模型质量（GSM8K 等）与基线同分”，
   token 一致率只作诊断指标。改动门禁前先跑第 1 步确认差异来自 target 数值
   而不是拼装 bug。

**2026-12-02 rebase 后复测状态**

rebase 到 develop `89481aa` 后，性能阶段在 8192 点遇到设备级 coredump，套件
没跑到 accuracy，因此**当前树还没有新的 L2 数据**。上面的 1/25 结论来自
rebase 前的 `codex/npu-mk-long-context`。重新测时注意：8192 点会同时暴露
KI-001，先把窗口收在 128 页、只跑 ≤2048 的 prompt 才能干净地测 target 数值。

**证据**

- `benchmark/agentx/results/20261202_default/accuracy/accuracy_compare.md`

---

## MK-KI-005（RESOLVED）索引器的 Hadamard 旋转在 MK 里没有实现（由 develop f03dec1 关闭）

原先 KI-001 用"把 `pool.indexer_hadamard_128` 换成单位阵"绕开了旋转，代价是
放弃旋转带来的量化保真度（Hadamard 让 128 维激活的动态范围更均匀，per-token FP8
误差更小）。

develop `f03dec1` 已按下面的方式真正实现，本条关闭：

- `DSAIndexer` 注册归一化 BF16 `_hadamard_128`，量化前 `F.linear(flat, H)`；
- `operators/native/matmul_v3.py` 新增 `_HADAMARD_128` 变体
  （`row=1..1024, inner=128, column=128`），使 128 维矩阵乘可以进捕获图。

验收（已由 f03dec1 满足）：needle start/middle 的 accept 与原生一致，且 8192 的
accept ≥ 3.2、ITL ≤ 9 ms。

> 注：capture 期设备化崩溃已由 `c0a5eb1` 修复，临时单位阵规避开关已移除（见 KI-006）。

---

## MK-KI-006（RESOLVED）capture 期 `prepare_hadamard` 崩溃与单位阵规避开关残留

**现象**：
1. 早期 MK 启动时在 capture 内惰性创建 128×128 Hadamard 矩阵，Blade 以 meta 张量追踪，
   `_create_hadamard_128_cpu().to(device=...)` 抛 `Cannot copy out of meta tensor`，
   scheduler 初始化失败；Plan D 当时用临时开关 `SGLANG_NPU_MK_IDENTITY_HADAMARD=1`
   将两边改为单位阵规避。
2. 后续 `c0a5eb1` 已在 `preprocess_weights` 阶段调用 `DSAIndexer.prepare_hadamard()`，
   在 capture 前将 `_hadamard_128` 落到 NPU，capture 崩溃已解决；但 `9872b2e` 合入的
   `SGLANG_NPU_MK_IDENTITY_HADAMARD` 开关只改了 prefill 侧 `pool.indexer_hadamard_128`，
   未改 MK 侧 `DSAIndexer`。一旦运行环境继续传 `SGLANG_NPU_MK_IDENTITY_HADAMARD=1`，
   prefill 写未旋转 K、MK 用旋转 Q，长上下文（32K/64K）accept 掉到 `1.016–1.037`
   （反向 KI-001）。

**修复**：
- `c0a5eb1`：在 `Glm52Attention.preprocess_weights`（target 与 MTP draft 均调用）提前
  调用 `self.indexer.prepare_hadamard(...)`，capture 前完成设备侧 Hadamard-128 构造；
- 本次提交：彻底移除 `policy.identity_hadamard()` 与 `binding.open_role` 中覆盖
  `pool.indexer_hadamard_128` 的逻辑，两端统一走真实 Hadamard-128 旋转。

**注意**：部署/测试脚本不再传 `SGLANG_NPU_MK_IDENTITY_HADAMARD=1`（现已无效且不应存在）。

---

## MK-KI-007（OPEN）BS≥4 的图捕获/显存边界：capture abort 与运行期 OOM

**现象**（2026-12-03 矩阵，MEM 0.75/0.80，TP=8，greedy）：

| 配置 | 结果 |
| --- | --- |
| ctx=65536 / BS=4 / MTP=3 | capture 推进中 `[PK_ASSERT] blade/builder/include/memory/buffer_manager.h:44` → `Fatal Python error: Aborted`，scheduler exit=-6，3 次重试全失败 |
| ctx=32768 / BS=8 / MTP=3 | 同上（捕获 56 条后 abort，两次重试同样失败） |
| ctx=32768 / BS=8 / MTP=5 | 启动 2020 s 成功，ISL=4096 点 NPU OOM（需 758 MiB，剩 218 MiB） |
| ctx=32768 / BS=8 / MTP=7 | 启动 1021 s 成功，ISL=1024 点 NPU OOM（需 74 MiB，剩 37.8 MiB） |

同配置 sglang 基线全部正常。BS=1（256K）与 BS=2（128K）三档 MTP 均完整跑通。

**影响范围**：MK 在 BS≥8 时不可用；BS=4 能否启动取决于 MTP 与运行点，mtp3 不可用。
启动时间随 BS 线性增长（bs1 ≈ 11–14 min，bs4 ≈ 19–26 min，bs8 ≈ 17–34 min）。

**后续**：裁剪 `CUDA_GRAPH_BS` 子集、复用 capture buffer、或在捕获前做显存预算检查；
在此之前容量表不能把 BS≥4 的 MK 算作可交付配置。

---

## MK-KI-008（RESOLVED）拆条：`host_verify` 不是独立问题

Plan D 初写时把三件事捆成一条 OPEN。它们不是同一个根因，后续分别并入 KI-010 / KI-009。

`dispatch=host_verify` 只是 `target_route` 返回 `HOST` 时的首次命中日志
（`binding.py`：`hit("host_verify")`），本身不是缺陷。常见触发：该 shape 没有 MK
session（`generic_ready=False`）、非 greedy、`window_fits` 越界、shape 不匹配。
`hit()` 每个路由只打一次，不能当回退频率。

| 原现象 | 归属 | 状态 |
| --- | --- | --- |
| BS≥4 日志出现 `host_verify` | KI-010：size≥3 的 target verify 建图失败 → `generic_ready=False` → HOST | RESOLVED（MIX 门控修好后 `host_verify=0`） |
| BS=4/8 短 ISL（512/4096）ITL 暴涨 | KI-009 A：`static_tune` 叠在首测点 | OPEN（无效数据，预热后复测） |
| BS=2 长 ISL（32K/64K）变慢 | KI-009 B：全程 `replay_*`，没有 `host_verify` | OPEN（待 kernel profile） |

MIX 真机验证（`results/mix_gate_validate5`）已确认：建图成功后 `host_verify=0`，
dispatch 为 `replay_target_verify_short`。同点 ITL/TTFT 仍高，那是 KI-009 A
（首点、未预热）的复测，不是新问题；见下。

---

## MK-KI-009（RESOLVED）显著数据异常点目录——B/C decode 异常由多波请求口径解释

2026-12-03 Plan D 矩阵（159 点）里，以下点的数据不可直接用于性能结论，按性质分三类。
原始产物在 `benchmark/agentx/results/20261202_matrix_planD/`，报告见
`benchmark/agentx/reports/2026-12-03-planD-matrix-paused.md`。A/B 两类原先混在
KI-008 里，与 `host_verify` / MIX 建图失败（KI-010）无关。

### A 类：首点被 blade 静态调优污染（需预热后复测）

| 组 | 点 | 基线 avg/p50 ms | MK avg/p50 ms | TTFT p50 基线/MK | 证据 |
| --- | --- | --- | --- | --- | --- |
| BS=4 mtp5 | ISL 512 | 18.3 / 18.0 | 42.3 / 36.6 | 995 / 5511 | 7 组 `static_tune` 落在该点时间窗内 |
| BS=4 mtp7 | ISL 512 | 12.2 / 12.6 | 45.8 / 39.1 | 1047 / 3005 | 4 组 `static_tune`（graph 10/2/6/8）落在该点窗口内 |
| BS=4 mtp5 | ISL 4096 | 12.4 / 11.8 | 53.6 / 66.5 | 2662 / 2054 | 6 组 `static_tune`（graph 9/1/11/3/5/7）落在窗口内 |
| BS=4 mtp7 | ISL 4096 | 13.0 / 12.6 | 57.0 / 56.5 | 1897 / 2057 | 6 组 `static_tune`（graph 9/1/11/3/5/7）落在窗口内 |
| BS=8 mtp5 | ISL 512 | 24.8 / 27.0 | 92.1 / 101.6 | 2141 / 4598 | 7 组 `static_tune` 落在窗口内 |
| BS=8 mtp7 | ISL 512 | 22.1 / 23.6 | 71.5 / 67.2 | 1915 / 4927 | 6 组 `static_tune`（graph 6/8/12/16 等）落在窗口内 |

判读：BS=4 的 12 组调优**全部**发生在启动后首两个测量点内；BS=8 的 13 组调优同样集中在
第一个点。紧随其后的 ISL=1024（BS=4/BS=8）就恢复到 +1.6%~+2.4%，与"调优完成后干净"一致。
**处理**：这些点标记为无效数据；复测时先跑一次同 shape 预热（或让 `static_tune` 结果落盘
复用），再开始正式测量，并至少带上 16384 作为对照（Plan D 里该点已恢复）。

**2026-12-03 MIX 后同点复测（原误开为 KI-011）**：`mix_gate_validate5` 测的就是上表
BS=4 mtp5 ISL=4096。MIX 修好后 verify 进了图（`host_verify=0`），ITL 从 Plan D 的
53.6/66.5 降到 28.4/30.3（基线 17.7/17.4），TTFT p50 2341 vs 1157。调优虽在 ready
之前结束，但这次仍是该服务的**唯一测量点**、8 请求、没有同 shape 预热、没有 16384
对照——不满足上面的复测条件，不能据此开新问题，也不能下“MIX kernel 本身慢”的结论。
后续仍按 A 类：预热后测 4096 + 16384。

### B 类：真实变慢，原因未定位

| 组 | 点 | 基线 avg/p50/p99 | MK avg/p50/p99 | 说明 |
| --- | --- | --- | --- | --- |
| BS=2 mtp3 | ISL 32768 | 18.0 / 18.2 / 24.9 | 28.3 / 32.2 / 38.5 | avg +57% |
| BS=2 mtp3 | ISL 65536 | 31.2 / 29.9 / 53.2 | 45.2 / 35.7 / 98.5 | avg +45%，长尾更差 |
| BS=2 mtp5 | ISL 32768 | 18.4 / 17.4 / 29.1 | 27.8 / 31.8 / 38.5 | avg +51% |

同一 BS/上下文下 mtp7 持平（17.7 vs 17.8），BS=1 的 131072 还更快（8.74 vs 10.67），
所以不是"长上下文必然慢"，更像 MTP 相关的 draft/verify 路径差异。调优时间线已排除
（这些点都在最后一次 `static_tune` 之后）。2026-12-03 后续复测把 65536 定位为
4 请求下 chunked prefill 与 decode 交错造成的测量放大，见本节末「新版本复测」。

### C 类：分布异常但吞吐相同（记录，不当作回退）

| 组 | 点 | 基线 avg/p50/p99 | MK avg/p50/p99 | 说明 |
| --- | --- | --- | --- | --- |
| BS=2 mtp3 | ISL 130048 | 78.2 / 57.7 / 184.0 | 77.4 / 98.3 / 102.4 | avg 相同；基线是长尾，MK 是均匀慢 |
| BS=2 mtp7 | ISL 130048 | 77.6 / 57.1 / 183.7 | 77.2 / 98.2 / 103.2 | 同上 |

结论：这两个点只能用 avg/p99 比较，p50 会得出相反的结论。是否可接受取决于业务对尾延迟
的要求，先记录。

### 2026-12-03 新版本复测（accept 修复后）

插件 `015ad80` 移除半接线的 `SGLANG_NPU_MK_IDENTITY_HADAMARD` 后，长上下文 accept
恢复到 2.79–3.05。BS=2 / MTP=3 三个点重测（先做同 ISL 预热排除 `static_tune`）：

| 点 | 本次 ITL avg/p50/p99 | accept | 基线 ITL | 变化 |
| --- | --- | --- | --- | --- |
| ISL 32768 | 18.13 / 18.16 / 26.22 | 2.789 | 17.99 / 18.19 / 24.85 | **+0.8%** |
| ISL 65536 | 44.71 / 35.41 / 97.49 | 2.936 | 31.21 / 29.92 / 53.21 | **+43.3%** |
| ISL 130048 | 54.67 / 55.59 / 96.20 | 3.045 | 78.15 / 57.68 / 184.02 | **-30.1%** |

- **B 类 ISL 32768 已恢复基线**，不再是回退点。
- **B 类 ISL 65536 的 4 请求 +43.3% 是测试口径放大，不是纯 decode kernel 回退**。
  同服务只把请求数从 4 改为 2（ISL/OSL/并发不变），三次结果为
  29.55/29.59/29.67 ms（p99 48.34/48.39/48.57），已回到基线 31.21 ms。
  2 请求的前两个 payload hash 与 4 请求相同，`static_tune` 保持 48 行不变。
  4 请求时后两个 65536 prompt 的 8 个 8192 chunk prefill 会插入前两个请求的 decode，
  拉高 ITL/p99；该点不再按 kernel 性能回退跟踪。
- **C 类 ISL 130048 的 decode 已优于基线**，但 TTFT p50 17.6 s vs 11.97 s（+47.2%），
  需要单独归入 prefill/TTFT 观察项。
- 65536 / OSL16 profile：draft decode 图几乎全部由一次 HCCL allreduce 组占据
  （rank0 9.46/11.76 ms，图 wall 10.58/12.86 ms），计算 kernel 均 <0.1 ms；
  target verify 图也以 allreduce 等待为主。后续 32768 两请求 profile 同样出现
  38–72 ms 的 allreduce span，说明该等待不是 64K 特有，包含 profile 开销和 rank
  偏斜，不能单独作为 64K 根因。

完整记录与 profile 路径：
`benchmark/agentx/reports/2026-12-03-ki009-bc-bs2-mtp3-remeasure.md`。

### 2026-12-04 一波请求全量复测（RESOLVED）

`0875e37` 把 BS>1 的 sweep 请求数改成等于并发（BS=2 时 2 请求），在远端容器
`l30075062_mega_oss` 重跑 MK 和 `sglang_spec` 基线。MK 先做同 ISL 预热，
`static_tune` 从 16 行增到 64 行后保持稳定。

| ISL | MK ITL avg | 基线 ITL avg | MK vs 基线 | 昨天 MK vs 基线 |
| --- | --- | --- | --- | --- |
| 512 | 8.68 | 10.89 | -20.3% | -0.1% |
| 1024 | 9.74 | 12.12 | -19.6% | -9.9% |
| 4096 | 9.64 | 11.24 | -14.3% | -1.6% |
| 16384 | 11.40 | 12.07 | -5.6% | -5.0% |
| 32768 | 17.81 | 18.18 | **-2.0%** | **+57.3%** |
| 65536 | 29.77 | 29.87 | **-0.4%** | **+44.7%** |
| 130048 | 52.41 | 53.69 | -2.4% | -1.0% |

- **B 类 32768/65536 回退消失**：一波口径下 MK 与基线持平或略快，昨天的
  +57.3% / +44.7% 来自 `requests > concurrency` 的 prefill/decode 交错。
- **C 类 130048 也恢复**：MK 52.41 vs 基线 53.69，p99 93.75 vs 94.56。
- 新 MK 在所有 ISL 上都不慢于同口径基线；短 ISL 快 14–20%。
- 旧 Plan D 的 BS=2 decode 数据不再用于结论；后续矩阵必须保持
  `requests == concurrency`（BS=1 仍为 4 条串行）。
- 新发现短 ISL TTFT 高于基线，单独记录为 **MK-KI-012**。

完整记录：
`benchmark/agentx/reports/2026-12-04-planD-bs2-mtp3-one-wave.md`。

---

## MK-KI-010（RESOLVED）BS≥4 时 size≥3 的 target verify 图捕获失败且不重试——该 shape 的 verify 全程回落 SGLang 图

这就是 Plan D 里 BS≥4 `dispatch=host_verify` 的根因（原写在 KI-008）。capture 失败后
没有 MK session，`target_route` 只能返回 HOST，日志打 `host_verify`，verify 走
`super().replay`。

**现象**（BS=4/BS=8 的 MK 服务日志，每个 rank 一致）：

```
target pass（Capture target verify NPU graph）：
  size=1,2 : generic=True  short=True
  size>=3  : generic=False short=False，并打印
             Ascend MK target_verify uses the original graph:
               QuantBatchMatmulV3 has no matching compiled tile contract
             Ascend MK target_verify_short uses the original graph: 同上
draft pass（随后 Capture draft decode）：
  所有 size 均 generic=True short=True
```

日志里同一 size 出现"先 False 后 True"的两条 capture 记录，**后者是 draft 角色**，
不是 target 重试——target verify 对 size≥3 只捕获一次，失败后没有第二次机会。

**后果**：size≥3 的 target verify 没有 MK session，`target_route` 只能返回 HOST，
整段 verify 走 SGLang NPU 图（`super().replay`）。BS=4 的实测可以佐证：
`replay_target_verify` 首次命中发生在 05:29:06，当时 `#running-req: 2`——
即只有批次缩到 ≤2 个请求时才第一次进 MK verify。

**影响**：
- BS≥4 的 `mega_spec_fused_draft` 数据实际上是 **MK draft + SGLang verify** 的混合路径，
  不能代表 MK target verify 的性能；BS=1/BS=2 才是全路径 MK；
- BS=4 去掉首点污染后的 +2% 与基线持平，也与此吻合（verify 回来了，但走的是 SGLang 图）。

**根因（已定位）**：见下节的 host 探针结果——M>16 时 CANN 生成 MIX kernel，blade 拒绝。

**算子实现分析（已定位到具体条件）**：host 侧直接调 `_prepare` 复现了阈值：

| 调用 | M=6/8/12/16 | M=18/24/32/48 |
| --- | --- | --- |
| `_NZ_MATMUL`（kv_a：K=6144，N=576，FP32 输出） | OK（tiling_key=131088，blocks=18，独立 Cube child） | `UnsupportedCANNChild: Unverified MIX child synchronization or engine geometry` |
| 同上，`core_num=16` | — | 仍失败 |
| 同上，`core_num=8` | — | **OK**（M=18/24/32 已确认，SDK 改走独立 Cube child） |

也就是说：M≤16 时 SDK 生成独立 Cube kernel，blade 能验证；M>16 时 SDK 改生成
MIX（cube+vector，taskRation=1:2）kernel，blade 以"未验证的 MIX 同步/引擎几何"为由拒绝。
失败点在 `blade/graph/compile/cann_compiler.py` 的 MIX 校验分支，而不是
`_emit_coarse_plan` 的 block 白名单（后者在 M=6..32 时 blocks 都是 18）。

**修复路线（已定）**：补齐 blade 的 MIX child 校验，方案见
`benchmark/agentx/reports/2026-12-03-mix-child-verification-plan.md`。

- 关键判断：MIX 的链接链路（`_link_mixed_child`、adapter/dispatch 编译）其实已存在，
  缺的是 `compile_child` 里 5 项校验的"满核几何"假设（`blockDim == min(cubes, vectors//2)`），
  对小 N（576 → blockDim 由 tiling 决定为 18）几乎必然不成立；
- 改为"与 tiling 一致、且不超过物理资源"的校验，保留 sync/key/commands 约束；
- 备选（已验证不可通用）：`core_num=8` 能让 kv_a f32 在 M=18..128 走独立 Cube，
  但 q_a 的 BF16 变体仍失败，所以只作为性能对照手段，不作为主线修复。

**性能注意**：`core_num=8` 只用 8 个 Cube core，可能影响 M≤16 或大 M 的吞吐；建议按
row 分组（≤16 用默认，>16 用 8 核）并实测。

**修复与验证（2026-12-03）**：
- blade：MIX 门控接受按 tiling 缩放的 block 数，sync-all 时要求满物理 1:2 lanes
  （megakernel `e2193922f`）；
- 插件：`_NZ_MATMUL` 声明 `allow_sync_all=True`，`_NZ_MATMUL_BF16` 补回 `mix` coarse key；
- host 探针：kv_a / q_a bf16 / q_b f32 的 `_prepare` 在 M=16…128 全部通过；
- 真机（`results/mix_gate_validate5`，ctx=65536 / BS=4 / MTP=5）：
  size=4 与 size=3 均 `generic=True` 建图成功，8 rank 一致；`uses the original graph`=0、
  `host_verify`=0；dispatch 首次命中 `replay_target_verify_short` + `replay_draft_decode`；
  ISL=4096 点的 accept 3.024 vs 基线 2.915（+0.11，门限 0.2 内）。
- **功能问题关闭**。同点 ITL/TTFT 仍高于基线，归 KI-009 A（首点未预热），不是新问题。

---

## MK-KI-011（RESOLVED）并入 KI-009 A：不是新的性能问题

`mix_gate_validate5` 的测点就是 KI-009 A 目录里的 **BS=4 mtp5 ISL=4096**。

相对 Plan D 只多了两件事：MIX 修好后 verify 真正进 MK，以及 `static_tune` 挪到了
ready 之前。ITL 从 66 ms 降到 28 ms，说明 KI-010 混合路径 + 调优窗口叠加上去了；
但这次仍是该次启动的**首点且唯一一点**（8 请求、无同 shape 预热、无 16384 对照）。
Plan D 里同一组紧随其后的 1024/16384 已恢复到 +2%~+5%，A 类处理本来就是
“预热后再测，不要用首点下结论”。

因此不构成独立 OPEN。数字留在 KI-009 A 的 MIX 复测注记里；要判断进图后的 MK
是否真慢，仍按 A 类复测。KI-009 B（BS=2 长 ISL）与此无关。

---

## MK-KI-012（OPEN）短 ISL 下 MK TTFT 高于同口径基线

**现象**：2026-12-04 一波请求复测（BS=2 / MTP=3，`requests=concurrency=2`）中，
MK 的 ITL 全面不慢于基线，但短 ISL 的 TTFT p50 明显更高：

| ISL | MK TTFT p50 | 基线 TTFT p50 | 变化 |
| --- | --- | --- | --- |
| 512 | 652 ms | 468 ms | **+39.3%** |
| 1024 | 637 ms | 440 ms | **+44.8%** |
| 4096 | 1422 ms | 1148 ms | **+23.9%** |
| 16384 | 3220 ms | 3049 ms | +5.6% |
| 32768 | 5320 ms | 5153 ms | +3.2% |
| 65536 | 9633 ms | 9441 ms | +2.0% |
| 130048 | 17845 ms | 17748 ms | +0.5% |

**影响**：短 prompt 的端到端首 token 延迟落后基线约 24–45%；长上下文收敛到 2% 以内。
ITL/accept 正常，因此不是 decode 路径回退，也不影响 KI-009 的 decode 结论。

**已排除**：输入数据与基线同 hash；服务端 `requests=concurrency=2`，没有下一波
prefill 插入 decode；`static_tune` 已预热完成。

**待查**：首波调度/MK 初始化或 capture 路径、prefill 侧 host 开销、以及 TTFT 统计是否
只被第一条请求拉高。需要带 host 时间线的 profile 或逐请求 TTFT 分布，而不是只看 p50。

---

## MK-KI-013（OPEN）`_Glm52ModelCore.forward` 类型注解与实际返回不一致

**现象**：`sgl_npu_mega/models/glm52/glm5_2_model.py` 的 `_Glm52ModelCore.forward`
标注返回 `Tuple[Tensor, Tensor]`，实际只返回 final norm 后的 `hidden_states`
（单个 `Tensor`）。唯一调用方 `Glm52MegaModel.forward` 也按单值接收。

**证据**：

- `glm5_2_model.py:132`：`-> Tuple[Tensor, Tensor]`
- `glm5_2_model.py:155`：`return hidden_states`
- `glm5_2_model.py:227`：`hidden_states = self.model(...)`

**影响**：无运行时影响；但类型检查器和读者会误以为需要解包两个值。这类注解偏差
不在 pylint 现有规则覆盖范围内，是 2026-12-06 补 docstring 时人工核对的副产物。

**扫描范围**：同日对 `sgl_npu_mega` 做 AST 扫描，检查两类偏差：

1. 标注 `Tuple[...]` / `tuple[...]`，但所有 `return` 都不是元组；
2. 标注非 `Optional`，却存在裸 `return` / `return None`。

仅确认本条目为真实偏差；`policy._server_geometry` 返回的是元组变量，
`Glm52MTPModel.forward` 转发的是元组返回值，均属扫描误报。

**后续**：将注解改为 `-> Tensor`（行为与调用方都按单值）；若设计上本应返回
`(hidden_states, residual)`，则需先改实现和调用方。修改时同步检查 `Tuple`
import 是否变为未使用。

---

## 附：基准测试必须用 greedy

`binding.py` 的 `target_route` 用 `greedy(batch)` 做门控。temperature > 0 时
target 直接走 HOST，**测到的不是 MK**。2026-12-01 第一版报告（默认采样
temperature 1.0）的性能结论受此影响，以 2026-12-02 的 greedy 数据为准。
`bench_perf.sh` 默认保留服务端采样；需要测 MK 时用
`PERF_EXTRA_INPUTS="temperature:0 top_k:1"`。
