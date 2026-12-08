# 服务启动 / 编译耗时记录（mega，2026-12-07）

记录 mega_perf_mtp5 各 group 的服务启动时间，以及 megakernel 编译缓存的实际命中情况。
这是落地部署需要关注的固定成本：**每次 server 启动都要 8–21 分钟**，其中绝大部分是 kernel 编译/图捕获。

## 1. 实测启动耗时

数据来自 `results/20261207_191353_mega_perf_mtp5/servers/*/server.log` 的首条日志与 ready 行
（`The server is fired up`），环境：GLM-5.3、MTP=5、mem=0.75、8 卡、单机。

| group | ctx | 首条日志 | ready | 耗时 | 备注 |
| --- | ---: | --- | --- | ---: | --- |
| bs1 | 262144 | 19:14:53 | 19:23:05 | **8.2 min** | 首次启动，kernel cache 冷 |
| bs2 | 262144 | 19:45:54 | 19:55:46 | **9.9 min** | |
| bs4 | 262144 | 22:27:20 | 22:40:47 | **13.5 min** | 之前有两次启动失败（HBM 未释放 / 内存不均） |
| bs8 | 262144 → 65536 | 22:52:05 | 23:30:40（第二次 ready） | **约 31 min** | 两次尝试：首次 262144 启动 20.9 min，首请求 OOM；改 65536 后再次启动 10.0 min（复用了已编 kernel），另含约 6 min 停止/重启间隔，墙钟约 38.6 min |
| bs16 | 32768 | 23:41:49 | —（三次均失败） | **未就绪** | ① 40 min `load_timeout` 超时（捕获 8/16，249 s/batch）；② 清缓存重试后 `rtGetAddrByFun failed` → `Static warmup launch failed: -1`；③ 再重试 `[PK_ASSERT] blade/builder/include/memory/buffer_manager.h:48`（scheduler exit -6） |

观察：

- 同一 ctx 下，bs 越大启动越慢（bs1 8 min → bs8 21 min），因为 graph bs 1..N 每档都要捕获；
- 降 ctx 后第二次启动只要 10 min，但**不能当作 65536 的冷启动时间**：它复用了第一次（262144）已经编好的 kernel 和 CANN 缓存；
- 因此 BS8 的“真实启动成本”应按整组算：两次尝试合计约 31 min（墙钟约 38.6 min，含停止/重启间隔）；
- bs4 的 13.5 min 里含失败重试的等待，非纯编译时间。

## 2. 编译缓存的实际状态

每次启动日志都会出现：

```text
KernelCache initialized at /root/.cache/megakernel
Recovered 0 kernels from cache dir (total: 0), loaded=0 scanned=0
```

检查 `/root/.cache/megakernel`（约 666 MB）：

- `cann/mk_cann_<hash>/`：有 `<hash>.o` + `result.json`，是 **CANN/bisheng 的原生编译缓存**，按 hash 命中；
- `native_runtime/<hash>/`：只有 `kernel.o`、`resources.cpp/.ld/.o`，**没有 `compile.json`**；
- 全盘没有 `registry.json`，也没有任何 `compile.json`。

对照 megakernel 源码（`blade/graph/cache/kernel.py`、`blade/graph/compile/compiler.py`）：

- `KernelCache` 的持久化依赖两层：`registry.json`（`finalize()` 时写）与各 kernel 目录下的 `compile.json`（`KernelCompiler.compile()` 里写）；
- 扫描逻辑只认 `compile.json`，找不到就 `scanned=0`；registry 不存在则 `loaded=0`；
- 我们 workload 的内核走 AscendC/native 编译（`cann_compiler`），落盘的是 `kernel.o` + `resources.*`，**不写 `compile.json`**；
- `finalize()` 只在正常收尾时调用，而测试里 server 多为 SIGTERM/SIGKILL 停止，registry 也没机会落盘。

结论：**blade 层的 KernelCache 在我们这条路径上等于完全没命中**；真正起作用的是 CANN 的 `mk_cann_*` 缓存
（hash 命中就跳过 bisheng）。所以「重启后仍然要编译」是预期行为，不是偶发。

## 3. 落地建议

1. **镜像/节点预热**：把 `/root/.cache/megakernel`（尤其 `cann/`）随镜像分发或在部署时预跑一遍目标配置，
   避免首次上线 8–21 分钟的冷启动。
2. **正常收尾**：停止服务时给进程留出 `finalize()` 时间（SIGTERM + 等待，而不是直接 SIGKILL），
   让 registry 落盘；同时确认 `compile.json` 对 native 内核也会写（需要 megakernel 侧支持，本仓不改）。
3. **按 BS 收敛 ctx**：如本仓 `configs/runs/mega_perf_mtp5.yml`，BS8/16 用更小的 ctx，
   既避免 OOM，也把启动时间从 ~21 分钟压到 ~10 分钟。
4. **容量规划**：单次部署若需要覆盖 BS1/2/4/8/16 五档，按上表预留 **约 80–100 分钟**纯启动时间
   （不含跑点与停止），quality 侧同理（quality 已统一 ctx=16384，启动更快）。

## 4. OOM 记录

- bs8 / ctx=262144 / max-running-requests=8：首请求 `NPU out of memory`，
  `91.75 GiB total capacity, 71.41 GiB already allocated`，申请 710 MiB 失败；调整后 bs8 用 ctx=65536 通过。
- bs16 / ctx=32768：三次尝试分别是 40 min 超时、kernel 注册失败（`rtGetAddrByFun`）、构图 `PK_ASSERT buffer_manager.h:48`；最后一次已把 `LOAD_TIMEOUT` 放宽到 7200s、清掉可疑 kernel 缓存，仍在 bs16 图捕获阶段断言，属 megakernel 侧构图内存边界（legacy 记录里 bs4 也出现过同类断言）。
