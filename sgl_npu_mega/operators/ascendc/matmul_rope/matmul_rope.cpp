#include "blade.h"
#include "pk_launch.h"
#include "logger.h"

#include "register_matmul_rope.h"
#include "print_callback/print_callback.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "cpu_simulator.h"

namespace {

// Prefer a head count that does not divide core count evenly so
// tNumHead can exceed 1 (e.g. 24/28-core A3/A5). On 32-core A5,
// tile2DMesh(1,32,32) yields tNumHead=1; 48 still stresses multi-head
// tiles on 32-core (f2=16 → tNumHead=3).
constexpr int64_t kNumHead = 48;
constexpr int64_t kQcHeadSize = 192;
constexpr int64_t kQrHeadSize = 64;
constexpr int64_t kQnHeadSize = 512;

// One (bs, path) case: build the graph, run 5 launches, compare against the
// CPU reference. xIsBf16 selects the fine path (BF16 X + main's
// MK_MATMUL_ROPE_CAST_IN_PREV=1 -> matmul_rope_fine); F32 X keeps the
// dual-op form (matmul_rope_cast + matmul_rope) regardless of the env var.
// Returns the number of mismatched output elements.
int64_t runCase(int64_t bs, bool xIsBf16, aclrtStream stm) {
    using namespace blade;

    cpuSimulator::MatmulRope matmulRope(bs, 1, kNumHead, kQcHeadSize,
        kQrHeadSize, kQnHeadSize, xIsBf16);
    auto hostW = matmulRope.b();
    auto hostSin = matmulRope.sin();
    auto hostCos = matmulRope.cos();
    auto hostY = matmulRope.c();

    GraphBuilder gb;
    GraphTensor inputX = gb.tensor("X", matmulRope.aShape(),
        xIsBf16 ? DType::BF16 : DType::F32).pool(MemoryPool::Recyclable);
    GraphTensor inputW = gb.tensor("W", matmulRope.bShape(), DType::BF16);
    GraphTensor inputSin = gb.tensor("Sin", matmulRope.sinShape(), DType::BF16);
    GraphTensor inputCos = gb.tensor("Cos", matmulRope.cosShape(), DType::BF16);

    // 4-arg wrapper: dual path (default, FP32 X) inserts matmul_rope_cast and
    // wires its workSpace into the 5-input matmul_rope schema; fine path
    // (MK_MATMUL_ROPE_CAST_IN_PREV=1 + BF16 X) calls matmul_rope_fine.
    auto matmulRopeAscend = ops::matmul_rope(inputX, inputW, inputSin, inputCos);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan(graph, compileOpts);

    // debug
    TileGraphDumpOptions opts;
    opts.maxEdges = 200;
    blade::dumpTileGraph(plan.tileGraph, std::cout, opts);

    // 显存管理
    BufferManager bufferManager(plan); // 创建管理器
    bufferManager.allocate(); // 分配显存

    // X host buffer: F32 for the dual path, BF16 for the fine path (the
    // simulator pre-quantized A when xIsBf16, so the round-trip is exact).
    std::vector<bfloat16> hostXb;
    std::vector<float> hostXf;
    if (xIsBf16) {
        hostXb = matmulRope.aBf16();
    } else {
        hostXf = matmulRope.a();
    }
    const void *hostX = xIsBf16 ? static_cast<const void *>(hostXb.data())
                                : static_cast<const void *>(hostXf.data());

    for (int i = 0; i < 5; ++i) {
        bufferManager.copyToTensor("X", hostX); // 提供输入
        bufferManager.copyToTensor("W", hostW.data()); // 提供输入
        bufferManager.copyToTensor("Sin", hostSin.data()); // 提供输入
        bufferManager.copyToTensor("Cos", hostCos.data()); // 提供输入
        bufferManager.bindOpHandles();
        MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
                                        compileOpts.mega_kernel_home + "/libprint_callback.so",
                                        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), true));
        MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));
    }

    std::vector<bfloat16> hostResult(hostY.size());
    bufferManager.copyFromTensor(hostResult.data(), matmulRopeAscend.id()); // 获取输出
    int64_t err_cnt = 0;
    for (int64_t i = 0; i < bs * kNumHead; ++i) {
        for (int64_t j = 0; j < (kQnHeadSize + kQrHeadSize); ++j) {
            if (!almostEqual((float)hostResult[i * (kQnHeadSize + kQrHeadSize) + j], hostY[i * (kQnHeadSize + kQrHeadSize) + j], 0.15f, 0.15f)) {
                err_cnt++;
            }
        }
    }

    return err_cnt;
}

}  // namespace

int main() {
    using namespace blade;

    // prepare the device
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;

    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    // Route BF16 X to matmul_rope_fine. The F32 cases below still take the
    // dual-op path (the wrapper checks X's dtype), so one executable covers
    // both routes deterministically, independent of the runner's env.
    MK_ASSERT(0 == setenv("MK_MATMUL_ROPE_CAST_IN_PREV", "1", 1));

    // Case set rationale (regression guards for the AIV lane split and the
    // 16-aligned Mmad m):
    //  - bs=1: legacy single-token decode shape (tileBs=1 — the tile has no
    //    second token half, one AIV lane per tile stays idle by construction).
    //  - bs=2: minimal multi-token tile. With a broken lane split the tile's
    //    second token is never roped and this case fails numerically (the
    //    2026-11 fine-path dispatch bug shipped invisible because only bs=1
    //    was ever tested).
    //  - bs=5: odd tileBs — 3/2 token split plus the tokenCount clamp, and
    //    bs % 16 != 0 so the aligned-Mmad path is exercised.
    //  - bs=129: crosses the tBs=128 capacity cap — two token tiles per head
    //    column with a tileBs=1 tail tile, exercising startT mapping and
    //    per-tile clamping on every lane.
    struct Case {
        int64_t bs;
        bool xIsBf16;
        const char *note;
    };
    const std::vector<Case> cases = {
        {1, false, "dual F32 X bs=1"},
        {1, true, "fine BF16 X bs=1"},
        {2, true, "fine BF16 X bs=2"},
        {5, false, "dual F32 X bs=5"},
        {5, true, "fine BF16 X bs=5"},
        {129, true, "fine BF16 X bs=129"},
    };

    bool allOk = true;
    for (const auto &c : cases) {
        std::cout << "[matmul_rope] running case: " << c.note << std::endl;
        const int64_t err_cnt = runCase(c.bs, c.xIsBf16, stm);
        if (err_cnt == 0) {
            std::cout << "[matmul_rope] case " << c.note << " Successed" << std::endl;
        } else {
            allOk = false;
            std::cout << "[matmul_rope] case " << c.note
                      << " FAILED, total error count is " << err_cnt << std::endl;
        }
    }

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());
    return allOk ? 0 : 1;
}
