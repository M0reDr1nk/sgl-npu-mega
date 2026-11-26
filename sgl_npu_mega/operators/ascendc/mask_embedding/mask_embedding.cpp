#include "blade.h"
#include "pk_launch.h"
#include "register_mask_embedding.h"

#include <iostream>
#include <vector>
#include <cstdlib>
#include <cmath>

int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    // ==================== 2D: 词表掩码测试 ====================
    // 语义: 对每个词元的 token-id(idx) 计算 (与 vLLM get_masked_input_and_mask 一致):
    //   in_org(idx)   = (idx >= org_vocab_start_index) && (idx < org_vocab_end_index)
    //   in_added(idx) = (idx >= added_vocab_start_index) && (idx < added_vocab_end_index)
    //   in_vocab(idx) = in_org(idx) || in_added(idx)
    //   y[idx]    = (idx - (in_org*org_start + in_added*added_offset_val)) * in_vocab(idx)
    //   mask[idx] = in_vocab(idx) ? 0 : 1   (out-of-vocab = 1, = ~vocab_mask)
    //
    // added_offset_val 由 tiling 计算: = added_start - (org_end - org_start) - padding
    // 测试区间: org=[0,1000), added=[80000,151936), padding=0
    //   -> added_offset_val = 80000 - (1000 - 0) - 0 = 79000
    //   org 域 idx in [0,1000):   y = idx - 0 = idx,     mask=0
    //   added 域 idx in [80000,151936): y = idx - 79000, mask=0
    //   其它:                                y = 0,      mask=1
    {
        int64_t M = 16;
        int64_t numCol = 8;
        int64_t org_start = 0;
        int64_t org_end = 1000;
        int64_t added_start = 80000;
        int64_t added_end = 151936;

        std::cout << "=== MaskEmbedding 2D M=" << M << " numCol=" << numCol << " ===" << std::endl;

        GraphBuilder gb;
        GraphTensor x = gb.tensor("x", {M, numCol}, DType::I64).pool(MemoryPool::Recyclable);

        OpAttributes attrs;
        attrs.items["org_vocab_start_index"]   = static_cast<int64_t>(org_start);
        attrs.items["org_vocab_end_index"]     = static_cast<int64_t>(org_end);
        attrs.items["num_org_vocab_padding"]   = static_cast<int64_t>(0);
        attrs.items["added_vocab_start_index"] = static_cast<int64_t>(added_start);
        attrs.items["added_vocab_end_index"]   = static_cast<int64_t>(added_end);

        // mask_embedding 双输出: y(INT64) + mask(U8)
        auto result = ops::mask_embedding(attrs, x);

        OpGraph graph = gb.buildOpGraph();
        LaunchPlanner compiler;
        blade::CompileOptions compileOpts;
        compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
        auto plan = compiler.buildLaunchPlan(graph, compileOpts);

        for (size_t i = 0; i < plan.opHandles.size(); i++) {
            const auto& h = plan.opHandles[i];
            std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                      << " tilingDataSize=" << h.tilingDataSize << std::endl;
        }

        std::vector<int64_t> hostX(M * numCol);
        std::vector<int64_t> hostY(M * numCol, 0);
        std::vector<uint8_t> hostMask(M * numCol, 0);

        // 输入: 每行填入有代表性的 token-id, 覆盖 org 域 / added 域 / 其它域
        // (org/added 分支按 attrs 起始值偏移, 与 test_mask_embedding.py 的输入构造一致,
        //  保证取值真正落在对应的词表区间内)
        for (int64_t i = 0; i < M * numCol; i++) {
            int64_t p = i % 10;
            if (p < 4) {
                hostX[i] = org_start + i;              // org 域
            } else if (p < 7) {
                hostX[i] = added_start + i;            // added 域
            } else {
                hostX[i] = 200000 + i;                 // 其它域 (越界)
            }
        }

        BufferManager<> bufferManager(plan);
        bufferManager.allocate();
        bufferManager.copyToTensor("x", hostX.data());
        bufferManager.bindOpHandles();

        aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
            compileOpts.mega_kernel_home + "/libprint_callback.so",
            plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
        aclrtSynchronizeStream(stm);

        bufferManager.copyFromTensor(hostY.data(), result.outputs[0].id());
        bufferManager.copyFromTensor(hostMask.data(), result.outputs[1].id());

        // Golden (与 vLLM get_masked_input_and_mask 的 mask 极性一致: out-of-vocab = 1)
        int64_t added_offset_val = added_start - (org_end - org_start) - 0;
        int err = 0;
        for (int64_t i = 0; i < M * numCol; i++) {
            int64_t idx = hostX[i];
            bool in_org = (idx >= org_start) && (idx < org_end);
            bool in_added = (idx >= added_start) && (idx < added_end);
            bool in_vocab = in_org || in_added;
            int64_t expY = in_vocab ? (idx - (in_org ? org_start : 0) - (in_added ? added_offset_val : 0)) : 0;
            uint8_t expMask = in_vocab ? 0 : 1;
            if (hostY[i] != expY || hostMask[i] != expMask) {
                if (err++ < 5) std::cout << "[" << i << "] idx=" << idx
                    << " expY=" << expY << " gotY=" << hostY[i]
                    << " expM=" << (int)expMask << " gotM=" << (int)hostMask[i] << std::endl;
            }
        }
        std::cout << "MaskEmbedding 2D " << (err == 0 ? "PASS!" : "FAILED!") << " errors=" << err << std::endl;
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
