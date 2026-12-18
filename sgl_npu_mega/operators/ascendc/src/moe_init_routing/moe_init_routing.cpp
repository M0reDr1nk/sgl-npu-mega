/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MoeInitRouting standalone example.
 *
 * Build with -DBUILD_OPERATOR_EXAMPLES=ON, then run with DEVICE_ID / MEGA_KERNEL_HOME
 * set. The kernel copies MX-quantized bytes, so the host only has to check the
 * expert-sorted placement, the inverse map and the per-expert counts.
 */

#include "blade.h"
#include "pk_launch.h"

namespace mk::operators {
struct MoeInitRoutingTilingData;
}  // namespace mk::operators

#include "register_moe_init_routing.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <vector>

int main() {
    using namespace blade;

    const char *deviceEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = deviceEnv ? std::stoi(deviceEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    const int64_t rows = 8;
    const int64_t width = 1024;
    const int64_t topk = 2;
    const int64_t experts = 4;
    const int64_t routes = rows * topk;
    const int64_t scaleBytes = width / 32;

    GraphBuilder graphBuilder;
    GraphTensor x = graphBuilder.tensor("x", {rows, width}, DType::FP8_E4M3)
                        .pool(MemoryPool::Recyclable);
    GraphTensor scale = graphBuilder.tensor("scale", {rows, width / 64, 2}, DType::U8)
                            .pool(MemoryPool::Recyclable);
    GraphTensor expertIds = graphBuilder.tensor("expert_ids", {rows, topk}, DType::I32)
                                .pool(MemoryPool::Recyclable);

    OpAttributes attrs;
    attrs.items["num_experts"] = int64_t{experts};
    attrs.items["blocks"] = int64_t{1};
    auto opResult = graphBuilder.addOpWithShapeInfer(
        "moe_init_routing", "moe_init_routing",
        {x.id(), scale.id(), expertIds.id()}, attrs);

    OpGraph graph = graphBuilder.buildOpGraph();
    LaunchPlanner compiler;
    CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);

    std::vector<uint8_t> hostX(static_cast<size_t>(rows * width));
    std::vector<uint8_t> hostScale(static_cast<size_t>(rows * scaleBytes));
    std::vector<int32_t> hostIds(static_cast<size_t>(routes));
    for (size_t i = 0; i < hostX.size(); ++i) {
        hostX[i] = static_cast<uint8_t>(i % 251);
    }
    for (size_t i = 0; i < hostScale.size(); ++i) {
        hostScale[i] = static_cast<uint8_t>(0x7f);
    }
    for (int64_t token = 0; token < rows; ++token) {
        for (int64_t slot = 0; slot < topk; ++slot) {
            hostIds[static_cast<size_t>(token * topk + slot)] =
                static_cast<int32_t>((token * 3 + slot) % experts);
        }
    }

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", hostX.data());
    bufferManager.copyToTensor("scale", hostScale.data());
    bufferManager.copyToTensor("expert_ids", hostIds.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stream,
        compileOpts.mega_kernel_home + "/libbladert_print_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
    aclrtSynchronizeStream(stream);

    std::vector<uint8_t> hostExpandedX(static_cast<size_t>(routes * width));
    std::vector<uint8_t> hostExpandedScale(static_cast<size_t>(routes * scaleBytes));
    std::vector<int32_t> hostInverse(static_cast<size_t>(routes));
    std::vector<int64_t> hostCounts(static_cast<size_t>(experts));
    bufferManager.copyFromTensor(hostExpandedX.data(), opResult.output(0));
    bufferManager.copyFromTensor(hostExpandedScale.data(), opResult.output(1));
    bufferManager.copyFromTensor(hostInverse.data(), opResult.output(2));
    bufferManager.copyFromTensor(hostCounts.data(), opResult.output(3));

    std::vector<int32_t> order(static_cast<size_t>(routes));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t lhs, int32_t rhs) {
        const int32_t lhsExpert = hostIds[static_cast<size_t>(lhs)];
        const int32_t rhsExpert = hostIds[static_cast<size_t>(rhs)];
        return lhsExpert < rhsExpert || (lhsExpert == rhsExpert && lhs < rhs);
    });

    int errors = 0;
    for (int64_t rank = 0; rank < routes; ++rank) {
        const auto position = static_cast<size_t>(order[static_cast<size_t>(rank)]);
        if (hostInverse[position] != static_cast<int32_t>(rank)) {
            std::cerr << "inverse mismatch at route " << position << std::endl;
            ++errors;
        }
        const int64_t token = static_cast<int64_t>(position) / topk;
        for (int64_t column = 0; column < width; ++column) {
            if (hostExpandedX[static_cast<size_t>(rank * width + column)] !=
                hostX[static_cast<size_t>(token * width + column)]) {
                std::cerr << "activation mismatch at rank " << rank << std::endl;
                ++errors;
                break;
            }
        }
        for (int64_t column = 0; column < scaleBytes; ++column) {
            if (hostExpandedScale[static_cast<size_t>(rank * scaleBytes + column)] !=
                hostScale[static_cast<size_t>(token * scaleBytes + column)]) {
                std::cerr << "scale mismatch at rank " << rank << std::endl;
                ++errors;
                break;
            }
        }
    }
    for (int64_t expert = 0; expert < experts; ++expert) {
        const int64_t expected = std::count(
            hostIds.begin(), hostIds.end(), static_cast<int32_t>(expert));
        if (hostCounts[static_cast<size_t>(expert)] != expected) {
            std::cerr << "count mismatch for expert " << expert << std::endl;
            ++errors;
        }
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    std::cout << "MoeInitRouting " << (errors == 0 ? "PASS!" : "FAILED!") << std::endl;
    return errors == 0 ? 0 : 1;
}
