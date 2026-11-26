#include "blade.h"
#include "pk_launch.h"
#include "register_moe_combine.h"

#include "host/data_plane/shmem_host_cc.h"
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"
#include "host/shmem_host_def.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr size_t kBlockBytes = 100UL * 1024 * 1024;
constexpr uint32_t kSendRows = 4;
constexpr uint32_t kLocalExperts = 2;
constexpr uint32_t kHiddenSize = 64;
constexpr uint32_t kRounds = 10;
void *gShmemPtr = nullptr;
size_t gShmemBytes = 0;

bool InitShmem(uint32_t rank, uint32_t rankSize)
{
    shmem_init_attr_t attrs;
    std::memset(&attrs, 0, sizeof(attrs));
    attrs.my_pe = rank;
    attrs.n_pes = rankSize;
    const std::string endpoint = "tcp://127.0.0.1:8792";
    const int endpointLen = std::min(endpoint.size(), sizeof(attrs.ip_port) - 1);
    std::strncpy(attrs.ip_port, endpoint.c_str(), endpointLen);
    attrs.ip_port[endpointLen] = '\0';
    attrs.local_mem_size = 1024UL * 1024 * 1024;
    const int attrVersion = (1 << 16) + sizeof(aclshmemx_init_attr_t);
    attrs.option_attr = {attrVersion, ACLSHMEM_DATA_OP_MTE, 10000, 10000, 10000};
    if (aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attrs) != ACLSHMEM_SUCCESS) {
        return false;
    }
    gShmemBytes = (attrs.local_mem_size / kBlockBytes) * kBlockBytes;
    gShmemPtr = aclshmem_malloc(gShmemBytes);
    return gShmemPtr != nullptr;
}

uint16_t RowMarker(uint32_t round, uint32_t source, uint32_t packedRow)
{
    return static_cast<uint16_t>(0x1000U + round * 0x100U + source * 0x10U + packedRow);
}

struct RouteCase {
    std::vector<int64_t> counts;
    std::vector<int64_t> cumsum;
};

RouteCase BuildRouteCase(uint32_t rankSize, bool allToE0)
{
    const uint32_t globalExperts = rankSize * kLocalExperts;
    RouteCase route;
    route.counts.assign(static_cast<size_t>(globalExperts) * rankSize, 0);
    for (uint32_t source = 0; source < rankSize; ++source) {
        if (allToE0) {
            route.counts[source] = kSendRows;
            continue;
        }
        for (uint32_t row = 0; row < kSendRows; ++row) {
            const uint32_t owner = (source + row) % rankSize;
            const uint32_t expert = owner * kLocalExperts + source % kLocalExperts;
            ++route.counts[static_cast<size_t>(expert) * rankSize + source];
        }
    }
    route.cumsum = route.counts;
    for (uint32_t source = 0; source < rankSize; ++source) {
        int64_t running = 0;
        for (uint32_t expert = 0; expert < globalExperts; ++expert) {
            const size_t index = static_cast<size_t>(expert) * rankSize + source;
            running += route.counts[index];
            route.cumsum[index] = running;
        }
    }
    return route;
}

std::vector<uint16_t> BuildOwnerInput(
    const RouteCase &route, uint32_t owner, uint32_t rankSize, uint32_t round)
{
    std::vector<uint16_t> input(
        static_cast<size_t>(kSendRows) * rankSize * kHiddenSize, 0);
    size_t recvRow = 0;
    const uint32_t firstExpert = owner * kLocalExperts;
    for (uint32_t localExpert = 0; localExpert < kLocalExperts; ++localExpert) {
        const uint32_t expert = firstExpert + localExpert;
        for (uint32_t source = 0; source < rankSize; ++source) {
            const size_t matrixIndex = static_cast<size_t>(expert) * rankSize + source;
            const int64_t rows = route.counts[matrixIndex];
            const int64_t packedBegin = expert == 0
                ? 0
                : route.cumsum[static_cast<size_t>(expert - 1) * rankSize + source];
            for (int64_t row = 0; row < rows; ++row) {
                std::fill_n(input.begin() + recvRow * kHiddenSize,
                    kHiddenSize,
                    RowMarker(round, source, static_cast<uint32_t>(packedBegin + row)));
                ++recvRow;
            }
        }
    }
    return input;
}

int VerifyOutput(
    const std::vector<uint16_t> &got, uint32_t rank, uint32_t round)
{
    int errors = 0;
    for (uint32_t row = 0; row < kSendRows; ++row) {
        const uint16_t expected = RowMarker(round, rank, row);
        for (uint32_t col = 0; col < kHiddenSize; ++col) {
            const size_t index = static_cast<size_t>(row) * kHiddenSize + col;
            if (got[index] != expected) {
                if (errors < 5) {
                    std::cerr << "rank" << rank << " round" << round
                              << " row=" << row << " col=" << col
                              << " got=" << got[index] << " expected=" << expected << '\n';
                }
                ++errors;
            }
        }
    }
    return errors;
}

} // namespace

int main(int argc, char **argv)
{
    const uint32_t deviceId = argc > 1 ? static_cast<uint32_t>(std::stoul(argv[1])) : 0U;
    const uint32_t rank = argc > 2 ? static_cast<uint32_t>(std::stoul(argv[2])) : 0U;
    const uint32_t rankSize = argc > 3 ? static_cast<uint32_t>(std::stoul(argv[3])) : 2U;
    if (rankSize == 0 || rankSize > 8 || rank >= rankSize) {
        std::cerr << "moe_combine expects 1 <= rankSize <= 8 and rank < rankSize\n";
        return 2;
    }
    if (aclInit(nullptr) != ACL_ERROR_NONE || aclrtSetDevice(deviceId) != ACL_ERROR_NONE ||
        !InitShmem(rank, rankSize)) {
        std::cerr << "rank" << rank << ": device or SHMEM initialization failed\n";
        return 1;
    }

    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);
    const int64_t globalExperts = static_cast<int64_t>(rankSize) * kLocalExperts;
    const int64_t recvCapacityRows = static_cast<int64_t>(kSendRows) * rankSize;

    blade::GraphBuilder gb;
    auto localOutput = gb.tensor("local_expert_output",
        {recvCapacityRows, kHiddenSize}, blade::DType::BF16);
    auto cumsum = gb.tensor("expert_cumsum_matrix",
        {globalExperts, static_cast<int64_t>(rankSize)}, blade::DType::I64);
    blade::OpAttributes attrs;
    attrs.items["rank"] = static_cast<int64_t>(rank);
    attrs.items["rank_size"] = static_cast<int64_t>(rankSize);
    attrs.items["global_expert_num"] = globalExperts;
    auto result = blade::ops::moe_combine(attrs, localOutput, cumsum);
    const int outputId = result.id();

    auto graph = gb.buildOpGraph();
    blade::LaunchPlanner planner;
    blade::CompileOptions options;
    const char *home = std::getenv("MEGA_KERNEL_HOME");
    options.mega_kernel_home = home ? home : "";
    auto plan = planner.buildLaunchPlan(graph, options);
    blade::BufferManager<> buffers(plan);
    buffers.setShmemMemory(gShmemPtr, gShmemBytes);
    buffers.allocate();
    buffers.bindOpHandles();

    const auto &workspaceIds = plan.tileOpIoByOp.at(0).workspaceTensorIds;
    if (workspaceIds.size() != 1) {
        std::cerr << "rank" << rank << ": expected one packed moe_combine workspace\n";
        return 1;
    }
    const int syncTensorId = workspaceIds[0];
    aclrtMemsetAsync(buffers.devicePtr(syncTensorId),
        plan.memoryPlan.addrByTensor.at(syncTensorId).bytes,
        0,
        mk::operators::moe_ep::kSyncBytes,
        stream);
    aclrtSynchronizeStream(stream);
    aclshmem_barrier_all();

    const RouteCase mixedRoute = BuildRouteCase(rankSize, false);
    const RouteCase allToE0Route = BuildRouteCase(rankSize, true);
    const std::string callbackPath = home
        ? std::string(home) + "/libdefault_callback.so"
        : "./callbacks/libdefault_callback.so";
    int errors = 0;
    for (uint32_t round = 0; round < kRounds; ++round) {
        const RouteCase &route = (round & 1U) ? allToE0Route : mixedRoute;
        const std::vector<uint16_t> hostInput = BuildOwnerInput(route, rank, rankSize, round);
        buffers.copyToTensor("local_expert_output", hostInput.data());
        buffers.copyToTensor("expert_cumsum_matrix", route.cumsum.data());
        aclshmem_barrier_all();

        const int launchRet = aclrtLaunchMega(plan.opHandles.data(),
            plan.opHandles.size(), 24, 1, stream, callbackPath.c_str(),
            plan.serializedCbCtx.data(), plan.serializedCbCtx.size());
        if (launchRet != 0 || aclrtSynchronizeStream(stream) != ACL_ERROR_NONE) {
            std::cerr << "rank" << rank << " round" << round << ": launch failed\n";
            ++errors;
            continue;
        }
        std::vector<uint16_t> got(static_cast<size_t>(kSendRows) * kHiddenSize);
        buffers.copyFromTensor(got.data(), outputId);
        errors += VerifyOutput(got, rank, round);
    }

    aclshmem_barrier_all();
    std::cout << "rank" << rank << ": "
              << (errors == 0 ? "PASSED" : "FAILED")
              << " errors=" << errors << '\n';
    aclrtDestroyStream(stream);
    shmem_finalize();
    aclrtResetDevice(deviceId);
    aclFinalize();
    return errors == 0 ? 0 : 1;
}
