#include "blade.h"
#include "pk_launch.h"
#include "register_moe_dispatch.h"

#include "host/init/shmem_host_init.h"
#include "host/data_plane/shmem_host_cc.h"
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

    const auto ret = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attrs);
    if (ret != ACLSHMEM_SUCCESS) {
        std::cerr << "rank" << rank << ": aclshmemx_init_attr failed: " << ret << '\n';
        return false;
    }

    const size_t blockCount = attrs.local_mem_size / kBlockBytes;
    gShmemBytes = blockCount * kBlockBytes;
    gShmemPtr = aclshmem_malloc(gShmemBytes);
    return gShmemPtr != nullptr;
}

uint8_t TokenMarker(uint32_t round, uint32_t rank, uint32_t packedRow)
{
    return static_cast<uint8_t>(round * 37 + rank * 17 + packedRow);
}

uint8_t ScaleMarker(uint8_t tokenMarker)
{
    return static_cast<uint8_t>(tokenMarker ^ 0x5aU);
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

        // Every source sends one row to each destination when rankSize == 4.
        // The source parity selects one of the destination's two local experts.
        for (uint32_t row = 0; row < kSendRows; ++row) {
            const uint32_t owner = (source + row) % rankSize;
            const uint32_t localExpert = source % kLocalExperts;
            const uint32_t expert = owner * kLocalExperts + localExpert;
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

void BuildExpected(
    const RouteCase &route,
    uint32_t rank,
    uint32_t rankSize,
    uint32_t round,
    std::vector<uint8_t> &tokenMarkers,
    std::vector<uint8_t> &scaleMarkers,
    std::vector<int64_t> &localCumsum,
    std::vector<int32_t> &localActive)
{
    tokenMarkers.clear();
    scaleMarkers.clear();
    localCumsum.assign(kLocalExperts, 0);
    localActive.assign(kLocalExperts + 1, 0);

    int64_t recvRows = 0;
    int32_t activeCount = 0;
    const uint32_t firstExpert = rank * kLocalExperts;
    for (uint32_t localExpert = 0; localExpert < kLocalExperts; ++localExpert) {
        const uint32_t expert = firstExpert + localExpert;
        int64_t expertRows = 0;
        for (uint32_t source = 0; source < rankSize; ++source) {
            const size_t countIndex = static_cast<size_t>(expert) * rankSize + source;
            const int64_t rows = route.counts[countIndex];
            const int64_t packedBegin = expert == 0
                ? 0
                : route.cumsum[static_cast<size_t>(expert - 1) * rankSize + source];
            for (int64_t row = 0; row < rows; ++row) {
                const uint8_t marker = TokenMarker(
                    round, source, static_cast<uint32_t>(packedBegin + row));
                tokenMarkers.push_back(marker);
                scaleMarkers.push_back(ScaleMarker(marker));
            }
            expertRows += rows;
        }
        recvRows += expertRows;
        localCumsum[localExpert] = recvRows;
        if (expertRows > 0) {
            localActive[++activeCount] = static_cast<int32_t>(localExpert);
        }
    }
    localActive[0] = activeCount;
}

int VerifyRows(
    const std::vector<uint8_t> &got,
    uint32_t rowBytes,
    const std::vector<uint8_t> &expectedMarkers,
    const char *name,
    uint32_t rank,
    uint32_t round)
{
    int errors = 0;
    for (size_t row = 0; row < expectedMarkers.size(); ++row) {
        for (uint32_t col = 0; col < rowBytes; ++col) {
            const auto index = row * rowBytes + col;
            if (got[index] != expectedMarkers[row]) {
                if (errors < 5) {
                    std::cerr << "rank" << rank << " round" << round << " " << name
                              << " row=" << row << " byte=" << col
                              << " got=" << static_cast<int>(got[index])
                              << " expected=" << static_cast<int>(expectedMarkers[row]) << '\n';
                }
                ++errors;
            }
        }
    }
    return errors;
}

template <typename T>
int VerifyVector(
    const std::vector<T> &got,
    const std::vector<T> &expected,
    const char *name,
    uint32_t rank,
    uint32_t round)
{
    int errors = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (got[i] != expected[i]) {
            if (errors < 5) {
                std::cerr << "rank" << rank << " round" << round << " " << name
                          << " index=" << i << " got=" << got[i]
                          << " expected=" << expected[i] << '\n';
            }
            ++errors;
        }
    }
    return errors;
}

} // namespace

int main(int argc, char **argv)
{
    const uint32_t deviceId = argc > 1 ? static_cast<uint32_t>(std::stoul(argv[1])) : 10U;
    const uint32_t rank = argc > 2 ? static_cast<uint32_t>(std::stoul(argv[2])) : 0U;
    const uint32_t rankSize = argc > 3 ? static_cast<uint32_t>(std::stoul(argv[3])) : 2U;
    if (rankSize == 0 || rankSize > 8 || rank >= rankSize) {
        std::cerr << "moe_dispatch test expects 1 <= rankSize <= 8 and rank < rankSize.\n";
        return 2;
    }

    constexpr int64_t kHiddenSize = 64;
    constexpr int64_t kScaleGroups = 1;
    constexpr int64_t kScaleLanes = 2;
    constexpr uint32_t kRounds = 10;
    const int64_t globalExperts = static_cast<int64_t>(rankSize) * kLocalExperts;
    const int64_t recvCapacityRows = kSendRows * rankSize;

    if (aclInit(nullptr) != ACL_ERROR_NONE || aclrtSetDevice(deviceId) != ACL_ERROR_NONE) {
        std::cerr << "rank" << rank << ": ACL initialization failed\n";
        return 1;
    }
    if (!InitShmem(rank, rankSize)) {
        std::cerr << "rank" << rank << ": SHMEM initialization failed\n";
        return 1;
    }

    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    blade::GraphBuilder graphBuilder;
    auto expandedX = graphBuilder
                         .tensor("expanded_x", {kSendRows, kHiddenSize}, blade::DType::FP8_E4M3)
                         .pool(blade::MemoryPool::Persistent);
    auto expandedScale = graphBuilder
                             .tensor("expanded_scale",
                                 {kSendRows, kScaleGroups, kScaleLanes},
                                 blade::DType::FP8_E8M0)
                             .pool(blade::MemoryPool::Persistent);
    auto cumsumMatrix = graphBuilder
                            .tensor("expert_cumsum_matrix",
                                {globalExperts, static_cast<int64_t>(rankSize)},
                                blade::DType::I64)
                            .pool(blade::MemoryPool::Persistent);

    blade::OpAttributes attrs;
    attrs.items["rank"] = static_cast<int64_t>(rank);
    attrs.items["rank_size"] = static_cast<int64_t>(rankSize);
    attrs.items["global_expert_num"] = globalExperts;
    auto result = blade::ops::moe_dispatch(attrs, expandedX, expandedScale, cumsumMatrix);

    const int recvXId = result.output(0).id();
    const int recvScaleId = result.output(1).id();
    const int localCumsumId = result.output(2).id();
    const int localActiveId = result.output(3).id();

    auto graph = graphBuilder.buildOpGraph();
    blade::LaunchPlanner compiler;
    blade::CompileOptions options;
    const char *megaKernelHome = std::getenv("MEGA_KERNEL_HOME");
    options.mega_kernel_home = megaKernelHome ? megaKernelHome : "";
    auto plan = compiler.buildLaunchPlan(graph, options);

    blade::BufferManager<> bufferManager(plan);
    bufferManager.setShmemMemory(gShmemPtr, gShmemBytes);
    bufferManager.allocate();
    bufferManager.bindOpHandles();

    const auto &workspaceIds = plan.tileOpIoByOp.at(0).workspaceTensorIds;
    if (workspaceIds.size() != 1) {
        std::cerr << "rank" << rank << ": expected one packed moe_dispatch workspace\n";
        return 1;
    }
    const int syncTensorId = workspaceIds[0];
    void *syncPtr = bufferManager.devicePtr(syncTensorId);
    const size_t syncBytes = plan.memoryPlan.addrByTensor.at(syncTensorId).bytes;
    aclrtMemsetAsync(syncPtr, syncBytes, 0, mk::operators::moe_ep::kSyncBytes, stream);
    aclrtSynchronizeStream(stream);
    aclshmem_barrier_all();

    // Alternate a balanced cross-rank route with the maximum-capacity edge
    // case where every source row targets global expert 0.
    const RouteCase mixedRoute = BuildRouteCase(rankSize, false);
    const RouteCase allToE0Route = BuildRouteCase(rankSize, true);

    const char *home = std::getenv("MEGA_KERNEL_HOME");
    const std::string callbackPath = home
        ? std::string(home) + "/libdefault_callback.so"
        : "./callbacks/libdefault_callback.so";

    int totalErrors = 0;
    for (uint32_t round = 0; round < kRounds; ++round) {
        // Do not reset sync_shmem here: the test is intended to catch stale
        // flags once the kernel's generation protocol is implemented.
        const bool allToE0 = (round & 1U) != 0;
        const RouteCase &route = allToE0 ? allToE0Route : mixedRoute;

        std::vector<uint8_t> hostX(kSendRows * kHiddenSize);
        std::vector<uint8_t> hostScale(kSendRows * kScaleGroups * kScaleLanes);
        for (uint32_t row = 0; row < kSendRows; ++row) {
            const uint8_t marker = TokenMarker(round, rank, row);
            std::fill_n(hostX.begin() + row * kHiddenSize, kHiddenSize, marker);
            std::fill_n(hostScale.begin() + row * kScaleLanes,
                kScaleLanes,
                ScaleMarker(marker));
        }
        bufferManager.copyToTensor("expanded_x", hostX.data());
        bufferManager.copyToTensor("expanded_scale", hostScale.data());
        bufferManager.copyToTensor("expert_cumsum_matrix", route.cumsum.data());
        aclshmem_barrier_all();

        const int launchRet = aclrtLaunchMega(plan.opHandles.data(),
            plan.opHandles.size(),
            24,
            1,
            stream,
            callbackPath.c_str(),
            plan.serializedCbCtx.data(),
            plan.serializedCbCtx.size());
        if (launchRet != 0 || aclrtSynchronizeStream(stream) != ACL_ERROR_NONE) {
            std::cerr << "rank" << rank << " round" << round << ": launch failed\n";
            ++totalErrors;
            continue;
        }

        std::vector<uint8_t> gotX(recvCapacityRows * kHiddenSize);
        std::vector<uint8_t> gotScale(recvCapacityRows * kScaleGroups * kScaleLanes);
        std::vector<int64_t> gotLocalCumsum(kLocalExperts);
        std::vector<int32_t> gotLocalActive(kLocalExperts + 1);
        bufferManager.copyFromTensor(gotX.data(), recvXId);
        bufferManager.copyFromTensor(gotScale.data(), recvScaleId);
        bufferManager.copyFromTensor(gotLocalCumsum.data(), localCumsumId);
        bufferManager.copyFromTensor(gotLocalActive.data(), localActiveId);

        std::vector<uint8_t> expectedTokenMarkers;
        std::vector<uint8_t> expectedScaleMarkers;
        std::vector<int64_t> expectedLocalCumsum;
        std::vector<int32_t> expectedLocalActive;
        BuildExpected(route,
            rank,
            rankSize,
            round,
            expectedTokenMarkers,
            expectedScaleMarkers,
            expectedLocalCumsum,
            expectedLocalActive);

        totalErrors += VerifyRows(
            gotX, kHiddenSize, expectedTokenMarkers, "recv_x", rank, round);
        totalErrors += VerifyRows(
            gotScale, kScaleLanes, expectedScaleMarkers, "recv_scale", rank, round);
        totalErrors += VerifyVector(
            gotLocalCumsum, expectedLocalCumsum, "local_cumsum", rank, round);
        totalErrors += VerifyVector(
            gotLocalActive, expectedLocalActive, "local_active", rank, round);
    }

    aclshmem_barrier_all();
    std::cout << "rank" << rank << ": "
              << (totalErrors == 0 ? "PASSED" : "FAILED")
              << " errors=" << totalErrors << '\n';

    aclrtDestroyStream(stream);
    shmem_finalize();
    aclrtResetDevice(deviceId);
    aclFinalize();
    return totalErrors == 0 ? 0 : 1;
}
