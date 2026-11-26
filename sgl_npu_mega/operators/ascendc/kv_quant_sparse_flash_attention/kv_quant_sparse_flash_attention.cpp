#include "tests/case_plan.h"

#include <cerrno>
#include <sys/wait.h>
#include <unistd.h>

#ifndef MK_SFA_HOST_ONLY
#include "blade.h"
#include "pk_launch.h"
#include "common/get_core_num.h"
#include "register/register_kv_quant_sparse_flash_attention.h"
#include "print_callback/print_callback.h"
#include <acl/acl.h>
#endif

namespace {
using qsfa_verify::Case;

#ifndef MK_SFA_HOST_ONLY
void checkAcl(aclError code, const char *operation)
{
    if (code != ACL_ERROR_NONE)
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(code));
}

unsigned envNumber(const char *name, unsigned fallback, unsigned maximum)
{
    const char *value = std::getenv(name);
    if (value == nullptr) return fallback;
    if (!*value) throw std::invalid_argument(std::string(name) + " is empty");
    uint64_t result = 0;
    for (const char *p = value; *p; ++p) {
        if (*p < '0' || *p > '9') throw std::invalid_argument(std::string(name) + " must be unsigned");
        result = result * 10 + static_cast<unsigned>(*p - '0');
        if (result > maximum) throw std::invalid_argument(std::string(name) + " is out of range");
    }
    return static_cast<unsigned>(result);
}

struct DeviceContext {
    bool initialized = false;
    bool selected = false;
    int32_t device = 0;
    aclrtStream stream = nullptr;

    void open()
    {
        device = static_cast<int32_t>(envNumber("DEVICE_ID", 0, INT32_MAX));
        checkAcl(aclInit(nullptr), "aclInit");
        initialized = true;
        checkAcl(aclrtSetDevice(device), "aclrtSetDevice");
        selected = true;
        checkAcl(aclrtCreateStream(&stream), "aclrtCreateStream");
    }

    void close()
    {
        if (stream) { checkAcl(aclrtDestroyStream(stream), "aclrtDestroyStream"); stream = nullptr; }
        if (selected) { checkAcl(aclrtResetDevice(device), "aclrtResetDevice"); selected = false; }
        if (initialized) { checkAcl(aclFinalize(), "aclFinalize"); initialized = false; }
    }

    ~DeviceContext()
    {
        try { close(); }
        catch (const std::exception &error) { std::cerr << "cleanup: " << error.what() << '\n'; }
    }
};

struct DeviceBuffer {
    void *ptr = nullptr;
    size_t bytes;

    explicit DeviceBuffer(size_t size) : bytes(std::max<size_t>(size, 1))
    {
        checkAcl(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    void close()
    {
        if (ptr) { checkAcl(aclrtFree(ptr), "aclrtFree"); ptr = nullptr; }
    }
    ~DeviceBuffer()
    {
        try { close(); }
        catch (const std::exception &error) { std::cerr << "cleanup: " << error.what() << '\n'; }
    }
    template <class T> void copy(const std::vector<T> &source)
    {
        checkAcl(aclrtMemcpy(ptr, bytes, source.data(), source.size() * sizeof(T),
                            ACL_MEMCPY_HOST_TO_DEVICE), "input copy");
    }
    template <class T> void checkUnchanged(const std::vector<T> &source)
    {
        std::vector<T> actual(source.size());
        checkAcl(aclrtMemcpy(actual.data(), actual.size() * sizeof(T), ptr, bytes,
                            ACL_MEMCPY_DEVICE_TO_HOST), "input readback");
        if (actual != source) throw std::runtime_error("operator modified an input");
    }
};

bool runDevice(const Case &item, const mk_task::HostInputs &host,
               const std::vector<float> &golden, aclrtStream stream)
{
    using namespace blade;
    const auto &spec = item.reference;
    const auto queryDtype = spec.queryDtype == Mega::QSFA_DTYPE_BFLOAT16 ? DType::BF16 : DType::FP16;
    DeviceBuffer query(host.query.size()), key(host.packedKey.size());
    DeviceBuffer sparse(host.sparseIndices.size() * sizeof(int32_t));
    DeviceBuffer actualQ(host.actualSeqQ.size() * sizeof(int32_t));
    DeviceBuffer actualKv(host.actualSeqKv.size() * sizeof(int32_t));
    DeviceBuffer blocks(host.blockTable.size() * sizeof(int32_t));
    query.copy(host.query); key.copy(host.packedKey); sparse.copy(host.sparseIndices);
    actualQ.copy(host.actualSeqQ); actualKv.copy(host.actualSeqKv); blocks.copy(host.blockTable);

    GraphBuilder builder;
    auto q = builder.tensor("query", {spec.batch, spec.qSeq, spec.heads, mk_task::Q_DIM}, queryDtype)
        .pool(MemoryPool::External).addr(query.ptr);
    const auto maxBlocks = mk_task::MaxBlocksPerBatch(spec);
    const Shape keyShape = mk_task::IsPa(spec)
        ? Shape{spec.batch * maxBlocks, spec.blockSize, 1, mk_task::PACKED_K_DIM}
        : Shape{spec.batch, spec.kvCapacity, 1, mk_task::PACKED_K_DIM};
    auto k = builder.tensor("key", keyShape, DType::I8).pool(MemoryPool::External).addr(key.ptr);
    auto value = builder.tensor("value", keyShape, DType::I8).pool(MemoryPool::External).addr(key.ptr);
    auto indices = builder.tensor("sparse_indices", {spec.batch, spec.qSeq, 1, spec.sparseCount}, DType::I32)
        .pool(MemoryPool::External).addr(sparse.ptr);
    auto table = builder.tensor("block_table", {spec.batch, maxBlocks}, DType::I32)
        .pool(MemoryPool::External).addr(blocks.ptr);
    auto qLengths = builder.tensor("actual_seq_lengths_query", {spec.batch}, DType::I32)
        .pool(MemoryPool::External).addr(actualQ.ptr);
    auto kvLengths = builder.tensor("actual_seq_lengths_kv", {spec.batch}, DType::I32)
        .pool(MemoryPool::External).addr(actualKv.ptr);

    OpAttributes attrs;
    attrs.items["layout_query"] = std::string("BSND");
    attrs.items["layout_kv"] = spec.keyLayout;
    attrs.items["scale_value"] = static_cast<double>(mk_task::SOFTMAX_SCALE);
    attrs.items["sparse_mode"] = spec.sparseMode;
    attrs.items["query_dtype"] = static_cast<int64_t>(spec.queryDtype);
    attrs.items["key_dtype"] = static_cast<int64_t>(spec.keyDtype);
    attrs.items["output_dtype"] = static_cast<int64_t>(spec.queryDtype);
    auto output = ops::kv_quant_sparse_flash_attention(attrs, q, k, value, indices, table, qLengths, kvLengths);
    const auto graph = builder.buildOpGraph();
    const auto &outputDesc = graph.tensor(output.id()).desc;
    if (outputDesc.shape != Shape{spec.batch, spec.qSeq, spec.heads, mk_task::LATENT_DIM}
        || outputDesc.dtype != queryDtype || outputDesc.bytes() != golden.size() * 2)
        throw std::runtime_error("inferred output shape/dtype differs from frozen task");

    CompileOptions options;
    const char *home = std::getenv("MEGA_KERNEL_HOME");
    if (!home || !*home) throw std::runtime_error("MEGA_KERNEL_HOME must point to the matching output tree");
    options.mega_kernel_home = home;
    options.enableCache = false;
    LaunchPlanner planner;
    auto plan = planner.buildLaunchPlan<pk_runtime::callbacks::PrintCtx>(graph, options);
    if (plan.opHandles.size() != 1) throw std::runtime_error("expected a single operator plan");
    const auto &handle = plan.opHandles[0];
    if (!handle.tilingData || handle.tilingDataSize != sizeof(Mega::KvQuantSparseFlashAttentionTilingDataMla))
        throw std::runtime_error("unexpected SFA tiling ABI");
    const auto *tiling = static_cast<const Mega::KvQuantSparseFlashAttentionTilingDataMla *>(handle.tilingData);
    const unsigned group = std::min<unsigned>(spec.heads, item.headTileCap ? item.headTileCap : 64);
    if (tiling->headsPerTile != group)
        throw std::runtime_error("linked registrar did not select the requested head tile");
    std::cout << "case=" << item.id() << " heads_per_tile=" << tiling->headsPerTile
              << " total_tiles=" << tiling->totalTileNum << " actualKv=" << host.actualSeqKv[0] << '\n';

    {
        BufferManager buffers(plan);
        buffers.allocate();
        buffers.bindOpHandles();
        const auto bytes = plan.memoryPlan.addrByTensor.at(output.id()).bytes;
        if (bytes != golden.size() * 2) throw std::runtime_error("planned output size mismatch");
        // NaN in both FP16 and BF16: any unwritten output is rejected by the
        // frozen comparison's nonfinite check, even with a 99.5% pass ratio.
        checkAcl(aclrtMemset(buffers.devicePtr(output.id()), bytes, 0xFF, bytes), "output sentinel");
        const uint32_t cores = blade::get_core_num(blade::CoreType::AICORE);
        checkAcl(aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), cores, 1, stream,
            options.mega_kernel_home + "/libprint_callback.so", plan.serializedCbCtx.data(),
            plan.serializedCbCtx.size()), "aclrtLaunchMega");
        checkAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
        std::vector<uint8_t> actual(bytes);
        buffers.copyFromTensor(actual.data(), output.id());
        query.checkUnchanged(host.query); key.checkUnchanged(host.packedKey);
        sparse.checkUnchanged(host.sparseIndices); actualQ.checkUnchanged(host.actualSeqQ);
        actualKv.checkUnchanged(host.actualSeqKv); blocks.checkUnchanged(host.blockTable);
        if (!mk_task::CheckOutput(spec, actual, golden)) return false;
    }
    query.close(); key.close(); sparse.close(); actualQ.close(); actualKv.close(); blocks.close();
    return true;
}

int runSingle(const Case &item, bool smoke)
{
    bool passed = false;
    std::string errorType, message;
    try {
        if (setenv("MK_SFA_HEADS_PER_TILE", std::to_string(item.headTileCap).c_str(), 1) != 0)
            throw std::runtime_error("cannot set head tile environment");
        // Reference construction and computation precede all device work.
        const auto inputs = mk_task::MakeInputs(item.reference);
        const auto expected = mk_task::Golden(item.reference, inputs);
        mk_task::ValidateOutputs(item.reference, expected);
        DeviceContext device;
        device.open();
        passed = runDevice(item, inputs, expected, device.stream);
        device.close();
        if (!passed) errorType = "precision";
    } catch (const std::exception &error) {
        passed = false; errorType = "execution"; message = error.what();
    }
    const auto line = mkverify::resultJsonLine(item.id(), "operator", qsfa_verify::inputSpec(item),
        passed, errorType, message.empty() ? "" : ",\"message\":" + mkverify::quoteJson(message));
    mkverify::appendJsonlLine(std::getenv("MK_VERIFY_RESULTS"), line);
    if (passed) {
        if (smoke) mkverify::printSmokePassed();
        else mkverify::printCasePass(item.id());
    } else {
        std::cerr << "[FAIL] " << item.id() << ": " << errorType << ' ' << message << '\n';
    }
    return passed ? 0 : 1;
}

// The parent never initializes ACL. Each dtype/configuration gets an exec'd
// process, so runtime specialization and graph caches cannot cross cases.
int runAll(const std::vector<Case> &items, const char *executable)
{
    unsigned failed = 0;
    for (const auto &item : items) {
        const pid_t pid = fork();
        if (pid < 0) throw std::runtime_error("fork failed");
        if (pid == 0) {
            const auto id = item.id();
            char *const args[] = {const_cast<char *>(executable), const_cast<char *>("--case"),
                                 const_cast<char *>(id.c_str()), nullptr};
            execvp(executable, args);
            _exit(127);
        }
        int status = 0;
        pid_t waited;
        do { waited = waitpid(pid, &status, 0); } while (waited < 0 && errno == EINTR);
        if (waited < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) ++failed;
    }
    if (failed) mkverify::printAllCasesFail();
    else mkverify::printAllCasesPass();
    return failed ? 1 : 0;
}
#endif
}

int main(int argc, char **argv)
{
    try {
        if (argc == 2 && std::string(argv[1]) == "--list-cases") {
            qsfa_verify::listCases();
            return 0;
        }
        std::string selection = mkverify::getVerifyCaseSelection();
        if (argc == 3 && std::string(argv[1]) == "--case") selection = argv[2];
        else if (argc != 1) {
            std::cerr << "usage: " << argv[0] << " [--list-cases | --case CASE_ID]\n";
            return 2;
        }
        const auto items = qsfa_verify::cases();
        const bool all = mkverify::selectionIsAll(selection);
        const bool smoke = mkverify::selectionIsSmoke(selection);
        auto found = std::find_if(items.begin(), items.end(), [&](const Case &item) { return item.id() == selection; });
        if (!all && !smoke && found == items.end()) {
            std::cerr << "unknown case: " << selection << '\n';
            return 2;
        }
#ifdef MK_SFA_HOST_ONLY
        std::cerr << "CPU build supports only --list-cases; no device adapter is linked.\n";
        return 2;
#else
        if (all) return runAll(items, argv[0]);
        return runSingle(smoke ? items.front() : *found, smoke);
#endif
    } catch (const std::exception &error) {
        std::cerr << "[ERROR] " << error.what() << '\n';
        return 1;
    }
}
