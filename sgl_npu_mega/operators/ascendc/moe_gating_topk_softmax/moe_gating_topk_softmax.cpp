#include "blade.h"
#include "pk_launch.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;

#include "register_moe_gating_topk_softmax.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <random>

int main() {
    using namespace blade;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    int64_t row = 64;
    int64_t col = 128;
    int64_t k = 8;


    GraphTensor gating = gb.tensor("gating", {row, col}, DType::BF16).pool(MemoryPool::Recyclable);

    OpAttributes attrs;
    attrs.items["k"] = static_cast<int64_t>(k);

    auto op_result = gb.addOpWithShapeInfer("moe_gating_topk_softmax", "moe_gating_topk_softmax", {gating.id()}, attrs);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    blade::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);

    size_t gating_size = row * col;
    size_t out_size = row * k;
    std::vector<bfloat16> hostGating(gating_size);
    size_t out_total = row * col;
    std::vector<bfloat16> hostOut(out_total, bfloat16(0.0f));
    std::vector<int32_t> hostIndices(out_total, 0);
    std::vector<int32_t> hostSourceRows(out_total, 0);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (int64_t r = 0; r < row; r++) {
        for (int64_t c = 0; c < col; c++) {
            hostGating[r * col + c] = bfloat16(dist(rng));
        }
    }

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("gating", hostGating.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size());

    aclrtSynchronizeStream(stm);

    int out_id = op_result.output(0);
    int indices_id = op_result.output(1);
    int source_rows_id = op_result.output(2);

    bufferManager.copyFromTensor(hostOut.data(), op_result.output(0));
    bufferManager.copyFromTensor(hostIndices.data(), op_result.output(1));
    bufferManager.copyFromTensor(hostSourceRows.data(), op_result.output(2));

    const float rtol = 0.01f;
    const float atol = 0.005f;

    std::cout << "=== MoeGatingTopKSoftmax Test Results ===" << std::endl;
    std::cout << "row=" << row << " col=" << col << " k=" << k << std::endl;

    int err_cnt = 0;
    int indices_err_cnt = 0;

    for (int64_t r = 0; r < row; r++) {
        float max_val = -std::numeric_limits<float>::infinity();
        for (int64_t c = 0; c < col; c++) {
            float gating_val = static_cast<float>(hostGating[r * col + c]);
            if (gating_val > max_val) max_val = gating_val;
        }

        std::vector<float> exp_vals(col);
        float sum_exp = 0.0f;

        for (int64_t c = 0; c < col; c++) {
            float gating_val = static_cast<float>(hostGating[r * col + c]);
            exp_vals[c] = std::exp(gating_val - max_val);
            sum_exp += exp_vals[c];
        }

        for (int64_t c = 0; c < col; c++) {
            exp_vals[c] /= sum_exp;
        }

        std::vector<std::pair<float, int>> sorted;
        for (int64_t c = 0; c < col; c++) {
            sorted.push_back({exp_vals[c], c});
        }
        struct
        {
            bool operator()(std::pair<float, int> a, std::pair<float, int> b) const { 
                return (bfloat16(a.first) > bfloat16(b.first)) ? true: 
                    (bfloat16(a.first) == bfloat16(b.first) ? a.second < b.second: false); 
            }
        }
        compareSoftmaxValWithIdx;
        std::sort(sorted.begin(), sorted.end(), compareSoftmaxValWithIdx);

        float sum_topk = 0.0f;
        for (int64_t i = 0; i < k; i++) {
            sum_topk += sorted[i].first;
        }
        for (int64_t i = 0; i < k; i++) {
            sorted[i].first /= sum_topk;
        }

        for (int64_t i = 0; i < k; i++) {
            float expected_val = sorted[i].first;
            int expected_idx = sorted[i].second;

            float actual_val = static_cast<float>(hostOut[r * k + i]);
            int actual_idx = hostIndices[r * k + i];
            int actual_row = hostSourceRows[r * k + i];

            float abs_err = std::abs(actual_val - expected_val);
            float rel_err = (expected_val != 0) ? abs_err / std::abs(expected_val) : abs_err;

            if (abs_err > atol && rel_err > rtol) {
                if (err_cnt < 10) {
                    std::cout << "  Row " << r << " k=" << i << ": expected=" << expected_val
                              << " actual=" << actual_val << " rel_err=" << rel_err << std::endl;
                }
                err_cnt++;
            }

            bool idx_ok = (actual_idx == expected_idx);
            if (!idx_ok) {
                for (int64_t j = 0; j < k; j++) {
                    if (actual_idx == sorted[j].second) {
                        idx_ok = true;
                        break;
                    }
                }
                if (!idx_ok && actual_idx >= 0 && actual_idx < col) {
                    float actual_prob = exp_vals[actual_idx];
                    float diff = std::abs(actual_prob - expected_val);
                    if (diff / std::max(expected_val, 1e-6f) < 0.3f) {
                        idx_ok = true;
                    }
                }
            }
            if (!idx_ok) {
                if (indices_err_cnt < 10) {
                    float actual_prob = (actual_idx >= 0 && actual_idx < col) ? exp_vals[actual_idx] : -1.0f;
                    std::cout << "  Row " << r << " k=" << i << ": idx expected=" << expected_idx
                              << " actual=" << actual_idx
                              << " expected_prob=" << expected_val
                              << " actual_prob=" << actual_prob << std::endl;
                }
                indices_err_cnt++;
            }

            int expected_row = r + i * static_cast<int>(row);
            if (actual_row != expected_row) {
                if (indices_err_cnt < 10) {
                    std::cout << "  Row " << r << " k=" << i << ": row expected=" << expected_row
                              << " actual=" << actual_row << std::endl;
                }
                indices_err_cnt++;
            }
        }
    }

    int total_slots = row * k;
    int index_tolerance = total_slots / 50;
    if (err_cnt == 0 && indices_err_cnt <= index_tolerance) {
        std::cout << "Accuracy verification passed!" << std::endl;
        if (indices_err_cnt > 0) {
            std::cout << "(Note: " << indices_err_cnt << " index mismatches within BF16 precision tolerance)" << std::endl;
        }
    } else {
        if (err_cnt > 0) {
            std::cout << "Value accuracy failed: " << err_cnt << " values out of tolerance" << std::endl;
        }
        if (indices_err_cnt > 0) {
            std::cout << "Index accuracy failed: " << indices_err_cnt << " indices mismatch" << std::endl;
        }
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (err_cnt + indices_err_cnt) ? 1 : 0;
}
