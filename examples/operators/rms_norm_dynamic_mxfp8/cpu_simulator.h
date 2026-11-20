#ifndef MEGAKERNEL_CPU_SIMULATOR_H
#define MEGAKERNEL_CPU_SIMULATOR_H

#include <cmath>
#include "bfloat16.h"
#include "../operator_common/helper.h"

using bfloat16 = op::bfloat16;

namespace cpuSimulator {
namespace {
constexpr int64_t BLOCK = 32;
}  // namespace

class RmsNormCpu {
public:
    RmsNormCpu(int64_t row, int64_t col, float epsilon) {
        epsilon_ = epsilon;
        // matrixX
        auto matrixX = generateRandomData<float>(row * col, std::uniform_real_distribution<float>(-1.0f, 1.0f));
        initMatrix<float>(matrixX, matrixX_, {row, col});
        // matrixGamma
        auto matrixGamma = generateRandomData<float>(col, std::uniform_real_distribution<float>(-1.0f, 1.0f));
        initMatrix<bfloat16>(matrixGamma, matrixGamma_, {col});
        // matrixY
        computeMatrixY(row, col);
    }

    std::vector<float> x() const {
        return matrixX_.matrix_;
    }
    std::vector<int64_t> xShape() const {
        return matrixX_.shape_;
    }
    std::vector<bfloat16> gamma() const {
        return matrixGamma_.matrix_;
    }
    std::vector<int64_t> gammaShape() const {
        return matrixGamma_.shape_;
    }
    std::vector<float> y() const {
        return matrixY_.matrix_;
    }
    std::vector<int64_t> yShape() const {
        return matrixY_.shape_;
    }

private:
    template <typename T>
    struct Matrix {
        std::vector<T> matrix_;
        std::vector<int64_t> shape_;
    };

    template <typename T>
    void initMatrix(const std::vector<float> &randomData, Matrix<T> &matrix, std::vector<int64_t> shape) {
        matrix.matrix_.reserve(randomData.size());
        (void)std::transform(randomData.begin(), randomData.end(), std::back_inserter(matrix.matrix_), [](float val) {
            return (T)val;
        });
        matrix.shape_ = shape;
    }

    void computeMatrixY(int64_t row, int64_t col) {
        matrixY_.matrix_.resize(row * col);
        matrixY_.shape_ = {row, col};
        for (int64_t i = 0; i < row; ++i) {
            float rowSum = 0.0f;
            for (int64_t j = 0; j < col; ++j) {
                rowSum += matrixX_.matrix_[i * col + j] * matrixX_.matrix_[i * col + j];
            }
            float mean = rowSum / col;
            float rstd = 1.0f / std::sqrt(mean + epsilon_);

            for (int64_t j = 0; j < col; ++j) {
                matrixY_.matrix_[i * col + j] = matrixX_.matrix_[i * col + j] * (float)matrixGamma_.matrix_[j] * rstd;
            }
        }
    }

    float epsilon_;
    Matrix<float> matrixX_;
    Matrix<bfloat16> matrixGamma_;
    Matrix<float> matrixY_;
};
}  // namespace cpuSimulator

#endif // MEGAKERNEL_CPU_SIMULATOR_H
