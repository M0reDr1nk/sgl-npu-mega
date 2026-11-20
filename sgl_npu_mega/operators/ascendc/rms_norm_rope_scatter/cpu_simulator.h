#ifndef MEGAKERNEL_CPU_SIMULATOR_H
#define MEGAKERNEL_CPU_SIMULATOR_H

#include "bfloat16.h"
#include "../operator_common/fp8_type.h"
#include "../operator_common/helper.h"

using bfloat16 = op::bfloat16;

namespace cpuSimulator {
class RmsNormRopeScatterCpu {
public:
    RmsNormRopeScatterCpu(int64_t row, int64_t rmsNormHeadSize, int64_t ropeHeadSize, float epsilon) {
        epsilon_ = epsilon;
        // matrixX
        auto matrixX = generateRandomData<float>(row * (rmsNormHeadSize + ropeHeadSize), std::uniform_real_distribution<float>(-1.0f, 1.0f));
        initMatrix<float>(matrixX, matrixX_, {row, rmsNormHeadSize + ropeHeadSize});
        // matrixGamma
        auto matrixGamma = generateRandomData<float>(rmsNormHeadSize, std::uniform_real_distribution<float>(-1.0f, 1.0f));
        initMatrix<bfloat16>(matrixGamma, matrixGamma_, {rmsNormHeadSize});
        // matrixSin
        auto matrixSin = generateRandomData<float>(row * ropeHeadSize, std::uniform_real_distribution<float>(-1.0f, 1.0f));
        initMatrix<bfloat16>(matrixSin, matrixSin_, {row, ropeHeadSize});
        // matrixCos
        auto matrixCos = generateRandomData<float>(row * ropeHeadSize, std::uniform_real_distribution<float>(-1.0f, 1.0f));
        initMatrix<bfloat16>(matrixCos, matrixCos_, {row, ropeHeadSize});
        // matrixCacheIndex
        matrixCacheIndex_.shape_ = {row};
        for (int64_t i = 0; i < row; ++i) {
            matrixCacheIndex_.matrix_.push_back(i);
        }
        int64_t blockNum = 1;
        int64_t blockSize = 128;
        int64_t headNum = 1;
        int64_t dTile = 656;
        matrixKvKrCacheIn_.shape_ = {blockNum, blockSize, headNum, dTile};
        matrixKvKrCacheIn_.matrix_.resize(blockNum * blockSize * headNum * dTile, (fp8_e4m3)0.0f);
        matrixKvKrCacheIn_.shape_ = {blockNum, blockSize, headNum, dTile};
        matrixKvKrCacheUpdate_.matrix_.resize(blockNum * blockSize * headNum * dTile, 0.0f);
        computeRmsNorm(row, rmsNormHeadSize, rmsNormHeadSize + ropeHeadSize, dTile);
        computeRope(row, ropeHeadSize, rmsNormHeadSize, rmsNormHeadSize + ropeHeadSize, dTile);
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
    std::vector<bfloat16> sin() const {
        return matrixSin_.matrix_;
    }
    std::vector<int64_t> sinShape() const {
        return matrixSin_.shape_;
    }
    std::vector<bfloat16> cos() const {
        return matrixCos_.matrix_;
    }
    std::vector<int64_t> cosShape() const {
        return matrixCos_.shape_;
    }
    std::vector<fp8_e4m3> kvKrCacheIn() const {
        return matrixKvKrCacheIn_.matrix_;
    }
    std::vector<int64_t> kvKrCacheInShape() const {
        return matrixKvKrCacheIn_.shape_;
    }
    std::vector<int64_t> cacheIndex() const {
        return matrixCacheIndex_.matrix_;
    }
    std::vector<int64_t> cacheIndexShape() const {
        return matrixCacheIndex_.shape_;
    }
    std::vector<float> kvKrCacheUpdate() const {
        return matrixKvKrCacheUpdate_.matrix_;
    }
    std::vector<int64_t> kvKrCacheUpdateShape() const {
        return matrixKvKrCacheUpdate_.shape_;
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

    void computeRmsNorm(int64_t row, int64_t col, int64_t stride, int64_t dTile) {
        for (int64_t i = 0; i < row; ++i) {
            float rowSum = 0.0f;
            for (int64_t j = 0; j < col; ++j) {
                rowSum += matrixX_.matrix_[i * stride + j] * matrixX_.matrix_[i * stride + j];
            }
            float mean = rowSum / col;
            float rstd = 1.0f / std::sqrt(mean + epsilon_);

            for (int64_t j = 0; j < col; ++j) {
                matrixKvKrCacheUpdate_.matrix_[i * dTile + j] = matrixX_.matrix_[i * stride + j] * (float)matrixGamma_.matrix_[j] * rstd;
            }
        }
    }

    void computeRope(int64_t row, int64_t col, int64_t offset, int64_t stride, int64_t dTile) {
        for (int64_t i = 0; i < row; ++i) {
            for (int64_t j = 0; j < col / 2; ++j) {
                matrixKvKrCacheUpdate_.matrix_[offset + i * dTile + j] = matrixX_.matrix_[offset + i * stride + j * 2] *
                                                                         (float)matrixCos_.matrix_[i * col + j] -
                                                                         matrixX_.matrix_[offset + i * stride + j * 2 + 1] *
                                                                         (float)matrixSin_.matrix_[i * col + j];
            }
            for (int64_t j = 0; j < col / 2; ++j) {
                matrixKvKrCacheUpdate_.matrix_[offset + i * dTile + col / 2 + j] = matrixX_.matrix_[offset + i * stride + j * 2 + 1] *
                                                                         (float)matrixCos_.matrix_[i * col + col / 2 + j] +
                                                                         matrixX_.matrix_[offset + i * stride + j * 2] *
                                                                         (float)matrixSin_.matrix_[i * col + col / 2 + j];
            }
        }
    }

    float epsilon_;
    Matrix<float> matrixX_;
    Matrix<bfloat16> matrixGamma_;
    Matrix<bfloat16> matrixSin_;
    Matrix<bfloat16> matrixCos_;
    Matrix<fp8_e4m3> matrixKvKrCacheIn_;
    Matrix<int64_t> matrixCacheIndex_;
    Matrix<float> matrixKvKrCacheUpdate_;
};
}  // namespace cpuSimulator
#endif // MEGAKERNEL_CPU_SIMULATOR_H
