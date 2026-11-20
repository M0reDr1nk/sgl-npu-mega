#ifndef MEGAKERNEL_MATMUL_MXFP8_CPU_SIMULATOR_H
#define MEGAKERNEL_MATMUL_MXFP8_CPU_SIMULATOR_H

#include <cmath>
#include <vector>
#include "../operator_common/helper.h"
#include "../operator_common/fp8_type.h"

namespace cpuSimulator {
namespace {
constexpr int64_t BLOCK = 32;
constexpr int64_t NZN_BLOCK = 32;
constexpr int64_t NZK_BLOCK = 16;
}  // namespace

class MatmulMxfp8Cpu {
public:
    MatmulMxfp8Cpu(int64_t m, int64_t n, int64_t k) {
        int64_t nzN = (n + BLOCK - 1) / BLOCK * BLOCK;
        int64_t nzK = (k + BLOCK - 1) / BLOCK * BLOCK;
        // matrixA
        auto matrixA = randomMatrix(m, k, m, nzK, false);
        initMatrix(matrixA, matrixA_, {m, nzK});
        // matrixB
        auto matrixB = randomMatrix(n, k, nzN, nzK, false);
        initMatrix(matrixB, matrixB_, {nzN, nzK});
        // scaleA
        auto scaleA = randomMatrix(m, nzK / BLOCK, m, nzK / BLOCK, true);
        initMatrix(scaleA, scaleA_, {m, nzK / BLOCK});
        // scaleB
        auto scaleB = randomMatrix(n, nzK / BLOCK, nzN, nzK / BLOCK, true);
        initMatrix(scaleB, scaleB_, {nzN, nzK / BLOCK});
        // matrixC
        computeMatrixC(m, nzN, nzK);
    }
    ~MatmulMxfp8Cpu() = default;
    std::vector<fp8_e4m3> a() const {
        return matrixA_.matrix_;
    }
    std::vector<int64_t> aShape() const {
        return matrixA_.shape_;
    }
    std::vector<fp8_e4m3> b() const {
        return matrixB_.matrix_;
    }
    std::vector<int64_t> bShape() const {
        return matrixB_.shape_;
    }
    std::vector<fp8_e8m0> aScale() const {
        return scaleA_.matrix_;
    }
    std::vector<int64_t> aScaleShape() const {
        return scaleA_.shape_;
    }
    std::vector<fp8_e8m0> bScale() const {
        return scaleB_.matrix_;
    }
    std::vector<int64_t> bScaleShape() const {
        return scaleB_.shape_;
    }
    std::vector<float> c() const {
        return matrixC_.matrix_;
    }
    std::vector<int64_t> cShape() const {
        return matrixC_.shape_;
    }
    std::vector<fp8_e4m3> bNz() const {
        std::vector<fp8_e4m3> res(matrixB_.matrix_.size());
        for (int64_t dim0 = 0; dim0 < matrixB_.shape_[0] / NZN_BLOCK; ++dim0) {
            for (int64_t dim1 = 0; dim1 < matrixB_.shape_[1] / NZK_BLOCK; ++dim1) {
                for (int64_t dim2 = 0; dim2 < NZK_BLOCK; ++dim2) {
                    for (int64_t dim3 = 0; dim3 < NZN_BLOCK; ++dim3) {
                        int64_t srcPos = (dim0 * NZN_BLOCK + dim3) * matrixB_.shape_[1] + dim1 * NZK_BLOCK + dim2;
                        int64_t dstPos = dim0 * NZN_BLOCK * matrixB_.shape_[1] + dim1 * NZK_BLOCK * NZN_BLOCK +
                                         dim2 * NZN_BLOCK + dim3;
                        res[dstPos] = matrixB_.matrix_[srcPos];
                    }
                }
            }
        }
        return res;
    }
    std::vector<int64_t> bNzShape() const {
        return {matrixB_.shape_[0] / NZN_BLOCK, matrixB_.shape_[1] / NZK_BLOCK, NZK_BLOCK, NZN_BLOCK};
    }

private:
    template <typename T>
    struct Matrix {
        std::vector<T> matrix_;
        std::vector<int64_t> shape_;
    };

    std::vector<float> randomMatrix(int64_t row, int64_t col, int64_t rowPad, int64_t colPad, bool isScale) {
        std::vector<float> res;
        float padValue = 0.0f;
        if (isScale) {
            res = generateRandomData<float>(rowPad * colPad, std::uniform_int_distribution<int32_t>(0, 3));
            for (size_t i = 0; i < res.size(); ++i) {
                res[i] = std::pow(2.0f, res[i]);
            }
            padValue = 1.0f;
        } else {
            res = generateRandomData<float>(rowPad * colPad, std::uniform_real_distribution<float>(-1.0f, 1.0f));
            padValue = 0.0f;
        }
        for (int64_t i = row; i < rowPad; ++i) {
            std::fill_n(res.begin() + i * colPad, rowPad, padValue);
        }
        if (col < colPad) {
            for (int64_t i = 0; i < row; ++i) {
                std::fill_n(res.begin() + row * colPad + col, colPad - col, padValue);
            }
        }
        return res;
    }

    template <typename T>
    void initMatrix(const std::vector<float> &randomData, Matrix<T> &matrix, std::vector<int64_t> shape) {
        matrix.matrix_.reserve(randomData.size());
        (void)std::transform(randomData.begin(), randomData.end(), std::back_inserter(matrix.matrix_), [](float val) {
            return (T)val;
        });
        matrix.shape_ = shape;
    }

    void computeMatrixC(int64_t m, int64_t n, int64_t k) {
        matrixC_.matrix_.resize(m * n, 0.0f);
        matrixC_.shape_ = {m, n};
        for (int64_t row = 0; row < m; ++row) {
            for (int64_t col = 0; col < n; ++col) {
                int64_t position = row * n + col;
                for (int64_t j = 0; j < k; ++j) {
                    matrixC_.matrix_[position] += (float)matrixA_.matrix_[row * k + j] *
                                                  (float)matrixB_.matrix_[col * k + j] *
                                                  (float)scaleA_.matrix_[row * k / BLOCK + j / BLOCK] *
                                                  (float)scaleB_.matrix_[col * k / BLOCK + j / BLOCK];
                }
            }
        }
    }

    Matrix<fp8_e4m3> matrixA_;
    Matrix<fp8_e4m3> matrixB_;
    Matrix<fp8_e8m0> scaleA_;
    Matrix<fp8_e8m0> scaleB_;
    Matrix<float> matrixC_;
};
}  // namespace cpuSimulator

#endif //MEGAKERNEL_MATMUL_MXFP8_CPU_SIMULATOR_H
