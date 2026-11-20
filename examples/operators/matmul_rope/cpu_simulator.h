#ifndef MEGAKERNEL_CPU_SIMULATOR_H
#define MEGAKERNEL_CPU_SIMULATOR_H

#include "../operator_common/helper.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;

namespace cpuSimulator {
class MatmulRope {
public:
    MatmulRope(int64_t batch, int64_t seqLen, int64_t numHead, int64_t qcHeadSize, int64_t qrHeadSize, int64_t qnHeadSize) {
        // matrixA
        auto matrixA = generateRandomData<float>(batch * seqLen * numHead * (qcHeadSize + qrHeadSize), std::uniform_real_distribution<float>(-1.0f, 1.0f));
        initMatrix<float>(matrixA, matrixA_, {batch * seqLen, numHead * (qcHeadSize + qrHeadSize)});
        // matrixB
        auto matrixB = generateRandomData<float>(numHead * qcHeadSize * qnHeadSize, std::uniform_real_distribution<float>(-1.0f, 1.0f));
        initMatrix<bfloat16>(matrixB, matrixB_, {numHead, qcHeadSize, qnHeadSize});
        // matrixSin
        auto matrixSin = generateRandomData<float>(batch * seqLen * qrHeadSize, std::uniform_real_distribution<float>(-1.0f, 1.0f));
        initMatrix<bfloat16>(matrixSin, matrixSin_, {batch * seqLen, qrHeadSize});
        // matrixCos
        auto matrixCos = generateRandomData<float>(batch * seqLen * qrHeadSize, std::uniform_real_distribution<float>(-1.0f, 1.0f));
        initMatrix<bfloat16>(matrixCos, matrixCos_, {batch * seqLen, qrHeadSize});
        // matrixCos
        auto matrixWorkSpace = generateRandomData<float>(batch * seqLen * numHead * qcHeadSize, std::uniform_real_distribution<float>(-0.0f, 0.0f));
        initMatrix<bfloat16>(matrixWorkSpace, matrixWorkSpace_, {batch * seqLen, numHead * qcHeadSize});
        matrixC_.shape_ = {batch * seqLen, numHead, (qnHeadSize + qrHeadSize)};
        matrixC_.matrix_.resize(batch * seqLen * numHead * (qnHeadSize + qrHeadSize), 0.0f);
        computeMatmul(numHead, qcHeadSize, qrHeadSize, qnHeadSize);
        computeRope(batch * seqLen, numHead, qrHeadSize, qcHeadSize, qnHeadSize);
    }

    std::vector<float> a() const {
        return matrixA_.matrix_;
    }
    std::vector<int64_t> aShape() const {
        return matrixA_.shape_;
    }
    std::vector<bfloat16> b() const {
        return matrixB_.matrix_;
    }
    std::vector<int64_t> bShape() const {
        return matrixB_.shape_;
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
    std::vector<bfloat16> workSpace() const {
        std::vector<bfloat16> res(matrixWorkSpace_.matrix_.size(), 0.0f);
        return res;
    }
    std::vector<int64_t> workSpaceShape() const {
        return matrixWorkSpace_.shape_;
    }
    std::vector<float> c() const {
        return matrixC_.matrix_;
    }
    std::vector<int64_t> cShape() const {
        return matrixC_.shape_;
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

    void computeMatmul(int64_t numHead, int64_t qcHeadSize, int64_t qrHeadSize, int64_t qnHeadSize) {
        for (int64_t bs = 0; bs < matrixWorkSpace_.shape_[0]; ++bs) {
            for (int64_t headIndex = 0; headIndex < numHead; ++headIndex) {
                int64_t srcOffset = bs * numHead * (qcHeadSize + qrHeadSize) + headIndex * (qcHeadSize + qrHeadSize);
                int64_t dstOffset = bs * numHead * qcHeadSize + headIndex * qcHeadSize;
                for (int64_t k = 0; k < qcHeadSize; ++k) {
                    matrixWorkSpace_.matrix_[dstOffset + k] = (bfloat16)matrixA_.matrix_[srcOffset + k];
                }
            }
        }
        for (int64_t bs = 0; bs < matrixC_.shape_[0]; ++bs) {
            for (int64_t headIndex = 0; headIndex < matrixC_.shape_[1]; ++headIndex) {
                int64_t aOffset = bs * matrixC_.shape_[1] * qcHeadSize +
                                  headIndex * qcHeadSize;
                int64_t bOffset = headIndex * qcHeadSize * qnHeadSize;
                int64_t cOffset = bs * matrixC_.shape_[1] * matrixC_.shape_[2] +
                                  headIndex * matrixC_.shape_[2];
                for (int64_t i = 0; i < qnHeadSize; ++i) {
                    for (int64_t k = 0; k < qcHeadSize; ++k) {
                        matrixC_.matrix_[cOffset + i] += (float)matrixWorkSpace_.matrix_[aOffset + k] *
                                                         (float)matrixB_.matrix_[bOffset + i + k * qnHeadSize];
                    }
                }
            }
        }
    }

    void computeRope(int64_t bs, int64_t row, int64_t col, int64_t inOffset, int64_t outOffset) {
        for (int64_t curBs = 0; curBs < bs; ++curBs) {
            for (int64_t i = 0; i < row; ++i) {
                for (int64_t j = 0; j < col / 2; ++j) {
                    matrixC_.matrix_[outOffset + curBs * row * (col + outOffset) + i * (col + outOffset) + j] =
                        matrixA_.matrix_[inOffset + curBs * row * (col + inOffset) + i * (col + inOffset) + j * 2] *
                            (float)matrixCos_.matrix_[curBs * col + j] -
                        matrixA_.matrix_[inOffset + curBs * row * (col + inOffset) + i * (col + inOffset) + j * 2 + 1] *
                            (float)matrixSin_.matrix_[curBs * col + j];
                }
                for (int64_t j = 0; j < col / 2; ++j) {
                    matrixC_.matrix_[outOffset + curBs * row * (col + outOffset) + i * (col + outOffset) + col / 2 + j] =
                        matrixA_.matrix_[inOffset + curBs * row * (col + inOffset) + i * (col + inOffset) + j * 2 + 1] *
                            (float)matrixCos_.matrix_[curBs * col + col / 2 + j] +
                        matrixA_.matrix_[inOffset + curBs * row * (col + inOffset) + i * (col + inOffset) + j * 2] *
                            (float)matrixSin_.matrix_[curBs * col + col / 2 + j];
                }
            }
        }
    }

    Matrix<float> matrixA_;
    Matrix<bfloat16> matrixB_;
    Matrix<bfloat16> matrixSin_;
    Matrix<bfloat16> matrixCos_;
    Matrix<bfloat16> matrixWorkSpace_;
    Matrix<float> matrixC_;
};
} // namespace cpuSimulator
#endif // MEGAKERNEL_CPU_SIMULATOR_H
