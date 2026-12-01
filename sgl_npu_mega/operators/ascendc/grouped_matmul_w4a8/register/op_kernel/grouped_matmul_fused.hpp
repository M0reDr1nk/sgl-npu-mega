#pragma once

#include "grouped_matmul_fused_tiling.h"
#include "catlass/gemm/tile/ascend950/copy_l0c_to_ub.hpp"
#include "../../../swiglu_group_quant/register/op_kernel/swiglu_group_quant_base.h"

namespace MkGroupedFusion {
using namespace Catlass;
__aicore__ inline uint32_t DivUp(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
__aicore__ inline uint32_t MinSize(uint32_t a, uint32_t b) { return a < b ? a : b; }
constexpr AscendC::FixpipeConfig UB_CONFIG{AscendC::CO2Layout::ROW_MAJOR, true};

constexpr AscendC::MicroAPI::CastTrait FINALIZE_TO_FLOAT = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN,
};
constexpr AscendC::MicroAPI::CastTrait FINALIZE_TO_BF16 = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT,
};

template <uint32_t Stride, bool HasSkip>
__simd_vf__ inline void FinalizeTop8Vf(__ubuf__ bfloat16_t *out,
    __ubuf__ bfloat16_t *results, __ubuf__ float *weights,
    __ubuf__ bfloat16_t *skip, float routedScale, uint32_t cols)
{
    using namespace AscendC::MicroAPI;
    constexpr uint32_t FLOAT_LANES = 64;
    const uint16_t blocks = cols / FLOAT_LANES;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<bfloat16_t> bf16;
    RegTensor<float> sum, tmp, weight;
    for (uint16_t block = 0; block < blocks; ++block) {
        uint32_t offset = block * FLOAT_LANES;
        DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(bf16, results + offset);
        Cast<float, bfloat16_t, FINALIZE_TO_FLOAT>(sum, bf16, mask);
        DataCopy<float, LoadDist::DIST_BRC_B32>(weight, weights);
        Mul(sum, sum, weight, mask);
        for (uint16_t rank = 1; rank < 8; ++rank) {
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(bf16, results + rank * Stride + offset);
            Cast<float, bfloat16_t, FINALIZE_TO_FLOAT>(tmp, bf16, mask);
            DataCopy<float, LoadDist::DIST_BRC_B32>(weight, weights + rank);
            Mul(tmp, tmp, weight, mask);
            Add(sum, sum, tmp, mask);
        }
        Cast<bfloat16_t, float, FINALIZE_TO_BF16>(bf16, sum, mask);
        Cast<float, bfloat16_t, FINALIZE_TO_FLOAT>(sum, bf16, mask);
        Muls(sum, sum, routedScale, mask);
        Cast<bfloat16_t, float, FINALIZE_TO_BF16>(bf16, sum, mask);
        if constexpr (HasSkip) {
            Cast<float, bfloat16_t, FINALIZE_TO_FLOAT>(sum, bf16, mask);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(bf16, skip + offset);
            Cast<float, bfloat16_t, FINALIZE_TO_FLOAT>(tmp, bf16, mask);
            Add(sum, sum, tmp, mask);
            Cast<bfloat16_t, float, FINALIZE_TO_BF16>(bf16, sum, mask);
        }
        DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(out + offset, bf16, mask);
    }
}

// Same Fixpipe scale and BF16 conversion as the proven GM-output A8W4
// kernel, with destination UB on AIV0. This preserves the GEMM BF16 boundary.
template <class TensorSrc, class TensorDst>
struct CopyScaledL0CToUb {
    struct Params { float scale = 1.0f; } params;
    __aicore__ inline void operator()(
        const TensorDst &dst, const TensorSrc &src, uint8_t unitFlag = 0) {
        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> p;
        p.nSize = tla::get<1>(dst.shape());
        p.mSize = tla::get<0>(dst.shape());
        p.srcStride = tla::get<1, 1>(src.stride()) / tla::get<0, 0>(src.stride());
        p.dstStride = tla::get<0>(dst.stride());
        p.quantPre = Gemm::Tile::CopyL0CToDstQuantMode<
            Arch::Ascend950, float, bfloat16_t, Gemm::Tile::ScaleGranularity::PER_TENSOR>::VALUE;
        p.deqScalar = static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&params.scale));
        p.unitFlag = unitFlag;
        p.dualDstCtl = 0;
        p.subBlockId = 0;
        AscendC::Fixpipe<bfloat16_t, float, UB_CONFIG>(
            dst.data()[dst.layout()(dst.coord())], src.data()[src.layout()(src.coord())], p);
    }
};

template <class Base>
struct UbTileCopy : Base {
    template <class TensorC>
    using CopyL0CToDst = CopyScaledL0CToUb<typename Base::TensorL0C, TensorC>;
};

template <bool GateUp, uint32_t TileN = 256>
class Kernel {
public:
    // BlockPrologue uses two pairs of 32-KiB input/output buffers. Epilogue
    // storage starts after them and is never aliased with weight unpacking.
    static constexpr uint32_t PROLOGUE_BYTES = 2 * (32 * 1024 + 32 * 1024);
    static constexpr uint32_t BLOCK_M = 16;
    static constexpr uint32_t BLOCK_N = TileN;
    static constexpr uint32_t BLOCK_K = TileN > 256 ? 128 : 256;
    static constexpr uint32_t BLOCK_ELEMENTS = BLOCK_M * BLOCK_N;
    static constexpr uint32_t RESULT_BYTES = BLOCK_ELEMENTS * sizeof(bfloat16_t);
    static constexpr uint32_t RESULT0 = PROLOGUE_BYTES;
    static constexpr uint32_t JOB_BYTES = (GateUp ? 2 : 1) * RESULT_BYTES;
    static constexpr uint32_t ORIGIN = RESULT0 + 2 * JOB_BYTES;
    static constexpr uint32_t FLOAT_SCRATCH = ORIGIN + RESULT_BYTES;
    static constexpr uint32_t INV_SCALE = FLOAT_SCRATCH + BLOCK_ELEMENTS * sizeof(float);
    static constexpr uint32_t QUANT = INV_SCALE + BLOCK_ELEMENTS / 8 * sizeof(float);
    static constexpr uint32_t SCALE = QUANT + BLOCK_ELEMENTS;
    static constexpr uint32_t MX_SCRATCH = SCALE + BLOCK_M * 32;
    static constexpr uint32_t UB_END = MX_SCRATCH + BLOCK_M * 32 * sizeof(uint16_t) * 2;
    static constexpr uint16_t READY = 12;
    static constexpr uint16_t CONSUMED = 14;
    static constexpr uint16_t SUBCORE_OFFSET = 16;
    static constexpr uint8_t SYNC_MODE = 4;
    static_assert(UB_END <= Arch::Ascend950::UB_SIZE);
    // Each AIV unpacks half of a K block into one fixed 32-KiB slot.
    static_assert(BLOCK_N * BLOCK_K / 2 <= 32 * 1024);

    using L1Shape = tla::Shape<tla::Int<BLOCK_M>, tla::Int<BLOCK_N>, tla::Int<BLOCK_K>>;
    using L0Shape = tla::Shape<tla::Int<BLOCK_M>, tla::Int<BLOCK_N>, tla::Int<128>>;
    using ScaleLayoutA = decltype(tla::MakeMxScaleLayout<float8_e8m0_t, layout::RowMajor, false>(1U, 8U));
    using ScaleLayoutB = decltype(tla::MakeMxScaleLayout<float8_e8m0_t, layout::ColumnMajor, true>(8U, 256U));
    using BaseCopy = Gemm::Tile::PackedMxA8W4TileCopyTla<
        Arch::Ascend950, float8_e4m3_t, layout::RowMajor,
        float4_e2m1x2_t, layout::Weight4BitnZ, float8_e4m3_t, layout::nZ,
        float8_e8m0_t, ScaleLayoutA, float8_e8m0_t, ScaleLayoutB,
        bfloat16_t, layout::RowMajor, void, false, Gemm::Tile::ScaleGranularity::PER_TENSOR>;
    using TileCopy = UbTileCopy<BaseCopy>;
    using MmadPolicy = Gemm::MmadA8W4Mx<Arch::Ascend950, true, false, 16, 1, 2, 2, 2, (TileN > 256 ? 1 : 2)>;
    using BlockMmad = Gemm::Block::BlockMmadA8W4Mx<
        MmadPolicy, L1Shape, L0Shape, float8_e4m3_t, float8_e4m3_t, bfloat16_t, void, TileCopy>;
    using BlockPrologue = Gemm::Block::BlockPrologue<
        Gemm::MxA8W4Prologue<Arch::Ascend950, 2>,
        Gemm::GemmType<float4_e2m1x2_t, layout::Weight4BitnZ>,
        Gemm::GemmType<float8_e4m3_t, layout::nZ>, L1Shape, TileCopy>;


    __aicore__ inline Kernel(__gm__ uint8_t *ios, __gm__ uint8_t *args,
                            uint16_t tile, uint16_t tiles)
        : io(reinterpret_cast<__gm__ uint64_t *>(ios)), tileId(tile), tileCount(tiles) {
        auto gm = reinterpret_cast<__gm__ GroupedMatmulFusedArgs *>(args);
        p.m = gm->m; p.n = gm->n; p.k = gm->k; p.numExperts = gm->numExperts;
        p.lanes = gm->lanes; p.topk = gm->topk; p.hasSkip = gm->hasSkip;
        p.dumpIntermediates = gm->dumpIntermediates; p.routedScale = gm->routedScale;
        p.pipelineDepth = gm->pipelineDepth;
        p.balanceGateTail = gm->balanceGateTail;
        groups.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(io[2]));
        active.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(io[5]));
        if constexpr (!GateUp) {
            rowMap.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(io[7]));
            experts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(io[8]));
            weights.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[9]));
        }
    }

    __aicore__ inline void Run() {
        auto layoutB = tla::MakeLayout<float4_e2m1x2_t, layout::Weight4BitnZ>(static_cast<uint32_t>(p.k), static_cast<uint32_t>(p.n));
        typename BlockPrologue::Params pp{L1Shape{}, layoutB, false, resource};
        if ASCEND_IS_AIC {
            for (uint16_t stage = 0; stage < 2; ++stage) {
                AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(8 + stage);
                AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(8 + stage + SUBCORE_OFFSET);
            }
            BlockMmad mm(resource);
            Tasks<true>(mm, pp);
            DrainCube();
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        if ASCEND_IS_AIV {
            AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
            BlockPrologue prologue(pp);
            Tasks<false>(prologue, pp);
            ConsumePending();
            for (uint16_t stage = 0; stage < 2; ++stage) {
                AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(8 + stage);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

private:
    template <class T>
    __aicore__ inline AscendC::LocalTensor<T> Ub(uint32_t offset) {
        return resource.ubBuf.template GetBufferByByte<T>(offset);
    }

    template <bool Cube, class Block>
    __aicore__ inline void Matmul(Block &block, const typename BlockPrologue::Params &pp,
                                 uint32_t expert, uint32_t row, uint32_t rows,
                                 uint32_t col, uint32_t cols, uint32_t ubOffset) {
        GemmCoord shape{rows, cols, static_cast<uint32_t>(p.k)};
        if constexpr (Cube) {
            AscendC::GlobalTensor<float8_e4m3_t> a;
            a.SetGlobalBuffer(reinterpret_cast<__gm__ float8_e4m3_t *>(io[0]));
            auto ta = tla::MakeTensor(a, tla::MakeLayout<float8_e4m3_t, layout::RowMajor>(static_cast<uint32_t>(p.m), static_cast<uint32_t>(p.k)), Arch::PositionGM{});
            auto ba = GetTile(ta, tla::MakeCoord(row, 0U), tla::MakeShape(rows, p.k));
            const uint64_t scaleK = DivUp(p.k, uint64_t{64}) * 2;
            AscendC::GlobalTensor<float8_e8m0_t> sa, sb;
            sa.SetGlobalBuffer(reinterpret_cast<__gm__ float8_e8m0_t *>(io[3]) + row * scaleK);
            sb.SetGlobalBuffer(reinterpret_cast<__gm__ float8_e8m0_t *>(io[4]) + expert * scaleK * p.n);
            auto tsa = tla::MakeTensor(sa, tla::MakeMxScaleLayout<float8_e8m0_t, layout::RowMajor, false>(rows, DivUp(p.k, uint64_t{32})), Arch::PositionGM{});
            auto tsb = tla::MakeTensor(sb, tla::MakeMxScaleLayout<float8_e8m0_t, layout::ColumnMajor, true>(DivUp(p.k, 32U), static_cast<uint32_t>(p.n)), Arch::PositionGM{});
            auto bsb = GetTile(tsb, tla::MakeCoord(0U, col), tla::MakeShape(DivUp(p.k, uint64_t{32}), cols));
            auto tc = tla::MakeTensor(Ub<bfloat16_t>(ubOffset),
                tla::MakeLayout<bfloat16_t, layout::RowMajor>(rows, cols), Arch::PositionUB{});
            block(ba, tc, shape, tsa, bsb);
        } else {
            AscendC::GlobalTensor<float4_e2m1x2_t> b;
            b.SetGlobalBuffer(reinterpret_cast<__gm__ float4_e2m1x2_t *>(io[1]) + expert * (p.k / 2) * p.n);
            auto tb = tla::MakeTensor(b, pp.layoutPrologueB, Arch::PositionGM{});
            auto bb = GetTile(tb, tla::MakeCoord(0U, col), tla::MakeShape(p.k, cols));
            Prefetch(block, bb, shape, pp);
        }
    }

    struct Pending {
        uint32_t row, rows, col, cols, stage;
        bool valid = false;
    } pending{};
    uint32_t issued = 0;

    __aicore__ inline uint32_t Stage() const {
        return p.pipelineDepth == 2 ? issued % 2 : 0;
    }
    __aicore__ inline uint32_t ResultOffset() const {
        return RESULT0 + Stage() * JOB_BYTES;
    }
    __aicore__ inline void WaitConsumed(uint32_t stage) {
        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(CONSUMED + stage);
        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(CONSUMED + stage + SUBCORE_OFFSET);
    }
    template <bool Cube>
    __aicore__ inline void Acquire() {
        if constexpr (Cube) {
            if (p.pipelineDepth == 2 && issued >= 2) WaitConsumed(Stage());
        }
    }
    __aicore__ inline void DrainCube() {
        if (p.pipelineDepth == 2) {
            const uint32_t first = issued > 2 ? issued - 2 : 0;
            for (uint32_t i = first; i < issued; ++i) WaitConsumed(i % 2);
        }
    }
    __aicore__ inline void ConsumePending() {
        if (!pending.valid) return;
        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(READY + pending.stage);
        if (AscendC::GetSubBlockIdx() == 0) {
            const uint32_t offset = RESULT0 + pending.stage * JOB_BYTES;
            if constexpr (GateUp) Swiglu(pending.row, pending.rows, pending.col, pending.cols, offset);
            else Finalize(pending.row, pending.col, pending.cols, offset);
            // Scratch is shared between epilogues; finish vector work and GM
            // stores before reuse, including optional diagnostic stores.
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(CONSUMED + pending.stage);
        pending.valid = false;
    }
    template <bool Cube>
    __aicore__ inline void Handoff(uint32_t row, uint32_t rows, uint32_t col, uint32_t cols) {
        const uint32_t stage = Stage();
        if constexpr (Cube) {
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(READY + stage);
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(READY + stage + SUBCORE_OFFSET);
            if (p.pipelineDepth != 2) WaitConsumed(stage);
        } else {
            pending = {row, rows, col, cols, stage, true};
            if (p.pipelineDepth != 2) ConsumePending();
        }
        ++issued;
    }

    // Reuse Catlass's NZ unpack/copy implementation. Only the K-loop driver
    // changes: stage next weights before running the previous epilogue, so
    // Cube can advance while AIV0 applies SwiGLU/quant or ordered routing.
    template <class TensorB>
    __aicore__ inline void Prefetch(BlockPrologue &block, const TensorB &b,
                                   const GemmCoord &shape, const typename BlockPrologue::Params &pp) {
        const uint32_t loops = DivUp(p.k, BLOCK_K);
        for (uint32_t ki = 0; ki < loops; ++ki) {
            const uint32_t k = MinSize(BLOCK_K, p.k - ki * BLOCK_K);
            const uint32_t halfK = DivUp(k / AscendC::GetSubBlockNum(), 32U) * 32;
            const uint32_t sub = AscendC::GetSubBlockIdx();
            const bool disabled = sub != 0 && halfK > k;
            const uint32_t rows = sub == 0 ? halfK : (disabled ? 0 : k - halfK);
            auto lb = tla::MakeLayout<float8_e4m3_t, layout::nZ>(BLOCK_K, BLOCK_N);
            auto l1 = tla::MakeTensor(block.l1BTensorList[block.l1BListId], lb, Arch::PositionL1{});
            auto src = GetTile(b, tla::MakeCoord(ki * BLOCK_K + halfK * sub, 0U),
                               tla::MakeShape(rows, shape.n()));
            auto dst = GetTile(l1, tla::MakeCoord(halfK * sub, 0U), tla::MakeShape(rows, shape.n()));
            block.ProcessL1Nz(dst, src, disabled);
            block.l1BListId = (block.l1BListId + 1) % BlockPrologue::L1B_STAGES;
            if (ki + 1 == MinSize(loops, BlockPrologue::L1B_STAGES)) ConsumePending();
        }
    }

    template <bool Cube, class Block>
    __aicore__ inline void GateExpertColumns(
        Block &block, const typename BlockPrologue::Params &pp, uint32_t ordinal,
        uint32_t col, uint32_t cols, uint32_t halfN) {
        const uint32_t expert = active.GetValue(ordinal + 1);
        const uint32_t begin = expert == 0 ? 0 : groups.GetValue(expert - 1);
        const uint32_t end = groups.GetValue(expert);
        for (uint32_t row = begin; row < end; row += BLOCK_M) {
            const uint32_t rows = MinSize(BLOCK_M, end - row);
            Acquire<Cube>();
            Matmul<Cube>(block, pp, expert, row, rows, col, cols, ResultOffset());
            Matmul<Cube>(block, pp, expert, row, rows, col + halfN, cols,
                         ResultOffset() + RESULT_BYTES);
            Handoff<Cube>(row, rows, col, cols);
        }
    }

    template <bool Cube, class Block>
    __aicore__ inline void Tasks(Block &block, const typename BlockPrologue::Params &pp) {
        if constexpr (GateUp) {
            const uint32_t halfN = p.n / 2;
            const uint32_t nBlocks = DivUp(halfN, BLOCK_N);
            uint32_t firstTask = 0;
            const uint32_t activeCount = active.GetValue(0);
            // Q8 has one full 256-column job per active expert. Split the
            // residual wave when both halves fit across the available lanes.
            const bool q8Gate = p.m == 64 && p.k == 6144 && halfN == 256
                && BLOCK_N == 256 && (tileCount == 28 || tileCount == 32);
            if (q8Gate && (p.balanceGateTail & 2u) && activeCount <= 12) {
                // Two column tiles per expert fit in the first wave.
                if (tileId < 2 * activeCount) {
                    GateExpertColumns<Cube>(block, pp, tileId / 2,
                                            (tileId % 2) * 128, 128, halfN);
                }
                return;
            }
            if (q8Gate && (p.balanceGateTail & 1u) && activeCount <= tileCount + tileCount / 2u) {
                if (tileId < MinSize(activeCount, static_cast<uint32_t>(tileCount))) {
                    GateExpertColumns<Cube>(block, pp, tileId, 0, halfN, halfN);
                }
                if (activeCount > tileCount && tileId < 2 * (activeCount - tileCount)) {
                    GateExpertColumns<Cube>(block, pp, tileCount + tileId / 2,
                                            (tileId % 2) * 128, 128, halfN);
                }
                return;
            }
            // Each listed expert owns at least one of p.m routed rows. If
            // even the largest possible expert fits one M tile, task ordinal
            // maps directly to expert/N tile. This is the same assignment as
            // the prefix scan below, without every lane scanning every expert.
            if (activeCount != 0 && p.m < static_cast<uint64_t>(activeCount) + BLOCK_M) {
                for (uint32_t task = tileId; task < activeCount * nBlocks; task += tileCount) {
                    const uint32_t expert = active.GetValue(task / nBlocks + 1);
                    const uint32_t row = expert == 0 ? 0 : groups.GetValue(expert - 1);
                    const uint32_t rows = groups.GetValue(expert) - row;
                    const uint32_t col = task % nBlocks * BLOCK_N;
                    const uint32_t cols = MinSize(BLOCK_N, halfN - col);
                    Acquire<Cube>();
                    Matmul<Cube>(block, pp, expert, row, rows, col, cols, ResultOffset());
                    Matmul<Cube>(block, pp, expert, row, rows, col + halfN, cols, ResultOffset() + RESULT_BYTES);
                    Handoff<Cube>(row, rows, col, cols);
                }
                return;
            }
            for (uint32_t ordinal = 0; ordinal < activeCount; ++ordinal) {
                const uint32_t expert = active.GetValue(ordinal + 1);
                const uint32_t begin = expert == 0 ? 0 : groups.GetValue(expert - 1);
                const uint32_t count = groups.GetValue(expert) - begin;
                const uint32_t tasks = DivUp(count, BLOCK_M) * nBlocks;
                const uint32_t localFirst = (tileId + tileCount - firstTask % tileCount) % tileCount;
                for (uint32_t local = localFirst; local < tasks; local += tileCount) {
                    const uint32_t row = begin + (local / nBlocks) * BLOCK_M;
                    const uint32_t col = (local % nBlocks) * BLOCK_N;
                    const uint32_t rows = MinSize(BLOCK_M, begin + count - row);
                    const uint32_t cols = MinSize(BLOCK_N, halfN - col);
                    Acquire<Cube>();
                    Matmul<Cube>(block, pp, expert, row, rows, col, cols, ResultOffset());
                    Matmul<Cube>(block, pp, expert, row, rows, col + halfN, cols, ResultOffset() + RESULT_BYTES);
                    Handoff<Cube>(row, rows, col, cols);
                }
                firstTask += tasks;
            }
        } else {
            const uint32_t nBlocks = DivUp(static_cast<uint32_t>(p.n), BLOCK_N);
            const uint32_t tokens = p.m / p.topk;
            for (uint32_t task = tileId; task < tokens * nBlocks; task += tileCount) {
                const uint32_t token = task / nBlocks;
                const uint32_t col = task % nBlocks * BLOCK_N;
                const uint32_t cols = MinSize(BLOCK_N, static_cast<uint32_t>(p.n) - col);
                Acquire<Cube>();
                for (uint32_t rank = 0; rank < p.topk; ++rank) {
                    const uint32_t source = token * p.topk + rank;
                    // Routing ids/weights are token-major; the inverse row map is K-major.
                    Matmul<Cube>(block, pp, experts.GetValue(source), rowMap.GetValue(rank * tokens + token),
                                 1, col, cols, ResultOffset() + rank * BLOCK_N * sizeof(bfloat16_t));
                }
                Handoff<Cube>(token, 1, col, cols);
            }
        }
    }

    template <class T>
    __aicore__ inline void Store(uint64_t address, const AscendC::LocalTensor<T> &src,
                                uint32_t rows, uint32_t cols, uint32_t stride,
                                bool compact = false) {
        AscendC::GlobalTensor<T> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(address));
        AscendC::DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(T)), 0,
                                      static_cast<int64_t>((stride - cols) * sizeof(T)), 0};
        if (compact) {
            // E8M0 scales are packed between rows in the vector helper.
            AscendC::DataCopyPad<T, AscendC::PaddingMode::Compact>(dst, src, copy);
        } else {
            AscendC::DataCopyPad(dst, src, copy);
        }
    }

    __aicore__ inline void Swiglu(uint32_t row, uint32_t rows, uint32_t col, uint32_t cols, uint32_t resultOffset) {
        using namespace SwigluGroupQuant;
        auto gate = Ub<bfloat16_t>(resultOffset);
        auto up = Ub<bfloat16_t>(resultOffset + RESULT_BYTES);
        auto origin = Ub<bfloat16_t>(ORIGIN);
        auto fp32 = Ub<float>(FLOAT_SCRATCH);
        auto invScale = Ub<float>(INV_SCALE);
        auto quant = Ub<fp8_e4m3fn_t>(QUANT);
        auto scale = Ub<fp8_e8m0_t>(SCALE);
        auto scratch = Ub<uint16_t>(MX_SCRATCH);
        auto maxExp = scratch;
        auto halfScale = scratch[rows * RoundUp<uint16_t>(DivUp(cols, 32U))];
        VFProcessSwigluMxFp8InvScale<bfloat16_t, fp8_e4m3fn_t, false, true, false>(
            origin, fp32, scale.template ReinterpretCast<uint8_t>(), invScale,
            gate, up, fp32, 0.0f, rows, cols);
        AscendC::PipeBarrier<PIPE_V>();
        VFComputeMaxExpMXFP4(origin, maxExp, rows, cols);
        AscendC::PipeBarrier<PIPE_V>();
        VFComputeScaleMXFP4(maxExp, scale.template ReinterpretCast<uint16_t>(), halfScale,
                           rows, cols, LOWER_BOUND_OF_MAX_EXP_FOR_E4M3);
        AscendC::PipeBarrier<PIPE_V>();
        VFComputeDataMXFP8OCP<bfloat16_t, fp8_e4m3fn_t>(origin, halfScale, quant, rows, cols);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(4);
        const uint32_t halfN = p.n / 2;
        Store(io[8] + row * halfN + col, quant, rows, cols, halfN);
        Store(io[9] + row * (halfN / 32) + col / 32, scale, rows, cols / 32, halfN / 32, true);
        if (p.dumpIntermediates) {
            Store(io[7] + (row * p.n + col) * sizeof(bfloat16_t), gate, rows, cols, p.n);
            Store(io[7] + (row * p.n + col + halfN) * sizeof(bfloat16_t), up, rows, cols, p.n);
            Store(io[10] + (row * halfN + col) * sizeof(bfloat16_t), origin, rows, cols, halfN);
        }
    }

    __aicore__ inline void Finalize(uint32_t token, uint32_t col, uint32_t cols, uint32_t resultOffset) {
        auto out = Ub<bfloat16_t>(ORIGIN);
        if (BLOCK_N == 512 && p.m == 64 && p.n == 6144 && p.k == 256 &&
            p.topk == 8 && cols % 64 == 0) {
            auto localWeights = Ub<float>(MX_SCRATCH);
            auto result = Ub<bfloat16_t>(resultOffset);
            auto skip = Ub<bfloat16_t>(QUANT);
            AscendC::DataCopy(localWeights, weights[token * p.topk], 8);
            if (p.hasSkip) {
                AscendC::GlobalTensor<bfloat16_t> skipGm;
                skipGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[10]) + token * p.n + col);
                AscendC::DataCopy(skip, skipGm, cols);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
            auto *outAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(out.GetPhyAddr());
            auto *resultAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(result.GetPhyAddr());
            auto *weightsAddr = reinterpret_cast<__ubuf__ float *>(localWeights.GetPhyAddr());
            auto *skipAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(skip.GetPhyAddr());
            if (p.hasSkip) {
                FinalizeTop8Vf<BLOCK_N, true>(outAddr, resultAddr, weightsAddr, skipAddr, p.routedScale, cols);
            } else {
                FinalizeTop8Vf<BLOCK_N, false>(outAddr, resultAddr, weightsAddr, skipAddr, p.routedScale, cols);
            }
        } else {
            FinalizeHighLevel(token, col, cols, resultOffset, out);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(4);
        Store(io[12] + (token * p.n + col) * sizeof(bfloat16_t), out, 1, cols, p.n);
        if (p.dumpIntermediates) {
            for (uint32_t rank = 0; rank < p.topk; ++rank) {
                const uint32_t row = rowMap.GetValue(rank * (p.m / p.topk) + token);
                Store(io[11] + (row * p.n + col) * sizeof(bfloat16_t),
                      Ub<bfloat16_t>(resultOffset + rank * BLOCK_N * sizeof(bfloat16_t)), 1, cols, p.n);
            }
        }
    }

    __aicore__ inline void FinalizeHighLevel(uint32_t token, uint32_t col, uint32_t cols,
                                            uint32_t resultOffset, AscendC::LocalTensor<bfloat16_t> out) {
        auto sum = Ub<float>(FLOAT_SCRATCH);
        auto tmp = Ub<float>(INV_SCALE);
        for (uint32_t rank = 0; rank < p.topk; ++rank) {
            auto result = Ub<bfloat16_t>(resultOffset + rank * BLOCK_N * sizeof(bfloat16_t));
            AscendC::Cast(tmp, result, AscendC::RoundMode::CAST_NONE, cols);
            AscendC::PipeBarrier<PIPE_V>();
            const float weight = weights.GetValue(token * p.topk + rank);
            if (rank == 0) AscendC::Muls(sum, tmp, weight, cols);
            else {
                AscendC::Muls(tmp, tmp, weight, cols);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(sum, sum, tmp, cols);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        // Match the native routed BF16 result, routed scaling, then skip add.
        AscendC::Cast(out, sum, AscendC::RoundMode::CAST_RINT, cols);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(sum, out, AscendC::RoundMode::CAST_NONE, cols);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(sum, sum, p.routedScale, cols);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(out, sum, AscendC::RoundMode::CAST_RINT, cols);
        AscendC::PipeBarrier<PIPE_V>();
        if (p.hasSkip) {
            auto skip = Ub<bfloat16_t>(QUANT);
            AscendC::GlobalTensor<bfloat16_t> skipGm;
            skipGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[10]) + token * p.n + col);
            AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(cols * sizeof(bfloat16_t)), 0, 0, 0};
            AscendC::DataCopyPad(skip, skipGm, copy, AscendC::DataCopyPadExtParams<bfloat16_t>{});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
            AscendC::Cast(sum, out, AscendC::RoundMode::CAST_NONE, cols);
            AscendC::Cast(tmp, skip, AscendC::RoundMode::CAST_NONE, cols);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(sum, sum, tmp, cols);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(out, sum, AscendC::RoundMode::CAST_RINT, cols);
        }
    }

    Arch::Resource<Arch::Ascend950> resource;
    __gm__ uint64_t *io;
    GroupedMatmulFusedArgs p;
    uint32_t tileId, tileCount;
    AscendC::GlobalTensor<int64_t> groups;
    AscendC::GlobalTensor<int32_t> active, rowMap, experts;
    AscendC::GlobalTensor<float> weights;
};
} // namespace MkGroupedFusion
