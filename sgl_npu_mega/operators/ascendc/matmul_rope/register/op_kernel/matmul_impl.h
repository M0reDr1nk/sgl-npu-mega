#ifndef MEGAKERNEL_MATMUL_IMPL_H
#define MEGAKERNEL_MATMUL_IMPL_H

// Hang / 507015 L0A-ECC bisect for matmul_rope AIC (rebuild ops with
// -DMK_DEBUG_MATMUL_ROPE_L0A=<N>, or cmake env MK_DEBUG_MATMUL_ROPE_L0A=N).
// Levels (cumulative):
//   1: pipe_barrier(PIPE_ALL) immediately before Mmad (after L0A/L0B Wait)
//   2: also PIPE_ALL after LoadDataL1ToL0(A) before SetFlag MTE1_M
//   3: also CubeBufferInit entry PIPE_ALL (layout false is always-on now)
// Always-on under any level>0: soft size spin if Align(m)*Align(k)*sizeof(T)
// would exceed L0A/L0B ping — PC then lands on the spin, not MMAD.
#ifndef MK_DEBUG_MATMUL_ROPE_L0A
#define MK_DEBUG_MATMUL_ROPE_L0A 0
#endif

namespace matmulRope {
constexpr uint8_t UNIT_FLAG_DISABLE = 0;  // 0: disable: 不配置unitFlag
constexpr uint8_t UNIT_FLAG_CHECK = 0b10; // 2: enable: 将mmadParams.unitFlag设置为 0b10
constexpr uint8_t UNIT_FLAG_SET = 0b11;   // 3: enable: 在k的最后一轮循环，会将mmadParams.unitFlag设置为 0b11

/**
 * @brief Struct to encapsulate all local tensor objects for matrix multiplication
 * @tparam T Data type for A, B, and L0 tensors
 * @tparam O_L0C Data type for C L0 tensor
 */
template <typename T, typename O_L0C>
struct mmLocalTensors {
    LocalTensor<T> aL1Tensor;
    LocalTensor<T> bL1Tensor;
    LocalTensor<T> aL0Tensor;
    LocalTensor<T> bL0Tensor;
    LocalTensor<O_L0C> cL0Tensor;

    /**
     * @brief Initialize all local tensors with buffer addresses from bufParam
     * @param bufParam Buffer parameter object containing all buffer addresses
     */
    __aicore__ inline void Init(const MMBufParams &bufParam)
    {
        aL1Tensor.SetAddr(bufParam.aL1BufAddr);
        bL1Tensor.SetAddr(bufParam.bL1BufAddr);
        aL0Tensor.SetAddr(bufParam.aL0BufAddr);
        bL0Tensor.SetAddr(bufParam.bL0BufAddr);
        cL0Tensor.SetAddr(bufParam.cL0BufAddr);
    }
};

template <typename SrcT>
__aicore__ inline constexpr uint32_t GetC0Num()
{
    if (sizeof(SrcT) == sizeof(float)) {
        return 8;
    } else if (sizeof(SrcT) == sizeof(int8_t)) {
        return 32;
    }
    return 16;
}

template <typename T>
__aicore__ inline void CopyNDGmToL1(LocalTensor<T> &l1Tensor, const GlobalTensor<T> &gmSrcTensor, uint32_t srcN,
    uint32_t srcD, uint32_t srcDstride)
{
    Nd2NzParams nd2nzPara;
    nd2nzPara.ndNum = 1;
    nd2nzPara.nValue = srcN; // 行数
    nd2nzPara.dValue = srcD;
    nd2nzPara.srcDValue = srcDstride;
    nd2nzPara.dstNzC0Stride = CeilDivT(srcN, BLOCK_CUBE_SIZE) * BLOCK_CUBE_SIZE; // 对齐到16 单位 block
    nd2nzPara.dstNzNStride = 1;
    nd2nzPara.srcNdMatrixStride = 0;
    nd2nzPara.dstNzMatrixStride = 0;
    DataCopy(l1Tensor, gmSrcTensor, nd2nzPara);
}

template <typename T>
__aicore__ inline void CopyNZGmToL1(LocalTensor<T> &l1Tensor, const GlobalTensor<T> &gmSrcTensor, uint32_t srcN,
    uint32_t srcD, uint32_t srcNstride)
{
    DataCopyParams param;
    param.blockCount = CeilDivT(srcD, GetC0Num<T>());
    param.blockLen = srcN;                 // 单位为32B srcN*16/16
    param.srcStride = (srcNstride - srcN); // 单位为32B (srcNstride - srcN)*16/16
    param.dstStride = 0;
    DataCopy(l1Tensor, gmSrcTensor, param);
}

// L1A NZ footprint after ND2NZ (nValue=bs, dstNzC0Stride=Align(bs)): each
// K-C0 column is Align(bs) contiguous 32B blocks; only the first `bs` are
// written. LoadData l1H/mExtension use Align(bs) so every L0A fractal row the
// CUBE can fetch is written; Mmad m must ALSO be Align(bs) — the pre-2026-11
// scheme shrank it to the effective bs (244d615a6) and every tile with
// bs % 16 != 0 silently corrupted even its valid rows (demo 2026-11-10:
// dual+fine, tBs 1/2/5 all-garbage matmul half, tBs 128 correct). With the
// L1 pads zeroed below, an aligned Mmad computes zeros into C rows
// [bs, Align(bs)) — defined, never read by fixpipe (mSize = bs).
//
// Scheme (L1 pad zeroing + aligned L0A transfer + aligned-m Mmad):
//   1) ZeroL1APing: before ND2NZ, chunk-clear the full NZ tile
//      (mAligned * kC0 32B blocks, blockNum<=255 — oversized one-shot no-ops).
//   2) CopyNDGmToL1: write real rows only.
//   3) ZeroL1ANzPadRows: re-clear pad rows per K-C0 column after ND2NZ.
// Do NOT use repeatTimes+dstGap or default PIPE_ALL before Mmad (018cb3ab /
// MK_DEBUG_MATMUL_ROPE_L0A=1 stalled SGLang), and do NOT shrink LoadData's
// mExtension to the effective bs (option 2 regression: L0A fractal pad rows
// left never-written — the CUBE fetch is fractal-granular).
constexpr uint16_t L1A_INIT_CONST_MAX_BLOCKS = 255;

// Pre-ND2NZ: zero the contiguous NZ tile [0, mAligned * kC0) in 32B blocks.
template <typename T>
__aicore__ inline void ZeroL1APing(LocalTensor<T> &aL1, uint32_t mInput, uint32_t k)
{
    const uint32_t mAligned = Align(mInput, BLOCK_CUBE_SIZE);
    if (mAligned <= mInput) {
        return;
    }
    const uint32_t kC0 = CeilDivT(k, GetC0Num<T>());
    // Cap to L1A ping size in 32B blocks (never one-shot the whole ping).
    uint32_t blocks = mAligned * kC0;
    const uint32_t maxBlocks = static_cast<uint32_t>(L1_A_SIZE >> 5);
    if (blocks > maxBlocks) {
        blocks = maxBlocks;
    }
    LocalTensor<half> aL1Half = aL1.template ReinterpretCast<half>();
    uint32_t offsetBlocks = 0;
    while (blocks > 0) {
        const uint16_t chunk = blocks > L1A_INIT_CONST_MAX_BLOCKS
            ? L1A_INIT_CONST_MAX_BLOCKS
            : static_cast<uint16_t>(blocks);
        InitConstValueParams<half> initParams;
        initParams.repeatTimes = 1;
        initParams.blockNum = chunk;
        initParams.dstGap = 0;
        initParams.initValue = 0;
        // half elements: 32B block = 16 halves.
        InitConstValue(aL1Half[offsetBlocks * 16U], initParams);
        offsetBlocks += chunk;
        blocks -= chunk;
    }
    PipeBarrier<PIPE_MTE2>();
}

// Post-ND2NZ: clear only pad rows in each K-C0 column (blockNum=padM<=15).
template <typename T>
__aicore__ inline void ZeroL1ANzPadRows(LocalTensor<T> &aL1, uint32_t mInput, uint32_t k)
{
    const uint32_t mAligned = Align(mInput, BLOCK_CUBE_SIZE);
    if (mAligned <= mInput) {
        return;
    }
    // Serialize after ND2NZ DataCopy on MTE2 before touching the same L1.
    PipeBarrier<PIPE_MTE2>();
    const uint16_t padM = static_cast<uint16_t>(mAligned - mInput);
    const uint32_t kC0 = CeilDivT(k, GetC0Num<T>());
    LocalTensor<half> aL1Half = aL1.template ReinterpretCast<half>();
    for (uint32_t c0 = 0; c0 < kC0; ++c0) {
        // Column c0 pad starts at block (c0 * mAligned + mInput).
        const uint32_t halfOff = (c0 * mAligned + mInput) * 16U;
        InitConstValueParams<half> initParams;
        initParams.repeatTimes = 1;
        initParams.blockNum = padM;
        initParams.dstGap = 0;
        initParams.initValue = 0;
        InitConstValue(aL1Half[halfOff], initParams);
    }
    // Drain pad writes before SetFlag<MTE2_MTE1> → Wait → LoadData L1→L0A.
    PipeBarrier<PIPE_MTE2>();
}

template <typename T, bool preload = false>
__aicore__ inline void LoadL1A(const GlobalTensor<T> &tensorAGm, const uint32_t mInput, const uint32_t k,
    const uint32_t tokenInStride, MMBufParams &bufParam)
{
    uint32_t bufIter = bufParam.aL1BufIter;
    if constexpr (preload) {
        bufIter++;
    }
    LocalTensor<T> aL1Tensor;
    aL1Tensor.SetAddr(bufParam.aL1BufAddr);
    uint32_t aL1Offset = L1_A_SIZE / sizeof(T);

    WaitFlag<HardEvent::MTE1_MTE2>(A_EVENT0 + (bufIter & 1u));
    LocalTensor<T> aL1 = aL1Tensor[(bufIter & 1u) * aL1Offset];
    if (Align(mInput, BLOCK_CUBE_SIZE) > mInput) {
        // Pre-zero full NZ tile so Align(m) pad is defined even if post-clear
        // misses a column; ND2NZ then overwrites the real bs rows.
        ZeroL1APing(aL1, mInput, k);
    }
    // Still copy only mInput GM rows (no GM OOB).
    CopyNDGmToL1(aL1, tensorAGm, mInput, k, tokenInStride);
    if (Align(mInput, BLOCK_CUBE_SIZE) > mInput) {
        ZeroL1ANzPadRows(aL1, mInput, k);
    }
    SetFlag<HardEvent::MTE2_MTE1>(A_EVENT0 + (bufIter & 1u));
}

template <typename T, DataFormat loadFormat = DataFormat::NZ, bool preload = false>
__aicore__ inline void LoadL1B(const GlobalTensor<T> &tensorBGm, const uint32_t nL1Size, const uint32_t nInput,
    const uint32_t kL1StepSize, const uint32_t kInput, MMBufParams &bufParam)
{
    uint32_t bufIter = bufParam.bL1BufIter;
    if constexpr (preload) {
        bufIter++;
    }
    LocalTensor<T> bL1Tensor;
    bL1Tensor.SetAddr(bufParam.bL1BufAddr);
    uint32_t bL1Offset = L1_B_SIZE / sizeof(T);

    WaitFlag<HardEvent::MTE1_MTE2>(B_EVENT0 + (bufIter & 1u));
    LocalTensor<T> bL1 = bL1Tensor[(bufIter & 1u) * bL1Offset];
    if constexpr (loadFormat == DataFormat::NZ) {
        CopyNZGmToL1(bL1, tensorBGm, kL1StepSize, nL1Size, kInput);
    } else {
        CopyNDGmToL1(bL1, tensorBGm, kInput, nL1Size, nInput);
    }
    SetFlag<HardEvent::MTE2_MTE1>(B_EVENT0 + (bufIter & 1u));
}

/**
 * @brief 将AB矩阵从GM加载到L1缓存以进行矩阵乘法运算
 * @tparam T 张量的数据类型
 * @tparam hasL1ALoaded A矩阵是否已经加载到L1中
 * @param tensorAGm GM中的A矩阵
 * @param tensorBGm GM中的B矩阵
 * @param kL1 当前K L1循环迭代次数
 * @param kL1Loops K L1循环的总次数
 * @param para 包含维度和步长信息的矩阵乘法参数
 * @param nL1Offset L1缓冲区中的N维度偏移
 * @param nL1Size L1缓冲区中的N维度大小
 * @param kOffesetUnit K维度寻址的偏移单位
 * @param bufParam L1缓冲区管理的参数对象
 */
template <typename T, bool hasL1ALoaded, DataFormat bLoadFormat = DataFormat::NZ>
__aicore__ inline void LoadL1AB(const GlobalTensor<T> &tensorAGm, const GlobalTensor<T> &tensorBGm, uint32_t kL1,
    uint32_t kL1Loops, const MMParams &para, uint32_t nL1Offset, uint32_t nL1Size,
    uint32_t kOffesetUnit, MMBufParams &bufParam)
{
    if (kL1 == 0) {
        if constexpr (!hasL1ALoaded) {
            // A is sourced from the cast workSpace, laid out as the schema's
            // [B*S, numHead*matmulK] 2-D matrix: per-token row stride is
            // wsTokenStride (= numHead*matmulK), and this tile's heads occupy
            // the contiguous column segment starting at tensorAGm. Row count
            // is bs (tokens), NOT para.m (the head count of this tile).
            LoadL1A(tensorAGm[kL1 * para.kL1StepSize], para.bs, para.kL1StepSize, para.wsTokenStride, bufParam);
        }
        if constexpr (bLoadFormat == DataFormat::NZ) {
            LoadL1B(tensorBGm[para.k * nL1Offset + kL1 * kOffesetUnit], nL1Size, para.n, para.kL1StepSize, para.k,
                bufParam);
        } else {
            LoadL1B<T, DataFormat::ND, false>(tensorBGm[kL1 * para.kL1StepSize * para.n + nL1Offset], nL1Size, para.n,
                para.kL1StepSize, para.kL1StepSize, bufParam);
        }
    }

    if (kL1 + 1 < kL1Loops) {
        if constexpr (!hasL1ALoaded) {
            LoadL1A<T, true>(tensorAGm[(kL1 + 1) * para.kL1StepSize], para.bs, para.kL1StepSize, para.wsTokenStride, bufParam);
        }
        if constexpr (bLoadFormat == DataFormat::NZ) {
            LoadL1B<T, DataFormat::NZ, true>(tensorBGm[para.k * nL1Offset + (kL1 + 1) * kOffesetUnit], nL1Size, para.n,
                para.kL1StepSize, para.k, bufParam);
        } else {
            LoadL1B<T, DataFormat::ND, true>(tensorBGm[(kL1 + 1) * para.kL1StepSize * para.n + nL1Offset], nL1Size,
                para.n, para.kL1StepSize, para.kL1StepSize, bufParam);
        }
    }
}

/**
 * @brief 使用3D Pro模式将数据从L1加载到L0，可选择是否进行转置操作
 * @tparam T 张量的数据类型
 * @tparam enTranspose 是否启用转置操作（用于B矩阵）
 * @param l0Tensor L0缓冲区中的目标张量
 * @param l1Tensor L1缓冲区中的源张量
 * @param mSize 行维度（对应A矩阵的m，B矩阵的k）
 * @param kSize 列维度（对应A矩阵的k，B矩阵的n）
 * @param l1StepSize L1缓冲区中的步长大小，用于B矩阵转置
 * @param kl1Size L1缓冲区中的大小，用于B矩阵转置
 */
template <typename T, bool enTranspose = false>
__aicore__ inline void LoadDataL1ToL0(const LocalTensor<T> &l0Tensor, const LocalTensor<T> &l1Tensor,
    const uint32_t mSize, const uint32_t kSize, const uint32_t l1StepSize = 0)
{
    if constexpr (enTranspose) { // B
        LoadData2DParamsV2 loadData2DV2;
        loadData2DV2.mStartPosition = 0;
        loadData2DV2.kStartPosition = 0;
        loadData2DV2.mStep = ((mSize + ROUND_UP_UNIT) >> SHIFTS_UNIT << SHIFTS_UNIT) / BLOCK_CUBE_SIZE;
        loadData2DV2.kStep = ((kSize + ROUND_UP_UNIT) >> SHIFTS_UNIT << SHIFTS_UNIT) / BLOCK_CUBE_SIZE;
        loadData2DV2.srcStride = ((l1StepSize + ROUND_UP_UNIT) >> SHIFTS_UNIT << SHIFTS_UNIT) / BLOCK_CUBE_SIZE;
        loadData2DV2.dstStride = ((kSize + ROUND_UP_UNIT) >> SHIFTS_UNIT << SHIFTS_UNIT) / BLOCK_CUBE_SIZE;
        loadData2DV2.ifTranspose = true;
        LoadData<T>(l0Tensor, l1Tensor, loadData2DV2);
    } else { // A
        // L1 NZ column height is Align(m) (dstNzC0Stride from ND2NZ); the L0A
        // destination height MUST be the aligned fractal height (catlass:
        // mExtension is a 16-multiple). Writing only the effective bs rows
        // (option 2) leaves L0A fractal rows [bs, Align) never written, and
        // the CUBE fetch is fractal-granular — that IS the L0A multi-bit ECC.
        // L1 pad rows are already zeroed (ZeroL1APing/ZeroL1ANzPadRows), so
        // the extra rows carry defined zeros; Mmad m stays the effective bs.
        const uint32_t mAligned = Align(mSize, BLOCK_CUBE_SIZE);
        LoadData3DParamsV2<T> loadDataAParams;
        loadDataAParams.l1W = 1;
        loadDataAParams.l1H = mAligned;
        loadDataAParams.channelSize = kSize;
        loadDataAParams.kExtension = kSize;
        loadDataAParams.mExtension = mAligned;
        loadDataAParams.kStartPt = 0;
        loadDataAParams.mStartPt = 0;
        loadDataAParams.strideW = 1;
        loadDataAParams.strideH = 1;
        loadDataAParams.filterW = 1;
        loadDataAParams.filterH = 1;
        loadDataAParams.dilationFilterW = 1;
        loadDataAParams.dilationFilterH = 1;
        loadDataAParams.enTranspose = false;
        loadDataAParams.enSmallK = false;
        loadDataAParams.padValue = 0;
        loadDataAParams.filterSizeW = 0;
        loadDataAParams.filterSizeH = 0;
        loadDataAParams.fMatrixCtrl = false;
        uint16_t dstStride = CeilDivT(mAligned, BLOCK_CUBE_SIZE);
        SetLoadDataRepeatWithStride({0, 1, 0, dstStride}); // >= 9.0.0 release 新 API
        LoadDataWithStride<T>(l0Tensor, l1Tensor, loadDataAParams);
    }
}

template <typename T, typename O>
__aicore__ inline void MatmulL0(MMBufParams &bufParam, const LocalTensor<T> &aL1, const LocalTensor<T> &bL1,
    const LocalTensor<T> &aL0Tensor, const LocalTensor<T> &bL0Tensor,
    const LocalTensor<O> &cL0Tensor, const MmadParams &mmadParams,
    const uint32_t kL1StepSize, const uint32_t kL1Size = 0,
    const LocalTensor<T> &aScaleL1 = {}, const LocalTensor<T> &bscaleL1 = {})
{
#if MK_DEBUG_MATMUL_ROPE_L0A
    // Soft capacity check: Align(m,16)*Align(k,16)*sizeof(T) must fit L0A ping;
    // B uses Align(k)*Align(n). Spin so fault PC lands here instead of MMAD.
    {
        // MmadParams.m/k/n are uint16_t; Align is a single-T template.
        const uint32_t mAligned = Align(static_cast<uint32_t>(mmadParams.m), BLOCK_CUBE_SIZE);
        const uint32_t kAligned = Align(static_cast<uint32_t>(mmadParams.k), BLOCK_CUBE_SIZE);
        const uint32_t nAligned = Align(static_cast<uint32_t>(mmadParams.n), BLOCK_CUBE_SIZE);
        const uint64_t aBytes =
            static_cast<uint64_t>(mAligned) * static_cast<uint64_t>(kAligned) * sizeof(T);
        const uint64_t bBytes =
            static_cast<uint64_t>(kAligned) * static_cast<uint64_t>(nAligned) * sizeof(T);
        if (aBytes > L0A_PP_SIZE || bBytes > L0B_PP_SIZE) {
            while (true) {
                pipe_barrier(PIPE_ALL);
            }
        }
    }
#endif
    WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0 + (bufParam.aL0BufIter & 1u));
    LocalTensor<T> aL0 = aL0Tensor[(bufParam.aL0BufIter & 1u) * (L0A_PP_SIZE / sizeof(T))];
    LoadDataL1ToL0<T>(aL0, aL1, mmadParams.m, mmadParams.k);
#if MK_DEBUG_MATMUL_ROPE_L0A >= 2
    // Drain MTE1 write into L0A harder than HardEvent Wait alone.
    pipe_barrier(PIPE_ALL);
#endif
    LocalTensor<T> bL0 = bL0Tensor[(bufParam.bL0BufIter & 1u) * (L0B_PP_SIZE / sizeof(T))];
    LoadDataL1ToL0<T, true>(bL0, bL1, mmadParams.k, mmadParams.n, kL1StepSize);

    SetFlag<HardEvent::MTE1_M>(L0A_EVENT0 + (bufParam.aL0BufIter & 1u));
    WaitFlag<HardEvent::MTE1_M>(L0A_EVENT0 + (bufParam.aL0BufIter & 1u));
#if MK_DEBUG_MATMUL_ROPE_L0A >= 1
    // Opt-in only: unconditional PIPE_ALL before every Mmad stalled SGLang
    // (018cb3ab). Use export MK_DEBUG_MATMUL_ROPE_L0A=1 to bisect sync vs pad.
    pipe_barrier(PIPE_ALL);
#endif
    Mmad(cL0Tensor, aL0, bL0, mmadParams);
    PipeBarrier<PIPE_M>();
    SetFlag<HardEvent::M_MTE1>(L0A_EVENT0 + (bufParam.aL0BufIter & 1u));
    bufParam.bL0BufIter++;
    bufParam.aL0BufIter++;
}

/**
 * @brief 执行矩阵乘法的K L0循环计算
 * @tparam T A和B矩阵的数据类型
 * @tparam O_L0C L0C缓存中的数据类型
 * @tparam enUnitFlag 是否启用unitFlag功能
 * @param cL0 L0缓存中的C矩阵张量
 * @param aL1 L1缓存中的A矩阵张量
 * @param bL1 L1缓存中的B矩阵张量
 * @param localTensors 矩阵乘法所需的本地张量对象
 * @param bufParam L1缓存管理的缓冲区参数对象
 * @param kL1 当前K L1循环迭代次数
 * @param kL1Loops K L1循环的总次数
 * @param stepK K L0步数
 * @param aOffsetUnit A矩阵L0寻址的偏移单位
 * @param bOffsetUnit B矩阵L0寻址的偏移单位
 * @param mmadParams 矩阵乘法参数
 * @param aOffset A矩阵计算的起始偏移
 * @param bOffset B矩阵计算的起始偏移
 */
template <typename T, typename O, typename S, typename O_L0C, bool enUnitFlag>
__aicore__ inline void MatmulL1(const LocalTensor<O_L0C> &cL0, const LocalTensor<T> &aL1, const LocalTensor<T> &bL1,
    const mmLocalTensors<T, O_L0C> &localTensors, MMBufParams &bufParam,
    const MMParams &para, uint32_t kL1, uint32_t kL1Loops, MmadParams &mmadParams,
    int64_t &aOffset)
{
    // L1 NZ step uses Align(bs); mmadParams.m is effective bs (set by caller).
    const uint32_t mAligned = Align(para.bs, BLOCK_CUBE_SIZE);
    uint32_t bOffset = 0;
    uint32_t aOffsetUnit = mAligned * para.baseK;
    uint32_t bOffsetUnit = GetC0Num<T>() * para.baseK;

    for (int64_t kL0Loops = 0; kL0Loops < para.stepK; kL0Loops++) {
        mmadParams.cmatrixInitVal = ((kL1 == 0) && (kL0Loops == 0));
        if constexpr (enUnitFlag) {
            mmadParams.unitFlag =
                (kL1 == kL1Loops - 1) && (kL0Loops == para.stepK - 1) ? UNIT_FLAG_SET : UNIT_FLAG_CHECK;
        }
        MatmulL0<T, O_L0C>(bufParam, aL1[aOffset], bL1[bOffset], localTensors.aL0Tensor, localTensors.bL0Tensor, cL0,
            mmadParams, para.kL1StepSize, para.k);
        aOffset += aOffsetUnit; // 16(BS)*256=4096
        bOffset += bOffsetUnit; // 32(Get<T>)*256=8192
    }
}

template <typename T, typename O, typename O_L0C, bool enUnitFlag = false>
__aicore__ inline void GetTensorC(const GlobalTensor<O> &tensorCGm, const LocalTensor<O_L0C> &cL0, const uint32_t mSize,
    const uint32_t nSize, const uint32_t srcStride, const uint32_t dstStride,
    MMBufParams &bufParam)
{
    FixpipeParamsV220 fixParams;
    fixParams.nSize = nSize;         // 实现切片大小
    fixParams.mSize = mSize;         // msdIterNum * gSize; // 有效数据不足16行，只需要输出部分行即可
    fixParams.srcStride = srcStride; // ((fixParams.mSize + 15) / 16) * 16
    fixParams.dstStride = dstStride;
    fixParams.ndNum = 1;
    if constexpr (enUnitFlag) {
        fixParams.unitFlag = UNIT_FLAG_SET;
    } else {
        fixParams.unitFlag = UNIT_FLAG_DISABLE;
    }
    if constexpr (std::is_same<O_L0C, float>::value && std::is_same<O, bfloat16_t>::value) {
        fixParams.quantPre = QuantMode_t::F322BF16;
    }
    if constexpr (!enUnitFlag) {
        SetFlag<HardEvent::M_FIX>(L0C_EVENT0 + (bufParam.cL0BufIter & 1u));
        WaitFlag<HardEvent::M_FIX>(L0C_EVENT0 + (bufParam.cL0BufIter & 1u));
    }
    Fixpipe(tensorCGm, cL0, fixParams);
}

/**
 * @brief MatmulSplitK 通过切分K轴，进行L1的数据管理和矩阵乘运算; 用于mmCq, mmCKvKr和mmQcQr。
 * @param tensorAGm A矩阵在GM的位置
 * @param tensorBGm B矩阵在GM的位置
 * @param tensorCGm C矩阵在GM的位置
 * @param para 表示matmul形状信息的结构体参数
 * @param bufParam 管理L1 buffer地址和同步计数的结构体参数
 * @param nL1Offset 本次计算中，L1 buffer内B矩阵在n轴上的偏移
 * @param nL1Size 本次计算中，L1 buffer内B矩阵在n轴上的计算量
 * @param tensorAScaleGm AScale矩阵在GM的位置
 * @param tensorBScaleGm BScale矩阵在GM的位置
 */
template <typename T, typename O, typename S, bool hasL1ALoaded = false, bool scaleSrcPadFlag = false,
    bool enUnitFlag = false, DataFormat bLoadFormat = DataFormat::NZ>
__aicore__ inline void
MatmulSplitK(const GlobalTensor<O> &tensorCGm, const GlobalTensor<T> &tensorAGm, const GlobalTensor<T> &tensorBGm,
    const MMParams &para, MMBufParams &bufParam, const uint32_t nL1Offset, const uint32_t nL1Size,
    const GlobalTensor<S> &tensorAScaleGm = {}, const GlobalTensor<S> &tensorBScaleGm = {})
{
    using O_L0C = typename std::conditional<std::is_same<T, int8_t>::value, int32_t, float>::type;

    // 全局L1管理
    uint32_t kOffesetUnit = para.kL1StepSize * GetC0Num<T>();
    // mAligned: L1 NZ / Fixpipe srcStride / MMAD m. Mmad m MUST stay
    // 16-aligned (m = effective bs corrupted even valid rows on every
    // bs % 16 != 0 tile — see the header comment above); the zeroed L1 pads
    // make the extra C rows defined zeros that fixpipe (mSize = bs) skips.
    const uint32_t mAligned = Align(para.bs, BLOCK_CUBE_SIZE);
    const uint32_t mCompute = mAligned;
    uint32_t kL1Loops = CeilDivT(para.k, para.kL1StepSize);

    mmLocalTensors<T, O_L0C> localTensors;
    localTensors.Init(bufParam);

    LocalTensor<T> aL1;
    LocalTensor<T> bL1;

    if constexpr (hasL1ALoaded) {
        aL1 = localTensors.aL1Tensor[(bufParam.aL1BufIter & 1u) * L1_A_SIZE / sizeof(T)];
    }

    WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + (bufParam.cL0BufIter & 1u));
    LocalTensor<O_L0C> cL0 = localTensors.cL0Tensor[(bufParam.cL0BufIter & 1u) * (L0C_PP_SIZE / sizeof(O_L0C))];

    MmadParams mmadParams = MmadParams(mCompute, nL1Size, para.baseK, UNIT_FLAG_DISABLE, false, true);

    int64_t aOffset = 0;

    for (uint32_t kL1 = 0; kL1 < kL1Loops; kL1++) {
        // Load data from global memory to L1 cache
        LoadL1AB<T, hasL1ALoaded, bLoadFormat>(tensorAGm, tensorBGm, kL1, kL1Loops, para, nL1Offset, nL1Size,
            kOffesetUnit, bufParam);

        WaitFlag<HardEvent::MTE2_MTE1>(B_EVENT0 + (bufParam.bL1BufIter & 1u));
        bL1 = localTensors.bL1Tensor[(bufParam.bL1BufIter & 1u) * L1_B_SIZE / sizeof(T)];
        if constexpr (!hasL1ALoaded) {
            WaitFlag<HardEvent::MTE2_MTE1>(A_EVENT0 + (bufParam.aL1BufIter & 1u));
            aL1 = localTensors.aL1Tensor[(bufParam.aL1BufIter & 1u) * L1_A_SIZE / sizeof(T)];
            aOffset = 0;
        }

        // Perform core K L0 loops computation
        MatmulL1<T, O, S, O_L0C, enUnitFlag>(cL0, aL1, bL1, localTensors, bufParam, para, kL1, kL1Loops, mmadParams,
            aOffset);

        SetFlag<HardEvent::MTE1_MTE2>(B_EVENT0 + (bufParam.bL1BufIter & 1u));
        bufParam.bL1BufIter++;
        if constexpr (!hasL1ALoaded) {
            SetFlag<HardEvent::MTE1_MTE2>(A_EVENT0 + (bufParam.aL1BufIter & 1u));
            bufParam.aL1BufIter++;
        }
    }
    GetTensorC<T, O, O_L0C, enUnitFlag>(tensorCGm[nL1Offset], cL0, para.bs, nL1Size, mAligned,
        para.tokenOutStride, bufParam);
    SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + (bufParam.cL0BufIter & 1u));
    bufParam.cL0BufIter++;
}

/**
 * @brief MatmulFullLoad A，B矩阵能够全载L1时的矩阵运算，用于mmQn;
 * @param tensorAGm A矩阵在GM的位置
 * @param tensorBGm B矩阵在GM的位置
 * @param tensorCGm C矩阵在GM的位置
 * @param para 表示matmul形状信息的结构体参数
 * @param bufParam 管理L1 buffer地址和同步计数的结构体参数
 */
template <typename T, typename O, bool hasL1BLoaded = false, bool enUnitFlag = false>
__aicore__ inline void MatmulFullLoad(const GlobalTensor<O> &tensorCGm, const GlobalTensor<T> &tensorAGm,
    const GlobalTensor<T> &tensorBGm, const MMParams &para, MMBufParams &bufParam)
{
    using O_L0C = typename std::conditional<std::is_same<T, int8_t>::value, int32_t, float>::type;
    const uint32_t mAligned = Align(para.bs, BLOCK_CUBE_SIZE);
    // Mmad m must be 16-aligned like everywhere else in this file; the L1 pad
    // rows are zeroed so the extra C rows carry defined zeros and fixpipe
    // (mSize = bs) never publishes them.
    const uint32_t mCompute = mAligned;
    constexpr uint32_t aL1Offset = L1_A_SIZE / sizeof(T);
    constexpr uint32_t bL1Offset = L1_B_SIZE / sizeof(T);

    mmLocalTensors<T, O_L0C> localTensors;
    localTensors.Init(bufParam);

    // A comes from the cast workSpace (schema layout [B*S, numHead*matmulK],
    // per-token stride wsTokenStride = numHead*matmulK), not from the original
    // float X layout.
    LoadL1A(tensorAGm, para.bs, para.k, para.wsTokenStride, bufParam);
    WaitFlag<HardEvent::MTE2_MTE1>(A_EVENT0 + (bufParam.aL1BufIter & 1u));
    LocalTensor<T> aL1 = localTensors.aL1Tensor[(bufParam.aL1BufIter & 1u) * aL1Offset];

    if constexpr (!hasL1BLoaded) {
        LoadL1B<T, DataFormat::ND, false>(tensorBGm, para.n, para.n, para.k, para.k, bufParam);
        WaitFlag<HardEvent::MTE2_MTE1>(B_EVENT0 + (bufParam.bL1BufIter & 1u));
    }
    LocalTensor<T> bL1 = localTensors.bL1Tensor[(bufParam.bL1BufIter & 1u) * bL1Offset];

    uint32_t nSplitSize = 128;
    uint32_t nSplitSizeAct = nSplitSize;
    uint32_t nloops = CeilDivT(para.n, nSplitSize);

    MmadParams mmadParams = MmadParams(mCompute, nSplitSizeAct, para.k, UNIT_FLAG_DISABLE, false, true);

    for (uint32_t n = 0; n < nloops; n++) {
        if (n == nloops - 1) {
            nSplitSizeAct = para.n - (nloops - 1) * nSplitSize;
            mmadParams.n = nSplitSizeAct;
        }
        // Perform matrix multiplication computation for current N-dimension split
        if constexpr (enUnitFlag) {
            mmadParams.unitFlag = UNIT_FLAG_SET;
        }
        WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + (bufParam.cL0BufIter & 1u));
        LocalTensor<O_L0C> cL0 = localTensors.cL0Tensor[(bufParam.cL0BufIter & 1u) * (L0C_PP_SIZE / sizeof(O_L0C))];
        MatmulL0<T, O_L0C>(bufParam, aL1, bL1[para.k * nSplitSize * n], localTensors.aL0Tensor,
            localTensors.bL0Tensor, cL0, mmadParams, para.k);
        GetTensorC<T, O, O_L0C, enUnitFlag>(tensorCGm[n * nSplitSize], cL0, para.bs, nSplitSizeAct, mAligned,
            para.tokenOutStride, bufParam);
        SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + (bufParam.cL0BufIter & 1u));
        bufParam.cL0BufIter++;
    }

    SetFlag<HardEvent::MTE1_MTE2>(B_EVENT0 + (bufParam.bL1BufIter & 1u));
    bufParam.bL1BufIter++;
    SetFlag<HardEvent::MTE1_MTE2>(A_EVENT0 + (bufParam.aL1BufIter & 1u));
    bufParam.aL1BufIter++;
}

/**
 * @brief CastPerTokenQc 用于对Qc做类型转换；按行做cast流程，给oriRow * col的数据做类型转换
 * @param outputGm 输出tensor
 * @param inputGm 输入tensor
 * @param shareTmpUb 临时buffer
 * @param castRowColStrideParams 描述待处理数据的排布，包括
          row 行数
          col 列数
          stride 一行的真实长度
 * @param oriRow 一共有多少行
*/
template <typename T, typename O>
__aicore__ inline void CastPerTokenQc(const GlobalTensor<O> &outputGm, const GlobalTensor<T> &inputGm,
    const LocalTensor<uint8_t> &shareTmpUb, Rectangle castRowColStrideParams,
    uint32_t oriRow)
{
    int64_t count = castRowColStrideParams.row * castRowColStrideParams.col;

    LocalTensor<T> inputLocal = shareTmpUb.ReinterpretCast<T>();                       // count * sizeof(T)
    LocalTensor<O> outputLocal = inputLocal[count + 16].template ReinterpretCast<O>(); // count * sizeof(O)

    DataCopyParams copyParams{
        static_cast<uint16_t>(castRowColStrideParams.row),
        static_cast<uint16_t>(castRowColStrideParams.col * sizeof(T) / 32U),
        static_cast<uint16_t>((castRowColStrideParams.stride - castRowColStrideParams.col) * sizeof(T) / 32U), 0};

    for (int64_t rowOffset = 0; rowOffset < oriRow; rowOffset += castRowColStrideParams.row) {
        int64_t inputOffset = rowOffset * castRowColStrideParams.stride;
        int64_t outputOffset = rowOffset * castRowColStrideParams.col;
        // copy in
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        DataCopy(inputLocal, inputGm[inputOffset], copyParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        // cast
        Cast(outputLocal, inputLocal, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        // copy out
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopy(outputGm[outputOffset], outputLocal, count);
    }
}
} // namespace matmulRope

#endif // MEGAKERNEL_MATMUL_IMPL_H
