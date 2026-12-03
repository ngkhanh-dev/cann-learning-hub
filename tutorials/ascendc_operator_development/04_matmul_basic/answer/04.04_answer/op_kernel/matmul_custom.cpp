
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace matmul;
// Helper function: ceiling integer division for computing the number of tiles
__aicore__ inline uint32_t Ceiling(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

template <typename aType, typename bType, typename cType, typename biasType> 
class MatmulKernel {
public:
    __aicore__ inline MatmulKernel(){};
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR bias, GM_ADDR c, GM_ADDR workspace,
                                uint64_t memSize, const TCubeTiling &tiling);
    template <bool setTmpSpace = false> __aicore__ inline void Process(AscendC::TPipe *pipe);

    __aicore__ inline void CalcOffset(int32_t blockIdx, const TCubeTiling &tiling, int32_t &offsetA, int32_t &offsetB,
                                      int32_t &offsetC, int32_t &offsetBias);

    // Core Matmul high-level API object; template parameters describe A/B/C/Bias type info:
    // - Memory position: GM (Global Memory)
    // - Data format: ND (row-major; automatically converted to fractal format inside the API)
    // - Data type: specified by template parameters aType/bType/cType/biasType
    Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, aType>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bType>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, cType>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, biasType>>
        matmulObj;

    // Global tensor views assigned to the current core (offset to sub-regions after initialization)
    AscendC::GlobalTensor<aType> aGlobal;
    AscendC::GlobalTensor<bType> bGlobal;
    AscendC::GlobalTensor<cType> cGlobal;
    AscendC::GlobalTensor<biasType> biasGlobal;

    TCubeTiling tiling;      // Stores tiling parameters passed from the Host
    uint64_t localMemSize;   // Stores the current platform's UB size for workspace allocation
};

template <typename aType, typename bType, typename cType, typename biasType>
__aicore__ inline void
MatmulKernel<aType, bType, cType, biasType>::CalcOffset(int32_t blockIdx, const TCubeTiling &tiling,
                                                        int32_t &offsetA, int32_t &offsetB,
                                                        int32_t &offsetC, int32_t &offsetBias)
{
    // Number of single-core blocks partitioned along dimension M (ceiling division to handle tail blocks)
    auto mSingleBlocks = Ceiling(tiling.M, tiling.singleCoreM);
    // Index of the current core along dimension M (0 to mSingleBlocks - 1)
    auto mCoreIndx = blockIdx % mSingleBlocks;
    // Index of the current core along dimension N
    auto nCoreIndx = blockIdx / mSingleBlocks;

    // Matrix A shape [M, Ka], row-major layout: offset = start_row * Ka
    offsetA = mCoreIndx * tiling.Ka * tiling.singleCoreM;
    // Matrix B shape [Kb, N], row-major layout: offset = start_col (each core handles a contiguous N-dimension block)
    offsetB = nCoreIndx * tiling.singleCoreN;
    // Matrix C shape [M, N]: offset = start_row * N + start_col
    offsetC = mCoreIndx * tiling.N * tiling.singleCoreM + nCoreIndx * tiling.singleCoreN;
    // Bias vector of length N, partitioned along N: offset = start_col
    offsetBias = nCoreIndx * tiling.singleCoreN;
}

template <typename aType, typename bType, typename cType, typename biasType>
__aicore__ inline void
MatmulKernel<aType, bType, cType, biasType>::Init(GM_ADDR a, GM_ADDR b, GM_ADDR bias, GM_ADDR c,
                                                  GM_ADDR workspace, uint64_t memSize,
                                                  const TCubeTiling &tiling)
{
    // Store tiling parameters and UB size
    this->tiling = tiling;
    this->localMemSize = memSize;

    // Bind Global Memory addresses to GlobalTensor and specify total element counts of the full tensors
    aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ aType *>(a), tiling.M * tiling.Ka);
    bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ bType *>(b), tiling.Kb * tiling.N);
    cGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ cType *>(c), tiling.M * tiling.N);
    biasGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ biasType *>(bias), tiling.N);

    // Compute the offset of the current core within the global matrices
    int32_t offsetA = 0, offsetB = 0, offsetC = 0, offsetBias = 0;
    CalcOffset(GetBlockIdx(), tiling, offsetA, offsetB, offsetC, offsetBias);

    // Obtain sub-tensor views starting at the computed offsets via GlobalTensor's subscript operator [offset]
    // This operation only updates address pointers and involves no data transfer
    aGlobal = aGlobal[offsetA];
    bGlobal = bGlobal[offsetB];
    cGlobal = cGlobal[offsetC];
    biasGlobal = biasGlobal[offsetBias];

    // Return early if the system workspace pointer is null
    if (GetSysWorkSpacePtr() == nullptr) {
        return;
    }
}

template <typename aType, typename bType, typename cType, typename biasType>
template <bool setTmpSpace>
__aicore__ inline void
MatmulKernel<aType, bType, cType, biasType>::Process(AscendC::TPipe *pipe)
{
    // Step 4.1 (optional): Explicitly allocate UB workspace and pass its base address to Matmul
    if constexpr (setTmpSpace) {
        AscendC::TBuf<> tmpMMFormatUb;
        AscendC::LocalTensor<uint8_t> mmformatUb;
        pipe->InitBuffer(tmpMMFormatUb, localMemSize);     // Initialize buffer with size localMemSize
        mmformatUb = tmpMMFormatUb.Get<uint8_t>(localMemSize); // Obtain local tensor of specified size
        matmulObj.SetLocalWorkspace(mmformatUb);           // Assign UB workspace to the Matmul object
    }

    // Step 4.2: Pass the current core's input addresses to the Matmul object
    matmulObj.SetTensorA(aGlobal);
    matmulObj.SetTensorB(bGlobal);
    matmulObj.SetBias(biasGlobal);

    // Step 4.3: Execute the complete matrix multiplication and write results directly to Global Memory at cGlobal
    matmulObj.IterateAll(cGlobal);

    // Step 5: Finalize matrix multiplication and release Matmul compute resources
    matmulObj.End();
}

extern "C" __global__ __aicore__ void matmul_custom(GM_ADDR a, GM_ADDR b, GM_ADDR bias, GM_ADDR c,
                                                    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    // ----- Step 1 (Instantiation): Create MatmulKernel object containing the Matmul object -----
    MatmulKernel<int8_t, int8_t, int32_t, int32_t> matmulKernel;

    // ----- Step 2: Initialize Matmul object -----
    AscendC::TPipe pipe;
    // The REGIST_MATMUL_OBJ macro binds the Matmul object with the pipeline and tiling parameters
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), matmulKernel.matmulObj,
                      &tilingData.cubeTilingData);

    // ----- Step 3: Configure input data (initialization + offset slicing) -----
    matmulKernel.Init(a, b, bias, c, workspace,
                      tilingData.localMemSize, tilingData.cubeTilingData);

    // ----- Steps 4 & 5: Select execution path by TilingKey, perform computation and cleanup -----
    if (TILING_KEY_IS(1)) {
        // Platform does not require explicit UB workspace (e.g., Ascend910B)
        matmulKernel.Process(&pipe);
    } else if (TILING_KEY_IS(2)) {
        // Platform requires explicit UB workspace (e.g., Ascend310P)
        matmulKernel.Process<true>(&pipe);
    }
}