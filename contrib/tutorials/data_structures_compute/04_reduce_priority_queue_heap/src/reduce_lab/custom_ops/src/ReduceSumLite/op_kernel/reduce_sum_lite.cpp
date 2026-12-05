/*
 * ============================================================
 * ReduceSumLite — Sum Reduction Operator Kernel (Tutorial Edition)
 * ============================================================
 *
 * [Learning Objectives]
 * 1. Understand the AscendC programming model: GM -> Compute -> GM data flow
 * 2. Understand multi-core parallelism: 8 AI Cores each process a slice of the data
 * 3. Understand the Tiling mechanism: Host computes the tiling strategy and passes it to the kernel via the tiling struct
 * 4. Understand the difference between output tensors and workspace
 *
 * [Core AscendC Concepts]
 * - GM (Global Memory): Device global memory shared by all cores
 * - UB (Unified Buffer): Core-local on-chip memory used for computation
 * - GlobalTensor<T>: Tensor view over GM, accessed via SetValue/GetValue
 * - GetBlockIdx(): Query the index of the current core (0~7)
 *
 * [Data Flow]
 *   Host: Read input x -> allocate output y[BLOCK_DIM] -> invoke kernel
 *   Kernel: Read x[start..end] -> accumulate -> write y[blockId]
 *   Host: Read y[0..7] -> sum -> final result
 */
#include "reduce_sum_lite_tiling.h"
#include "kernel_operator.h"
using namespace AscendC;

class KernelReduceSumLite {
public:
    __aicore__ inline KernelReduceSumLite() {}

    /*
     * Init: Initialize the kernel
     *
     * [Key Point] GlobalTensor::SetGlobalBuffer binds GM addresses
     * - xGm: Input data (N half elements)
     * - yGm: Output data (8 half elements, one written per core)
     *
     * [Note] The shape of output tensor y is [BLOCK_DIM], not [1]
     * This works around a 310B D-cache/UB hardware erratum:
     * writing to workspace via SetValue triggers an error, whereas writing to the output tensor is safe
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
                                uint32_t totalLength, uint32_t blockLength,
                                uint32_t tileLength, uint32_t tileNum,
                                uint32_t lastTileLength, uint32_t outputSize,
                                uint32_t outputStride) {
        this->totalLength = totalLength;
        this->blockLength = blockLength;
        this->tileLength = tileLength;
        this->tileNum = tileNum;
        this->lastTileLength = lastTileLength;
        this->outputSize = outputSize;
        this->outputStride = outputStride;
        xGm.SetGlobalBuffer((__gm__ half *)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ half *)y, outputSize);
    }

    /*
     * Process: Execute reduction computation
     *
     * [Multi-Core Partitioning]
     *   blockId = 0..7 (310B has 8 AI Cores)
     *   start = blockId * blockLength
     *   end = min(start + blockLength, totalLength)
     *   Each core processes only its assigned data range
     *
     * [Reduction Logic]
     *   1. Iterate over the core's assigned data range
     *   2. Read each element from GM using GetValue()
     *   3. Cast to float for accumulation (to avoid FP16 precision loss)
     *   4. Cast the final result back to half and write to output tensor y[blockId]
     *
     * [Tiling Parameters]
     *   - tileLength = 1024: Process 1024 elements per iteration
     *   - tileNum: Number of iterations = ceil(blockLength / tileLength)
     *   - lastTileLength: Valid length in the final iteration
     */
    __aicore__ inline void Process() {
        uint32_t blockId = GetBlockIdx();
        uint32_t start = blockId * blockLength;
        uint32_t end = start + blockLength;
        if (end > totalLength) end = totalLength;

        float localSum = 0.0f;
        for (uint32_t t = 0; t < tileNum; ++t) {
            uint32_t tileStart = start + t * tileLength;
            if (tileStart >= end) break;
            uint32_t validLen = tileLength;
            if (tileStart + validLen > end) validLen = end - tileStart;
            for (uint32_t i = 0; i < validLen; ++i) {
                float v = static_cast<float>(xGm.GetValue(tileStart + i));
                localSum += v;
            }
        }
        // Write to output tensor (not workspace!)
        // This is the key to resolving the 310B D-cache erratum
        // Each core uses a separate 64-byte DCache slot in the output tensor.
        yGm.SetValue(blockId * outputStride, static_cast<half>(localSum));
    }

private:
    GlobalTensor<half> xGm;  // Input tensor (GM)
    GlobalTensor<half> yGm;  // Output tensor (GM)
    uint32_t totalLength, blockLength, tileLength, tileNum, lastTileLength, outputSize, outputStride;
};

__aicore__ inline void RunReduceSumLite(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    KernelReduceSumLite op;
    op.Init(x, y, workspace, tilingData.totalLength, tilingData.blockLength,
            tilingData.tileLength, tilingData.tileNum, tilingData.lastTileLength,
            tilingData.outputSize, tilingData.outputStride);
    op.Process();
}

/*
 * Kernel entry function
 * [Key Point] extern "C" __global__ __aicore__ is the standard AscendC kernel signature
 * Parameters: x (input), y (output), workspace (unused), tiling (tiling parameters)
 */
extern "C" __global__ __aicore__ void reduce_sum_lite(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    RunReduceSumLite(x, y, workspace, tiling);
}
