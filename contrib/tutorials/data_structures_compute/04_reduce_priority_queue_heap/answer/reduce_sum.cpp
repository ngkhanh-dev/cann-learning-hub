/*
 * ReduceSumLite — Reference Solution for ReduceSum Completion Exercise
 *
 * Complete kernel implementation of the ReduceSum operator.
 * Key logic in the Process() method:
 *   1. Retrieve the current core ID via GetBlockIdx()
 *   2. Compute the data range [start, end) assigned to each core
 *   3. Read data from Global Memory (GM) via GetValue() and accumulate in float
 *   4. Write to the output tensor's dedicated cache-line slot via SetValue()
 */
#include "reduce_sum_lite_tiling.h"
#include "kernel_operator.h"
using namespace AscendC;

class KernelReduceSumLite {
public:
    __aicore__ inline KernelReduceSumLite() {}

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

    __aicore__ inline void Process() {
        // [TODO 1] Retrieve the current core ID
        uint32_t blockId = GetBlockIdx();

        // [TODO 2] Compute the data range assigned to this core
        uint32_t start = blockId * blockLength;
        uint32_t end = start + blockLength;
        if (end > totalLength) end = totalLength;

        // [TODO 3] Accumulate the sum (use float to avoid FP16 precision loss)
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

        // [TODO 4] Write to the output tensor (not workspace!)
        yGm.SetValue(blockId * outputStride, static_cast<half>(localSum));
    }

private:
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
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

extern "C" __global__ __aicore__ void reduce_sum_lite(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    RunReduceSumLite(x, y, workspace, tiling);
}
