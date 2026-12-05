/*
 * ============================================================
 * ReduceMaxLite — Max-Reduction Operator Kernel (Instructional Version)
 * ============================================================
 *
 * [Differences from ReduceSumLite]
 * The only difference: the reduction operation changes from "+" to "max", and the identity element changes from 0 to -inf.
 * This demonstrates how modifying the reduction operation yields different reduction operators.
 *
 * [Learning Objectives]
 * 1. Understand the "reduction operation" abstraction: any associative binary operation can share the same multi-core tiling framework
 * 2. Understand the concept of the identity element:
 *    - Sum: identity = 0  (x + 0 = x)
 *    - Max: identity = -inf (max(x, -inf) = x)
 */
#include "reduce_max_lite_tiling.h"
#include "kernel_operator.h"
using namespace AscendC;

class KernelReduceMaxLite {
public:
    __aicore__ inline KernelReduceMaxLite() {}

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
        uint32_t blockId = GetBlockIdx();
        uint32_t start = blockId * blockLength;
        uint32_t end = start + blockLength;
        if (end > totalLength) end = totalLength;

        // Identity element: -1e30f (approximating -inf)
        // For any real number x, max(x, -1e30f) = x
        float localMax = -1e30f;
        for (uint32_t t = 0; t < tileNum; ++t) {
            uint32_t tileStart = start + t * tileLength;
            if (tileStart >= end) break;
            uint32_t validLen = tileLength;
            if (tileStart + validLen > end) validLen = end - tileStart;
            for (uint32_t i = 0; i < validLen; ++i) {
                float v = static_cast<float>(xGm.GetValue(tileStart + i));
                // Reduction operation: max (compare with + in ReduceSumLite)
                if (v > localMax) localMax = v;
            }
        }
        // Each core uses a separate 64-byte DCache slot in the output tensor.
        yGm.SetValue(blockId * outputStride, static_cast<half>(localMax));
    }

private:
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    uint32_t totalLength, blockLength, tileLength, tileNum, lastTileLength, outputSize, outputStride;
};

__aicore__ inline void RunReduceMaxLite(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    KernelReduceMaxLite op;
    op.Init(x, y, workspace, tilingData.totalLength, tilingData.blockLength,
            tilingData.tileLength, tilingData.tileNum, tilingData.lastTileLength,
            tilingData.outputSize, tilingData.outputStride);
    op.Process();
}

extern "C" __global__ __aicore__ void reduce_max_lite(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    RunReduceMaxLite(x, y, workspace, tiling);
}
