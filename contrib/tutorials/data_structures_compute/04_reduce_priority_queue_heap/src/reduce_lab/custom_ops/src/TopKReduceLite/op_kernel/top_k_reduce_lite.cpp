/*
 * ============================================================
 * TopKReduceLite — TopK Selection Operator Kernel (Tutorial Edition)
 * ============================================================
 *
 * [Learning Objectives]
 * 1. Understand the application of a min-heap in TopK selection
 * 2. Understand the two heap operations: insert (sift up) and replace root (sift down)
 * 3. Understand the multi-core parallel TopK merge strategy
 *
 * [Algorithm Description]
 * Goal: Select the K largest elements from N elements
 *
 * Method: Each core maintains a min-heap of size K
 *   - The heap root is the smallest element in the heap
 *   - During data traversal:
 *     * If the heap is not full (size < K): insert directly and sift up
 *     * If the new element > heap root: replace the root and sift down
 *   - After traversal, the heap holds the TopK elements for that core's data slice
 *
 * [Why Use a Min-Heap?]
 *   - Max-heap: the root is the maximum, making it impossible to quickly decide whether a new element should enter the heap
 *   - Min-heap: the root is the minimum, so a new element only needs to be compared against the root
 *   - Time complexity: O(N * logK), much better than full sorting at O(N * logN)
 *
 * [Multi-Core Merge]
 *   Each core outputs its local TopK -> Host merges the 8*K candidates -> global TopK
 */
#include "top_k_reduce_lite_tiling.h"
#include "kernel_operator.h"
using namespace AscendC;

static constexpr uint32_t MAX_K = 8;  // Maximum heap capacity (compile-time constant)

class KernelTopKReduceLite {
public:
    __aicore__ inline KernelTopKReduceLite() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR values, GM_ADDR indices,
                                GM_ADDR workspace,
                                uint32_t totalLength, uint32_t topK,
                                uint32_t blockLength, uint32_t tileLength,
                                uint32_t tileNum, uint32_t lastTileLength,
                                uint32_t blockDim, uint32_t valueStride,
                                uint32_t indexStride) {
        this->totalLength = totalLength;
        this->topK = topK;
        this->blockLength = blockLength;
        this->tileLength = tileLength;
        this->tileNum = tileNum;
        this->lastTileLength = lastTileLength;
        this->blockDim = blockDim;
        this->valueStride = valueStride;
        this->indexStride = indexStride;
        xGm.SetGlobalBuffer((__gm__ half *)x, totalLength);
        // Output tensors (not workspace!)
        valGm.SetGlobalBuffer((__gm__ half *)values, blockDim * valueStride);
        idxGm.SetGlobalBuffer((__gm__ int32_t *)indices, blockDim * indexStride);
    }

    __aicore__ inline void Process() {
        uint32_t blockId = GetBlockIdx();
        uint32_t start = blockId * blockLength;
        uint32_t end = start + blockLength;
        if (end > totalLength) end = totalLength;

        // [Min-Heap] Array representation (parent=i, left=2i+1, right=2i+2)
        float hVal[MAX_K];   // Heap value array
        int32_t hIdx[MAX_K]; // Heap index array (records original positions)
        uint32_t hN = 0;     // Number of elements currently in the heap

        if (start < end) {
            for (uint32_t t = 0; t < tileNum; ++t) {
                uint32_t tileStart = start + t * tileLength;
                if (tileStart >= end) break;
                uint32_t validLen = tileLength;
                if (tileStart + validLen > end) validLen = end - tileStart;
                for (uint32_t i = 0; i < validLen; ++i) {
                    uint32_t gi = tileStart + i;
                    float cs = static_cast<float>(xGm.GetValue(gi));
                    int32_t ci = static_cast<int32_t>(gi);

                    if (hN < topK) {
                        // [Phase 1: Heap not full] Insert directly and sift up
                        hVal[hN] = cs; hIdx[hN] = ci;
                        int32_t idx = static_cast<int32_t>(hN);
                        // Sift up: adjust upward from the insertion position
                        while (idx > 0) {
                            int32_t p = (idx - 1) / 2;  // Parent node
                            // Ordering rule: smaller values sit lower; on ties, larger indices sit lower
                            if (!(hVal[idx] < hVal[p] || (hVal[idx] == hVal[p] && hIdx[idx] > hIdx[p]))) break;
                            // Swap
                            float tv = hVal[idx]; hVal[idx] = hVal[p]; hVal[p] = tv;
                            int32_t ti = hIdx[idx]; hIdx[idx] = hIdx[p]; hIdx[p] = ti;
                            idx = p;
                        }
                        hN++;
                    } else if (cs > hVal[0] || (cs == hVal[0] && ci < hIdx[0])) {
                        // [Phase 2: Heap full] New element > root -> replace root and sift down
                        hVal[0] = cs; hIdx[0] = ci;
                        // Sift down: adjust downward from the heap root
                        int32_t idx = 0;
                        while (true) {
                            int32_t l = 2*idx+1, r = 2*idx+2, w = idx;
                            if (l < static_cast<int32_t>(hN) && (hVal[l] < hVal[w] || (hVal[l] == hVal[w] && hIdx[l] > hIdx[w]))) w = l;
                            if (r < static_cast<int32_t>(hN) && (hVal[r] < hVal[w] || (hVal[r] == hVal[w] && hIdx[r] > hIdx[w]))) w = r;
                            if (w == idx) break;  // Already the smallest
                            float tv = hVal[idx]; hVal[idx] = hVal[w]; hVal[w] = tv;
                            int32_t ti = hIdx[idx]; hIdx[idx] = hIdx[w]; hIdx[w] = ti;
                            idx = w;
                        }
                    }
                }
            }
        }

        // [Sort] Sort elements in the heap in descending order by value (insertion sort; fast since K is very small)
        for (uint32_t i = 1; i < hN; ++i) {
            float ks = hVal[i]; int32_t ki = hIdx[i];
            int32_t j = static_cast<int32_t>(i) - 1;
            while (j >= 0 && (ks > hVal[j] || (ks == hVal[j] && ki < hIdx[j]))) {
                hVal[j+1] = hVal[j]; hIdx[j+1] = hIdx[j]; j--;
            }
            hVal[j+1] = ks; hIdx[j+1] = ki;
        }

        // [Write Output] Each core writes its own slice values[core*K .. core*K+K]
        for (uint32_t k = 0; k < topK; ++k) {
            valGm.SetValue(blockId * valueStride + k, (k < hN) ? static_cast<half>(hVal[k]) : static_cast<half>(-1e30f));
            idxGm.SetValue(blockId * indexStride + k, (k < hN) ? hIdx[k] : -1);
        }
    }
private:
    GlobalTensor<half> xGm;
    GlobalTensor<half> valGm;      // Output: TopK values
    GlobalTensor<int32_t> idxGm;   // Output: TopK indices
    uint32_t totalLength, topK, blockLength, tileLength, tileNum, lastTileLength, blockDim, valueStride, indexStride;
};

__aicore__ inline void RunTopKReduceLite(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    KernelTopKReduceLite op;
    op.Init(x, values, indices, workspace, tilingData.totalLength, tilingData.topK,
            tilingData.blockLength, tilingData.tileLength, tilingData.tileNum, tilingData.lastTileLength,
            tilingData.blockDim, tilingData.valueStride, tilingData.indexStride);
    op.Process();
}

extern "C" __global__ __aicore__ void top_k_reduce_lite(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling) {
    RunTopKReduceLite(x, values, indices, workspace, tiling);
}
