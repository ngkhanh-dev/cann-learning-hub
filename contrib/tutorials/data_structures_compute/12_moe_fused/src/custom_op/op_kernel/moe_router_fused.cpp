/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License"); you may not use this file except in compliance
 * with the License.
 * THIS SOFTWARE IS PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT
 * LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the program repository for details regarding the License.
 */

/**
 * moe_router_fused: 4-in-1 MoE Router fused operator (single kernel, pure scalar implementation)
 *
 *   scores = x @ w_gate   [N,D] x [D,E] -> [N,E]   row-wise scalar dot product (FP16 input / FP32 accumulation)
 *   p      = softmax(scores)                       row-wise scalar (max/FastExp/sum)
 *   (v,i)  = topk(p, K)                            K rounds of max (selection problem, K<=E<=32)
 *   w      = v / sum(v)                            scalar renorm followed by cast to FP16 for write-back
 *
 * Design is completely isomorphic to attention_custom in sibling Chapter 08 (08_engineering_deployment_and_perf_analysis),
 * using only the simplest and most stable API subset ("scalar GM access + plain UB arrays"):
 *   - GlobalTensor GetValue/SetValue for direct scalar reads/writes to GM; no DataCopy/MTE, no
 *     TPipe/TQue, no vector instructions, and no workspace allocation;
 *   - Multi-core partitioning by contiguous blocks of token rows (core c processes [c*rowsPerCore, (c+1)*rowsPerCore),
 *     with the tail core handling the remainder), with no shared state across rows. Note: strided partitioning
 *     (row += blockDim) must NOT be used — scalar GM writes go through L2 (line = 64B), and concurrent
 *     multi-core writes to the same cache line lose partial writes (observed on Ascend 910B);
 *     contiguous blocks with 64B-aligned boundaries guarantee each cache line is written by only one core (see Process() comments);
 *   - Intermediate results (scores/softmax/topk buffers) all remain in plain UB arrays (class members) without spilling to GM.
 *
 * Rationale for pure scalar execution (observed on Ascend 910B + CANN 9.0.0):
 *   1. Vector Cast does not support BF16<->FP32, so the interface uses FP16;
 *   2. SyncAll() is classified as an AIC-channel instruction and triggers MIX compilation mode, where vector instructions
 *      become no-ops on the AIC side and dual tasks race on output writes;
 *   3. reduce-family instructions (vcadd/vpadd/vcgadd) produce no output, and the high-level ReduceSum hangs;
 *   4. Mixing "in-loop scalar reads + vector instructions" triggers a compiler bug (Chapter 08's pure scalar implementation
 *      was written specifically to work around this bug): data written by vector instructions hits a race / reads zero when read back via scalar GetValue.
 *   The pure scalar path (0 vector instructions, 0 queue protocols) bypasses all of the above failure modes, and this
 *   isomorphic design has already been verified on Chapter 08's attention_custom.
 *
 * Performance profile: row-wise O(D*E) scalar GM reads + scalar FMAs, so compute throughput is bound by the scalar pipeline;
 * the fusion benefit comes from zero GM round-trips for intermediate tensors (scores/gate/topk_scores) and coalescing 4 launches into 1.
 * Quantitative measurements and attribution are detailed in docs/design.md and the experiment report.
 */

#include <cstdint>
#include "kernel_operator.h"
#include "moe_router_fused_tiling.h"

using namespace AscendC;

namespace {
// Fast exponential approximation (same as Chapter 08 attention_custom; softmax input range is approximately [-20, 0])
__aicore__ inline float FastExp(float x)
{
    if (x < -20.0f) x = -20.0f;
    if (x > 0.0f) x = 0.0f;
    float y = x * 1.4426950408889634f;  // log2(e)
    int yi = static_cast<int>(y);
    float yf = y - static_cast<float>(yi);
    // 2^yf polynomial (yf in [0, 1))
    float p = 1.0f + yf * (0.69314718056f + yf * (0.240226507f + yf * (0.05550410866f + yf * 0.009618129107f)));
    // 2^yi bit manipulation
    union {
        uint32_t u;
        float f;
    } bits;
    bits.u = static_cast<uint32_t>(yi + 127) << 23;
    return p * bits.f;
}

// Upper bound of the scalar scores/topk arrays (host enforces E <= 32)
constexpr uint32_t kMaxE = 32;
}  // namespace

class KernelMoeRouterFused {
public:
    __aicore__ inline KernelMoeRouterFused() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR wGate, GM_ADDR topkIdx, GM_ADDR topkWeights,
                                const MoeRouterFusedTilingData &tilingData);
    __aicore__ inline void Process();

    GlobalTensor<half> xGlobal;           // x [N, D]
    GlobalTensor<half> wGlobal;           // w_gate [D, E] (E is the second dimension including padding)
    GlobalTensor<int32_t> idxGlobal;      // topk_idx [N, K]
    GlobalTensor<half> wtGlobal;          // topk_weights [N, K]

    uint32_t N;
    uint32_t D;
    uint32_t E;       // Second dimension of w_gate (including padding columns, determines GM row stride)
    uint32_t realE;   // Actual number of experts (<= E, only [0, realE) participate in softmax/topk)
    uint32_t K;
    uint32_t blockDim;
    uint32_t rowsPerCore;

private:
    // Plain UB arrays (class members, same pattern as scoresRow in Chapter 08; < 0.5 KB total, no stack-frame pressure)
    float scoresRow[kMaxE];
    float topkVal[kMaxE];
    int32_t topkIdxArr[kMaxE];
};

__aicore__ inline void KernelMoeRouterFused::Init(GM_ADDR x, GM_ADDR wGate, GM_ADDR topkIdx, GM_ADDR topkWeights,
                                                  const MoeRouterFusedTilingData &tilingData)
{
    N = tilingData.N;
    D = tilingData.D;
    E = tilingData.E;
    realE = tilingData.realE;
    K = tilingData.K;
    blockDim = tilingData.blockDim;
    rowsPerCore = tilingData.rowsPerCore;

    xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), N * D);
    wGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(wGate), D * E);
    idxGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(topkIdx), N * K);
    wtGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(topkWeights), N * K);
}

__aicore__ inline void KernelMoeRouterFused::Process()
{
    // Contiguous-block partitioning (non-strided): each core handles a contiguous row interval [n0, n1).
    // Reason (measured on Ascend 910B): scalar GM writes go through the L2 cache with a 64B cache line;
    // concurrent multi-core writes to the same cache line non-deterministically lose partial writes (no inter-core write coherency).
    // Under strided partitioning, output rows from different cores interleave at K*(4+2)B granularity and inevitably share cache lines;
    // contiguous-block partitioning with 64B-aligned block boundaries (host aligns by R_align = 64/gcd(2K, 64) rows)
    // guarantees that each cache line is written by only a single core.
    const uint32_t coreId = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t n0 = coreId * rowsPerCore;
    const uint32_t n1 = (coreId == blockDim - 1) ? N : (n0 + rowsPerCore);
    for (uint32_t n = n0; n < n1; ++n) {
        // ---- 1) scores[n,e] = sum_d x[n,d] * w_gate[d,e] (scalar dot product, tracking row max) ----
        float rowMax = -1.0e30f;
        for (uint32_t e = 0; e < realE; ++e) {
            float acc = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                acc += static_cast<float>(xGlobal.GetValue(n * D + d)) *
                       static_cast<float>(wGlobal.GetValue(d * E + e));
            }
            scoresRow[e] = acc;
            if (acc > rowMax) rowMax = acc;
        }

        // ---- 2) Row-wise softmax (subtract row max first to prevent overflow) ----
        float rowSum = 0.0f;
        for (uint32_t e = 0; e < realE; ++e) {
            float v = FastExp(scoresRow[e] - rowMax);
            scoresRow[e] = v;
            rowSum += v;
        }
        float invSum = 1.0f / rowSum;
        for (uint32_t e = 0; e < realE; ++e) {
            scoresRow[e] *= invSum;
        }

        // ---- 3) TopK: K rounds of max (strictly-greater comparison preserves smallest index, matching reference tie handling) ----
        for (uint32_t k = 0; k < K; ++k) {
            float best = -1.0e30f;
            int32_t bestIdx = 0;
            for (uint32_t e = 0; e < realE; ++e) {
                if (scoresRow[e] > best) {
                    best = scoresRow[e];
                    bestIdx = static_cast<int32_t>(e);
                }
            }
            topkVal[k] = best;
            topkIdxArr[k] = bestIdx;
            scoresRow[bestIdx] = -1.0e30f;  // Mask out the selected expert
        }

        // ---- 4) Renormalize and write back to GM (only N*K scalars; no intermediate tensors spill to GM after fusion) ----
        float sumK = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            sumK += topkVal[k];
        }
        float invK = 1.0f / sumK;
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t off = n * K + k;
            idxGlobal.SetValue(off, topkIdxArr[k]);
            wtGlobal.SetValue(off, static_cast<half>(topkVal[k] * invK));
        }
    }
}

extern "C" __global__ __aicore__ void moe_router_fused(GM_ADDR x, GM_ADDR w_gate, GM_ADDR topk_idx,
                                                       GM_ADDR topk_weights, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MoeRouterFusedTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelMoeRouterFused op;
    op.Init(x, w_gate, topk_idx, topk_weights, tilingData);
    op.Process();
}
