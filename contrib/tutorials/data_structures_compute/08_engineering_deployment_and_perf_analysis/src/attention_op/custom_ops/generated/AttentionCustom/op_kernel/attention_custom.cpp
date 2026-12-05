#include "kernel_operator.h"
#include "attention_custom_tiling.h"

// ---------------------------------------------------------------------------
// Naive three-step attention operator (pure scalar implementation, multi-core AIV row-wise partitioning, no workspace)
//
//   1) scores = Q x K^T   (scalar dot product)
//   2) P = softmax(scores * scale)     (row-wise, max/exp/sum)
//   3) o = P x V          (scalar dot product)
//
// Implementation notes: This environment (CANN 9.0.0 + Driver 25.5.0) has defects
// with advanced Ascend C features (MIX task crashes, non-writable workspace,
// TQue/printf anomalies, miscompilation of UB GetValue combined with large loops, etc.).
// Therefore, this implementation deliberately uses only "scalar GM access + plain UB arrays",
// i.e., the simplest and most stable API subset (isomorphic to the verified StackExprOps).
//
// Data flow:
//   The P row remains in a plain UB array (pRow) without spilling to GM;
//   The scores row is computed in two passes within the row (first compute the row and find max, then exp/sum normalize) without spilling to GM.
// ---------------------------------------------------------------------------
// Fast exponential approximation (for softmax, input range approx. [-20, 0])
__aicore__ inline float FastExp(float x)
{
    if (x < -20.0f) x = -20.0f;
    if (x > 0.0f) x = 0.0f;
    float y = x * 1.4426950408889634f;      // log2(e)
    int yi = (int)y;
    float yf = y - static_cast<float>(yi);
    // 2^yf polynomial (yf ∈ [0,1))
    float p = 1.0f + yf * (0.69314718056f + yf * (0.240226507f + yf * (0.05550410866f + yf * 0.009618129107f)));
    // 2^yi bit manipulation
    union { uint32_t u; float f; } bits;
    bits.u = static_cast<uint32_t>(yi + 127) << 23;
    return p * bits.f;
}

class AttentionKernel {
public:
    __aicore__ inline AttentionKernel() {}
    __aicore__ inline void Init(GM_ADDR q, GM_ADDR kt, GM_ADDR v, GM_ADDR o,
                                const AttentionCustomTilingData& tilingData);
    __aicore__ inline void Process();

    AscendC::GlobalTensor<half> qGlobal;        // Q  [S, D] (also serves as P batch staging after Phase A)
    AscendC::GlobalTensor<half> ktGlobal;       // Kᵀ [D, S] (pre-transposed)
    AscendC::GlobalTensor<half> vGlobal;        // V  [S, D]
    AscendC::GlobalTensor<half> oGlobal;        // o  [S, D]

    uint32_t seqLen;
    uint32_t dim;
    float scale;

private:
    // Pedagogical constraint: seq_len ≤ 4096 (stack frame limit: 4096×4B + 64×4B ≈ 16.5KB < 32KB)
    static constexpr uint32_t kMaxSeqLen = 4096;
    float scoresRow[kMaxSeqLen];    // One row of scores, transformed in-place into P after softmax (plain UB array)
    float oRow[64];                 // One row of o (plain UB array, dim ≤ 64)
};

__aicore__ inline void AttentionKernel::Init(GM_ADDR q, GM_ADDR kt, GM_ADDR v, GM_ADDR o,
                                             const AttentionCustomTilingData& tilingData)
{
    this->seqLen = tilingData.seqLen;
    this->dim = tilingData.dim;
    this->scale = tilingData.scale;

    qGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q), seqLen * dim);
    ktGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kt), seqLen * dim);
    vGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v), seqLen * dim);
    oGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o), seqLen * dim);
}

__aicore__ inline void AttentionKernel::Process()
{
    // Row-independent computation: after each row completes P = softmax(Q·Kᵀ·scale), immediately compute o = P·V.
    // No shared state across rows; multi-core row-wise partitioning (blockIdx is the core ID, stride blockDim).
    const uint32_t blockIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t blockDim = static_cast<uint32_t>(AscendC::GetBlockNum());
    for (uint32_t row = blockIdx; row < seqLen; row += blockDim) {
        // ---------- Phase A: P = softmax(Q[row] · Kᵀ · scale) ----------
        // Two-pass computation: compute scores row in-place and find max -> exp/sum normalization (in-place to P)
        float rowMax = -1.0e30f;
        for (uint32_t j = 0; j < seqLen; ++j) {
            float s = 0.0f;
            for (uint32_t k = 0; k < dim; ++k) {
                s += static_cast<float>(qGlobal.GetValue(row * dim + k))
                   * static_cast<float>(ktGlobal.GetValue(k * seqLen + j));
            }
            s *= scale;
            scoresRow[j] = s;
            if (s > rowMax) rowMax = s;
        }
        float rowSum = 0.0f;
        for (uint32_t j = 0; j < seqLen; ++j) {
            float e = FastExp(scoresRow[j] - rowMax);
            scoresRow[j] = e;
            rowSum += e;
        }
        float inv = 1.0f / rowSum;
        for (uint32_t j = 0; j < seqLen; ++j) {
            scoresRow[j] *= inv;
        }

        // ---------- Phase B: o = P x V ----------
        for (uint32_t j = 0; j < dim; ++j) {
            float s = 0.0f;
            for (uint32_t k = 0; k < seqLen; ++k) {
                s += scoresRow[k] * static_cast<float>(vGlobal.GetValue(k * dim + j));
            }
            oRow[j] = s;
        }
        for (uint32_t j = 0; j < dim; ++j) {
            oGlobal.SetValue(row * dim + j, static_cast<half>(oRow[j]));
        }
    }
}

extern "C" __global__ __aicore__ void attention_custom(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR o, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(AttentionCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);
    AttentionKernel op;
    op.Init(q, k, v, o, tilingData);
    op.Process();
}
