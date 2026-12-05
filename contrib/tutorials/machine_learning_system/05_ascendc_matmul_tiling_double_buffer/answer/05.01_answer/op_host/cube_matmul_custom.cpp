// ============================== Reference Answer ==============================
//   This file is the complete implementation of op_host/cube_matmul_custom.cpp, with TODO 1 completed.
//   The Host only constructs in-process tiling metadata; GM pointers and primitive integer parameters are passed across the kernel boundary.
//   It is recommended to complete this independently first before comparing against the reference.
// ==============================================================================

#include "experiment_config.h"

#include <algorithm>
#include <cstdint>

struct CubeMatmulCustomTiling {
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t mTiles = 0;
    uint32_t nTiles = 0;
    uint32_t kTiles = 0;
    uint32_t usedCoreNum = 0;
};

inline bool BuildCubeMatmulCustomTiling(uint32_t M, uint32_t N, uint32_t K,
                                        uint32_t cubeCoreNum,
                                        CubeMatmulCustomTiling* tiling)
{
    if (tiling == nullptr || cubeCoreNum == 0 || M == 0 || N == 0 || K == 0) {
        return false;
    }

    if (LAB_BASE_M % 16 != 0 || LAB_BASE_N % 16 != 0 || LAB_BASE_K % 16 != 0 ||
        M % LAB_BASE_M != 0 || N % LAB_BASE_N != 0 || K % LAB_BASE_K != 0) {
        return false;
    }

    // ---------------- Answer TODO 1: Compute tile counts along M/N/K ----------------
    // baseM/baseN/baseK partition M/N/K respectively. One output tile corresponds to an
    // (mTile, nTile) region of C; tiles along K accumulate and reduce within the same output
    // region rather than forming independent output tasks. Therefore, outputTileCount below
    // is mTiles * nTiles, without multiplying by kTiles.
    const uint32_t mTiles = M / LAB_BASE_M;
    const uint32_t nTiles = N / LAB_BASE_N;
    const uint32_t kTiles = K / LAB_BASE_K;

    const uint32_t outputTileCount = mTiles * nTiles;
    const uint32_t usedCoreNum = std::max(1U, std::min(outputTileCount, cubeCoreNum));

    tiling->M = M;
    tiling->N = N;
    tiling->K = K;
    tiling->mTiles = mTiles;
    tiling->nTiles = nTiles;
    tiling->kTiles = kTiles;
    tiling->usedCoreNum = usedCoreNum;
    return true;
}
