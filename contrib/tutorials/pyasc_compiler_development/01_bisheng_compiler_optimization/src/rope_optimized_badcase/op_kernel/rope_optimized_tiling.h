// ============================================================================
// Tiling constants and struct - shared by kernel and host
// ============================================================================
// This file contains only pure C/C++ syntax, without ASC keywords such as __aicore__ or __gm__
//
// rope_optimized is a partially optimized version of RoPE (v2):
//   - Single buffering (bufferNum=1), Double Buffer disabled
//   - Dynamic sTile calculation to process multiple rows at once
//   - baseRows/remainRows load-balanced multi-core partitioning
//   - Muls high-dimensional tiling + DataCopy UB->UB high-dimensional tiling
// ============================================================================

#pragma once

#include <cstdint>

// dtype flag: 0 = float (FP32), 1 = half (FP16)
constexpr int32_t DTYPE_FLOAT = 0;
constexpr int32_t DTYPE_HALF = 1;

// Single-buffering configuration (core v2 constraint: Double Buffer disabled)
constexpr uint32_t BUFFER_NUM = 1;

// Available UB capacity constant (bytes); TPipe available UB on DAV_2201 = TMP_UB_OFFSET = 184 KB
// (Total physical capacity TOTAL_UB_SIZE = 192 KB; the trailing 8 KB is reserved for KFC communication messages)
constexpr int64_t UB_SIZE = 184 * 1024;

// Tiling data structure - runtime parameters passed to the kernel
// Reference: DESIGN.md §6
struct RopeOptimizedTilingData {
    int64_t B;              // Batch size
    int64_t S;              // Sequence length
    int64_t H;              // Head num
    int64_t D;              // Head dim (must be even)
    int64_t BH;             // B * H

    int32_t coreNum;        // Actual number of cores used
    int32_t baseRows;       // Base rows (processed per core)
    int32_t remainRows;     // Remainder rows (first remainRows cores process 1 extra row)
    int32_t blockNum;       // Actual number of blocks

    int32_t sTile;          // UB tiling size along S dimension (sTile rows processed per iteration)
    int32_t sLoop;          // Loop count along S dimension
    int32_t sTail;          // Tail size along S dimension

    int32_t dtype;          // 0 = FP32 (float), 1 = FP16 (half) — consistent with rope_naive
};
