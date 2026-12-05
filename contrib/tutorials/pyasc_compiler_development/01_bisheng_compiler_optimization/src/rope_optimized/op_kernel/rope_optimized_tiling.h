// ============================================================================
// Tiling Constants and Struct - Shared Between Kernel and Host
// ============================================================================
// This file uses pure C/C++ syntax only, without ASC keywords such as __aicore__ or __gm__
//
// rope_optimized is the partially optimized RoPE version (v2):
//   - Single buffering (bufferNum=1); double buffering disabled
//   - Dynamic sTile calculation to process multiple rows per tile
//   - baseRows/remainRows load-balanced multi-core tiling
//   - High-dimensional tiled Muls + high-dimensional tiled UB-to-UB DataCopy
// ============================================================================

#pragma once

#include <cstdint>

// dtype identifier: 0 = float (FP32), 1 = half (FP16)
constexpr int32_t DTYPE_FLOAT = 0;
constexpr int32_t DTYPE_HALF = 1;

// Single-buffering configuration (core v2 constraint: no double buffering)
constexpr uint32_t BUFFER_NUM = 1;

// Usable UB capacity constant (bytes); TPipe usable UB on DAV_2201 = TMP_UB_OFFSET = 184 KB
// (Total physical capacity TOTAL_UB_SIZE = 192 KB, with the trailing 8 KB reserved for KFC communication messages)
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
    int32_t baseRows;       // Base number of rows (processed per core)
    int32_t remainRows;     // Remainder rows (first remainRows cores process 1 extra row)
    int32_t blockNum;       // Actual block count

    int32_t sTile;          // UB tile size along the S dimension (process sTile rows per tile)
    int32_t sLoop;          // Loop count along the S dimension
    int32_t sTail;          // Tail size along the S dimension

    int32_t dtype;          // 0 = FP32 (float), 1 = FP16 (half) — consistent with rope_naive
};
