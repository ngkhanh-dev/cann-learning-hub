// Header file for the tiling struct definition
#pragma once

#include <cstdint>

struct AsStridedTilingData {
    uint32_t totalOutputElements;   // Total number of output elements = product(size)
    uint32_t tileSize;              // Number of elements processed per tile
    uint32_t inputTotalElements;    // Total number of input elements
    uint32_t ndim;                  // Number of dimensions (1-4)
    uint32_t size[4];               // Output size along each dimension
    int32_t stride[4];              // Output stride along each dimension (may be negative)
    int32_t storageOffset;          // Storage offset
    uint32_t dimStride[4];          // Cumulative stride per dimension (used when precomputing offsets on the Host)
    uint32_t pathFlag;              // 0=PathA, 1=PathB
    uint32_t blockDim;              // Number of cores used
    uint32_t offsetTableInTiling;   // 1=offset table appended to tiling data, 0=computed on-the-fly in the kernel
};
