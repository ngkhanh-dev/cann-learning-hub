/**
 * Ascend C Operator Tiling Data Structure Template
 * 
 * Usage:
 * 1. Replace "Op" with the actual operator name
 * 2. Add the required tiling parameters
 */

#ifndef OP_TILING_H
#define OP_TILING_H
#include <cstdint>

struct OpTilingData {
    // Basic parameters
    uint32_t totalLength;    // Total number of elements
    uint32_t blockDim;       // Number of cores used
    int32_t dtype;           // Data type (used for template selection in the kernel)
    
    // TODO: Add operator-specific parameters
    // uint32_t axisLength;
    // uint32_t axisStride;
    // uint32_t outerLength;
    // uint32_t innerLength;
    // int32_t axis;
    
    // Attribute parameters (passed from Host to Kernel)
    // int32_t exclusive;
    // int32_t reverse;
};

#endif
