#pragma once

#ifndef ${OPERATOR_NAME_UPPER}_TILING_H
#define ${OPERATOR_NAME_UPPER}_TILING_H

#include <cstdint>

// Define constants as needed
constexpr uint32_t MAX_DIM = 8;
constexpr uint32_t ALIGN_NUM = 8;

struct ${OPERATOR_CLASS}TilingData {
    // Core parameters
    uint32_t blockNum;              // Number of cores used
    uint32_t totalElements;         // Total number of output elements
    uint32_t inputTotalElements;    // Total number of input elements (for boundary checks)
    
    // Tiling parameters
    uint32_t numPerCore;            // Number of elements processed per core
    uint32_t tailNumLastCore;       // Number of tail elements on the last core
    
    // TODO: Add other required parameters
    // e.g., shape, stride, attribute parameters, etc.
};

#endif
