#ifndef ATTENTION_CUSTOM_TILING_H
#define ATTENTION_CUSTOM_TILING_H
#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

struct AttentionCustomTilingData {
    uint32_t seqLen;                                          // Sequence length S
    uint32_t dim;                                             // Attention head dimension D
    float scale;                                              // Scaling factor 1/sqrt(D)
};

#endif // ATTENTION_CUSTOM_TILING_H
