/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT
 * LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the program repository for details regarding the License.
 */

#ifndef MOE_ROUTER_FUSED_TILING_H
#define MOE_ROUTER_FUSED_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

// Tiling data for moe_router_fused (populated by host-side TilingFunc, consumed on the kernel side)
//
// Design follows attention_custom in sibling Chapter 08 (08_engineering_deployment_and_perf_analysis):
// pure scalar tiling fields without embedding any high-level library tiling structs (no TCubeTiling / TopkTiling);
// the host side performs no MultiCoreMatmulTiling / TopKTilingFunc computation, and the kernel uses no workspace.
struct MoeRouterFusedTilingData {
    uint32_t N;            // Number of tokens (output row count)
    uint32_t D;            // Hidden dimension (x column count / w_gate row count)
    uint32_t E;            // Second dimension of w_gate (including padding columns, <= 32, determines GM row stride)
    uint32_t realE;        // Actual number of experts (<= E; columns in [realE, E) are excluded from softmax/topk)
    uint32_t K;            // top-K
    uint32_t blockDim;     // Number of cores participating in computation (partitioned into contiguous blocks by token rows)
    uint32_t rowsPerCore;  // Rows per core (aligned to 64B cache line boundaries; tail core handles remaining rows)
};
#endif  // MOE_ROUTER_FUSED_TILING_H
