/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT
 * LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the program repository for details regarding the License.
 */

#include <algorithm>
#include <cstdio>
#include "../op_kernel/moe_router_fused_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace optiling {

// Integer greatest common divisor (custom implementation because the host library compilation standard lacks std::gcd)
static inline uint32_t GcdU32(uint32_t a, uint32_t b)
{
    while (b != 0) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// TilingFunc: pure scalar tiling (following the simplified style of Chapter 08 attention_custom)
// Does not use MultiCoreMatmulTiling / TopKTilingFunc, and allocates no workspace.
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    MoeRouterFusedTilingData *tiling = context->GetTilingData<MoeRouterFusedTilingData>();

    // Input shapes: x [N, D], w_gate [D, E] (E is the column count including padding)
    const gert::StorageShape *xShape = context->GetInputShape(0);
    const gert::StorageShape *wShape = context->GetInputShape(1);
    int32_t N = static_cast<int32_t>(xShape->GetStorageShape().GetDim(0));
    int32_t D = static_cast<int32_t>(xShape->GetStorageShape().GetDim(1));
    int32_t E = static_cast<int32_t>(wShape->GetStorageShape().GetDim(1));
    // Attributes: k (index 0), e (index 1, actual number of experts; -1 means e=E)
    const int64_t *kAttr = context->GetAttrs()->GetInt(0);
    int32_t K = (kAttr != nullptr) ? static_cast<int32_t>(*kAttr) : 2;
    const int64_t *eAttr = context->GetAttrs()->GetInt(1);
    int32_t realE = (eAttr != nullptr && *eAttr > 0) ? static_cast<int32_t>(*eAttr) : E;

    // Validity check (pure scalar implementation, no alignment requirement)
    // - E <= 32: upper bound of the scalar scores/topk arrays inside the kernel (kMaxE)
    // - realE <= E: [realE, E) are padding columns excluded from softmax/topk
    if (N < 1 || D < 1 || E < 1 || E > 32 || realE < 1 || realE > E || K < 1 || K > realE) {
        fprintf(stderr, "[tiling] validation failed N=%d D=%d E=%d realE=%d K=%d\n", N, D, E, realE, K);
        return ge::GRAPH_FAILED;
    }

    // Multi-core execution: partitioned into contiguous blocks along token rows.
    // Constraint source (measured on Ascend 910B): scalar GM writes go through the L2 cache (line = 64B);
    // concurrent multi-core writes to the same cache line non-deterministically lose partial writes.
    // Therefore, block boundaries must fall on 64B-aligned output addresses:
    // output bytes per row = K*4 (idx) and K*2 (wt); taking R_align = 64/gcd(2K, 64) rows ensures that
    // the wt/idx byte size of any interval that is an integer multiple of R_align rows is a multiple of 64B.
    // Falls back to single-core execution when N < R_align (serial single-core, equivalent in correctness to blockDim=1 PASS).
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = ascendcPlatform.GetCoreNum();
    }
    const uint32_t rAlign = 64 / GcdU32(2u * static_cast<uint32_t>(K), 64u);
    uint32_t blockDim;
    uint32_t rowsPerCore;
    if (static_cast<uint32_t>(N) < rAlign) {
        blockDim = 1;
        rowsPerCore = static_cast<uint32_t>(N);
    } else {
        blockDim = std::min(coreNum, static_cast<uint32_t>(N) / rAlign);
        // Round up to a multiple of rAlign and recompute blockDim so the row-count difference between any two cores is < rAlign,
        // avoiding tail-core load imbalance caused by assigning full chunks to the first (blockDim - 1) cores and the remainder to the tail core
        // (measured at N=1024/E=32: the tail core took 3.7x rows and dictated the total latency)
        rowsPerCore = rAlign * ((static_cast<uint32_t>(N) + blockDim * rAlign - 1) / (blockDim * rAlign));
        blockDim = (static_cast<uint32_t>(N) + rowsPerCore - 1) / rowsPerCore;
    }

    tiling->N = static_cast<uint32_t>(N);
    tiling->D = static_cast<uint32_t>(D);
    tiling->E = static_cast<uint32_t>(E);
    tiling->realE = static_cast<uint32_t>(realE);
    tiling->K = static_cast<uint32_t>(K);
    tiling->blockDim = blockDim;
    tiling->rowsPerCore = rowsPerCore;

    context->SetBlockDim(blockDim);

    // workspace: all intermediate results remain in UB; no workspace is allocated (declaring a LibApi workspace
    // marks the operator as dependent on the matmul library and triggers MIX compilation mode)
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    fprintf(stderr, "[tiling] moe_router_fused N=%d D=%d E=%d realE=%d K=%d blockDim=%u rowsPerCore=%u\n", N, D, E,
            realE, K, blockDim, rowsPerCore);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    int32_t N = static_cast<int32_t>(xShape->GetDim(0));
    const int64_t *kAttr = context->GetAttrs()->GetInt(0);
    int32_t K = (kAttr != nullptr) ? static_cast<int32_t>(*kAttr) : 2;
    gert::Shape *outIdxShape = context->GetOutputShape(0);
    outIdxShape->SetDimNum(2);
    outIdxShape->SetDim(0, N);
    outIdxShape->SetDim(1, K);
    gert::Shape *outWtShape = context->GetOutputShape(1);
    outWtShape->SetDimNum(2);
    outWtShape->SetDim(0, N);
    outWtShape->SetDim(1, K);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    // topk_idx: INT32; topk_weights: matches the input dtype (FP16)
    context->SetOutputDataType(0, ge::DT_INT32);
    context->SetOutputDataType(1, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class MoeRouterFused : public OpDef {
public:
    explicit MoeRouterFused(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("w_gate")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("topk_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("topk_weights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("k").Int(2).Comment("top-K value");
        this->Attr("e").Int(-1).Comment("real expert count (<= w_gate second dim); -1 means equal to E");

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(MoeRouterFused);
}  // namespace ops
