/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You should refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A
 * PARTICULAR PURPOSE. See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gelu_approx_plugin.cpp
 * \brief gelu_approx API layer - torch.library registration (compiled with g++)
 *
 * Interface contract (requirements analysis doc R3/R4):
 *   schema: gelu_approx(Tensor x) -> Tensor
 *   namespace: op_gelu_approx (torch.ops.op_gelu_approx.gelu_approx(x, y))
 *   validation: matching shapes, both fp32, row-major contiguous; raises RuntimeError on
 *   shape mismatch or non-fp32 (message includes shape/dtype for diagnosis, L2-1~L2-4 contract);
 *   empty tensor returns directly (numel=0 does not launch, L2-5~L2-7 contract).
 *   The kernel does not handle broadcasting or non-contiguous inputs
 *   (R4: shape mismatch / non-contiguous tensors are materialized by the caller on the host side).
 */

#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#include "../op_kernel/gelu_approx_launch.h"

namespace op_gelu_approx {

// Schema registration (aligned with requirements analysis doc R3 interface contract)
TORCH_LIBRARY_FRAGMENT(op_gelu_approx, m)
{
    m.def("gelu_approx(Tensor x) -> Tensor");
}

// Input validation + output shape/dtype inference (shared by Meta and NPU implementations)
torch::Tensor gelu_approx_meta(const torch::Tensor &x)
{
    TORCH_CHECK(x.scalar_type() == torch::kFloat32,
        "gelu_approx: input must be float32 dtype, got ", x.scalar_type());
    TORCH_CHECK(x.is_contiguous(),
        "gelu_approx: input must be contiguous (row-major)");
    return torch::empty_like(x);
}

TORCH_LIBRARY_IMPL(op_gelu_approx, Meta, m)
{
    m.impl("gelu_approx", gelu_approx_meta);
}

// NPU implementation (computes tiling + launches kernel)
torch::Tensor gelu_approx_npu(const torch::Tensor &x)
{
    const c10::OptionalDeviceGuard guard(x.device());
    auto z = gelu_approx_meta(x);
    int64_t totalLength = x.numel();
    if (totalLength == 0) {
        return z;  // Empty tensor: return directly without launching kernel (R4)
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    int64_t numBlocks, blockLength, tileElems;
    std::tie(numBlocks, blockLength, tileElems) = calc_gelu_approx_tiling_params(totalLength);
    auto x_ptr = (GM_ADDR)x.data_ptr();
    auto z_ptr = (GM_ADDR)z.data_ptr();

    auto acl_call = [=]() -> int {
        if (x.scalar_type() == torch::kFloat32) {
            launch_gelu_approx_kernel_float(x_ptr, z_ptr, totalLength, numBlocks, blockLength,
                                        static_cast<uint32_t>(tileElems), stream);
        }
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("Xlog1py", acl_call);
    return z;
}

TORCH_LIBRARY_IMPL(op_gelu_approx, PrivateUse1, m)
{
    m.impl("gelu_approx", gelu_approx_npu);
}

}  // namespace op_gelu_approx
