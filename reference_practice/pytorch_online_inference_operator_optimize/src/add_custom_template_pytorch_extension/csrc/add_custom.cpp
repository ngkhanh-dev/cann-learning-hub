/**
 * @file add_custom.cpp
 *
 * Copyright (C) 2024-2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include <torch/library.h>
#include "pytorch_npu_helper.hpp"
#include "function.h"
using variable_list = std::vector<at::Tensor>;

// Register the forward implementation for NPU devices.
at::Tensor add_custom_impl_npu(const at::Tensor& self, const at::Tensor& other) {
    // Allocate the output tensor.
    at::Tensor result = at::empty_like(self);

    // Compute the result through the aclnn API.
    EXEC_NPU_CMD(aclnnAddCustomTemplate, self, other, result);
    return result;
}


// Register the forward and backward implementations for NPU devices.
// The NPU dispatch key is PrivateUse1 in PyTorch 2.1 and later. Use XLA for earlier versions.
TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("add_custom", &add_custom_impl_npu);
}


