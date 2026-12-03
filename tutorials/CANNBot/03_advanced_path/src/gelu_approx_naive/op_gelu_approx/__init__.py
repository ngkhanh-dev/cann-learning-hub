# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A
# PARTICULAR PURPOSE. See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Python package for the direct-launch gelu_approx operator.

Build and install:
    bash operators/gelu_approx/build.sh --install

Usage:
    import op_gelu_approx
    z = op_gelu_approx.gelu_approx(x, y)              # or
    z = torch.ops.op_gelu_approx.gelu_approx(x, y)    # x/y are same-shape contiguous NPU fp32 tensors
"""

import torch

try:
    from . import _C
except ImportError as e:
    raise ImportError(
        "Cannot import _C. Please make sure the `op_gelu_approx` package is properly installed "
        "(bash operators/gelu_approx/build.sh --install)."
    ) from e


def gelu_approx(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Element-wise z = isnan(y) ? y : (x == 0 ? +0 : x * log1p(y)).

    Fixed rule precedence: Rule 1 (first) x == 0 (including ±0) ⟹ z = +0;
    Rule 2 (second, overrides Rule 1) y is NaN ⟹ z = y. Supports only same-shape contiguous fp32 inputs.
    """
    return torch.ops.op_gelu_approx.gelu_approx(x, y)
