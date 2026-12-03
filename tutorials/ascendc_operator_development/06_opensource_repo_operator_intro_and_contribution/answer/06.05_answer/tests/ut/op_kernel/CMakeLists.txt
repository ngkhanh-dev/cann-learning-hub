# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if (UT_TEST_ALL OR OP_KERNEL_UT)
    # Add tiling dependency files to CMakeLists.txt
    # set(elewise_common_tiling_files
    #         ${CANN_ROOT}/ops/built-in/op_tiling/runtime/elewise_tiling.cc
    #         )
    # Path to the operator's own tiling source file
    set(sigmoid_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/sigmoid_tiling.cpp
        )
    # Register test case using AddOpTestCase
    # param1: operator name, following the kernel naming convention
    # param2: SoC version(s), semicolon-separated if multiple, e.g., "ascend950PR_99;AscendB1"
    # param3: custom compile options, typically specifying a representative data type combination for testing; pass an empty string if not needed, e.g., "-DDTYPE_X=float" (space-separated for multiple options, e.g., "-DDTYPE_X=float -DDTYPE_Y=float")
    # param4: all tiling source files that this operator depends on
    AddOpTestCase(sigmoid "ascend910b" "" "${sigmoid_tiling_files}")
endif()