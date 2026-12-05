# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# Standard operator projects cannot call target_compile_options directly on regular targets.
# Different CANN versions provide add_ops_compile_options or npu_op_kernel_options respectively;
# both branches pass only the official -sanitizer flag to the kernel compiler.
set(LAB05_KERNEL_COMPILE_OPTIONS)
if(LAB05_ENABLE_SANITIZER)
    if("${CMAKE_BUILD_TYPE}x" STREQUAL "Debugx")
        message(FATAL_ERROR "The official course path for standard operator msSanitizer must use Release: "
                            "verified on CANN 9.0.0 hardware that Debug (-g/-O0) causes memcheck false negatives.")
    endif()
    list(APPEND LAB05_KERNEL_COMPILE_OPTIONS -sanitizer)
    message(STATUS "LAB05_ENABLE_SANITIZER=ON: enabling kernel-side msSanitizer instrumentation")
else()
    message(STATUS "LAB05_ENABLE_SANITIZER=OFF: kernel-side msSanitizer instrumentation disabled")
endif()

if(LAB05_KERNEL_COMPILE_OPTIONS)
    if(COMMAND add_ops_compile_options)
        message(STATUS "Found add_ops_compile_options: applying ${LAB05_KERNEL_COMPILE_OPTIONS}")
        add_ops_compile_options(ALL OPTIONS ${LAB05_KERNEL_COMPILE_OPTIONS})
    elseif(COMMAND npu_op_kernel_options)
        message(STATUS "add_ops_compile_options not found, using npu_op_kernel_options: applying ${LAB05_KERNEL_COMPILE_OPTIONS}")
        npu_op_kernel_options(ascendc_kernels ALL OPTIONS ${LAB05_KERNEL_COMPILE_OPTIONS})
    elseif(LAB05_ENABLE_SANITIZER)
        message(FATAL_ERROR "LAB05_ENABLE_SANITIZER=ON, but the current ASC/CANN build system provides neither "
                            "add_ops_compile_options nor npu_op_kernel_options, so kernel-side msSanitizer "
                            "instrumentation cannot be completed; set LAB05_ENABLE_SANITIZER=OFF or "
                            "switch to a CANN toolchain providing the above helper functions; silent uninstrumented builds are prohibited.")
    else()
        message(STATUS "Current toolchain does not provide standard kernel option helpers; skipping optional Debug flags")
    endif()
endif()

# CANN 9 does not forward custom -D flags here to kernel preprocessing, so configure_file is used
# to generate source code for the selected fault mode in the build directory without modifying course source files.
set(LAB05_KERNEL_GEN_DIR "${CMAKE_BINARY_DIR}/lab05_generated_kernel")
file(MAKE_DIRECTORY "${LAB05_KERNEL_GEN_DIR}")
configure_file(add_custom_msanitizer.cpp.in
    "${LAB05_KERNEL_GEN_DIR}/add_custom_msanitizer.cpp" @ONLY)
configure_file(add_custom_msanitizer_tiling.h
    "${LAB05_KERNEL_GEN_DIR}/add_custom_msanitizer_tiling.h" COPYONLY)
message(STATUS "LAB05_OPERATOR_FAULT_MODE=${LAB05_OPERATOR_FAULT_MODE}: "
               "Kernel source generated from template into ${LAB05_KERNEL_GEN_DIR}")

# The kernel reads only the source code and tiling header generated in the previous step.
npu_op_kernel_sources(ascendc_kernels
    KERNEL_DIR ./
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${LAB05_KERNEL_GEN_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${package_name}
    LIBRARY
        ascendc_kernels
)
