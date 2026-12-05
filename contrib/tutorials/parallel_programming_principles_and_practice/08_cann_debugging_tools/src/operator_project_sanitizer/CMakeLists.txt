# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# Standard operator project version of the msSanitizer example.
# LAB05_OPERATOR_FAULT_MODE selects the fault; LAB05_ENABLE_SANITIZER controls kernel instrumentation.
# The fault mode is written to the build directory via configure_file, leaving the source tree unchanged.

cmake_minimum_required(VERSION 3.16.0)
project(operator_project_sanitizer)

# By default, generate operator artifacts for both 910B and A3 series (ascend910_93; Ascend910_9362 maps to this identifier);
# to build for a single platform only, override at configure time with -DASCEND_COMPUTE_UNIT=<unit>.
set(ASCEND_COMPUTE_UNIT "ascend910b;ascend910_93" CACHE STRING
    "Target compute unit list, defaulting to ascend910b and ascend910_93")
find_package(ASC REQUIRED)

# This example performs sanitizer checks under the Release build type.
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

set(package_name customize)

# Select one fault mode.
set(LAB05_OPERATOR_FAULT_MODE "baseline" CACHE STRING
    "Lab05 operator fault mode: baseline / memcheck / racecheck / initcheck / synccheck")
set_property(CACHE LAB05_OPERATOR_FAULT_MODE PROPERTY STRINGS
    baseline memcheck racecheck initcheck synccheck)
set(LAB05_ALLOWED_FAULT_MODES baseline memcheck racecheck initcheck synccheck)
if(NOT LAB05_OPERATOR_FAULT_MODE IN_LIST LAB05_ALLOWED_FAULT_MODES)
    message(FATAL_ERROR
        "LAB05_OPERATOR_FAULT_MODE must be one of baseline, memcheck, racecheck, initcheck, or synccheck, "
        "got '${LAB05_OPERATOR_FAULT_MODE}'")
endif()

# Convert the selected mode into 0/1 literals required by the template.
foreach(mode IN ITEMS MEMCHECK RACECHECK INITCHECK SYNCCHECK)
    string(TOLOWER "${mode}" mode_lower)
    if(LAB05_OPERATOR_FAULT_MODE STREQUAL "${mode_lower}")
        set(LAB05_FAULT_MODE_${mode}_LITERAL 1)
    else()
        set(LAB05_FAULT_MODE_${mode}_LITERAL 0)
    endif()
endforeach()
message(STATUS
    "LAB05 fault literals: memcheck=${LAB05_FAULT_MODE_MEMCHECK_LITERAL}, "
    "racecheck=${LAB05_FAULT_MODE_RACECHECK_LITERAL}, "
    "initcheck=${LAB05_FAULT_MODE_INITCHECK_LITERAL}, "
    "synccheck=${LAB05_FAULT_MODE_SYNCCHECK_LITERAL} "
    "(mode=${LAB05_OPERATOR_FAULT_MODE})")

# Control kernel-side msSanitizer instrumentation.
set(LAB05_ENABLE_SANITIZER "ON" CACHE BOOL
    "Lab05: whether to enable kernel-side msSanitizer instrumentation (-sanitizer), implemented by the two-tier compatibility branch in op_kernel/CMakeLists.txt")
if(LAB05_ENABLE_SANITIZER)
    message(STATUS "LAB05_ENABLE_SANITIZER=ON: msSanitizer instrumentation will be enabled in op_kernel/CMakeLists.txt")
else()
    message(STATUS "LAB05_ENABLE_SANITIZER=OFF: msSanitizer instrumentation disabled")
endif()

# Fault modes must be paired with instrumentation to avoid false negatives.
if(NOT LAB05_OPERATOR_FAULT_MODE STREQUAL "baseline" AND NOT LAB05_ENABLE_SANITIZER)
    message(FATAL_ERROR
        "LAB05_OPERATOR_FAULT_MODE=${LAB05_OPERATOR_FAULT_MODE} must be paired with "
        "LAB05_ENABLE_SANITIZER=ON: running without instrumentation causes false negatives; rejected at configure time.")
endif()

message(STATUS "LAB05_OPERATOR_FAULT_MODE=${LAB05_OPERATOR_FAULT_MODE}")
message(STATUS "LAB05_ENABLE_SANITIZER=${LAB05_ENABLE_SANITIZER}")
message(STATUS "CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}")

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
