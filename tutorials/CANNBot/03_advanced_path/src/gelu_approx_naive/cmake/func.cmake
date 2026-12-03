# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------

# Direct launch operator registration macro
# Operator directories register themselves into the global lists via register_direct_launch_op()
# NOTE: Bisheng compile flags (--npu-arch, -xasc) are set centrally in the
# top-level CMakeLists.txt via KERNEL_COMPILE_FLAGS, derived from NPU_ARCH.

# Global variable definitions
set(ALL_KERNEL_SRCS "" CACHE INTERNAL "All kernel source files")
set(ALL_KERNEL_INCLUDE_DIRS "" CACHE INTERNAL "All kernel include directories")
set(ALL_PLUGIN_SRCS "" CACHE INTERNAL "All plugin source files")
set(ALL_PLUGIN_INCLUDE_DIRS "" CACHE INTERNAL "All plugin include directories")

# Register a Direct Launch operator
# Parameters:
#   KERNEL_SRCS: List of kernel source files (compiled with bisheng)
#   KERNEL_INCLUDE_DIR: Include directory required by the kernel
#   PLUGIN_SRCS: List of plugin source files (compiled with g++)
#   PLUGIN_INCLUDE_DIR: Include directory required by the plugin
macro(register_direct_launch_op KERNEL_SRCS KERNEL_INCLUDE_DIR PLUGIN_SRCS PLUGIN_INCLUDE_DIR)
    get_filename_component(OP_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)
    message(STATUS "Registering direct launch op: ${OP_NAME}")

    # Append kernel source files to the global list
    set(_TEMP_KERNEL ${ALL_KERNEL_SRCS})
    list(APPEND _TEMP_KERNEL ${KERNEL_SRCS})
    set(ALL_KERNEL_SRCS ${_TEMP_KERNEL} CACHE INTERNAL "All kernel source files")

    # Append kernel include directory
    set(_TEMP_KERNEL_INC ${ALL_KERNEL_INCLUDE_DIRS})
    list(APPEND _TEMP_KERNEL_INC ${CMAKE_CURRENT_SOURCE_DIR}/${KERNEL_INCLUDE_DIR})
    set(ALL_KERNEL_INCLUDE_DIRS ${_TEMP_KERNEL_INC} CACHE INTERNAL "All kernel include directories")

    # Append plugin source files to the global list
    set(_TEMP_PLUGIN ${ALL_PLUGIN_SRCS})
    list(APPEND _TEMP_PLUGIN ${PLUGIN_SRCS})
    set(ALL_PLUGIN_SRCS ${_TEMP_PLUGIN} CACHE INTERNAL "All plugin source files")

    # Append plugin include directory
    set(_TEMP_PLUGIN_INC ${ALL_PLUGIN_INCLUDE_DIRS})
    list(APPEND _TEMP_PLUGIN_INC ${CMAKE_CURRENT_SOURCE_DIR}/${PLUGIN_INCLUDE_DIR})
    set(ALL_PLUGIN_INCLUDE_DIRS ${_TEMP_PLUGIN_INC} CACHE INTERNAL "All plugin include directories")

    message(STATUS "Registered ${OP_NAME}: kernel=${KERNEL_SRCS}, plugin=${PLUGIN_SRCS}")
endmacro()