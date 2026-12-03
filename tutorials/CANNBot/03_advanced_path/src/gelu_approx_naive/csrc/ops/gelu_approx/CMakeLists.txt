# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------------------------------------

# Self-registration for the gelu_approx operator

# Kernel source files (compiled with bisheng)
set(XLOG1PY_KERNEL_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/gelu_approx_kernel.cpp
)

# Plugin source files (compiled with g++)
set(XLOG1PY_PLUGIN_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/op_plugin/gelu_approx_plugin.cpp
)

# Register to the global list
register_direct_launch_op(
    "${XLOG1PY_KERNEL_SRCS}"
    op_kernel
    "${XLOG1PY_PLUGIN_SRCS}"
    op_kernel
)
