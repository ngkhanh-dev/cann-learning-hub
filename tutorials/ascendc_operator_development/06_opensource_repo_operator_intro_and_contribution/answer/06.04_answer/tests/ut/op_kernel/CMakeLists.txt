
if (UT_TEST_ALL OR OP_KERNEL_UT)
    # Add files that tiling depends on to CMakeLists.txt
    # set(elewise_common_tiling_files
    #         ${CANN_ROOT}/ops/built-in/op_tiling/runtime/elewise_tiling.cc
    #         )
    # Path to the operator's own tiling source file
    set(add_custom_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/add_custom_tiling.cpp
        )
    # Use AddOpTestCase
    # param1: Operator name, following the kernel naming convention
    # param2: SoC version; separate multiple versions with semicolons, e.g., "ascend910_95;ascend910b"
    # param3: Custom compiler options, typically specifying a representative data type combination for testing; pass an empty string if none is needed, e.g., "-DDTYPE_X=float", or separate multiple options with spaces, e.g., "-DDTYPE_X=float -DDTYPE_Y=float"
    # param4: All tiling source files that this operator depends on
    AddOpTestCase(add_custom "ascend910b" "-DDTYPE_X1=float -DDTYPE_X2=float -DDTYPE_Y=float" "${add_custom_tiling_files}")
endif()
