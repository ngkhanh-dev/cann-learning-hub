# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------------------------------------

# Automatically discover and add all operator directories
# Each operator directory registers itself into the global list by calling register_direct_launch_op() in its own CMakeLists.txt

# Collect all subdirectories
file(GLOB SUB_DIRS LIST_DIRECTORIES true ${CMAKE_CURRENT_SOURCE_DIR}/*)

foreach(SUB_DIR ${SUB_DIRS})
    if(IS_DIRECTORY ${SUB_DIR})
        get_filename_component(DIR_NAME ${SUB_DIR} NAME)
        message(STATUS "Adding op directory: ${DIR_NAME}")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()