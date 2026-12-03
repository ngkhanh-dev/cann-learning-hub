cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(static_tensor_vector LANGUAGES ASC CXX)

# Compiles Add by default; exercises and solutions specify -DKERNEL_SOURCE=/absolute/path/sub_static.asc.
set(KERNEL_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/add_static.asc" CACHE FILEPATH "Kernel source")
add_executable(demo "${KERNEL_SOURCE}")
target_compile_options(demo PRIVATE $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>)
