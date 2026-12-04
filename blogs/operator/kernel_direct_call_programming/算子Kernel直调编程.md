# Calling Ascend C Operator Kernels Directly

## 1 Basic knowledge preparation

The content of this paper is derived from the Ascend C operator development, and readers who are not yet aware of the operator development can learn through the following resources:

[Ascend C operator Development Document Manual](https://www.hiascend.com/document/redirect/CannCommunityOpdevAscendC)

[Ascend C operator Development Series](https://gitcode.com/cann/cann-learning-hub/tree/master/tutorials/ascendc_operator_development)

## 2 Background

Kernel has the advantage of having a light code quantization, developing visual ease, further improving and optimizing Kernel ' s direct tone during the full open source of CANN, adding an Ascend C mix programming and an AscendOps template programming to make deployment and development of operator less difficult.

## 3 Ascend C mixed programming and AscendOps template programming overview

### 3.1 Ascend C Ismography

Ascend C isomer mix programming mode supports the integration of the Ascend C code of the device end (Device) with the C++ code of the host (Host) in the same code file. Host side by`<<<>>>`Internal approval caller direct call kernel, and can be done by compiling commands from the command line or by a simple CMake code operator Edits calls.

Open the box (Out-of-the-Box): can be used manually by installing the CANN package and configure the environment variables.

Easy programming (Developer-Friendly): The number of code files is low and the logic is clear.

Deployment Easy (Deployment-Convenently): operator compiled deployment by one line command or CMake code with the remaining 20 line.

### 3.2 AscendOps Template

Ascend C isomer mix programming provides a simple and easy way to develop C++ operator calls, using either Python or PyTorch frames to call operator. The AscendOps template can be used to program. AssendOps is a lightweight, high-performance operator development engineering template that combines PyTorch, PyBind11 and Ascend CANN, providing a complete tool chain from operator to Python.

Open box is used (Out-of-the-Box): Preset the full Ascend NPU operator development environment configuration, so that the clone can be developed.

🧩 Minimalist Design: The code structure is clear and is focused on the core operator development process.

One-key deployment (One-Click Development): Integration of setuptools construction systems to support the compilation and installation of one key.

🔌 PyTorch Integration: A seamlessly integrated PyTorch volume operation to support automatic fractions and a unified GPU/NPU interface.

## 4 Environment preparedness

**1.Install Python Dependence (request Python > = 3.8 version)**

```
pip install 'numpy>=1.19.2,<=1.24.0' pyyaml build decorator scipy
attrs psutil expecttest
```

**2.Install community version CANN toolkit**

Downloads match according to physical environment`Ascend-cann-toolkit_${cann_version}_linux-${arch}.run`packages, download links as

x86_64 packs:

https://ascend-cann.obs.cn-north-4.myhuaweicloud.com/CANN/2025091701_newest/Ascend-cann-toolkit_8.3.RC1_linux-x86_64_tmp.run

Aarch64 packs:

https://ascend-cann.obs.cn-north-4.myhuaweicloud.com/CANN/2025091701_newest/Ascend-cann-toolkit_8.3.RC1_linux-aarch64_temp.run

The installation order is as follows:

```
# Ensure that installation packages have executable privileges
chmod +x Ascend-cann-toolkit_${cann_version}_linux-${arch}.run
# Install Command
./Ascend-cann-toolkit_${cann_version}_linux-${arch}.run --full --force --install-path=${install_path}
```

**3.Configure Environment Variables**

Select the command to match the configuration environment variables according to how the CANN package is installed in the current environment.

Installed by:

https://hiascend.com/document/redirect/CannCommunityInstSoftware

Default path, root users install CANN packages

```
export ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest
```

Default path, non-root users install CANN packages

```
export ASCEND_INSTALL_PATH=$HOME/Ascend/ascend-toolkit/latest
```

Specify Path`install_path`, install the CANN package

```
export ASCEND_INSTALL_PATH=${install_path}/ascend-toolkit/latest
```

Configures the installation path and executes the following command for uniform configuration environment variables.

```
# Configure CanN environment variables
source ${ASCEND_INSTALL_PATH}/../set_env.sh
source ${ASCEND_INSTALL_PATH}/bin/setenv.bash
# Add Ascend CCMake Module Search Path to Environment Variable
export CMAKE_PREFIX_PATH=${ASCEND_INSTALL_PATH}/compiler/tikcpp/ascendc_kernel_cmake:$CMAKE_PREFIX_PATH
```

**4. Install`torch`and`torch_npu`Package (AscendOps dependent, AscendC mix programming not installed) (request PyTorch > = 2.1.0 version)**

Downloads match according to physical environment`torch`Pack and install:`torch-${torch_version}+cpu-${python_version}-linux_${arch}.whl`, download links to:

http://download.pytorch.org/whl/torch

The installation order is as follows:

```
pip install torch-${torch_version}+cpu-${python_version}-linux_${arch}.whl
```

Installation corresponding to physical environment`torch-npu`Package:`torch_npu-${torch_version}-${python_version}-linux_${arch}.whl`.

It can be used directly.`pip`Command download installation. Please refer to version matching:

https://gitcode.com/Ascend/pytorch/blob/master/README.zh.md

The order is as follows:

```
pip install torch_npu
```

## 5 Ascend C mixed programming details

### 5.1 Preparation Notes

Ascend C isomer mix programming provides two ways to compile command lines and CMake. User on`.asc`Or...`.cpp`The completion of the Kernel implementation on the Devece side and the Host side call code will allow for the compilation and call in both ways.

#### Command Line compiles

**Compile`.asc`Code**

```
bisheng main.asc --npu-arch=dav-2201 -o main # Compile Code
```

**Compile`.cpp`Code**

```
bisheng -xasc main.cpp --npu-arch=dav-2201 -o main # Compile Code
```

`--npu-arch`For the npu architecture type, the current support is a dav-2201 structure, often compiled command such as`-c`、`-shared`、`-I`、`-L`、`-l`、`-D`option is used in the same way as clang.

#### CMake compiled

By`matmul_leakyrelu`Example:

```
# When compiling the module as a cpp file, the code file is configured as an ASC code
# set_source_files_properties(
#     matmul_leakyrelu.cpp PROPERTIES LANGUAGE ASC
# )
# add_executable(demo
#     matmul_leakyrelu.cpp
# )
# Library that requires links
target_link_libraries(demo PRIVATE
    tiling_api  # The Tiling function related library requires a link when using a high API related Tiling interface.
    register    # Tiling registers the relevant library and requires a link when using the high API-related Tiling interface.
    platform    # A hardware platform information library, which requires links to the information interface of the relevant hardware platform using PlatformAscendC.
    m           # Math Standard Library
)
# Add compile options
target_compile_options(demo PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201> # Configure Chip Type
)
```

### 5.2 Ismography Real Combat Demo - Add operator

Introduction to model operatorAdd development and call

#### 5.2.1 Development Process

**1.New Code File**

New ASC language code file under any directory`add_custom.asc`.

**2.Write operator to achieve and call logic**

Synchronising folder

```
// Standard library file on which this demo host is based
#include <cstdint>
...
// acl Answering oral documents
#include "acl/acl.h"
// Ascend C Answering Oral Documents
#include "kernel_operator.h"
```

operator Kernel is realized. kernel requires the Kernel type to be specified and the Kernel type to be supported can be consulted:

https://www.hiascend.com/document/detail/zh/canncommercial/82RC1/API/ascendcopapi/atlasascendc_api_07_0218.html

```
// kernel
__global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, AddCustomTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); // Specifies the Kernel type for operator. This setting is for starting Vector cores only
    KernelAdd op;
    op.Init(x, y, z, tiling.totalLength, tiling.tileNum);
    op.Process();
}
```

operator call realized. Host code passed.`<<<>>>`Internal approval caller calls directly to kernel.

```
std::vector<float> kernel_add(std::vector<float> &x,
std::vector<float> &y)
{
    ...
    // operator kernel call
    add_custom<<<blockDim, nullptr, stream>>>(xDevice, yDevice, zDevice, tiling);
    ...
    return z;
}
```

Detailed code for reference`samples`Example:

https://gitee.com/ascend/samples/blob/master/operator/ascendc/0_introduction/25_simple_add/add_custom.asc

**3.Compile and execute codes**

```
bisheng add_custom.asc --npu-arch=dav-2201 -o demo # Compile Code
./demo # Implementation
```

**4.Run Results**

```
Output: 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5
3.5 3.5 3.5 ...
Golden: 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5 3.5
3.5 3.5 3.5 3.5 3.5 3.5 ...
[Success] Case accuracy is verification passed.
```

#### 5.2.2 Code Vigilance

```
__global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y,
GM_ADDR z, AddCustomTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KernelAdd op;
    // Print tiling structure variables
    AscendC::printf("totalLength: %u, tileNum: %u\n", tiling.totalLength, tiling.tileNum);
    op.Init(x, y, z, tiling.totalLength, tiling.tileNum);
    op.Process();
}
```

The results are as follows:

![kernel_direct_call_execution_result](images/kernel_direct_call_execution_result.jpg)

## 6 AssendOps template programming details

The use of the AscendOps template is demonstrated by the PyTorch call-in-the-ground use of the AssendOps template through the IsFinite operator development.

Tips: IsFinite operator developed and submitted to`ops-math`As a demonstration example, the following is a demonstration of how a new operator is developed from zero on the basis of a template, based on the status of operator that has not been submitted.

### 6.1 operator Code Development

**1.Download the operator template item and enter the corresponding directory**

```
git clone https://gitcode.com/cann/ops-math.git
cd examples/fast_kernel_launch_example/
```

**2.Writing operator call files**

Yes. `ascend_ops/csrc/` Add a new operator directory under the directory `isfinite`Yes. `isfinite` Add new operator call file under directory `isfinite_torch.cpp`, achieves three functions and one registered.

Synchronising folder

```
// All operators developed based on the AscendOps template are to include the following files
#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/DeviceUtils.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "tiling/platform/platform_ascendc.h"
// The operator realization code is implemented using the isfinite in the math warehouse
#include "math/is_finite/op_kernel/is_finite.h"
#include "math/is_finite/op_host/is_finite_tiling_common.h"
```

operator Kernel Implementation

```
template <typename T>
__global__ __aicore__ void isfinite_kernel(
    __gm__ uint8_t* x, __gm__ uint8_t* y, const IsFiniteTilingData tilingData)
{
    if constexpr (std::is_same_v<T, c10::Half>) {
        // I've called the imath warehouse's already realized Isfinite Kernel to achieve logic.
        IsFiniteKernelImpl<IS_FINITE_TPL_FP16, IS_FINITE_TPL_BOOL>(x, y, &tilingData);
        return;
    }
    if constexpr (std::is_same_v<T, c10::BFloat16>) {
        // I've called the imath warehouse's already realized Isfinite Kernel to achieve logic.
        IsFiniteKernelImpl<IS_FINITE_TPL_BF16, IS_FINITE_TPL_BOOL>(x, y, &tilingData);
        return;
    }
    if constexpr (std::is_same_v<T, float>) {
        // I've called the imath warehouse's already realized Isfinite Kernel to achieve logic.
        IsFiniteKernelImpl<IS_FINITE_TPL_FP32, IS_FINITE_TPL_BOOL>(x, y, &tilingData);
        return;
    }
}
```

operator entrance API implemented. Enter Torch Tensor data to execute operator and then output Torch Tensor

```
template <typename T>
void isfinite_api(aclrtStream stream, const at::Tensor& x, const at::Tensor& y)
{
    int64_t num_element = x.numel();
    IsFiniteTilingData tilingData;
    // I've called the imath warehouse's already realized Isfinite tiling to achieve logic
    IsFiniteTiling::IsFiniteCommonTiling<at::Tensor>(x, tilingData);
    uint32_t blockDim = tilingData.needCoreNum;
    auto x_ptr = x.data_ptr<T>();
    auto y_ptr = y.data_ptr<bool>();
    // Kernel function realized last step
    isfinite_kernel<T><<<blockDim, nullptr, stream>>>((__gm__ uint8_t*)x_ptr, (__gm__ uint8_t*)y_ptr, tilingData);
}
// operator does not support the double type, so defining this function as dropping an anomaly when entering the double type
template <>
void isfinite_api<double>(aclrtStream stream, const at::Tensor& x, const at::Tensor& y)
{
    throw std::runtime_error("double is not supported on aicore!");
}
```

operator wrapper interface to register custom interfaces with PyTorch

```
torch::Tensor isfinite_npu(torch::Tensor x)
{
    TORCH_CHECK(torch_npu::utils::is_npu(x), "Input tensor must be on NPU device");
    TORCH_CHECK(x.scalar_type() != at::kDouble, "Double type is not supported by isfinite_npu");
    at::Tensor y = at::empty_like(x, at::dtype(at::kBool));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto acl_call = [=]() -> int {
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::kHalf, at::kBFloat16, x.scalar_type(), "isfinite_npu", [&] { isfinite_api<scalar_t>(stream, x, y); });
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("IsFinite", acl_call);
    return y;
}
```

PyTorch operator Register, bind python pytorch interface using the wrapper interface

```
// Register Ascend implementations for isfinite
TORCH_LIBRARY_IMPL(ascend_ops, PrivateUse1, m)
{
    m.impl("isfinite", isfinite_npu);
}
```

**3.Compile document development**

Yes.`isfinite`Create under Directory`CMakeLists.txt`Documentation

```
message(STATUS "BUILD_TORCH_OPS ON in isfinite")
# ISFINITE operation sources
file(GLOB ISFINITE_NPU_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
# set(ISFINITE_SOURCES ${ISFINITE_CPP_HEADER} ${ISFINITE_CPP_SOURCES} ${ISFINITE_NPU_SOURCES})
set(ISFINITE_SOURCES ${ISFINITE_NPU_SOURCES})
# Mark .cpp files with special properties
set_source_files_properties(
    ${ISFINITE_NPU_SOURCES} PROPERTIES
    LANGUAGE CXX
    COMPILE_FLAGS "--cce-soc-version=Ascend910B1 --cce-soc-core-type=VecCore --cce-auto-sync -xcce"
)
# Create object library
add_library(is_finite_objects OBJECT ${ISFINITE_SOURCES})
target_compile_options(is_finite_objects PRIVATE ${COMMON_COMPILE_OPTIONS})
target_include_directories(is_finite_objects PRIVATE ${COMMON_INCLUDE_DIRS})
return()
```

**4.Yes.`ascend_ops/csrc/npu_ops_def.cpp`Add`TORCH_LIBRARY_IMPL`Definitions**

```
TORCH_LIBRARY(ascend_ops, m) {
    m.def("isfinite(Tensor x) -> Tensor");
}
```

**5.(optional) in`ascend_ops/ops.py`Containing custom interfaces**

```
def isfinite(x: Tensor) -> Tensor:
    """Performs isfinite(x, beta) in an efficient fused kernel"""
    return torch.ops.ascend_ops.isfinite.default(x)
```

### 6.2 operator compile and install

**1.Build from Source`.whl`Bags.**

```
python -m build --wheel -n
```

![build_wheel_command](images/build_wheel_command.jpg)

![build_wheel_output](images/build_wheel_output.jpg)

**2.Installed built`.whl`Bags.**

```
pip install dist/xxx.whl
```

Re-installation is possible using the following command to overwrite the installed version.

```
pip install dist/xxx.whl --force-reinstall --no-deps
```

![pip_install_wheel_command](images/pip_install_wheel_command.jpg)

**3.Please perform the following command clean-up compilation cache before re-constructing**

```
python setup.py clean
```

### 6.3 operator call test

operator compiles and installs the call method and PyTorch operator is basically consistent, entered through a registered custom PyTorch interface`torch.Tensor`Completes the operator call, which can be easily integrated into the PyTorch framework model code.

**1. Test Code Development**
Create`test_isfinite.py`Script, compares the results of the NPU IsFilite custom operator and CPU Torch IsFitte operator that we have achieved, to verify that the operator function accuracy is normal.

```
import torch
import torch_npu
import ascend_ops

supported_dtypes = {torch.float16, torch.bfloat16, torch.float}
for data_type in supported_dtypes:
    print(f"DataType = <{data_type}>")
    x = torch.randn(40, 10000).to(data_type)
    print(f"Tensor x = {x}")
    cpu_result = torch.isfinite(x)
    print(f"cpu: isfinite(x) = {cpu_result}")
    x_npu = x.npu()
    # Call custom interfaces
    npu_result = torch.ops.ascend_ops.isfinite(x_npu).cpu()
    print(f"[OK] torch.ops.ascend_ops.isfinite<{data_type}> successfully!")
    print(f"npu: isfinite(x) = {npu_result}")
    print(f"compare CPU Result vs NPU Result: {torch.allclose(cpu_result, npu_result)}\\n\\n")
```

**2.Test Script Run**

```
python test_isfinite.py
```

![isfinite_test_command](images/isfinite_test_command.jpg)

![isfinite_test_output](images/isfinite_test_output.jpg)

More detailed information can be consulted:

https://gitcode.com/cann/ops-math/blob/master/examples/fast_kernel_launch_example/README.md

## 7 Summary

The Ascend C mix programming and the AssendOps template further enhanced the ease of use of Kernel directly programming and obtained good feedback with the actual use of developers. These two programming methods allow developers to focus more on the code logic of operator itself, making it less difficult for operator to compile deployments and develop calls, and significantly improve development efficiency and code readability.
