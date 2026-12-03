## Overview
This example calls the AddCustom operator through aclnn.
## Directory Structure
```
├── test
│   ├── CMakeLists.txt      // Build rules
│   ├── main.cpp            // Entry point for the single-operator application
│   └── run.sh              // Script to build and run the operator
```
## Implementation
After developing and deploying a custom operator, validate it by calling it individually. The application in `main.cpp` calls the C single-operator API directly, without an operator description file or offline model conversion.

Building and deploying the custom operator generates its single-operator API. An application can call it directly. The API typically has two stages:
   ```cpp
   // Get the required workspace size
   aclnnStatus aclnnAddCustomGetWorkspaceSize(const aclTensor *x, const aclTensor *y, const aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);
   // Execute the operator
   aclnnStatus aclnnAddCustom(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
   ```
The first stage, `aclnnAddCustomGetWorkspaceSize`, determines how much workspace memory this invocation requires. Allocate `workspaceSize` bytes on the device, then call `aclnnAddCustom` to execute the operation. See [Single-Operator API Calls](https://hiascend.com/document/redirect/CannCommunityAscendCInVorkSingleOp).
## Run the Example Operator
### 1. Build the Operator Project
Before running the example, follow [Build the Operator Project](../README.md#operatorcompile).
### 2. Run the aclnn Example

  - Open the example directory
    Download the sample from the command line. This example assumes the `master` branch.
    ```bash
    cd ${git_clone_path}/reference_practice/pytorch_online_inference_operator_optimize/src/add_custom_template/test
    ```
  - Update the build configuration

    In `CMakeLists.txt`, replace "/usr/local/Ascend/ascend-toolkit/latest" with the actual CANN installation path.
    eg:/home/HwHiAiUser/Ascend/ascend-toolkit/latest

  - Configure environment variables

    Set `NPU_HOST_LIB`. The following example is for x86.
    ```bash
    export NPU_HOST_LIB=/home/HwHiAiUser/Ascend/ascend-toolkit/latest/x86_64-linux/lib64
    ```
  - Run the example

    The example generates test data, builds and runs the aclnn application, and prints the results.
    ```bash
    mkdir -p build
    cd build
    cmake .. && make
    ./execute_add_op
    ```

    You can also use `run.sh` to build and run the example.
    ```bash
    bash run.sh
    ```

## Revision History
| Date       | Change       |
| ---------- | ------------ |
| 2024/05/22 | Added this README |
| 2024/12/31 | Reorganized the example directories |
