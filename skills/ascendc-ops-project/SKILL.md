---
name: ascendc-ops-project
description: Develop a complete Ascend C operator project from creation and compilation through packaging, installation, deployment, and aclnn API testing. Covers tiling templates, attributes, TBuf, and workspace allocation. Use for creating and packaging projects, testing aclnn APIs, and implementing tiling or operator attributes.
---

# Ascend C Operator Project Development

## When to Use This Skill

1. Create a standard operator project from scratch.
2. Compile, package, install, and deploy an operator.
3. Follow the full design, implementation, testing, and deployment workflow.
4. Verify an operator through the two-stage aclnn interface.
5. Implement tiling templates, attributes, TBuf, or workspace allocation.

---

## Follow the Operator Prototype Exactly

Framework integration depends on matching the prototype.

### What the Prototype Specifies

The operator prototype defines the following.
- Input names, types, and count
- Output names, types, and count
- Attribute names, types, and default values
- API signature

### Prototype Requirements

| Requirement | Rationale | Incorrect example | Correct approach |
|------|------|----------|----------|
| **Preserve inputs as inputs** | Inputs carry runtime data. Attributes are fixed at compile time. | Convert the `axis` input into an attribute | Keep `axis` as an input and read it during tiling with `ValueDepend` |
| **Preserve attributes as attributes** | Attribute values are fixed at compile time | Convert the `dim` attribute into an input tensor | Keep `dim` as an attribute and read it with `GetAttrs()` |
| **Preserve the input and output lists** | The lists must match the prototype exactly | Remove an input | Keep all inputs, including unused ones |
| **Preserve data types** | Data types must match the prototype | Substitute float for the declared float16 | Implement the data types listed in the prototype |
| **Preserve parameter order** | The prototype determines the API argument order | Reorder inputs | Use the order declared in the prototype |

### Why the Prototype Matters

1. The generator uses the prototype to set argument types and order in `aclnnOpGetWorkspaceSize`.
2. The framework passes arguments in the order and form specified by the prototype.
3. Tests call the API defined by the prototype.

---

## Match the Reference Operator

Implement the reference operator's full behavior, including special cases.

### Why Reference Semantics Matter

The problem often names a reference such as `torch.histc` or `torch.nn.functional.softmax` and requires matching its behavior. Incomplete coverage can lead to the following issues.
- Failing test cases
- Incorrect handling of boundary conditions
- Incorrect interpretation of defaults

### Verification Steps

1. **Consult the official documentation**.
   - Verify the documented meaning of each parameter.
   - Pay close attention to special behavior triggered by default values.
   - Identify boundary conditions.

2. **Interpret default values**.
   - A default may be a sentinel that selects special behavior.
   - Common examples include the following.
     - `value=0` can trigger automatic computation.
     - `value=-1` can select the default behavior.
     - `value=None` can indicate an optional argument.

3. **Test boundary conditions where possible**.
   - Run the reference operator with special parameter values.
   - Confirm that the results match your interpretation.

### Examples

#### Example 1: Default Range in torch.histc

Implement Histogram using `torch.histc` as the reference.

**Incorrect interpretation**
```cpp
// Incorrect: Treat min=0.0 and max=0.0 as an explicit range.
// Substitute the default range [0.0, 1.0].
```

**Documented PyTorch behavior**
```python
# torch.histc(input, bins=100, min=0, max=0)
# When min == 0 and max == 0, use the minimum and maximum of input.
```

**Implementation**
```cpp
// Detect the sentinel values.
if (min_val == 0.0f && max_val == 0.0f) {
    // Compute the actual data range at runtime.
    need_compute_range = true;
}

// In the kernel:
if (need_compute_range) {
    // Scan the input for its minimum and maximum.
    ComputeDataRange();
}
```

#### Example 2: Meaning of axis=-1

In this convention, `axis=-1` selects the last dimension.

```cpp
// Normalize a negative axis.
int32_t axis = attrs->GetInt(0);
int32_t rank = shape.GetDimNum();
if (axis < 0) {
    axis = axis + rank;  // Convert to a nonnegative index.
}
```

### Reference Semantics Checklist

- [ ] Consult the reference operator's official documentation.
- [ ] Verify each parameter's meaning and default.
- [ ] Determine whether any default acts as a sentinel.
- [ ] Specify behavior for boundary cases and special values.
- [ ] Check your interpretation against the reference operator where possible.

### Incorrect and Correct Operator Declarations

```cpp
// Incorrect: Declare the axis input as an attribute.
this->Attr("axis").Int(0);  // Incorrect declaration.

// Correct: Declare axis as an input and read it during tiling with ValueDepend.
this->Input("axis")
    .ParamType(REQUIRED)
    .DataType({ge::DT_INT32, ge::DT_INT64})
    .ValueDepend(REQUIRED, DependScope::TILING);  // Correct declaration.
```

### Where to Find the Prototype

1. **Problem statement**. Read the problem or requirements document.
2. **Framework reference**. Consult the corresponding PyTorch or TensorFlow operator prototype.
3. **Existing implementation**. Consult the prototype of the corresponding built-in CANN operator.

---

## Part 1: Development Workflow

### Workflow

```
Requirements → Prototype → Project generation → Tiling design → Host implementation → Kernel implementation → Build and install → Verification
```

### Steps at a Glance

| Step | File or tool | What to check |
|------|------|--------|
| 1. Define the prototype | `op.json` | Use matching numbers of input and output data-type entries |
| 2. Generate the project | `msopgen` | Specify the target processor |
| 3. Define tiling data | `*_tiling.h` | Include all parameters that must be passed to the kernel |
| 4. Implement the host | `op_host/*.cpp` | Compute tiling and read attributes and value-dependent inputs |
| 5. Implement the kernel | `op_kernel/*.cpp` | Use templates, dispatch by data type, and partition work across cores |
| 6. Build and install | `build.sh` | Check compiler output for errors |
| 7. Verify the result | `test.cpp` | Test multiple shapes, data types, and attribute combinations |

---

## Part 2: Common Issues and Solutions

### 2.1 Read Input Tensors During Tiling with ValueDepend

An input tensor such as `axis` requires explicit value dependency for its contents to be available during tiling.

The configuration shown here requires matching data-type entries for each ValueDepend input and supports only **float, int64, or bool**.

```
Example diagnostic: ValueDepend input dtype must be the same and must be float, int64, or bool.
```

**Examples**
```cpp
// Invalid: int32 is unsupported by this ValueDepend configuration.
this->Input("axis")
    .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
    .ValueDepend(REQUIRED, DependScope::TILING);  // Rejected during compilation.

// Invalid: the data-type entries differ.
this->Input("axis")
    .DataType({ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64})
    .ValueDepend(REQUIRED, DependScope::TILING);  // Rejected during compilation.

// Valid: each data-type entry is int64.
this->Input("axis")
    .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
    .ValueDepend(REQUIRED, DependScope::TILING);  // Matching entries.
```

**Operator registration and tiling**
```cpp
// Register the operator on the host.
this->Input("axis")
    .ParamType(REQUIRED)
    .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
    .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
    .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
    .ValueDepend(REQUIRED, DependScope::TILING);

// Read the input in the tiling function.
auto axis_tensor = context->GetInputTensor(1);
int32_t axis = 0;
if (axis_tensor != nullptr) {
    const int64_t* data = axis_tensor->GetData<int64_t>();
    if (data != nullptr) {
        axis = static_cast<int32_t>(data[0]);
    }
}
```

Configuring ValueDepend changes the generated API signature in this example.
- Before: `aclnnOpGetWorkspaceSize(x, axis_tensor, ...)`
- After: `aclnnOpGetWorkspaceSize(x, axis_intarray, ...)`

### 2.2 Support Multiple Data Types with Templates

Device kernels in this workflow do not use runtime polymorphism.

Dispatch to a template specialization using a data-type field.

```cpp
// Put the data type in the tiling data.
struct TilingData {
    uint32_t totalLength;
    int32_t dtype;  // Data type
};

// Set the data type on the host.
auto input_dtype = context->GetInputDesc(0)->GetDataType();
tiling->dtype = static_cast<int32_t>(input_dtype);

// Define a templated device kernel class.
template<typename T>
class KernelOp {
    // Implement the computation for type T.
};

// Data-type values
// DT_FLOAT = 0, DT_FLOAT16 = 1, DT_INT8 = 2, DT_INT32 = 3

// Kernel entry point
extern "C" __global__ __aicore__ void op_kernel(...)
{
    int32_t dtype = tilingData.dtype;
    if (dtype == 0) {      // DT_FLOAT
        KernelOp<float> op;
        op.Init(...);
        op.Process();
    } else if (dtype == 1) { // DT_FLOAT16
        KernelOp<half> op;
        op.Init(...);
        op.Process();
    }
}
```

### 2.3 Float16 Arithmetic

The compiler can report `half precision operation is not allowed in aicore function`.

Convert to float32 for intermediate computation.

```cpp
template<>
__aicore__ inline void KernelOp<half>::ProcessForward(...)
{
    float sum = 0.0f;  // Accumulate in float.
    for (...) {
        half value_half = xGm.GetValue(offset);
        float value = (float)value_half;  // Promote to float.
        sum = sum + value;
        yGm.SetValue(offset, (half)sum);  // Convert back to half on writeback.
    }
}
```

### 2.4 Multicore Partitioning

Incorrect partitioning can cause races and incorrect results.

**Execution options**

```cpp
// Option 1: use a single core for simple cases.
uint32_t blockDim = 1;
context->SetBlockDim(blockDim);

// Option 2: partition work across cores.
// Pass blockDim in the tiling data.
tiling->blockDim = blockDim;

// Use the value in the kernel.
uint32_t blockIdx_ = AscendC::GetBlockIdx();
uint32_t outerPerCore = (outerLength + blockDim - 1) / blockDim;
uint32_t outerStart = blockIdx_ * outerPerCore;
uint32_t outerEnd = (outerStart + outerPerCore) < outerLength ? (outerStart + outerPerCore):outerLength;
```

### 2.5 Number of Data-Type Entries in the Prototype

`msopgen` requires the same number of type entries for each input.

Repeat the fixed type across the supported combinations.
```json
{
    "input_desc": [
        {"name": "x", "type": ["float16", "float", "int32", "int8"]},
        {"name": "axis", "type": ["int32", "int32", "int32", "int32"]}  // Match the number of entries.
    ]
}
```

---

## Part 3: Create the Operator Project

### Step 1: Define the Operator Prototype

**Basic example**
```json
[{
    "op": "AddCustom",
    "input_desc": [
        {"name": "x", "param_type": "required", "format": ["ND", "ND"], "type": ["float16", "float"]},
        {"name": "y", "param_type": "required", "format": ["ND", "ND"], "type": ["float16", "float"]}
    ],
    "output_desc": [
        {"name": "z", "param_type": "required", "format": ["ND", "ND"], "type": ["float16", "float"]}
    ]
}]
```

**Example with an attribute**
```json
[{
    "op": "Clamp",
    "input_desc": [{"name": "x", "param_type": "required", "format": ["ND"], "type": ["float"]}],
    "output_desc": [{"name": "y", "param_type": "required", "format": ["ND"], "type": ["float"]}],
    "attr": [
        {"name": "min", "type": "float", "param_type": "optional", "default_value": 0},
        {"name": "max", "type": "float", "param_type": "optional", "default_value": 1}
    ]
}]
```

### Step 2: Generate the Operator Project

```bash
msopgen gen -i op.json -c ai_core-ascend910b -lan cpp -out custom_op
```

### Step 3: Inspect the Project Layout

```
custom_op/
├── op_host/
│   ├── op.cpp              # Host implementation for tiling and shape inference
│   └── CMakeLists.txt
├── op_kernel/
│   ├── op_tiling.h         # Tiling data structure
│   ├── op.cpp              # Kernel implementation
│   └── CMakeLists.txt
├── CMakeLists.txt
├── CMakePresets.json
└── build.sh
```

---

## Part 4: Host Implementation Template

### 4.1 Complete Host Template

```cpp
#include "../op_kernel/op_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    TilingData *tiling = context->GetTilingData<TilingData>();
    
    // 1. Read the input shape.
    const gert::StorageShape* x_shape = context->GetInputShape(0);
    auto shape_dims = x_shape->GetStorageShape();
    int32_t rank = shape_dims.GetDimNum();
    
    // 2. Calculate the total number of elements.
    uint32_t totalLength = 1;
    for (int i = 0; i < rank; i++) {
        totalLength *= shape_dims.GetDim(i);
    }
    
    // 3. Read attributes if present.
    auto attrs = context->GetAttrs();
    bool attr1 = false;
    if (attrs != nullptr && attrs->GetBool(0) != nullptr) {
        attr1 = *attrs->GetBool(0);
    }
    
    // 4. Read tensor values if configured through ValueDepend.
    auto input_tensor = context->GetInputTensor(1);
    int32_t input_value = 0;
    if (input_tensor != nullptr) {
        const int32_t* data = input_tensor->GetData<int32_t>();
        if (data != nullptr) input_value = data[0];
    }
    
    // 5. Read the data type.
    auto input_dtype = context->GetInputDesc(0)->GetDataType();
    
    // 6. Populate the tiling data.
    tiling->totalLength = totalLength;
    tiling->dtype = static_cast<int32_t>(input_dtype);
    // ... other parameters
    
    // 7. Set the number of cores.
    uint32_t coreNum = platform.GetCoreNum();
    uint32_t blockDim = 1;  // Adjust for the workload if needed.
    context->SetBlockDim(blockDim);
    tiling->blockDim = blockDim;
    
    // 8. Set the workspace size.
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;  // Set the required size when workspace is needed.
    
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x_shape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class Op : public OpDef {
public:
    explicit Op(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // Optional attribute
        this->Attr("attr1").AttrType(OPTIONAL).Bool(false);
        
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(Op);
}
```

---

## Part 5: Kernel Implementation Template

### 5.1 Complete Kernel Template

```cpp
#include "kernel_operator.h"
#include "op_tiling.h"

template <typename T>
class KernelOp {
public:
    __aicore__ inline KernelOp() {}

    __aicore__ inline void Init(GM_ADDR x,GM_ADDR y, uint32_t totalLength,tilingData.blockDim)
    {
        blockIdx_ = AscendC::GetBlockIdx();
        uint32_t blockNum = AscendC::GetBlockNum();
        coreLength_ = totalLength / blockNum;

        uint64_t coreStart =static_cast<uint64_t>(blockIdx_) *coreLength_;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(x) + coreStart,coreLength_);

        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(y) + coreStart, coreLength_);
            
        tileNum_ = coreLength_ / TILE_LENGTH;
        
        pipe_.InitBuffer(ioQueue_, BUFFER_NUM,TILE_LENGTH * sizeof(T));}

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < tileNum_; ++i) {
            uint32_t offset = i * TILE_LENGTH;
            CopyIn(offset);
            CopyOut(offset);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset)
    {
        AscendC::LocalTensor<T> localTensor =ioQueue_.AllocTensor<T>();

        AscendC::DataCopyExtParams copyParams{1,TILE_LENGTH * sizeof(T),0, 0,0 };

        AscendC::DataCopyPadExtParams<T> padParams{false, 0,0, static_cast<T>(0)};

        AscendC::DataCopyPad(localTensor,xGm_[offset],copyParams,padParams);

        ioQueue_.EnQue(localTensor);
    }

    __aicore__ inline void CopyOut(uint32_t offset)
    {
        AscendC::LocalTensor<T> localTensor =ioQueue_.DeQue<T>();

        AscendC::DataCopyExtParams copyParams{1, TILE_LENGTH * sizeof(T), 0,0,0};

        AscendC::DataCopyPad( yGm_[offset], localTensor,copyParams);

        ioQueue_.FreeTensor(localTensor);
    }

private:
    static constexpr uint32_t TILE_LENGTH = 256;
    static constexpr uint32_t BUFFER_NUM = 2;

    AscendC::TPipe pipe_;

    AscendC::TQue<AscendC::QuePosition::VECIN,1> ioQueue_;

    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<T> yGm_;

    uint32_t coreLength_ = 0;
    uint32_t tileNum_ = 0;
    uint32_t blockIdx_ = 0;
};
```

---

## Part 6: Test Code Template

### 6.1 Complete Test Harness

```cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <acl/acl.h>
#include "aclnn/acl_meta.h"
#include "aclnn_op.h"

#define CHECK_ACL(ret) do { \
    if (ret != ACL_SUCCESS) { \
        std::cerr << "ACL error: " << ret << " at line " << __LINE__ << std::endl; \
        return false; \
    } \
} while(0)

// Reference implementation
template<typename T>
std::vector<T> ref_impl(const std::vector<T>& input, /* params */) {
    std::vector<T> output(input.size());
    // Implement the reference algorithm.
    return output;
}

// Compare results.
template<typename T>
bool compare_result(const std::vector<T>& output, const std::vector<T>& expected, 
                    float rtol = 1e-3, float atol = 1e-3) {
    for (size_t i = 0; i < output.size(); i++) {
        float diff = std::abs((float)output[i] - (float)expected[i]);
        float tolerance = atol + rtol * std::abs((float)expected[i]);
        if (diff > tolerance) {
            std::cerr << "Mismatch at index " << i << ": got " << (float)output[i]
                      << ", expected " << (float)expected[i] << std::endl;
            return false;
        }
    }
    return true;
}

// Helper functions
std::vector<int64_t> compute_stride(const std::vector<int64_t>& shape) {
    std::vector<int64_t> stride(shape.size());
    stride[shape.size() - 1] = 1;
    for (int i = shape.size() - 2; i >= 0; i--) {
        stride[i] = stride[i + 1] * shape[i + 1];
    }
    return stride;
}

int64_t compute_total(const std::vector<int64_t>& shape) {
    int64_t total = 1;
    for (auto d : shape) total *= d;
    return total;
}

// Test case
bool test_case(const std::vector<int64_t>& shape, int64_t axis, 
               bool exclusive, bool reverse, const std::string& name) {
    int64_t total = compute_total(shape);
    
    // Prepare the test data.
    std::vector<float> input(total);
    for (int64_t i = 0; i < total; i++) input[i] = (float)i;
    
    auto expected = ref_impl(input, axis, exclusive, reverse, shape);
    
    // Allocate device memory.
    float* x_dev = nullptr;
    float* y_dev = nullptr;
    CHECK_ACL(aclrtMalloc((void**)&x_dev, total * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void**)&y_dev, total * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(x_dev, total * sizeof(float), input.data(), 
                          total * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
    
    // Create tensors.
    auto stride = compute_stride(shape);
    aclTensor* x_tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, 
                                          stride.data(), 0, ACL_FORMAT_ND, 
                                          shape.data(), shape.size(), x_dev);
    aclIntArray* axis_array = aclCreateIntArray(&axis, 1);
    aclTensor* y_tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, 
                                          stride.data(), 0, ACL_FORMAT_ND, 
                                          shape.data(), shape.size(), y_dev);
    
    // Invoke the operator.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK_ACL(aclnnOpGetWorkspaceSize(x_tensor, axis_array, exclusive, reverse, 
                                      y_tensor, &workspaceSize, &executor));
    
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));
    CHECK_ACL(aclnnOp(workspace, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));
    
    // Retrieve the output.
    std::vector<float> output(total);
    CHECK_ACL(aclrtMemcpy(output.data(), total * sizeof(float), y_dev, 
                          total * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
    
    // Verify the result.
    bool pass = compare_result(output, expected);
    std::cout << name << ": " << (pass ? "✓" : "✗") << std::endl;
    
    // Release resources.
    if (workspace) CHECK_ACL(aclrtFree(workspace));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtFree(x_dev));
    CHECK_ACL(aclrtFree(y_dev));
    
    return pass;
}

int main() {
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtContext context;
    CHECK_ACL(aclrtCreateContext(&context, 0));
    CHECK_ACL(aclrtSetCurrentContext(context));
    
    int passed = 0, failed = 0;
    
    // Test different tensor shapes.
    if (test_case({2, 3, 4}, 1, false, false, "basic")) passed++; else failed++;
    if (test_case({128, 256}, 1, false, false, "large_2d")) passed++; else failed++;
    if (test_case({16, 32, 64}, 1, false, false, "large_3d")) passed++; else failed++;
    
    // Test different axis values.
    if (test_case({2, 3, 4}, 0, false, false, "axis0")) passed++; else failed++;
    if (test_case({2, 3, 4}, -1, false, false, "axis_neg")) passed++; else failed++;
    
    // Test different attribute values.
    if (test_case({2, 3, 4}, 1, true, false, "exclusive")) passed++; else failed++;
    if (test_case({2, 3, 4}, 1, false, true, "reverse")) passed++; else failed++;
    
    CHECK_ACL(aclrtDestroyContext(context));
    CHECK_ACL(aclrtResetDevice(0));
    CHECK_ACL(aclFinalize());
    
    std::cout << "Passed: " << passed << ", Failed: " << failed << std::endl;
    return failed == 0 ? 0 : -1;
}
```

---

## Part 7: Build, Package, Install, and Test

### 7.1 Build and Install Commands

```bash
# Build
cd custom_op && bash build.sh

# Install
./build_out/custom_opp_ubuntu_aarch64.run --install-path=${HOME} --quiet

# Load the environment
source ${HOME}/vendors/customize/bin/set_env.bash
```

### 7.2 Build the Test Program

```bash
source ${HOME}/vendors/customize/bin/set_env.bash

g++ -o test_op test_op.cpp \
    -I${ASCEND_HOME_PATH}/include \
    -I${ASCEND_HOME_PATH}/include/acl \
    -I${HOME}/vendors/customize/op_api/include \
    -L${ASCEND_HOME_PATH}/aarch64-linux/lib64 \
    -L${HOME}/vendors/customize/op_api/lib \
    -L${HOME}/vendors/customize/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64 \
    -lascendcl -lnnopbase -lcust_opapi -lcust_opmaster_rt2.0 \
    -std=c++17 \
    -Wl,-rpath,${ASCEND_HOME_PATH}/aarch64-linux/lib64 \
    -Wl,-rpath,${HOME}/vendors/customize/op_api/lib \
    -Wl,-rpath,${HOME}/vendors/customize/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64

./test_op
```

---

## Part 8: Advanced Tiling Templates

### 8.1 TilingKey

TilingKey selects among kernel implementations. The compiler generates separate operator binaries (.om files) for different tiling keys.

### 8.2 Tiling Template File Example

**op_kernel/tiling_key_op.h**:
```cpp
#ifndef TILING_KEY_OP_H
#define TILING_KEY_OP_H
#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(Op,
ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, ASCENDC_TPL_INPUT(0)),
ASCENDC_TPL_UINT_DECL(TILE_NUM, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_MIX, 1, 2, 4, 8),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16)),
);
#endif
```

---

## Part 9: Workspace and TBuf

### 9.1 Configure Workspace

```cpp
// On the host
auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
size_t userWorkspaceSize = 256 * 4;
size_t systemWorkspaceSize = platform.GetLibApiWorkSpaceSize();
size_t *currentWorkspace = context->GetWorkspaceSizes(1);
currentWorkspace[0] = userWorkspaceSize + systemWorkspaceSize;
```

### 9.2 Use TBuf

```cpp
class KernelOp {
private:
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;
};

__aicore__ inline void Init() {
    pipe.InitBuffer(tmpBuf, 256 * sizeof(float));
}

__aicore__ inline void Compute() {
    AscendC::LocalTensor<float> tmp = tmpBuf.Get<float>();
    // Use tmp directly. TBuf requires no EnQue, DeQue, or FreeTensor calls.
}
```

---

## Part 10: Data Type Enumerations

| Enumerator | Value | C++ type |
|--------|-----|---------|
| DT_FLOAT | 0 | float |
| DT_FLOAT16 | 1 | half |
| DT_INT8 | 2 | int8_t |
| DT_INT32 | 3 | int32_t |
| DT_INT64 | 9 | int64_t |
| DT_UINT8 | 4 | uint8_t |
| DT_BOOL | 12 | bool |

---

## Part 11: Checklists

### Operator Prototype Conformance
- [ ] Input and output counts match the prototype.
- [ ] Input and output names match the prototype.
- [ ] Data types match the prototype.
- [ ] Attribute names, types, and defaults match the prototype.
- [ ] Every input is declared as an input.
- [ ] Every attribute is declared as an attribute.
- [ ] API arguments are passed in the correct order.

### Project Creation
- [ ] The operator prototype is valid JSON with matching data-type entry counts.
- [ ] The project layout is complete.

### Host Implementation
- [ ] The tiling data structure includes all required parameters.
- [ ] ValueDepend is configured correctly where necessary.
- [ ] Attribute indices are correct.
- [ ] blockDim is appropriate for the workload.

### Kernel Implementation
- [ ] Templates support all required data types.
- [ ] Float16 computations use float32 intermediates.
- [ ] Multicore partitioning is correct.
- [ ] The kernel avoids virtual functions and inheritance.

### Verification
- [ ] Test multiple shapes.
- [ ] Test multiple data types.
- [ ] Test combinations of attributes.
- [ ] Test boundary cases.

---

## Part 12: API Best Practices

See the [API best practices guide](references/api_best_practices.md).

### Key Points

1. Keep `GlobalTensor::SetValue()` and `GetValue()` out of production kernels. The elementwise accesses in Part 5 and `templates/kernel_template.cpp` illustrate data flow. Use bulk DataCopy transfers for production.
2. Prefer DataCopyPad for transfers that may be unaligned.
3. Use TQue for MTE transfers and TBuf for computation-only buffers.
4. Enable double buffering through the `num` argument to `InitBuffer`. The template `depth` does not control this setting.
5. A `uint8_t` repeatTime has a maximum of 255. Split larger workloads into batches.

---

## Part 13: Tiling Design Quick Reference

See the [tiling design guide](references/tiling_design.md).

### Operator Categories

| Category | Characteristics | Examples | Tiling complexity |
|------|------|---------|--------------|
| Elementwise | Identical shapes, independent computation per element | Sin, Cos, Abs | Low |
| Reduction | Reduction along an axis | Softmax, LayerNorm | High |
| Broadcast | Different shapes aligned by broadcasting | Add, Mul | Medium |

### Common Design Requirements

For each operator, address these areas.
1. **Multicore partitioning**. Distribute work across AI Cores.
2. **UB tiling**. Determine the data processed per tile. Atlas A2/A3 has 192 KB of UB.
3. **Buffer allocation**. Plan input, output, and intermediate buffers.
4. **Branch coverage**. Handle data types, shapes, alignment, and boundaries.

---

## Part 14: Accuracy Verification Quick Reference

See the [accuracy verification guide](references/precision_standard.md).

### Choosing an Accuracy Standard

- **Floating-point computation**. Compare MERE and MARE against the applicable threshold.
- **Integer computation**. Require exact matching.
- **Non-computational operations**. Require exact matching.

### Floating-Point Thresholds

| Data type | Threshold | Approximate value |
|---------|-----------|------|
| FLOAT16 | 2^-10 | 0.000977 |
| FLOAT32 | 2^-13 | 0.000122 |
| BFLOAT16 | 2^-7 | 0.00781 |

### Acceptance Criteria

1. MERE < Threshold
2. MARE < 10 * Threshold

---

## References

### Guides
- [API best practices](references/api_best_practices.md) for API selection, restricted APIs, and troubleshooting
- [Tiling design](references/tiling_design.md) for operator categories, design considerations, and templates
- [Accuracy verification](references/precision_standard.md) for criteria, validation, and test design
- [CMake configuration](references/cmake_guide.md) for CMakeLists.txt and CMakePresets.json

### Complete Examples
- [AddCustom](examples/add_custom_example.md), a basic elementwise operator
- [Clamp](examples/clamp_example.md), an operator with an attribute

### Code Templates
- `templates/op_host_template.cpp` for the host implementation
- `templates/op_kernel_template.cpp` for the kernel implementation
- `templates/tiling_header_template.h` for the tiling data structure
- `templates/test_template.cpp` for test code
- `templates/build.sh.template` for the build script
- `templates/CMakeLists.txt.template` for CMake build configuration
- `templates/CMakePresets.json.template` for CMake presets
