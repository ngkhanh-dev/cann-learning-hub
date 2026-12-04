

## Custom Operator Development: Ascend C Runtime Compilation

### 1.Basic knowledge preparedness

The content of this paper is derived from the Ascend C operator development, and readers who are not yet aware of the operator development can learn through the following resources:

[Ascend C operator Development Document Manual](https://www.hiascend.com/document/redirect/CannCommunityOpdevAscendC)

[Ascend C operator Development Series](https://gitcode.com/cann/cann-learning-hub/tree/master/tutorials/ascendc_operator_development)

### 2.Background

Traditional operator static compilation techniques are saved to storage devices by pre-compiling operator into executable binary data for loading calls when the operator caller is running. In the current context of the application of the large model, the compilation presented two challenges:

1.The input statement of the large model is uncertain, leaving uncertainty in the model operatorshape, and static compilation is difficult to provide the best operator performance for each shape.

2.operator It's usually a continuous process of optimization, but it's still being compiled because operator For the delivery of the call process: operator Binary files, which need to be recompiled at each time operator It is not easy to maintain and optimize.

Therefore, Ascend has launched the **Ascend C RTC (Runtime Company)** technology to directly compile and execute the operator Kernel source code using the aclrtc interface while the operator caller is running, and operator inputshape, type, etc. has been identified and can be translated into the best performance operator binary files for a specific Shape; Also since operator compiles at the operator call program operation stage, the operator run delivery is no longer an operator binary file but an operator Kernel source code, further enhancing the ease of operator maintenance and optimization.

 ![ascendc_rtc_runtime_compilation](images/ascendc_rtc_runtime_compilation.jpeg)

### 3.Lighter

- When you run, you compile it according to the current input,
  operator Implementation performance enhancement
  。
- I'm not sure how many people have been killed.
  Increased speed of compilation
  。
- operator is delivered directly through Kernel Source to the operator caller,
  operator Maintenance and optimization is easier
  。

### 4.Introduction to Combat

**1.Compilation of binary data based on operator Kernel code**

 (1) Header File and Macro Definition

```
#include <iostream>
#include <fstream>
#include <vector>

#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "acl/acl_rt_compile.h"

#define CHECK_ACL(x)                                                                              \
    do {                                                                                          \
        aclError __ret = x;                                                                       \
        if (__ret != ACL_ERROR_NONE) {                                                            \
            std::cerr << __FILE__ << ":" << __LINE__ << " aclError:" << __ret << std::endl;       \  
        }                                                                                         \
    } while (0);
```

(2) Give Add operator Kernel code value to string variables

```
const char *src = R""""(
#include "kernel_operator.h"
constexpr int32_t TOTAL_LENGTH = 8 * 32;                              // total length of data
constexpr int32_t USE_CORE_NUM = 8;                                   // num of core used
constexpr int32_t BLOCK_LENGTH = TOTAL_LENGTH / USE_CORE_NUM;         // length computed of each core
constexpr int32_t TILE_NUM = 1;                                       // split data into 1 tiles for each core
constexpr int32_t BUFFER_NUM = 2;                                     // tensor num for each queue
constexpr int32_t TILE_LENGTH = BLOCK_LENGTH / TILE_NUM / BUFFER_NUM; // separate to 2 parts, due to double buffer

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z)
    {
        xGm.SetGlobalBuffer((__gm__ float *)x + BLOCK_LENGTH * AscendC::GetBlockIdx(), BLOCK_LENGTH);
        yGm.SetGlobalBuffer((__gm__ float *)y + BLOCK_LENGTH * AscendC::GetBlockIdx(), BLOCK_LENGTH);
        zGm.SetGlobalBuffer((__gm__ float *)z + BLOCK_LENGTH * AscendC::GetBlockIdx(), BLOCK_LENGTH);
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(float));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(float));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(float));
    }
    __aicore__ inline void Process()
    {
        int32_t loopCount = TILE_NUM * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
        AscendC::LocalTensor<float> yLocal = inQueueY.AllocTensor<float>();
        AscendC::DataCopy(xLocal, xGm[progress * TILE_LENGTH], TILE_LENGTH);
        AscendC::DataCopy(yLocal, yGm[progress * TILE_LENGTH], TILE_LENGTH);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }
    __aicore__ inline void Compute(int32_t progress)
    {
        AscendC::LocalTensor<float> xLocal = inQueueX.DeQue<float>();
        AscendC::LocalTensor<float> yLocal = inQueueY.DeQue<float>();
        AscendC::LocalTensor<float> zLocal = outQueueZ.AllocTensor<float>();
        AscendC::Add(zLocal, xLocal, yLocal, TILE_LENGTH);

        outQueueZ.EnQue<float>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }
    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<float> zLocal = outQueueZ.DeQue<float>();
        AscendC::DataCopy(zGm[progress * TILE_LENGTH], zLocal, TILE_LENGTH);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::GlobalTensor<float> xGm;
    AscendC::GlobalTensor<float> yGm;
    AscendC::GlobalTensor<float> zGm;
};
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KernelAdd op;
    op.Init(x, y, z);
    op.Process();
}
)"""";
```

(3) Create compiler through Kernel code string

```
    aclrtcProg prog;
    CHECK_ACL(aclrtcCreateProg(&prog, src, "add_custom", 0, nullptr, nullptr));
```

(4) Transfer to BP compile options for operator compile

```
    const char *options[] = {
        "--npu-arch=dav-2201",
    };
    int numOptions = sizeof(options) / sizeof(options[0]);
    CHECK_ACL(aclrtcCompileProg(prog, numOptions, options));
```

(5) Get compiled operator binary data and data size

```
    size_t binDataSizeRet;
    CHECK_ACL(aclrtcGetBinDataSize(prog, &binDataSizeRet));
    std::vector<char> deviceELF(binDataSizeRet);
    CHECK_ACL(aclrtcGetBinData(prog, deviceELF.data()));
```

**2.Load operator binary data call operator**

(1) Initialization of ACL resources.

```
    CHECK_ACL(aclInit(nullptr));
    int32_t deviceId = 0;
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));
```

(2) Enter output preparation, requesting memory of output input on the Host side and on the Device side, for input x and y assigned values, and copying the Host side input memory to the Device side.

```
    uint8_t *xHost, *yHost, *zHost;
    uint8_t *xDevice, *yDevice, *zDevice;
    size_t inputByteSize = 8 * 32 * sizeof(float);
    size_t outputByteSize = 8 * 32 * sizeof(float);
    CHECK_ACL(aclrtMallocHost((void **)(&xHost), inputByteSize));
    CHECK_ACL(aclrtMallocHost((void **)(&yHost), inputByteSize));
    CHECK_ACL(aclrtMallocHost((void **)(&zHost), outputByteSize));
    CHECK_ACL(aclrtMalloc((void **)&xDevice, inputByteSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&yDevice, inputByteSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&zDevice, outputByteSize, ACL_MEM_MALLOC_HUGE_FIRST));

    float *xHostAsFloat = reinterpret_cast<float*>(xHost);
    float *yHostAsFloat = reinterpret_cast<float*>(yHost);
    float *zHostAsFloat = reinterpret_cast<float*>(zHost);
    for (int i = 0; i < 8 * 32; i++) {
        xHostAsFloat[i] = 1;
        yHostAsFloat[i] = 2;
    }

    CHECK_ACL(aclrtMemcpy(xDevice, inputByteSize, xHost, inputByteSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(yDevice, inputByteSize, yHost, inputByteSize, ACL_MEMCPY_HOST_TO_DEVICE));
```

(3) Load operator binary data compiled and configure loading options through aclrtBinaryLoadOptions

```
    aclrtBinHandle binHandle = nullptr;
    aclrtBinaryLoadOptions loadOption;
    loadOption.numOpt = 1; // Configure the number of options
    aclrtBinaryLoadOption option;
    option.type = ACL_RT_BINARY_LOAD_OPT_LAZY_MAGIC;
    option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;   // Sets the Magic value for operator to execute on Vector Core
    loadOption.options = &option;
    CHECK_ACL(aclrtBinaryLoadFromData(deviceELF.data(), binDataSizeRet, &loadOption, &binHandle));
```

(4) Get operatorkernel handles and set kernel input output

```
    aclrtFuncHandle funcHandle = nullptr;

    CHECK_ACL(aclrtBinaryGetFunction(binHandle, "add_custom", &funcHandle)); // Get operatorkernel handles

    aclrtArgsHandle argsHandle = nullptr;
    aclrtParamHandle paramHandle = nullptr;
    CHECK_ACL(aclrtKernelArgsInit(funcHandle, &argsHandle));   
    CHECK_ACL(aclrtKernelArgsAppend(argsHandle, (void **)&xDevice, sizeof(uintptr_t), &paramHandle));
    CHECK_ACL(aclrtKernelArgsAppend(argsHandle, (void **)&yDevice, sizeof(uintptr_t), &paramHandle));
    CHECK_ACL(aclrtKernelArgsAppend(argsHandle, (void **)&zDevice, sizeof(uintptr_t), &paramHandle));
    CHECK_ACL(aclrtKernelArgsFinalize(argsHandle));
```

(5) operatorkernel executable and copying back to Host side memory

```
    uint32_t blockDim = 8;
    // kernel entrance
    CHECK_ACL(aclrtLaunchKernelWithConfig(funcHandle, blockDim, stream, nullptr, argsHandle, nullptr));

    CHECK_ACL(aclrtSynchronizeStream(stream));
    CHECK_ACL(aclrtMemcpy(zHost, outputByteSize, zDevice, outputByteSize, ACL_MEMCPY_DEVICE_TO_HOST));
```

(6) Print input and output results

```
    printf("x:");
    for (int i = 0; i < 32; i++) {
        printf(" %.1f", xHostAsFloat[i]);
    }
    printf("\n");

    printf("y:");
    for (int i = 0; i < 32; i++) {
        printf(" %.1f", yHostAsFloat[i]);
    }
    printf("\n");

    printf("z:");
    for (int i = 0; i < 32; i++) {
        printf(" %.1f", zHostAsFloat[i]);
    }
    printf("\n");
```

(7) Resource Release

```
    CHECK_ACL(aclrtBinaryUnLoad(binHandle));
    CHECK_ACL(aclrtFree(xDevice));
    CHECK_ACL(aclrtFree(yDevice));
    CHECK_ACL(aclrtFree(zDevice));
    CHECK_ACL(aclrtFreeHost(xHost));
    CHECK_ACL(aclrtFreeHost(yHost));
    CHECK_ACL(aclrtFreeHost(zHost));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    // Preparation and operation completed, destruction procedure
    CHECK_ACL(aclrtcDestroyProg(&prog));
```

**3.Compiling the above code**
 
 (1) Set the CANN package environment variable (please replace the CANN installation path yourself, following which the root user defaults to install the CANN)

```
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

(2) compile code into executable

```
g++ add_custom.cpp -I${ASCEND_HOME_PATH}/include -L${ASCEND_HOME_PATH}/lib64 -lascendcl -lacl_rtc -o main
```

(3) Execute generated main file complete operator call

```
./main
```

The results of the implementation are shown in the figure below:

 ![rtc_sample_execution_result](images/rtc_sample_execution_result.png)

Sample code and use of the note link: [https://www.hiascend.com/document/detail/zh/canncommercial/83RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_00040.html](https://www.hiascend.com/document/detail/zh/canncommercial/83RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_00040.html)

#### IV. Summary

Assend C RTC provides the capacity for instantaneous compilation of operator, providing a new direction for performance optimization and framework integration of large model scenarios with significant advantages over static compilation in terms of operator Kernel performance, operator optimization costs and operator compilation speed.
