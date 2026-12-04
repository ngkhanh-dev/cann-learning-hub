# Implementing Tiling Offload to AICPU

## Basic knowledge preparedness

The content of this paper is derived from the Ascend C operator development, and readers who are not yet aware of the operator development can learn through the following resources:

[Ascend C operator Development Document Manual](https://www.hiascend.com/document/redirect/CannCommunityOpdevAscendC)

[Ascend C operator Development Series](https://gitcode.com/cann/cann-learning-hub/tree/master/tutorials/ascendc_operator_development)



## Background

**Host Bound**has been a significant performance bottler for operator calls, and the central reason for**Host Bound**is that operator needs to calculate TilingData before Kernel can do it, and TilingData's calculations are usually re-copyed to the Device side on the Host side. In response to this problem, we have introduced a**AICPU Tiling down-programming approach**, which uses AICPU on the Device side to calculate TilingData, saving the Host side copy of TilingData to Device side steps and reducing the time-consuming implementation of operator.

## Show me the light.

- ** Upgrade operator performance by reducing the interaction between Host and Device**
- By calling AICPU,** programming costs have been reduced**


## AIPPU Tiling Decryption

### I. DEVELOPMENT PROCESS

1. **Contents structure**

   Take a simple demo **abs** operator for example:

   ```
   📁 aicpu_demo/             # demo directory
   ├── 📄 main.cpp            # operator entrance, call AICPU and AICORE, respectively
   ├── 📄 abs.aicpu           # operator AICPU Implementation
   ├── 📄 abs.asc             # operator AICORE Implementation
   ├── 📄 kernel_args.h       # Structure definition
   ├── 📄 CMakeLists.txt      # andake Files
   ```

2. **Prepare AICPU Tiling to achieve logic**

   - Define the KernelArgs input for AICPU tiling in **kernel_args.h**.

     The current AICPU function is called in a < > mode that can be called by entering a structural pointer, as follows: operator The desired TilingData address to calculate the participation and output of Tiling is defined in a rule.

     ```cpp
      
      // kernel_args.h
      struct TilingInfo {
        uint32_t data_size_per_block;
      };
      
      struct KernelArgs {
          uint32_t block_num;
          uint32_t data_size;
          TilingInfo *ti; // Parameters shared with aicore
      };
      
     ```

   - AICPU Tiling Implementation

     Apply the last-minute definition of Kernel Args as an input to the AICPU Tiling logic and write the calculated results into TilingData.

     ```cpp
     // abs.aicpu
     template<typename T>
     __global__ __aicpu__ int32_t TemplateAicpuKernel(T *args)
     {
         // Calculate the amount of data to be processed for each nuclear object and save the results in the device space corresponding to the Tiling address
         args->ti->data_size_per_block = args->data_size / args->block_num;
         return 0;
     }
     ```

3. **Preparation of AICORE logic**

   Achieves a simple example of abbs operator: use only one to calculate all input abs results and access the calculated tiling data through the tling address.

     ```cpp
   // abs.asc
   template<typename T>
   __aicore__ void hello_world_impl(GM_ADDR src_gm, GM_ADDR dst_gm, GM_ADDR tiling_addr)
   {
       __gm__ struct TilingInfo *tiling = (__gm__ struct TilingInfo *)tiling_addr;
       uint64_t dataSize =  tiling->data_size_per_block;
   
       AscendC::printf("aicore get dataSize %d\n", dataSize);
   
       AscendC::GlobalTensor<float> inputGlobal; 
       AscendC::GlobalTensor<float> outputGlobal; 
       inputGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src_gm), dataSize);
       outputGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst_gm), dataSize);
       AscendC::TPipe pipe;
   
       AscendC::TBuf<AscendC::TPosition::VECCALC> calcBuf;
       pipe.InitBuffer(calcBuf, dataSize * sizeof(float));
       AscendC::LocalTensor<float> tempTensor1 = calcBuf.Get<float>();
   
       AscendC::DataCopy(tempTensor1, inputGlobal, dataSize);
   
       event_t eventID1 = static_cast<event_t>(pipe.FetchEventID(AscendC::HardEvent::MTE2_V));
       AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventID1);
       AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventID1);
   
       AscendC::Abs(tempTensor1, tempTensor1, dataSize);
       
       event_t eventIdVToMte3 = static_cast<event_t>(pipe.FetchEventID(AscendC::HardEvent::V_MTE3));
       AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIdVToMte3);
       AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIdVToMte3);
   
       AscendC::DataCopy(outputGlobal, tempTensor1, dataSize);
   }
   
     ```


4. **Call AICPU and AICORE missions through two separate streams.**

   For performance reasons, two different streams are required to carry out the AICPU and AICORE missions, respectively, with the aim of enabling AICPU and AICORE calculations to be performed in parallel in the web setting; At the same time, for the internal realization of the single operator, an event mechanism is required to ensure that the AICORE task is carried out after the calculation of AICPU has been completed.

   ```cpp
   // main.cpp
   int32_t main(void) {
       CHECK_ACL(aclInit(nullptr));
       int32_t deviceId = 0;
       printf("acl init ok! \n");
       CHECK_ACL(aclrtSetDevice(deviceId));
       printf("set device ok! \n");
   
       aclrtStream aicpu_stream = nullptr;
       aclrtStream aicore_stream = nullptr;
       CHECK_ACL(aclrtCreateStream(&aicpu_stream));
       CHECK_ACL(aclrtCreateStream(&aicore_stream));
       printf("create stream ok! \n");
   
       aclrtEvent event;
       CHECK_ACL(aclrtCreateEventExWithFlag(&event, ACL_EVENT_SYNC));
   
       void *srcDevice;
       void *dstDevice;
       void *ti;
       CHECK_ACL(aclrtMalloc((void **)&srcDevice, 4096, ACL_MEM_MALLOC_HUGE_FIRST));
       CHECK_ACL(aclrtMalloc((void **)&dstDevice, 4096, ACL_MEM_MALLOC_HUGE_FIRST));
       CHECK_ACL(aclrtMalloc((void **)&ti, 4096, ACL_MEM_MALLOC_HUGE_FIRST));
       void *zHost = malloc(4096);
       memset(zHost, 0, 4096);
       CHECK_ACL(aclrtMemcpy(srcDevice, 4096, zHost, 4096, ACL_MEMCPY_HOST_TO_DEVICE));
       CHECK_ACL(aclrtMemcpy(dstDevice, 4096, zHost, 4096, ACL_MEMCPY_HOST_TO_DEVICE));
       struct KernelArgs args = {0};
       args.block_num = 1;
       args.data_size = 10;
       args.ti = (TilingInfo *)ti;
   
       TemplateAicpuKernel_do(aicpu_stream, &args);
   
       CHECK_ACL(aclrtRecordEvent(event, aicpu_stream));
       CHECK_ACL(aclrtStreamWaitEvent(aicore_stream, event));
   
       hello_world_do(1, aicore_stream, (uint8_t *)srcDevice, (uint8_t *)dstDevice, (uint8_t *)ti);
       printf("launch ok! \n");
   
       CHECK_ACL(aclrtSynchronizeStreamWithTimeout(aicore_stream, 10000));
       printf("sync ok!\n");
   
       CHECK_ACL(aclrtFree(srcDevice));
       CHECK_ACL(aclrtFree(dstDevice));
       free(zHost);
       CHECK_ACL(aclrtDestroyStream(aicpu_stream));
       CHECK_ACL(aclrtDestroyStream(aicore_stream));
       CHECK_ACL(aclrtResetDevice(deviceId));
       CHECK_ACL(aclFinalize());
       return 0;
   }
   ```

   - AICPU Tiling entrance

   ```cpp
   // abs.asc
   template<typename T>
   extern __global__ __aicpu__ int32_t TemplateAicpuKernel(T *args);
   
   template extern __global__ __aicpu__ int32_t TemplateAicpuKernel<KernelArgs>(KernelArgs *args);
   
   void TemplateAicpuKernel_do(void *stream, KernelArgs *args) // aicpu entrance
   {
       TemplateAicpuKernel<KernelArgs><<<1, nullptr, stream>>>(args, sizeof(KernelArgs));
   }
   ```

   - AICORE entrance

   ```cpp
   // abs.asc
   template<typename T>
   __global__ __aicore__ void hello_world(GM_ADDR src, GM_ADDR dst, GM_ADDR tiling)
   {
       hello_world_impl<T>(src, dst, tiling);
   }
   extern "C" {
       void hello_world_do(uint32_t blockDim, void *stream, uint8_t *src, uint8_t *dst, uint8_t *ti)  // aicore entrance
       {
           hello_world<int><<<1, nullptr, stream>>>(src, dst, ti);
       }
   }
   ```

5. **CMake compiled**

   Yes.`CMakeLists.txt`The document uses different compilation configurations to compile AICORE and AICPU, respectively, and eventually wraps the results into a static library.

   ```cpp
   // CMakeLists.txt
   cmake_minimum_required(VERSION 3.18)
   set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
   set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "ASCEND CANN package installation directory" FORCE)
   set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type Release/Debug (default Debug)" FORCE)
   set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_LIST_DIR}/out" CACHE STRING "path for install()" FORCE)
   set(CMAKE_PREFIX_PATH ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
   set(ASCEND_LIB_DIR "$ENV{ASCEND_HOME_PATH}/x86_64-linux/lib64")
   link_directories(${ASCEND_LIB_DIR})
   find_package(ASC REQUIRED)
   find_package(AICPU REQUIRED)
   add_library(my_kernel SHARED
       abs.aicpu
       abs.asc
   )
   set_target_properties(my_kernel PROPERTIES LINKER_LANGUAGE CXX)
   project(my_ops LANGUAGES ASC AICPU CXX)
   target_link_libraries(my_kernel PRIVATE
       ascendc_runtime
       profapi
       ascendalog
       ascendcl 
       runtime 
       c_sec 
       mmpa
       error_manager
       ascend_dump
       pthread
   )
   target_compile_options(my_kernel PRIVATE
       $<$<COMPILE_LANGUAGE:ASC>: --npu-arch=dav-2201>
   )
   target_include_directories(my_kernel PUBLIC
       $ENV{ASCEND_HOME_PATH}/lib64
       $ENV{ASCEND_HOME_PATH}/x86_64-linux/include
       $ENV{ASCEND_HOME_PATH}/x86_64-linux/lib64
       ${ASCEND_CANN_PACKAGE_PATH}/include/ascendc/aicpu_api
   )
   
   add_executable(main main.cpp)
   
   target_link_libraries(main PRIVATE
       my_kernel
       ascendcl
   )
   ```

##### II. Code measurements

- Host Side
  A universal C++ language is available for measurements, including printing, GDB, etc.

- Davice side

  - AICORE is directly usable`AscendC::printf`or`AscendC::DumpTensor`, print variable debug.

  - AICPU may also be used`AscendC::printf`Prints the debugging of variables.

    ```cpp
    template<typename T>
    __global__ __aicpu__ int32_t TemplateAicpuKernel(T *args)
    {
        int32_t var = 0;
        AscendC::printf("TemplateAicpuKernel inited! %d\n", var);
        ...
    }
    ```


##### III. Performance improvement

- As the Tiling calculations were moved to AICPU, TilingKey could not be obtained on Host and could only be judged by moving the original TilingKey distribution logic to AICORE Kernel; In the actual development of dequant_swiglu_quant operator, the initial performance test found that this change had led to an additional icche miss, operator overall performance decline 5%.

```cpp
__global__ __aicore__ __attribute__((aiv)) void dequant_swiglu_quant(GM_ADDR x, GM_ADDR weight_scale, GM_ADDR activation_scale, GM_ADDR bias, GM_ADDR quant_scale, GM_ADDR quant_offset, GM_ADDR y, GM_ADDR scale, GM_ADDR tiling_data) {
      __gm__ struct DequantSwigluQuantTiling *tiling = (__gm__ struct DequantSwigluQuantTiling *)tiling_data;
    
      if (AscendC::GetBlockIdx() >= tiling->core_num) {
        return;
      }
    
      // It's the Host that's supposed to judge.
      if (tiling->tiling_key == 0) {
        swiglu_quant_impl<float16_t, 2>(x, weight_scale, activation_scale, bias, quant_scale, quant_offset, y, scale, tiling_data);
      } else if (tiling->tiling_key == 1) {
        swiglu_quant_impl<bfloat16_t, 2>(x, weight_scale, activation_scale, bias, quant_scale, quant_offset, y, scale, tiling_data);
      } else if (tiling->tiling_key == 2) {
        swiglu_quant_impl<float16_t, 1>(x, weight_scale, activation_scale, bias, quant_scale, quant_offset, y, scale, tiling_data);
      } else if (tiling->tiling_key == 3) {
        swiglu_quant_impl<bfloat16_t, 1>(x, weight_scale, activation_scale, bias, quant_scale, quant_offset, y, scale, tiling_data);
      } else if (tiling->tiling_key == 4) {
        dequant_swiglu_quant_impl<2>(x, weight_scale, activation_scale, bias, quant_scale, quant_offset, y, scale, tiling_data);
      } else if (tiling->tiling_key == 5) {
        dequant_swiglu_quant_impl<1>(x, weight_scale, activation_scale, bias, quant_scale, quant_offset, y, scale, tiling_data);
      }
  }
```

- In response to this phenomenon, code segments can be preloaded to ICache using the ICachePreLoad interface provided by Ascend C, making the operator overall performance in a large case scene that is significantly influenced by Host-Bound comparable to the original upgrade of about 15% (see the table below for details of the speed of the data types). It should be noted that this conclusion is based on a large case-based physical business scenario, with small case-based costs being higher than fixed costs, Tiling having limited downfall earnings and some data types even slightly slower (see the table below).

 ```cpp
 template <int BufferNum>
 __aicore__  void dequant_swiglu_quant_impl(GM_ADDR x, GM_ADDR weight_scale, GM_ADDR activation_scale, GM_ADDR bias,
                            GM_ADDR quant_scale, GM_ADDR quant_offset, GM_ADDR y, GM_ADDR scale,
                            GM_ADDR tiling_data) {
  AscendC::ICachePreLoad(2); // Set parameters by interface document according to actual code segment length
  AscendC::TPipe pipe;
  DequantSwigluQuantKernel<BufferNum> op(&pipe);
  op.init(x, weight_scale, activation_scale, bias, quant_scale, quant_offset, y, scale, tiling_data);
  op.process();
 }
 ```

  > Note: This "big case" refers to a larger picture that is significantly influenced by Host-Bound, and a smaller one for a smaller one. Small case due to a higher share of fixed costs (e.g. synchronisation, distribution judgement), limited computational gains from the downfall of Tiling, and even slightly slower because of additional branch judgements on the AICCE side; The ratio of calculations to large cases is high, and ICachePreLoad’s returns are fully reflected.

  - AICPU Tiling+ICachePreLoad takes time:

| Data type | Grand Case(us) | Case(us) |
| -------- | ---------- | ---------- |
| FP16     | 60.8       | 9.6        |
| BF16     | 62.38      | 9.2        |
| INT32    | 85         | 11.36      |

  - Original time:

| Data type | Grand Case(us) | Case(us) |
| -------- | ---------- | ---------- |
| FP16     | 69.08      | 9.46       |
| BF16     | 69.48      | 8.56       |
| INT32    | 105        | 12.96      |

  > Performance summary: Large case FP16 about 12%, BF16 about 10%, INT32 about 19%, three averages about 14%, which corresponds to the "total upgrade about 15%" The INT32 below the small case is still at a rate of about 12%, but FP16 (9.6 vs 9.46) and BF16 (9.2 vs 8.56) are slightly slower due to high fixed cost ratios, which are an internal phenomenon and do not affect the overall benefits of large case-led business scenes.




## Summary

The AICPU Tiling sinking program optimizes the performance of the operator dynamically calculating the Tiling scene on the Host side, while calling AICPU to enable developers to easily match the program code. The programme is gradually being applied to the actual business landscape and is one of the effective ways to address the operator **Host-Bound** problem.

