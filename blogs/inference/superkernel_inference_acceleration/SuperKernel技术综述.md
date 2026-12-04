# SuperKernel Technology Overview

## 1. Background

At the beginning of 2025, with the opening of the DeepSeek V3/R1 network model, the large model inference entered a completely new phase. The model, based on a hybrid expert structure of MoE (Mixture of Experts), has achieved the dilution of parameters and has a large parameter capacity, but has a very low calculation volume (only about 5% parameters per Token). How to further enhance model performance becomes critical in the context of low computing volumes. Currently, model deployments have been introduced to separate PD deployments, optimized through resource consolidation, to lay the foundation for performance enhancement.

Based on the user experience perspective, the fluidity of the model depends mainly on two key indicators: (1) the time from the request to the first Token reflection (TTFT); (2) The average time to generate a single output token (TPOT). Of these, TTFT bottlenecks are mainly in Prefill, while TTPOT is limited to Decode. In particular, the Decode phase has become a significant bottleneck in the context of complex missions or over-extended scenarios. In order to enhance the user-optimal experience of these two indicators, we have introduced an implementation optimization method known as SuperKernel. This method reconfigures the entire network model into a large operator, thereby reducing hardware scheduling costs and optimizing Cache and same address access, and increasing the full network performance 10-20 percentage points based on the existing network optimization.

## 2. DeepSeek network model resolution

The DeepSeekV3 network model is a multilayered network containing 61 layers. Each layer has 20+operator, the basic structure of which is as follows:

![deepseek_model_architecture_diagram](images/deepseek_model_architecture_diagram.jpeg)

Figure 1. Outline of the structure of the DeepSeek V3 network

### 2.1 Model Optimization Tool

During the process of refining the in-depth learning model, various means of optimization are usually used to enhance its performance and efficiency, including: operator Improved level and network implementation. These tools can significantly reduce computing time and resource consumption and improve operational efficiency. However, even if these optimizations are applied, the models are... scheduling There is still room for further performance enhancement at the level. These means of optimization and their potential for further optimization are described in detail below.

### 2.1.1 Traditional operator Level Optimisation

operator tier optimization is the basic means for upgrading the efficiency of model calculations, and its core is to make them more appropriate to the bottom hardware architecture in order to reduce costs and increase resource utilization. The following are the main ways to do this:

(1) operator fusion: Reduction of memory access during calculation and Kernel start-up costs. Merge several consecutive small operators into a composite operator, so that intermediate results are kept in high-speed caches, thus significantly increasing the computational efficiency.

(2) Communications - Calculate overlap: Hide communication delays in distributed training or inference. Through pipeline technology, time overlaps between the computational data communication process (e.g. AllReduce) and another computing task are performed, and communication time is “hidden” within the calculation time to overcome network communication bottlenecks.

(3) Dynamic Shape optimization: efficient handling of dynamic changes in input data shape. The operator execution strategy or memory allocation is dynamically adjusted to the actual shape of the input load to avoid memory waste or computational inefficiency due to fixed shapes.

(4)Weight prefetch: Reduces the delay in the calculation unit reading from slow Global Memory because of data waiting. Prior to calculation, pre-empt key data such as model weights from Global Memory Loads to a faster L2 cache, allowing the calculation module to quickly capture data and increase the speed of calculation.

![deepseek_operator_optimize](images/deepseek_operator_optimize.jpeg)

Figure 2. Traditional examples of operator-level optimization

### 2.1.2 Network Implementation Optimisation

Network implementation optimization mainly through the integration of multiple parallels pipeline Technology to improve the utilization of hardware resources and the efficiency of mandate implementation. Its core tools can be grouped into three categories: (1) MultiBatch Parallel: Upgrade Calculating throughput and Make full use of computational resources by simultaneously processing multiple Batch data; (2) Multistream parallel: Multiple computational tasks can be performed in parallel by means of multistream parallel technology, reducing the delay in calculation; (3) Hide each other: improve the efficiency of computations by concealing between tasks, reducing waiting time between tasks.

![deepseek_framework_optimize](images/deepseek_framework_optimize.png)

Figure 3. Examples of network implementation optimization

While the above means of optimization have significantly enhanced the performance of the model, there is still room for further optimization in practical applications. Especially at the scheduling level of the model, by optimizing the task scheduling, reducing the waiting time in the calculation process and improving the operating efficiency of the model.

Using the first layer of the DeepSeek V3 network, an analysis of Profiling data shows that the observable Task on the network is more visible in waiting for scheduling costs. On average, the average cost of Task on the floor is around 18us, in a set of 96 sizes and 3K lengths of Sequence. Based on the 61 layer network, the total scheduling is waiting to be spent around 1.1ms. These costs are basically absolute and will be further expanded in the larger Batch scene.

In order to further reduce these, scheduling Waiting for expenses, we use SuperKernel technology. SuperKernel technology improves the operating efficiency of the model by combining multiple tasks into one super-task, reducing the cost of tasks scheduling.

## 3. SuperKernel Technical Rationale

Based on the calculation chart, the Kernel code within the marked range of operator has been redacted to the new operator using the ability of JIT to compile, as follows:

![superkernel_principle](images/superkernel_principle.png)

Figure 4. Example of Superkernel Technical Principles

```
__global__ __aicore__ void sk_start_xxx_stop_yyy(...)
```

Through detailed assessment and debugging, the basic benefit model following the SuperKernel technological optimization can be divided into three components: first, a reduction in scheduling costs between two Tasks; The second is that each Task will perform the Cache Flush operation after the end, refreshing all the modified Cache contents to include some unnecessary storage space; And finally... operator  scheduling Post-nuclear start-up time, including delays in queued access to the same address, initialization of Scalar.

![superkernel_benifit](images/superkernel_benifit.jpeg)

Figure 5. Revenue model maps

The implementation can fuse 58 of the 61 layers in DeepSeek V3 into one SuperKernel operator. Average end-to-end gains are about 10–20%, exceeding the contribution from task scheduling alone.

### 3.1 SuperKernel Implementation Process

![superkernel_execute_example](images/superkernel_execute_example.jpeg)

Figure 6. SuperKernel executory

![superkernel_workflow](images/superkernel_workflow.jpeg)

Figure 7. Basic processes for CANN SuperKernel

### 3.2 SuperKernel compiler

![simple_superkernel_debugging_process](images/simple_superkernel_debugging_process.png)

Figure 8. SuperKernel Simple Debugging Process

![superkernel_compile_flowchart](images/superkernel_compile_flowchart.jpeg)

Figure 9. SuperKernel compiler

The main points are explained as follows:

(b) relocatbale: based on function, parameter is passed to the register or to the store;

Executable: parameter passed through SPR, initialization of base site;

SuperKernel Code Generation: Generates the call code according to the dependency and execution order of subKernel and inserts the sync automatically.

### 3.3 SuperKernel Optimization Tool

While scheduling costs were successfully eliminated during the debugging process based on a simple SK model, synchronized costs between Kernel were introduced, and there were deviations between model execution behaviour and expectations, and the optimisation effect was below expectations. For this reason, we're from operator Both the level and the network level have been optimized.

#### 3.3.1 operator Level Optimisation

**1)ICache Preload optimization**

During the SuperKernel execution, the subKernel code segment was often not effectively captured by the hardware prefetch mechanism, resulting in an increase in the command cache (ICache) hit-rate because the system usually operates only with instructions from its entry point at prefetch.

In order to address this problem, proactive ICache preloading technology for sub-Kernel could be used. The technology will pre-position the next sub-Kernel code section prefetch to ICache in a 2KB alignment before the current sub-Kernel is completed. This "a Kernel" one. pipeline The preloading policy allows for the effective hiding of the delay in loading the command within the calculation time of the current Kernel, thereby significantly reducing the loss of performance caused by ICache Miss.

![icache_preload](images/icache_preload.jpeg)

Figure 10. ICache Preload optimization

**2) Same address memory access optimization and prosthesis deployment**

In the multinuclear processor system, when multiple computing cores are executed simultaneously with the same inner kernel, they access exactly the same command address in the memory (Text paragraph). Such simultaneous visits to the same address would form a series of visit queues at the shared L2 cache level, leading to competing requests from multiple cores, and even if data were delayed in L2, it would result in delays in access due to crowding, significantly reducing the performance improvements associated with multiple nuclear parallels.

In order to address this problem, the code segments of the kernels can be copied into multiple copies, enabling different nuclears to be mapped through the nucleotide to different physical addresses. This method both eases the competition for more than one cache address and allows nuclear energy to take full advantage of the stored cache instructions in follow-up implementation and improves overall implementation efficiency.

![same_address_memory_access_and_affinity_optimization](images/same_address_memory_access_and_affinity_optimization.jpeg)

Figure 11. Same address memory access and filiation optimisation

**3)Early-start optimization**

In the regular Task scheduling Two syncs within mechanism or SK operator Between, the system usually waits for all hardware threads to complete the current operation before starting the next operator . In practice, however, most operator will perform Scalar calculations at the beginning of the start-up before performing data in and out of the operation. This fixed synchronisation mechanism may cause pipeline to be idle and affect overall performance. The idea is to use the implementation gap between the initial Scalar phase of operator implementation and the removal of the MTE3 from the former Kernel, to start the next Kernel earlier. First, at the MTE3 stage of the former Kernel, a synthesizing point (set) of the line level was set; Second, prior to the next migration phase for the Kernel MTE2 component, only data-dependent parts were kept in sync (wait); Then, without waiting for the previous Kernel to complete in the Scalar phase, it can be activated directly, thus achieving an "early start" pipeline overlap between the two Kernels.

![early_start_optimize](images/early_start_optimize.jpeg)

Figure 12. Early-start optimization

**4) Synchronization between operator**

Between the two Kernels in SK and after inserting synchronisation to address data dependency, the cost of synchronization was higher, affecting overall performance. To this end, during the SK code generation phase, synchronisation patterns of different particle sizes can be dynamically selected and inserted depending on the two pre- and post-dependency operator-types, thereby effectively reducing synchronous costs and increasing the efficiency of implementation.

![inter_operator_synchronization_optimize](images/inter_operator_synchronization_optimize.jpeg)

Figure 13. Synchronization between operator

#### 3.3.2 Network-level optimization

**1) Support Tiling Down and Weight prefetch**

In actual optimization, Tiling sinkes operator as an important point of excellence, depending on the memory state within the device. This type of operator is performed by loading the Tiling value to AICPU and notifying AICORE of Kernel's execution after Tiling is completed. This process is done by synchronizing events. In addition, the Weight preloading mechanism, which was triggered before the operator implementation, will use the CMO mission to call SDMA hardware to load the GM memory data into L2 Cache to optimize the load efficiency.

![tiling_sink_and_weight_preload](images/tiling_sink_and_weight_preload.jpeg)

Figure 14. Example of Tiling sinking and Weight prefetch

In order to further improve efficiency, there is a need to replace the SK internal event sending and receiving functions used in both mechanisms with the Notify-Wait mechanism based on memory, thereby reducing reliance on Event and improving overall implementation efficiency.

**2) Supports double-flux integration**

Following the introduction of Cube/Vector by multi-flux, when the simple conversion to SK is done in a sequence of implementation only if the dependency relationship is not perceived, implementation within SK will be reduced to a chain of action, resulting in a decrease in overall performance compared to pre-integration.

In order to address this problem, operator could be classified by type and the implementation queue could be assigned within the SK according to the different characteristics of Cube and Vector; At the same time, in conjunction with the properties of the flow and the Event event, precision is inserted into the synchronous point, which enables Cube to perform efficiently and efficiently with Vector.

![dual_stream_concurrent_fusion](images/dual_stream_concurrent_fusion.jpeg)

Figure 15. Double-flux integration

## 4. Proceeds

The effectiveness of the SuperKernel optimization strategy used was validated through the analysis of performance data in multiple practical applications. These optimizations have led to significant improvements in system response speed, model operating efficiency and user experience.

Specifically, the overall network delay reduced 1.7 milliseconds and significantly increased system response speed at a given platform by enabling hybrid specialist (MoE) functions and optimizing the multiple operators involved. On a client cluster equipment, performance upgrades of 4.8 milliseconds were achieved through the use of a specific number of Batchs, optimizing the efficiency of large-scale batch processing.

At the model architecture level, optimization measures to separate the attention (ATTN) module from the front feed network (FFN) module have resulted in significant performance improvements for 4 milliseconds, which have significantly increased the computational efficiency of model operations.

In the field verification of a client, the optimisation operator provided by CANN and the optimization of custom development by the client operator successfully reduced the decoding phase by 6ms and effectively improved end-user use experience. In addition, the MMoE (Multi-gate Mixture-of-Experts) network was recommended through a SuperKernel-based video feed on TBE operator Extensions, full web performance 10% to 20% The upgrading further enhanced the system ' s competitiveness in dealing with complex recommended tasks.

In summary, the optimization measures have yielded clear performance gains across different application scenarios, providing a strong support for the overall efficiency and responsiveness of the system.

## 5. SuperKernel Usage

SuperKernel is a kind of operator The binary integration technology. It goes through. kernel Level optimizes depth and multi-subsections. kernel Merge into a single SuperKernel function, significantly reducing tasks scheduling Waiting time and scheduling Cost and optimize operator Head charges. The following are relevant usage methods and restrictions.

### 5.1 Start method.

When using torch.compile to enable SuperKernel functions, the core premise is to ensure that the calculation is static, i.e. that the shape (Shape) of all the volumes in the map is known.

```
class RunModel(nn.Module):
```

Specifically, two configurations are provided:

| Key parameters | Operational Steps | Applied scene |
| --- | --- | --- |
| dynamic=True | 1. Set dynamic=True when compiling models.<br/> 2. The model must be entered in a stento-face marked as static using torch._dynamo.mark_static().<br/> 3. Implementation model. | For scenarios that require dynamic control, a specific input can be treated staticly. |
| dynamic=False | 1. Sets dynamic=False directly when compiling models.<br/> 2. The application of the model is done directly without the need to manually mark the static load. | A typical static scenario for which you have a fixed input shape, which is easier to operate. |

### 5.2 Usage Limit

The following limitations exist in the practical application of the SuperKernel technology, which requires attention:

operator and hardware engine support is limited: operator currently developed in support of AscendC will skip automatically for the TBE operator SuperKernel feature and not merge

Custom operator needs to support the chart: Developer ' s custom operator must achieve the interface to ensure that it can be correctly identified and captured by the calculated map, otherwise it cannot be involved in the SuperKernel integration process.

Specific execution modalities need to be adapted: operator for the design of the original AIC and AIV matching of 1:1 needs to be adapted to enable it to be correctly implemented under the AIC and AIV matching of 1:2 to meet SuperKernel ' s scheduling requirements.

Only static graph mode: the current SuperKernel feature only supports static graph mode operations. This requires that the shape of all intermediate positions must be extrapolable and determined before the model is compiled. Do not support dynamic map operations.

Please note that interface support and restrictions may vary with the updates and recommend that timely attention be paid to the latest versions of the instructions. The developers can access the Open Source community and documents in Gitcode to access the latest developments in SuperKernel.

## 6. Visibility and problem positioning

### 6.1 how to confirm whether the map is static

Ultimately, it is necessary to make sure that Torch converts to GE as a static map, otherwise it is not possible to open SuperKernel's dynamic map identification method and, most directly, the map's Dump:

```
export DUMP_GE_GRAPH=3
export DUMP_GRAPH_LEVEL=3
```

Found ge_**_Build.txt/pbtxt files under the running directory.

Opens the view of the sub-map node at the end of the '_unknow ', or searches the submap node of 'unknow ', using the Netron tool.

```
node {
    name: "graph_2_sub_2_unknow"
	op_type: "subgraph"
}
```

Or see whether the Node operator '_is_unknown_shape 'requires are 1.

```
node {
    name: ""
    op_type: ""
    attribute {
      name: "_is_unknown_shape"
      i: 1
      type: INT
}
```

### 6.2 SuperKernel executes card kill position.

Open environment variable to keep the middle code generated by SuperKernel:

```
export ASCEND_OP_COMPILE_SAVE_KERNEL_META=1
```

Open the SuperKernel debugging option, with multiple SK options divided by colons, such as:

stream-fusion=1:compile-options=-g​​​​​​​

```
torchair.scope.super_kernel('layers', 'compile-options=-g') 
# Multicompile-option split by comma, e. g. comma
```

Reexecut model view logs:

```
The error from device(chipId:4, dieId:0), serial number is 16, there is an exception
of fftgplusaivector error, core id is 0, error code = 0, dump info:pc start:0x12c0c02421ec, current:0x12c0c0244260, vec error info: 0b5690606674,............
Aicore kernel execute failed, device_id=4, stream_id=64, report_stream_id=2,task_id=8,ftp_name,fault kernel_name=re_superkernel_9402ca1fea128689963df1b334led1b238c4c478452ba49888085161254686b36b364036c466c455473752c080186c816b8d_static_bin,fault kernel_info te_superkernel_9402ca1fea123485884b41b334led1b238c4c478452ba4988
```


Several key points are explained as follows:

- fftgpusaivecor error:vector, fftgplusaicore error in the case of cube;
- pc start: 0x12c0c02421ec, current: 0x12c0c0244260: PC offset 0x2074;
- Te_superkernel_9402ca1fea123485884b41b334led1b238c4c478452ba4988: The problematic object file is:

te_superkernel_9402ca1fea123485884b41b334led1b238c4c478452ba4988.o. View code lines using the countercompilation tool llvm-objdump (CANN package path), for example:

```
llvm-objdump -S -l 
te_superkernel_9402ca1fea123485884b41b334led1b238c4c478452ba4988.o
```

View the opposite code line. Note, if aivector error, pc start corresponds to

```
Te_superkernel_xx_mix_aiv sign address, if aicore error, pc start corresponds to te_superkernel_xx_mix_aic.
```

### 6.3 Precision Debugging

The corresponding SK options are as follows through Cache and synchronization:

```
torchair.scope.super_kernel('layers', 'debug-dcci-all=1') # Automatically insert cache refreshment after each operator with each operator about 2-3us time-consuming, only for checking problems
torchair.scope.super_kernel('layers', 'debug-sync-all=1') # Mandatory saturation sync mode between operator, which may be poor for double-fluent performance, only for screening problems
```

If debug-dcci-all = 1 excludes problems, then Cache will need to be updated in the operator code;

If the debug-sync-all = 1 excludes the problem, the correct sync in the code generated by SuperKernel will have to be checked for correct processing through the code generated by Review or by contacting SK R & D.

### 6.4 Developing Operators for SuperKernel

#### 6.4.1 adapts to Part API using API provided by Ascend C, SuperKernel

```
block_idx/get_block_idx() -> AscendC::GetBlockIdx() // Retrieve the current nucleic index, where sk makes a distinction between 1:1/ 1:2
block_num/get_block_num() -> AscendC::GetBlockNum() // Gets the current number of cores, sk makes the right match for the fixed number of cores inside.
get_task_ration() -> AscendC::GetTaskRation() // Get the vector/cube ratio when running, sk may fit in in the future
```

The GM address is updated using Cache, which relies on API when Scalar reads and writes, such as:

[By error]

```
*(__gm__ int32_t)xGm = 1;
auto scale = *(__gm__ float *)scaleGm;
```

Correct implementation

Using API from AscendC

SuperKernel will compile new instructions in the GetValue/SetValue/operator () at GlobalTensor:

```
auto xGlobal = GlobalTensor<int32_t>(...);
xGlobal.SetValue(0, 1);
auto scaleGlobal = GlobalTensor<float>(...);
auto scale = scaleGlobal.GetValue(0); // or scaleGlobal (0)
```

Motion Two.

(not recommended) DCCI non-standard API may have cross-generational compatibility issues:

```
*(__gm__ int32_t)xGm = 1;
dcci(xGm, 0, 2); // Refresh after writing, XGm address in cache line (line 64 byte, 64 alignment)
// ...
dcci(scaleGm, 0, 2); // Refresh before reading
auto scale = *(__gm__ float *)scaleGm;
```

#### 6.4.2 MiX 1: 1 operator, currently dependent on operator to support 1: 2 when running

```
if (AscendC::GetSubBlockIdx() != 0) {
  // NotifyEvent/WaitEvent is appropriate, without data removal and Vector calculations
}
```

## 7. Summary

SuperKernel technology has significantly reduced mission scheduling costs by converting multiple operator fusion into one large operator. It has also made several improvements at the operator level and network level, further enhancing the operational efficiency of the model and becoming an effective solution for the inference acceleration of the large model.
