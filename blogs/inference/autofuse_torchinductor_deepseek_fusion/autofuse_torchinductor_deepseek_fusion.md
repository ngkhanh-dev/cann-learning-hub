# Fusing DeepSeek Operators with AutoFuse and TorchInductor

### Background

MoE and multimodal models increasingly express computation through small, dynamic operators. This makes models flexible but can incur substantial memory traffic and scheduling overhead when each operator runs independently. Manually fusing these operations requires rewriting operator code. CANN integrated AutoFuse with the TorchInductor backend to automate fusion. In a production test, DeepSeekV3.1-Terminus performance improved by 17%.

### AutoFuse

AutoFuse is CANN's automatic operator fusion component for Ascend NPUs. It combines eligible operators while preserving model semantics, reducing intermediate transfers and repeated scheduling. Workloads dominated by small, memory-bound operators can benefit from local memory, parallel execution, and vector computation.

AutoFuse takes graphs in AscIR (AscGraph) as input. The framework and integration layer typically lower the framework IR and group operations into fused operators, each represented by an AscGraph. AutoFuse can also convert higher-level CANN Ascend IR into AscGraph. A framework integrating directly can provide an adapter that translates its IR to multiple AscGraphs. AutoFuse then uses `Schedule`, `Auto Tiling`, and `Codegen` to generate fused operators for Ascend NPUs.

![autofuse_schedule_pipeline](images/autofuse_schedule_pipeline.png)

- `Schedule`: Reorganize and optimize each AscGraph to generate candidate implementation graphs.

- `Auto Tiling`: Select an implementation graph based on input shapes and hardware constraints and determine the best tiling parameters for that graph.

- `Codegen`: Generate executable code for each candidate and use the tiling parameters to select the implementation at runtime.

#### Schedule

The AscGraph entering scheduling is called a `HintGraph`. It describes the computation of a fused operator without prescribing core allocation or memory management. Scheduling turns it into a set of candidate implementation graphs called `ImplGraph` objects.

Scheduling includes:

- Loop fusion: Restructure loops to reduce memory accesses and control overhead, improve locality, and create better scheduling opportunities.

- Generate `TilingCase` objects: Derive feasible partitioning strategies for the fused operator.

- Parallelization: Distribute outer loop work across cores and vectorize scalar inner-loop computation.

- Memory optimization: Reuse allocations across graph nodes to reduce peak memory and allocation time.

- Multiple implementation templates: Generate an ImplGraph for each feasible implementation of a TilingCase.

The best partition and implementation depend on the actual input shape and dtype. Schedule generates multiple TilingCases for each HintGraph. It creates a general implementation and specializations for different input ranges within each TilingCase, saving each candidate as an ImplGraph.

#### Auto Tiling

Auto Tiling selects the best `ImplGraph` for the actual input and passes concrete tiling parameters to Codegen for execution.

Auto Tiling has three stages:

![autotiling_constraint_search](images/autotiling_constraint_search.png)

1. Symbolic constraints: Extract memory, core count, and partitioning constraints from ImplGraph and encode them symbolically so generated code can check hardware requirements.

2. Latency modeling: Lower each ImplGraph to a pipelined execution graph of Ascend C APIs and model its runtime using the longest pipeline latency.

3. Solve for tiling: Use built-in performance models for the Ascend C APIs. With the input fixed, a solver searches the tiling parameters for the lowest estimated execution time.

The result is the selected ImplGraph and its tiling parameters.

#### Codegen

Codegen translates candidate `ImplGraph` objects into compilable Ascend C code. The host-side components include:

- `tiling_func`: Divide the computation into tiles for efficient device execution.

- `infer_shape`: Infer tensor shapes and related metadata.

- `get_kernel`: Retrieve device kernel code.

The device-side components include:

- `kernel`: Execute the computation on the Ascend NPU.

- `tiling_data`: Describe partitioning and processing using the parameters calculated by Auto Tiling.

Codegen produces a template function for each ImplGraph. The runtime entry point dispatches by TilingKey, which Auto Tiling passes in the tiling parameters. This connects the selected candidate to its generated code.

### Integrating TorchInductor and AutoFuse

#### TorchInductor

PyTorch 2.0 introduced just-in-time graph compilation. TorchInductor optimizes the FX graphs produced by TorchDynamo and AOTAutograd and generates code for the target hardware.

An FX graph typically goes through these stages in Inductor:

1. Lowering: Translate the FX operator graph to Inductor IR for dependency analysis, fusion, and backend code generation.

2. Scheduling: Transform Inductor IR into an ordered group of kernels. One key optimization is deciding which operators to fuse into each kernel.

3. Code generation: Generate compilable kernel source and invocation code for subsequent compilation and execution.

#### Inductor Integration with AutoFuse

The NPU Codegen extension converts Inductor loop IR to AscIR, then uses AutoFuse for schedule selection, Unified Buffer reuse, and tiling optimization to produce Ascend C kernels.

![torchinductor_autofuse_integration](images/torchinductor_autofuse_integration.png)

See the inductor_npu_ext source for the integration.

https://gitcode.com/Ascend/torchair/blob/master/experimental/_inductor_npu_ext/README.md

### Using TorchInductor with AutoFuse

Import inductor_npu_ext at the start of the script to enable the Inductor NPU backend extension.

```
import torch
import torch_npu
import inductor_npu_ext

@torch.compile
def test_add_sum(x, y):
    """
    The example adds two input tensors, then sums all elements of the result.
    Without fusion, add can write its output from AI Core Local Memory to Global Memory, and sum must read it back. With AutoFuse, the intermediate can stay in Local Memory for the sum.
    """
    return torch.add(x, y).sum()

x = torch.ones(32, 1024).npu()
y = torch.ones(1, 1024).npu()

out = test_add_sum(x, y)
print("out")

```

### Measured Performance

In deployment testing, TorchInductor with AutoFuse improved DeepSeekV3.1-Terminus throughput by 17% on a single Atlas A3-series device.

| Batch size | Eager TPS | TorchInductor + AutoFuse TPS | Gain |
| --- | --- | --- | --- |
| 16 | 157.58 | 185.10 | 17% |

### Summary

The TorchInductor integration connects PyTorch graph compilation to automatic fusion in CANN. It lowers Inductor IR to AscIR and generates Ascend C code. This reduces the effort of operator fusion and benefits MoE and multimodal models built from many fine-grained operators.

AutoFuse development continues in the open-source repository. Developers can use it to evaluate new fusion capabilities and extend the integration for Ascend NPU workloads.

AutoFuse source: <https://gitcode.com/cann/ge/tree/master/compiler/graph/optimize/autofuse>
