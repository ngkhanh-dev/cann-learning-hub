# Operator Fusion for TensorFlow Recommendation Models with AutoFuse

## Background

Recommendation models help e-commerce platforms present relevant products at the right time, improving user experience and conversion. One platform used several TensorFlow recommendation models with many small operators, including Add, ReLU, and LayerNorm. Frequent launches and transfers between operators reduced execution efficiency.

Fusing these operators reduces launches and allows reuse of local memory. Hand-writing and maintaining fused kernels is time-consuming. CANN AutoFuse automates this work for TensorFlow and delivered reported speedups of 20–48% across several recommendation models.

## AutoFuse Overview

AutoFuse analyzes the computation graph during compilation and merges eligible operators. Grouping frequently executed lightweight operators into larger kernels reduces NPU dispatch and memory traffic.

Its main capabilities are:

- Automatic scope discovery: Analyze the graph to determine which operators can be fused.

- Fused kernel generation: Analyze the graph in the frontend and generate optimized kernels and operator binaries in the backend.

- Auto Tiling: Select hardware-appropriate partitions for the fused computation.

![tensorflow_autofuse_integration_pipeline](images/tensorflow_autofuse_integration_pipeline.png)

## TensorFlow and AutoFuse Integration

TensorFlow integration has three stages:

1. Parse and convert the TensorFlow model.
GE Parser converts the TensorFlow model to Ascend IR, the common input to AutoFuse.

2. Identify fusion scopes.
Symbolic shape analysis, lowering, and fusion strategy selection identify eligible operators. Each fused computation is represented as an AscGraph.

3. Generate fused operator code.
Schedule, Codegen, and Auto Tiling process the AscGraph and generate Ascend C code for the NPU.

## Identify Fusion Scopes

### Symbolic Shapes

Operator shapes are essential for compilation and optimization. Static graphs usually allow input and output shapes to be inferred at compile time. Dynamic graphs often represent unknown dimensions as -1.

Even when a dimension value is unknown, shape inference can determine relationships such as equality, broadcasting, concatenation, or changes after reduction. Representing all unknown dimensions as -1 loses information needed by fusion, loop-axis merging, tiling, and memory optimization.

Before lowering, AutoFuse expresses dynamic dimensions symbolically, for example:

```
[3, -1]     -> [3, s0]
[-1, 5]     -> [s1, 5]
[-1, -1]    -> [s2, s3]

```

Symbols then propagate through the graph. If Concat takes inputs [s0, s1] and [s0, s2] along axis 1, the output is [s0, s1 + s2]. This preserves more shape information than [-1, -1].

### Lowering

Lowering happens at graph and operator levels. Graph lowering visits operators in topological order and calls each operator's lowering routine to express its computation in Loop IR.

Loop IR describes loads, broadcast indexing, how each element is computed, and how results are stored. Graph lowering uses it to decide when adjacent operators can be inlined together and represents eligible groups as AscGraphs.

Lowering primarily handles three structures:

1. Pointwise + Pointwise
Consecutive elementwise operators such as Add, Mul, Sub, Abs, and Sigmoid. Example: `Add -> Mul -> Abs`.

2. Pointwise + View
View-like operations such as Broadcast that change access or indexing. Examples: `Broadcast -> Add` and `Add -> Broadcast -> Mul`.

3. Pointwise + Reduction
Elementwise computation followed by reductions such as ReduceSum or ReduceMax. Example: `Add -> Abs -> ReduceSum`.

If an operator lacks a lowering rule, shape relationships are insufficient, loop or load limits are exceeded, or dependency or dtype constraints fail, lowering closes the current fusion group and passes the resulting AscGraph to later stages.

### Fusion Strategy

Lowering creates initial AscBackend nodes and AscGraphs. The fusion strategy then determines whether previously fused nodes can be combined further.

The decision uses two sets of conditions:

1. General CanFuse conditions
CanFuse considers graph structure and resource use:

  - Vertical fusion: One node consumes the other's output directly or indirectly. Fusion can eliminate intermediate stores and reloads.

  - Horizontal fusion: Two unrelated nodes consume the same upstream output. Fusion can share the input load.

  - Cycle detection: Preserve graph dependencies and avoid cycles.

  - Fusion size: Keep the fused group within backend limits.

  - Peak memory: Avoid substantially extending tensor lifetimes and increasing peak memory.

2. Backend conditions
The backend determines whether it can implement the resulting graph:

  - The loop axes of the two AscGraphs can be mapped to each other.

  - The result satisfies Schedule group merge rules and can produce a valid TilingCase.

The second fusion pass proceeds as follows:

1. Find potentially fusible node pairs in the current graph.

2. Estimate fusion benefit using memory saved and topological distance.

3. Sort candidates by priority.

4. Apply CanFuse and backend checks in order.

5. Merge eligible pairs and repeat.

Each fused operator in the resulting graph has a new AscGraph.

## Generate Fused Operator Code

The backend runs each resulting AscGraph through `Schedule`, `Auto Tiling`, and `Codegen` to generate an Ascend C operator that runs on the NPU.

![autofuse_code_generation_pipeline](images/autofuse_code_generation_pipeline.png)

- `Schedule`: Reorganize the AscGraph and generate candidate implementations.

- `Auto Tiling`: Select a candidate and tiling parameters based on the input shape and hardware constraints.

- `Codegen`: Generate executable code for each candidate. The tiling parameters determine which code runs for the current input. For more details, see [AutoFuse and TorchInductor operator fusion for DeepSeekV3.1-Terminus](https://mp.weixin.qq.com/s?__biz=MzA4MzM0ODMyMA==&mid=2447518312&idx=3&sn=af7fe04e2a743ea1d82cff5f921f635b&scene=21#wechat_redirect).

## TensorFlow and AutoFuse Example

This TensorFlow 1.x example takes two inputs, input1 and input2:

```text
output = ReLU(Add(Abs(input1), input2))
```

`output = ReLU(Abs(input1) + input2)`. Take the elementwise absolute value of input1, add input2, and apply ReLU.

Without AutoFuse, Abs, Add, and ReLU run separately, each with its own input transfer, computation, and output transfer. AutoFuse merges them, avoiding the writes of the Abs and Add results and their reloads by the following operators.

```
import tensorflow as tf
import numpy as np
## TF1.X environment
from npu_bridge.npu_init import *

if __name__ == '__main__':
input1 = tf.placeholder(tf.float32, shape=[128])
data1 = np.random.rand(128).astype(np.float32)
input2 = tf.placeholder(tf.float32, shape=[2560, 128])
data2 = np.random.rand(2560, 128).astype(np.float32)
## Build the Model
abs_0 = tf.abs(input1)
add_0 = tf.add(abs_0, input2)
output = tf.nn.relu(add_0)

sess_config = tf.ConfigProto(allow_soft_placement=True, log_device_placement=False)
custom_op = sess_config.graph_options.rewrite_options.custom_optimizers.add()
custom_op.name = "NpuOptimizer"
custom_op.parameter_map["use_off_line"].b = True
# Set inference mode
custom_op.parameter_map["graph_run_mode"].i = 0
feed_dict = {input1: data1, input2: data2}
step = 100
## Run the Model
with tf.compat.v1.Session(config=sess_config) as sess:
for _ in range(step):
sess.run(output, feed_dict=feed_dict)

```

## Results on Production Recommendation Models

| Model | Without AutoFuse | With AutoFuse | Speedup |
| --- | --- | --- | --- |
| Flash-sale recommendation | 1,341 µs | 906 µs | 48.01% |
| Subsidized-product recommendation | 2,256 µs | 1,877 µs | 20.19% |

## Summary

TensorFlow integration with AutoFuse reduces the effort of optimizing existing models and was validated on e-commerce recommendation workloads. Because most fusion work happens in Ascend IR and the AutoFuse backend, the approach can be reused for other frontends and is less sensitive to changes in TensorFlow. Future work will expand framework support and improve fusion performance.
