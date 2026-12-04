# Developing and Optimizing QAT Operators in Two Weeks with PyPTO and an Agent

## 1. Background

Low-bit quantization reduces memory and computation costs in inference, but post-training quantization (PTQ) can reduce model accuracy, particularly at low bit widths. Quantization-aware training (QAT) simulates deployment-time quantization during training so the model adapts to numerical perturbations and retains more of its accuracy.

QAT for large models requires efficient forward and backward operators for symmetric per-tensor, symmetric per-channel, and asymmetric per-group quantization across layers such as embeddings, the language model head, and Transformer linear layers. PyPTO and agent-assisted programming enabled implementation, tuning, and integration from scratch in two weeks.

![pypto_agent_workflow](images/pypto_agent_workflow.png)

## 2. QAT Implementation and Integration in the First Week

PyPTO expresses operators as tensor computations. For symmetric quantization in the forward pass, first guard against a zero scale, then normalize, round, and clip the weights. Finally, multiply by the scale to obtain the fake-quantized output.

$$s' = \max(s, \varepsilon)$$

$$q = \operatorname{clip}(\operatorname{round}(W / s'), min\_v, max\_v)$$

$$Y = q \times s'$$

In qat_impl.py, the formula maps directly to tensor APIs:

```python
scale_fp32 = pypto.cast(scale_tile, pypto.DT_FP32)
protected_scale = pypto.maximum(scale_fp32, eps)
normalized = pypto.div(weight_fp32, protected_scale)
rounded = pypto.round(normalized, decimals=0)
clamped = pypto.clip(rounded, min_v, max_v)
output = pypto.mul(clamped, protected_scale)
output_tile = pypto.cast(output, pypto.DT_BF16)
pypto.assemble(output_tile, [n_offset, 0], output_bf16)
```

maximum guards against a zero scale, div normalizes, round converts values to quantization levels, clip enforces the range, and mul applies the scale again. This mapping helps both developers and coding agents generate code, verify shapes and dtypes, and identify local changes without reconstructing the algorithm from data transfers, instruction schedules, and templates.

The PyPTO skills automate four stages of operator development:

- pypto-op-design: Map the formula to APIs, define precision paths, derive tiling, and specify the loop structure in an implementation design.

- pypto-op-develop: Turn the design, equations, and shape and dtype constraints into a PyPTO kernel.

- pypto-op-verify: Check outputs against a golden reference with detailed_tensor_compare.

- pypto-fused-op-integration: Connect the validated kernel to the model and test the full call path.

The team used these skills to complete functional implementation and model integration testing in the first week.

## 3. Performance Tuning with PyPTO

PyPTO separates computation from tuning controls, letting developers optimize three areas without changing the algorithm:

- pypto.frontend.jit provides compile-time and runtime options such as vec_nbuffer_setting and stitch_function_max_num.

- loop and unroll_list handle dynamic axes and control parallelism within a loop.

- tile_shape controls kernel data partitioning, affecting on-chip storage, vector computation, and reductions.

Once the bottleneck is identified, adjust unroll_list, set_vec_tile_shapes, or JIT options and measure performance again.

### 3.1 JIT: Merge Independent Subgraphs

In the QAT implementation, the JIT decorator specifies runtime and pass options, for example:

```python
@pypto.frontend.jit(
    runtime_options={
        "stitch_function_max_num": 64,
    },
    pass_options={"vec_nbuffer_setting": {-1: 4}},
)
```

QAT contains normalization, rounding, clipping, type conversion, and writeback subgraphs. Where dependencies permit, JIT options can help the compiler combine subgraphs and increase the amount of work issued together, improving pipeline utilization.

Tuning focused on vec_nbuffer_setting. For independent or loosely coupled subgraphs, the setting changes buffering and the amount of work the compiler can combine. The team adjusted the JIT pass settings and profiled each result. Asymmetric forward latency decreased from 286.76 µs to 258.8 µs, a 10.8% speedup.

### 3.2 Loop Unrolling: Increase Concurrency Within Resource Limits

QAT handles dynamic shapes. pypto.loop_unroll iterates over a dynamic axis, and unroll_list sets the unrolling factors. The per-tensor and per-channel implementations use the following pattern:

```python
unroll_list = [512, 32, 8]
for n_offset, unroll_length in pypto.loop_unroll(
    0, n, 1,
    name="LOOP_N_UNROLL",
    idx_name="n_offset",
    unroll_list=unroll_list
):
    tile_n = unroll_length
```

Small initial unroll factors limited the data processed per iteration and left compute resources underused. Increasing the factors allowed more parallel work per iteration.

Larger factors can increase memory use within a branch, and more specializations can increase compilation cost. Covering every possible shape with several branches consumes additional resources.

The final configuration uses unroll factors for shapes observed in models of different sizes. Specializing these common shapes increases concurrency without generating unnecessary branches. Symmetric forward latency fell from 1,809.32 µs to 1,518.18 µs, a 19.1% speedup.

### 3.3 Tile Shape: Account for Dtype, On-Chip Storage, and Reduction

Use pypto.set_vec_tile_shapes to control kernel partitioning. For example, choose a tile based on the last dimension:

```python
tile_shapes_m = min(m, 4096)
pypto.set_vec_tile_shapes(4, tile_shapes_m)
```

For a reduction, switch to a tile layout suited to the reduction:

```python
pypto.set_vec_tile_shapes(512, 1)
reduced_tile_a = pypto.sum(tile_a, dim=0, keepdim=True)
reduced_tile_b = pypto.sum(tile_b, dim=0, keepdim=True)
```

Use the largest tile that fits the available resources. Larger tiles process more data per kernel and can lower scheduling overhead and improve vector efficiency. Compute the footprint in bytes: BF16 and FP32 occupy different amounts of memory for the same shape. During tuning, the team generally kept tiles at or below 64 KB.

Splitting the reduction axis can introduce intermediate results that need a second merge. Prefer tiling along the contiguous last axis where possible, then switch to a shape suited to the reduction output.

Asymmetric backward latency fell from 455.78 µs to 367.58 µs, a 23.9% speedup.

### 3.4 Performance Tuning with PyPTO Skills

The pypto-op-perf-tune skill applies the three approaches through a workflow that measures each change and allows rollback:

- Validate the environment and numerical accuracy first. Confirm the NPU is available and that the operator passes accuracy checks before tuning.

- Collect profiling data. Use debug options to generate swimlane traces and data on pipeline idle gaps.

- Establish a baseline. Determine whether the bottleneck comes from frontend code, scheduling, subgraph merging, or execution within a task.

- Tune in phases. PHASE_FRONTEND focuses on loops, unroll_list, TileShape, and runtime options. PHASE_SWIMLANE looks at core utilization, load balance, Stitch, subgraph merging, and scheduling. PHASE_INCORE addresses instruction-level changes, in-core pipelining, and special shapes.

- Change one parameter at a time. Recheck accuracy and benchmark against the baseline. Revert changes that fail accuracy or compilation checks, time out, or regress performance.

Agent-assisted iteration tuned both forward and backward kernels across all target cases within two weeks.

## 4. Results

### 4.1 Numerical Validation

Loss converged as expected in a large-model QAT run using the fused operators on 2,048 devices.

![qat_loss_convergence](images/qat_loss_convergence.png)

### 4.2 Performance

1. The fused operators increased QAT throughput by **12%** over the implementation that chained small operators.

![qat_perf_12pct_gain](images/qat_perf_12pct_gain.png)

2. Quantization and dequantization add work compared with floating-point training. With the fused operators, QAT retained 95% of the floating-point training throughput.

![qat_perf_95pct_throughput](images/qat_perf_95pct_throughput.png)

## 5. Summary

PyPTO expresses the QAT algorithm through tensor APIs, with loop_unroll, tile_shape, and pypto.frontend.jit providing separate tuning controls. Agents can implement the equations, then adjust a small number of settings based on profiling. The team implemented, tuned, and integrated the QAT operators in two weeks and improved model training throughput. Further PyPTO development will focus on usability, performance, and the skills that support operator development. The implementations are available in the PyPTO example repository:

PyPTO repository:

https://gitcode.com/cann/pypto

PyPTO examples:

https://gitcode.com/cann/pypto-gym

QAT operator directory:

https://gitcode.com/cann/pypto-gym/tree/master/src/pypto_gym/ops/pypto_tensor/qat
