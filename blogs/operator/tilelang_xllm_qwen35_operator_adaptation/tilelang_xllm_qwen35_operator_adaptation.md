# Adapting Qwen3.5 Operators to Ascend with TileLang and xLLM

## Background

Qwen3.5 is a model of the vast language series of general questions, whose structure has introduced innovative modules such as Gated Delta Network (GDN), which have been brought together to enhance model expression capabilities. `causal_conv1d`、`fused_sigmoid_gating_delta_rule`、`chunk_gated_delta_rule_fwd_h` Waiting for a batch of computing-intensive, logically complicated customizations operator . These operators are used during inference with high frequency calls, and the efficiency of their implementation directly determines the overall inference performance of the model.

The xLLM frame has previously been connected to these operator, but its performance on Ascend NPU has not been as expected. At the same time, XLLLM already has the Tilelang operator access capability - the developers use Python to write operator Kernel, which is then compiled by the compiler into an optimized C++ code for Ascend NPU. To this end, we rewrite Qwen3.5 's key operator based on the TileLang-Ascend route, while maintaining development efficiency, significantly improves the performance of operator on Ascend NPU.

## Overall structure

```
┌─────────────────────────────────────────────────────────────────┐
│                        xLLM inference engine                  │
│                                                                 │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │                    C++ wrapper layer                     │  │
│  │ Validate tensors → specialize → look up kernel → launch  │  │
│  └───────────────────────┬───────────────────────────────────┘  │
│                          │ Runtime dispatch                   │
│  ┌───────────────────────▼───────────────────────────────────┐  │
│  │               Compiled TileLang artifact (.so)           │  │
│  │   causal_conv1d │ fused_sigmoid_gating │ chunk_gated_delta│  │
│  └───────────────────────▲───────────────────────────────────┘  │
│                          │ AOT compilation                    │
│  ┌───────────────────────┴───────────────────────────────────┐  │
│  │              TileLang Python Kernel                       │  │
│  │ @T.prim_func → generate_source() → Ascend C source       │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘

```

## XLLM 3-step access TileLang operator

XLLM access to a new TileLang operator only needs three steps: write Python Kernel→ compile  register.

```
  Step 1                Step 2                Step 3
┌──────────┐    ┌────────────────┐    ┌───────────────┐
│ Write    │    │ AOT compile    │    │ C++ wrapper   │
│ Python   │───▶│ Ascend C source│───▶│ CMake setup   │
│ kernel   │    │ → .so library  │    │ → validation  │
└──────────┘    └────────────────┘    └───────────────┘

```

### Step 1: by Python Kernel

By `chunk_gated_delta_rule_fwd_h` For example, use the TileLang DSL to define the operator computational logic (the following is a simplified conceptual pseudo-code that displays mainly the expression logic of TileLang):

```
@T.prim_func
def chunk_gated_delta_rule_fwd_h_kernel(
    h: T.Tensor, k: T.Tensor, v: T.Tensor,
    w: T.Tensor, g: T.Tensor, h0: T.Tensor, ht: T.Tensor, ...
):
    with T.Kernel(total_tasks, is_npu=True) as (cid, vid):
        # Allocation on-chip memory: UB (vector calculation), L1/L0C (mode calculation)
        h_state_ub = T.alloc_ub([2, K // 2, V_half], "bfloat16")
        h_state_float = T.alloc_ub([2, K // 2, V_half], "float32")
        k_chunk_l1 = T.alloc_L1([2, bt, K], "bfloat16")
        wh_frag = T.alloc_L0C([2, bt, V_half], "float32")

        for pair_idx in T.serial(num_pairs):
            # Load initial status (float32 accuracy)
            T.copy(h0[i_n, i_h, ...], h_state_float)

            for i in T.serial(NT_i):
                # Cube Core: Matrix Multiplication w@h,k@v_new
                with T.Scope("C"):
                    T.gemm_v0(w_chunk_l1, h_state_l1, wh_frag)
                    T.gemm_v0(k_chunk_l1, v_new_l1, hupd_frag, transpose_A=True)

                # Vector Core: Calculate delta rule status update by element
                with T.Scope("V"):
                    # v_new = v - w @ h
                    T.tile.sub(v_chunk_float, v_chunk_float, wh_float)
                    # h *= exp(g_last)，v_new *= exp(g_last - g)
                    T.tile.mul(h_state_float, h_state_float, g_last_scalar)
                    T.tile.mul(v_chunk_float, v_chunk_float, g_exp_broc)
                    # h += k @ v_new
                    T.tile.add(h_state_float, h_state_float, hupd_float)

            # Write back the final state (float32 accuracy)
            T.copy(h_state_float, ht[i_n, i_h, ...])

```

Core elements:

- Cube/Vector Two Nuclear Collaboration:`T.Scope("C")` scheduling Matrix Multiply (`T.gemm_v0`），`T.Scope("V")` scheduling Calculating Element-by-Element Vector`T.tile.sub/mul/add/exp`）

- Double Buffer pipeline: achieves an efficient overlap between data movement and calculation by benefiting from bottom automapping double buffering and blocking the bottom signal amount synchronization details.

- Precision control: SSM status `h_state_float` All the way. `float32` Store and update to ensure the stability of extrapolated calculations

### Step 2: AOT compile

TileLang compiler is responsible for the Tiling logic of Python compute pipeline Lines, which automatically map standard instructions to Ascend, and automatically calculate and fill the Tiling parameters for the corresponding hardware, thus avoiding the cumbersome task of calculating L1/UB deviations manually. Through `generate_source(...)` downgrade Python Kernel automatically to Ascend C code, then compiled by the Bristol compiler into a dynamic library:

```
@register_kernel
class ChunkGatedDeltaRuleFwdHKernel(TilelangKernel):
    SPECIALIZATIONS = [
        {"variant_key": "H32_Hg8_D256_bf16",
         "num_heads": 32, "num_groups": 8, "head_dim": 256, "dtype": "bf16"},
    ]

    @staticmethod
    def generate_source(num_heads, num_groups, head_dim, dtype) -> str:
        kernel = build_chunk_gated_delta_rule_fwd_h_kernel(...)
        kernel = tilelang.engine.lower(kernel)
        return kernel.kernel_source

```

I've got a line of orders.

```
python xllm/compiler/tilelang_launcher.py compile-kernels \
    --target ascend --device a3 \
    --kernels chunk_gated_delta_rule_fwd_h

```

### Step 3: C++ Wrapper Register

Creates the Wrapper bridge xLLM running and compiles the product and registers it in a row in CMake:

```
const auto* entry = find_chunk_gated_delta_rule_fwd_h_kernel_entry(specialization);
entry->fn(q_ptr, k_ptr, v_ptr, g_ptr, h0_ptr, h_out_ptr, stream);

```

```
tilelang_register_runtime_kernel(
    NAME chunk_gated_delta_rule_fwd_h
    WRAPPER_SRCS chunk_gated_delta_rule_fwd_h_wrapper.cpp
)

```

## Qwen3.5 Key operator Fit

Qwen3. The GDN architecture of 5 is complex and memory access-intensive. If traditional Ascend C primary development is used, developers will need to devote considerable effort to bottom UB/L1 memory management, Cube/Vector hardware synchronization and memory allocation. By introducing TileLang, we turn down the bottom hardware details to the compiler, allowing developers to focus on algorithmic logic, significantly shortening the core operator development and validation cycle.

The following are the appropriate matches and benefits for the three core operator:

### Causal_conv1d: Causal 1D

The operator is responsible for the implementation of the cause-and-effect volume (reliance only on current and historical token) for the input sequence and for maintaining the volume status (conv_state) to support the incremental Decode. In a long sequence scenario, memory access overlaps with calculations are key to performance optimization.

- Token-Block Autopipeline: To achieve an efficient overlap with memory access, we need to cut sequences into successive token blocks by nucleic count and calculate 4 tokens by serial rows within blocks. To benefit from TileLang's double buffering (Double Buffer) original language, the developers need to use a simple version `T.Pipelined`, the compiler automatically generates software and hardware synchronisation commands (e.g. DataCopy astro-movement) in the Ascend architecture, free of the pain of manual preparation of cumbersome Pipeline synchronisation signals.

- Flexible state management: through `cache_indices` Specifies the catch corresponding cache line to achieve prefix cache recovery. Python DSL of TileLang allows us to pass the standard flow of control (`if initial_state_mode == ...`) Quick-defined state load logic, the bottom automatically maps to an efficient read and write command to quantization.

- Development cycle: The logic that requires repeated memory of events and pipeline beats in Ascend C has been generated with automatic pipeline generation and completes the full process from Python Kernel, precision alignment to performance improvement with 3 weeks only.

### hunk_gaed_delta_rule_fwd_h: block door controlled Delta Rule forward

This operator achieves a block forward calculation of the Chunk level, which is the core of Prefill phase operator. The difficulty is the symmetry of the matrix (Cube) with Vector, and very high precision requirements.

- Cube/Vector Synergy: TileLang provides an extremely simple version `T.Scope("C")` and `T.Scope("V")` Abstract. We'll multiply the matrix in Chunk.`w @ h`, `k @ v_new`) Maps to Cube, will `h *= exp(g_last)` Waiting for element-by-element mapping to Vector. The TileLang compiler automatically completes the RAM conversion and execution of scheduling between the two, completely blocking the complexity of the Ascend bottom matrix formatting (e. g. Fractal_NZ) conversion.

- Zero-burden precision control: status matrix `h` It takes all the time. `float32` Update to avoid a collapse in accuracy. In TileLang expression, the developer only has to specify visibly when allocating UB memory `T.alloc_ub(..., "float32")`, the compiler will automatically insert the necessary `Cast` command to achieve a seamless connection between bfloat16 calculation and float32 state storage.

- Development cycle: 1.72x performance enhancement was achieved as TileLang automatically calculated and filled in complex Tiling parameters (avoiding a disaster that manually calculated the L1/L0C memory cap), a very complex logic of extrapolation operator with core development taking only 2 weeks.

### fused_sigmoid_gating_delta_rule: Fuse Sigmoid Gating with the Delta Rule

This operator is implemented mainly token-by-ten in the Decode phase, combining sigmoid activation, door control calculations and Delta Rule state updates into a single Kernel, which is an absolute compute capacity bottleneck for the GDN layer.

- AOT solves multiple operator fusion memory distribution problems: when handling this complex integration operator, will `A_log`(depreciation rate),`query`、`key`、`value`、`beta` When dozens of input outputs are integrated in one Kernel, they face problems of matching the highly overflowing sender allocation with the memory. TileLang compiler based on a powerful bottom IR analytical capability for a series of Python `T.tile.exp/add/mul` Mathematical expressions are automatically operator fusion and life cycle managed to ensure that intermediate results flow directly through the register or UB without writing back to Global Memory, which reduces memory access costs.

- Auto-processing of long sequences: via inbound `cu_seqlens` The developers are able to use the rules' dense mass of thinking to logically express themselves on the side of Python.

- Development cycle: The process of Qwen3.5-wide model landing on Ascend was significantly accelerated by the completion of the 3 week development process, which would have required a few months of compilation-level super-integration operator by bottom experts to optimize mathematically expressed advantages and auto-optimization of the compiler.

## Qwen3.5 + Tilelang

| operator | Baseline(us) | TileLang(us) | Performance improvement ratio |
| --- | --- | --- | --- |
| causal_conv1d(Decode) | 11173 | 4518 | 2.47x |
| chunk_gated_delta_rule_fwd_h | 4702 | 2727 | 1.72x |
| fused_sigmoid_gating_delta_rule(Decode) | 126 | 104 | 1.21x |
| (Note: The time-consuming data in the table above are obtained on the basis of specific test conditions. Of these, causal_conv1d presents a total cumulative time-consuming amount of 1200 minor calls. ) | <br> | <br> | <br> |

## Summary

TileLang + xLLM for Qwen3.5 Yes. Ascend On NPU operator The fit provides an efficient route:

- High performance: Critical operator achieves 2.47x accelerations, significantly better than Baseline achieves.

- Access is simple: Python writes Kernel, AOT automatically compiles, adding operator to follow only the three-step template.

- Reusable: The standardized access framework is not only applicable to Qwen3.5, but also provides a basis for the rapid deployment of a follow-up new architecture model.
