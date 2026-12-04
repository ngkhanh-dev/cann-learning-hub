# Delivering Ling-3.0-flash KDA in Seven Days with PyPTO and CANNBot

The team went from paper equations to deployment in a week. The PyPTO Tensor API and CANNBot's code generation and tuning supported a systematic implementation of KDA, a fused operator combining inversion, recurrence, and per-channel gating.

## 1. Background: Implementing KDA for Ling-3.0-flash

Ling-3.0-flash uses a hybrid linear-attention architecture that interleaves KDA and MLA layers at a 5:1 ratio. Kimi Delta Attention (KDA) adds fine-grained diagonal gates to the Delta Rule update, allowing feature channels to retain, decay, and write state independently. It reduces attention complexity from $O(L^2)$ to $O(L)$ while preserving within-block accuracy.

The core KDA recurrence from the Kimi Linear paper is:

$$S_t = (I - \beta_t k_t k_t^\top)\, \text{Diag}(\alpha_t)\, S_{t-1} + \beta_t k_t v_t^\top, \quad o_t = S_t^\top q_t$$

![kda_architecture](images/kda_architecture.png)

Here, $\text{Diag}(\alpha_t)$ is the per-channel diagonal decay gate, $\beta_t$ is the delta update weight, and $S_t \in \mathbb{R}^{d_k \times d_v}$ is a fixed-size state matrix. Channel-specific forgetting rates make the update more expressive than scalar decay.

KDA combines matrix multiplication, per-channel gated decay, blockwise inversion by forward substitution, and sequential state updates. Its data reuse and multicore scheduling requirements make hand-written kernels difficult to develop and tune quickly.

The Ascend port implemented the prefill and decode kernels, chunk_kda and fused_recurrent_kda, with PyPTO and the CANNBot PyPTO Agent. Implementation, correctness validation, and tuning took one week. The kernels were more than 10× faster than the previous implementation.

## 2. Developing and Tuning Fused Operators with PyPTO and CANNBot

### 2.1 PyPTO Tensor API

PyPTO uses Parallel Tensor/Tile Operation (PTO) programming. Developers describe the computation, and the framework handles its implementation:

- Formula-oriented Tensor API: A lower-triangular matrix multiplication can express a per-channel cumulative sum in one operation.

- Automatic tiling: The framework partitions tiles, inserts transfers, and assigns buffers, handling on-chip addresses.

- MPMD scheduling: Cube and Vector cores can interleave and overlap their work, with load balancing by the runtime scheduler.

- Parameterized tuning: TileShape, subgraph merging, and loop unrolling are configurable. Swimlane traces and pipeline idle fractions guide iteration.

These abstractions let an agent generate code at the tensor level.

### 2.2 Why PyPTO Supports Agent-Assisted Development

PyPTO handles address calculations and synchronization while the agent focuses on the algorithm and dataflow. The framework lowers tensor-level code through compilation. Explicit tuning knobs constrain the search over choices such as Cube tiling and loop unrolling. Swimlane traces and core utilization data support repeated analysis, edits, and validation.

### 2.3 CANNBot PyPTO Agent: 27 Operator Development Skills

The CANNBot PyPTO Agent uses multiple agents and 27 skills across the operator development workflow:

- Tuning knowledge: A symptom-indexed library lists 37 optimizations. The agent prioritizes candidates it has not tried.

- Validation gates: The agent checks 43 programming rules at the end of each stage. Failed checks block progression.

- Incremental implementation: Complex operators are split into independently validated modules and integrated in stages.

- Context isolation: Subagents exchange findings through shared memory files, reducing the amount of debugging output in each context.

## 3. KDA Implementation in Seven Days

chunk_kda handles prefill, and fused_recurrent_kda handles decode. Their computation granularity and scheduling differ, but both have long dependency chains, sequential state updates across blocks or tokens, and operations such as inversion without a native API.

### 3.1 Decompose a Long Computation Chain

chunk_kda uses blocks of $C=64$. Its computation includes gated prefix sums, exponential decay, lower-triangular matrix A construction, forward substitution on 8×8 blocks, delta correction (w/u), and state recurrence across blocks. Writing and debugging the entire kernel at once makes errors hard to isolate.

PyPTO separates the host wrapper, the JIT kernel entry point, and the loop body. The wrapper adapts layouts and preallocates outputs. The JIT entry declares types and runtime options, allowing multiple stages to share one kernel launch and reducing device-memory traffic. The innermost layer contains loops and computation, while the framework handles addresses and data movement. The developer still needs to decide how to split the computation.

The agent estimated complexity from the equations and divided chunk_kda into three independently validated modules. This replaced one approximately 800-line implementation pass with three smaller implementation passes of roughly 100–200 lines each, helping isolate errors.

### 3.2 Express Inversion with Tensor Primitives

Within a block, KDA needs $(I+A)^{-1}$ for a strictly lower-triangular A. PyPTO provides no native inversion API. A hand-written version would need to manage addresses and transfers during blockwise forward substitution.

PyPTO documents shape, dtype, and alignment requirements for tensor primitives such as views, reshaping, matrix multiplication, summation, and concatenation. It manages hardware buffers and caches. Combining the primitives makes inversion expressible, but still requires a correct forward-substitution and block-merge algorithm.

The agent reused a validated inversion algorithm and composition rules from its skills. Together these produced an 8×8 blockwise implementation within the framework constraints:

```python
def _inv_min_length(attn_dim1, eye, row_num, col_num):
    size = col_num // row_num
    cur = attn_dim1[:2, :]
    for i in range(2, row_num, 1):
        row = attn_dim1.view([1, col_num], [i, 0])
        row_exp = row.reshape([size, row_num]).view([size, i], [0, 0]) \
            .transpose(1, 0).reshape([size * i, 1])
        prod = pypto.sum((row_exp * cur.reshape([size*i, row_num])) \
            .reshape([i, col_num]), dim=0, keepdim=True)
        cur = pypto.concat([cur, row + prod], dim=0)
    return cur + eye
```

Using views, summation, and concatenation, it combined eight 8×8 inversions into four 16×16 blocks, then two 32×32 blocks, and finally one 64×64 block. The division into primitives made the generated implementation verifiable.

### 3.3 Express Sequential Dependencies

chunk_kda updates state $S$ sequentially across blocks. fused_recurrent_kda updates it in strict token order. A hand-written implementation must manage inter-iteration reads, writes, and synchronization explicitly. Errors can reduce performance or break correctness.

PyPTO tracks tensor reads and writes through declared slice offsets and shapes. It also inserts loop-carried dependencies. Loop unrolling controls how much work can overlap and provides a tuning knob. Together these abstractions replace manual synchronization with dependency declarations.

The agent specifies data slices and sequential boundaries. PyPTO handles dependency analysis and scheduling.

## 4. Parameterized Performance Tuning

Correctness is only the first step. KDA also faces blocked pipelines from inter-chunk dependencies, fragmented subgraphs with high scheduling overhead, M=1 matrix multiplications that underutilize Cube, and interacting tuning parameters.

### 4.1 Restore Overlap Across Chunks

The initial chunk_kda implementation forced each chunk to finish before the next began. Only part of the computation actually depends on the recurrence for $S$. Inversion and matrix construction can overlap across chunks.

PyPTO tensor dependencies serialize just the work with true data dependencies. Loop unrolling lets the scheduler overlap larger groups of subgraphs.

The agent used swimlane traces to inspect idle gaps and core utilization, then tried sequential constraints and unrolling settings from the tuning library. It tested numerical accuracy and performance at each iteration. An unroll factor of 8 worked best. A factor of 16 increased buffer pressure. The change achieved a 2.32× speedup without loss of accuracy.

### 4.2 Merge Fragmented Subgraphs

The 8×8 block inversion in chunk_kda created 2,080 small matrix multiplications averaging 1.9 µs. The article attributes most of the cost for the 60% of task instances below 2 µs to scheduling. Scheduling gaps and predecessor waits each accounted for about half of idle time.

PyPTO provides Cube L1 reuse and Cube multibuffering to merge equivalent Cube subgraphs and reuse L1 storage. Vector multibuffering controls merge size, and explicit scopes mark subgraphs for merging.

The agent used trace data to select subgraphs for merging, then adjusted parameters and benchmarked the results.

### 4.3 Move M=1 Matrix Multiplication to Vector Cores

fused_recurrent_kda updates state token by token. Each M=1 matrix multiplication has too little work to use Cube efficiently. A vector broadcast multiply and reduction are better suited to this shape.

PyPTO provides combine_axis to merge trailing-axis broadcast work and sg_set_scope to combine subgraphs.

The agent replaced the M=1 matrix multiplication with a Vector broadcast multiply and sum reduction. It grouped four subgraphs into one, reducing the task count from 512 to 128, and adjusted Vector multibuffering to merge more work and reduce scheduling overhead.

### 4.4 Results

The optimizations increased within-block parallelism, reduced fragmentation, and improved pipeline overlap and core utilization.

Before optimization

![kda_profiling_before](images/kda_profiling_before.png)

After optimization

![kda_profiling_after](images/kda_profiling_after.png)

## 5. Summary

The team implemented and tuned the Ling-3.0-flash prefill and decode KDA kernels in one week. They ran more than 10× faster than the previous implementation. PyPTO and CANNBot provide a workflow for expressing the algorithm, validating correctness, and optimizing performance for other operators targeting Ascend.

Further work will tune KDA, reduce MPMD scheduling gaps for small tasks, and improve automatic subgraph merging in PyPTO.

### Resources

KDA operator source:

https://gitcode.com/cann/pypto-gym/tree/master/src/pypto_gym/ops/pypto_tensor/ling_3_0_flash

PyPTO repository:

https://gitcode.com/cann/pypto

PyPTO operator library:

https://gitcode.com/cann/pypto-gym

CANNBot PyPTO Agent：

https://gitcode.com/cann/cannbot-skills

PyPTO Ling-3.0-flash inference example:

https://gitcode.com/cann/cann-recipes-infer/tree/master/integration/vllm/ling-3.0-flash

Developing and optimizing fused PyPTO operators for Ling-3.0-flash on NPUs:

https://gitcode.com/cann/cann-recipes-infer/blob/master/docs/integration/ling-3.0-flash/bailing_v3_pypto_operator_guide.md
