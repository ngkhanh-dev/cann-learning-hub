# 4.4 Exercise Answers

## Multiple-Choice Questions

**1. B** — Cube Only mode is enabled via the `@asc.jit(matmul_cube_only=True)` decorator. This parameter informs the compiler that the kernel function uses only the Cube Unit and does not involve Vector computations.

**2. B** — In Cube Only mode, the number of cores for kernel launch is `tiling.used_core_num` (not divided by 2). Because pure Cube mode uses only AIC cores, each AIC core independently processes one data partition.

**3. B** — In MIX mode, the number of cores for kernel launch is `USE_CORE_NUM // 2`. Because each AI Core contains 1 AIC and 1 AIV, MIX mode requires AIC+AIV pairs to work collaboratively, so the actual number of launched core groups is half the total core count.

**4. B** — `m_index = block_idx % m_single_blocks`, where `m_single_blocks = tiling.m.ceildiv(tiling.single_core_m)`. The number of tiles along the M direction determines each core's positional index on the M axis.

## Fill-in-the-Blank Questions

**5.** `asc.ascend_is_aic()` — In Cube Only mode, the computation logic inside the kernel function must be wrapped with `if asc.ascend_is_aic():` to ensure that Cube computation code executes only on AIC cores and is skipped by AIV cores.

**6.** Call `matmul_tiling.enable_bias(True)` in the tiling configuration to enable Bias, and call `matmul.set_bias(bias_global)` in the kernel to set the bias tensor. In Cube Only mode, `set_tail` takes 3 arguments: `set_tail(tail_m, tail_n, tiling.k_a)` (the same API takes 2 arguments in MIX mode, with `tail_k` defaulting to -1).

**7.** Tail-tile handling addresses cases where matrix dimensions are not evenly divisible by `single_core_m` or `single_core_n`. When `tail_m >= tiling.single_core_m`, it is set to `tiling.single_core_m` (a full tile); otherwise, the actual remaining size is retained. This is passed to the high-level API via `matmul.set_tail(tail_m, tail_n)`.

**8.** When `is_trans_a=True`, the offset calculation for matrix A changes from `m_index * tiling.k_a * tiling.single_core_m` to `m_index * tiling.single_core_m`, because transposing changes the contiguous memory layout direction of the M axis.
