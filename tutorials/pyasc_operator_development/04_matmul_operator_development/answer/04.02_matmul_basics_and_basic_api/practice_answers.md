# 4.2 Practice Exercise Answers

## Multiple-Choice Questions

**1. B** — The dataflow path for Cube computation is GM → L1(A1/B1) → L0A/L0B(A2/B2) → mmad → L0C(CO1) → fixpipe → GM. Data moves from GM through L1 to L0A/L0B; `mmad` reads from L0A/L0B, performs the computation, and writes results to L0C(CO1); finally, `fixpipe` transfers the output back to GM.

**2. B** — Under the fp16 data type, the fractal size of a Cube matrix is 16×16. Both the A2 and B2 fractal matrices contain 16×16 elements.

## Fill-in-the-Blank Questions

**3.** `asc.TPosition.A2` — The left matrix (`fm` parameter) of `asc.mmad` must reside in the A2 storage position, which is the input data layout requirement of the Cube hardware unit.

**4.** Data transfer from GM to L1 uses the `asc.data_copy` instruction with `asc.Nd2NzParams`, which converts data from **ND** format in GM to **NZ** format in L1. `Nd2NzParams` describes the ND-to-NZ format conversion using 8 parameters: `nd_num`, `n_value`, `d_value`, `src_nd_matrix_stride`, `src_d_value`, `dst_nz_c0_stride`, `dst_nz_n_stride`, and `dst_nz_matrix_stride`.

**5.** After `data_copy` (MTE2 pipeline) completes and before `load_data` (MTE1 pipeline) starts, `asc.set_flag` and `asc.wait_flag` synchronization instructions must be inserted, using the HardEvent `asc.HardEvent.MTE2_MTE1`. `set_flag` and `wait_flag` must appear in pairs, and `event_id` is obtained via `pipe.fetch_event_id()`.

**6.** In `MmadParams` of `asc.mmad`, `m` corresponds to the number of rows of left matrix A (M dimension), `n` corresponds to the number of columns of right matrix B (N dimension), and `k` corresponds to the number of columns of A / rows of B (K dimension, i.e., the reduction dimension). When the K dimension is large and requires tiled accumulation, `cmatrix_init_val` should be set to `True` on the first iteration (clearing L0C to execute `C = A_0 × B_0`), and `False` on subsequent iterations (retaining previous L0C values to execute `C += A_i × B_i`).
