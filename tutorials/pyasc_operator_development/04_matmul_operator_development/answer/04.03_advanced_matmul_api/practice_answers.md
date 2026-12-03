# 4.3 Exercise Answers

## Multiple-Choice Questions

**1. B** — The core purpose of `asc.adv.register_matmul(pipe, workspace, matmul, tiling)` is to initialize the Matmul object, associate the TPipe, workspace memory, and tiling parameters with the Matmul object, and complete internal resource allocation and configuration.

**2. B** — `host.MultiCoreMatmulTiling.set_dim(USE_CORE_NUM)` sets the number of cores for multi-core parallelism. This parameter determines how the tiling algorithm partitions the M×N matrix across multiple cores.

## Fill-in-the-Blank Questions

**3.** `matmul.iterate_all(c_global)` — The `iterate_all` interface computes all `baseM×baseN` tiles assigned to a single core in one call and writes the results to `c_global`. It is the highest-level computation interface and automatically handles K-axis iteration and tile loops internally.

**4.** Create the Matmul object (declaring the A/B/C/Bias types). The complete 7-step workflow is: create GlobalTensor → create TPipe → create Matmul object → register_matmul → set_tensor_a/b → set_tail + iterate_all → end.

**5.** `single_core_m` denotes the M-dimension size assigned to each core (multi-core partitioning level), whereas `base_m` denotes the M size of a single `mmad` computation (single-core iteration level). When M=1000 and `single_core_m=64`, there are 15 full tiles along the M direction (1000//64=15) and 1 tail tile (with tail tile size 1000 - 15×64 = 40).
