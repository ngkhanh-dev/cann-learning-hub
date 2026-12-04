# Distributed GMRES Tuning Exercises

## Objective

Run the same `CSR1` data with 1, 2, 4, and 8 ranks. Measure the shares of SpMV, vector operations, HCCL collectives, transfers, and synchronization in restarted GMRES. Keep the mathematical problem, matrix format, and convergence threshold fixed and change one optimization variable at a time.

## Four Controlled Experiments

1. Compute: Use one rank and profile `gmres_spmv`, `gmres_dot`, `gmres_axpy`, and `gmres_scale` separately with `msprof`. Dot is a single-AI-Core correctness baseline suitable for a tiled reduction exercise.
2. Communication: Fix device count and record device AllReduce calls and synchronization time. The device path supports MGS. `cgs` fails explicitly until a verifiable device multi-dot is implemented.
3. Memory: Compare `rank_rows/rank_nnz` and process memory across ranks. Keep only local CSR rows per rank and reuse persistent HCCL send and receive buffers sized for the maximum requirement.
4. Scheduling: Inspect synchronization, AllReduce counts, and the timeline for possible overlap between the next local operation and collectives. The device path records 0 AllGather calls. The one-stream implementation serves as the baseline for an asynchronous two-stream design.

## Reporting

| Matrix | NPU/rank | partition | orthogonalization | iter | residual | total | SpMV | Dot | AXPY | Norm | HCCL | transfer | sync | speedup |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

Use `--warmup 0` and `--repeat 10` and report both mean and variability. Matrix loading and partitioning and communicator setup run once outside the repeat loop. Each solve reconstructs its RTC and device state. Warm-up discards extra solver calls and does not measure a warm-cache steady state. Compute speedup as single-device wall time divided by distributed wall time with otherwise identical settings. Compute efficiency as `speedup / N`.

Each rank prints a local summary (`[rank r] observed global residual / local solution relative error / local total / local SpMV / local HCCL comm / local AllReduce calls`). Rank 0 reports `total_ms` and stage times as the MAX across the communicator, representing critical-path wall time. The average obtained from SUM/world_size is a different metric. Use maximum per-rank counts to report logical AllReduce and AllGather calls per solve without inflating counts with world size. `residual` is the observed global convergence residual. `local solution relative error` measures the rank's own solution partition.

## Correctness Criteria

- `converged = yes`；
- Explicit relative residual `||b-Ax||₂/||b||₂ <= 1e-6`.
- Relative solution error `< 1e-3`.
- All ranks exit normally.
- CANN runs report `backend = ACL + HCCL`. Use host stub results only to verify the workflow.

## Extensions

- Convert single-core `gmres_dot` to a tiled reduction and verify it against the FP32 reference.
- Store CSR values in BF16 with FP32 accumulation and compare accuracy and bandwidth.
- Compare imbalance with rows and nnz partitioning on long-tailed matrices.
- Overlap computation and communication using two streams, events, and asynchronous HCCL calls.
- Evaluate s-step or TSQR Arnoldi and quantify reduced collective counts and loss of orthogonality.
