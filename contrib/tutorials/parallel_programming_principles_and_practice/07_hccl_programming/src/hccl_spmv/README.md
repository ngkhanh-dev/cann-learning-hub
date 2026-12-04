# HCCL Distributed SpMV

This lab demonstrates multi-NPU HCCL programming using the CSR representation, cache, and benchmark sizes from the single-device `SpMV` project. Ranks share CSR metadata and each computes its row block `A_r x`. A Broadcast distributes the input vector and an AllGather assembles fixed-size output blocks.

## Directory Structure

```text
hccl-spmv/
├── CMakeLists.txt
├── include/{spmv.hpp,hccl_context.hpp}
├── src/{spmv_cpu.cpp,spmv_single_npu.cpp,spmv_distributed_hccl.cpp,hccl_context.cpp,main.cpp}
├── scripts/{build.sh,run.sh}
├── matrices/
└── results/
```

`U1/U2/L1/L2/B1/B2` match the reference matrix sizes: 100,000 rows and columns with 1,000,000 nnz for small matrices; 1,000,000 rows and columns with 10,000,000 nnz for large matrices. Cached files use the reference-compatible `CSR1` header (`int32 rows, int32 cols, int64 nnz`).

## Local Build Without CANN

```bash
cd hccl-spmv
HCCL_SPMV_STUB=1 bash scripts/build.sh
bash scripts/run.sh --matrix U1 --warmup 1 --repeat 3
```

Use explicit `-DHCCL_SPMV_STUB=ON` for host-side build diagnostics without CANN. The hardware workflow rejects stub output as device evidence.

## Ascend Build and Single-Device Check

```bash
source "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}/set_env.sh"
bash scripts/build.sh
bash scripts/run.sh --matrix U1 --warmup 10 --repeat 100
```

CMake looks for `acl/acl.h`, `hccl/hccl.h`, `ascendcl`, and `hccl`. Set `ASCEND_HOME_PATH` for a different installation path.

## Multi-Device HCCL Runs

Run `npu-smi info` and load the CANN environment first. For 910B with CANN 9.0, the lab recommends a JSON rank table. Query the HCCN IP of each device:

```bash
for d in 0 1 2 3 4 5 6 7; do hccn_tool -i "$d" -ip -g; done
```

Use the repository tool to generate a rank table with device addresses in order from 0 to 7:

```bash
python3 scripts/generate_rank_table.py \
  --server-ip <ACTUAL_MANAGEMENT_OR_SERVER_IP> \
  --device-ip <HCCN_DEVICE_IP_0> <HCCN_DEVICE_IP_1> <HCCN_DEVICE_IP_2> <HCCN_DEVICE_IP_3> \
              <HCCN_DEVICE_IP_4> <HCCN_DEVICE_IP_5> <HCCN_DEVICE_IP_6> <HCCN_DEVICE_IP_7> \
  --output /tmp/hccl_spmv_rank_table.json
```

Here is a two-device example. Substitute the actual addresses:

```json
{
  "version": "1.0",
  "server_count": "1",
  "server_list": [{
    "server_id": "127.0.0.1",
    "device": [
      {"device_id": "0", "device_ip": "device0_ip", "rank_id": "0"},
      {"device_id": "1", "device_ip": "device1_ip", "rank_id": "1"}
    ]
  }]
}
```

For eight devices, expand the `device` array to include `device_id/rank_id = 0...7`, save it to `/tmp/hccl_spmv_rank_table.json`, and share the file across ranks:

```bash
mkdir -p results
bash scripts/run.sh --npus 8 --rank-table /tmp/hccl_spmv_rank_table.json --matrix U1 --warmup 10 --repeat 100
```

On a single node without `hccn_tool`, omit `--rank-table`. In that mode, `scripts/run.sh` has rank 0 create a shared root-info file that the other ranks read:

```bash
bash scripts/run.sh --npus 8 --matrix U1 --warmup 10 --repeat 100
```

The default single-node scaling sweep uses 2, 4, and 8 devices:

```bash
bash scripts/run_scaling.sh --matrix U1 --warmup 10 --repeat 100
```

If the platform supports a 6-rank communicator, add it explicitly. A failed configuration does not stop the remaining tests:

```bash
bash scripts/run_scaling.sh --matrix U1 --npus-list 2,4,6,8 --warmup 10 --repeat 100
```

To test all matrices at 2, 4, and 8 devices:

```bash
for matrix in U1 U2 L1 L2 B1 B2; do
  bash scripts/run_scaling.sh --matrix "$matrix" --warmup 5 --repeat 20
done
```

Results are stored in `results/<matrix>_<n>npu.log`. When all child processes exit, `run.sh` replays each `results/rank_N.log` under `===== rank N =====`. Each case log therefore contains the full per-rank evidence, and the original current-run rank logs remain available.

If a scheduler starts the processes, assign each process a distinct `RANK_ID` (0 to N−1) and its corresponding `DEVICE_ID`, and share the same `RANK_SIZE` and rank table. All ranks must enter the collectives. For a timeout, check IP addresses, rank count, ports, and device mappings.

## Distributed Implementation

Each process controls one rank and one NPU on a single host. `scripts/run.sh` sets `RANK_ID`, `RANK_SIZE`, and `DEVICE_ID`. With a rank table, the application calls `HcclCommInitClusterInfo`. For single-node root-info setup, rank 0 calls `HcclGetRootInfo`, shares `HcclRootInfo` through a temporary file, and all processes call `HcclCommInitRootInfo`.

One distributed SpMV uses the following data flow:

1. All ranks use the same CSR matrix and input-vector seed.
2. Rank 0 broadcasts the complete input vector `x` using `HcclBroadcast`.
3. Partition CSR into contiguous row blocks. Set `chunk = ceil(rows / world_size)`; rank `r` gets `[r * chunk, min(rows, (r + 1) * chunk))`.
4. Each rank computes `A_r x`, then pads its output to one chunk with zeros.
5. Gather the fixed-size local blocks with `HcclAllGather`.
6. Remove padding in rank order to reconstruct `y_distributed`.
7. Check that maximum elementwise relative error against the CPU CSR reference is `< 1e-6`.

The Broadcast and AllGather buffers use ACL device memory. They are allocated on the first iteration and reused, avoiding repeated `aclrtMalloc/aclrtFree` overhead during steady-state measurements. A nonzero warm-up count can exercise that reuse before timing. Output fields:

- Each rank prints local summaries such as `Local Total Time`, `Local HCCL Communication`, and `Local Data Transfer` for auditability.
- Rank 0 reports the maximum across ranks with `HcclAllReduce(MAX)`. The fields include `Total Time (MAX across ranks)`, `Kernel launch overhead (MAX)`, `Local SpMV launch-to-complete (MAX)`, `HCCL Communication (MAX)`, `Data Transfer (MAX)`, and `Synchronization (MAX)`. Use MAX for critical-path wall time. SUM/world_size measures the mean rank time.
- `HCCL Communication`: Broadcast, AllGather, and associated stream synchronization.
- `Data Transfer`: H2D and D2H copies around the collectives.
- `Local SpMV launch-to-complete`: Time from submission to stream completion of the rank's Ascend C local SpMV, stored as `local_spmv_launch_to_complete_ms`.
- `Kernel launch overhead` and `Synchronization`: Separate submission and stream synchronization costs.
- `Total Time`: End-to-end time for collectives, transfers, local SpMV, and synchronization.

The device executes Broadcast, AllGather, and local row-block SpMV. HCCL accesses device buffers directly, and the local SpMV uses an RTC-compiled Ascend C FP32 kernel. Host `spmv_cpu` generates the correctness reference outside the measured path. The historical `HCCL collectives`, `ACL transfers`, `SpMV compute`, and `Distributed time` fields describe the earlier host-local version.

## Historical 910B Results: Host-Local SpMV with HCCL

These records illustrate trends in the older host-local implementation. The `SpMV compute` column measures host computation. Use current measurements for the device path.

The historical host had eight Ascend 910B devices, CANN 9.0, and root-info initialization. The sweep used 2, 4, and 8 devices, `warmup=10`, and `repeat=100`. Times are in milliseconds. Speedup divides the single baseline by distributed total from the same run. All 18 cases reported zero error.

| Matrix | NPU | Single baseline | Distributed total | HCCL collectives | ACL transfers | SpMV compute | Speedup | Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U1 | 2 | 3.245658 | 3.999525 | 1.518316 | 0.633024 | 1.783645 | 0.811511x | 0 |
| U1 | 4 | 3.896933 | 3.394089 | 1.736512 | 0.568609 | 0.998530 | 1.148153x | 0 |
| U1 | 8 | 5.086354 | 7.488879 | 6.030449 | 0.654001 | 0.694621 | 0.679188x | 0 |
| U2 | 2 | 104.579143 | 71.060812 | 7.124309 | 6.965360 | 55.288437 | 1.471685x | 0 |
| U2 | 4 | 104.700471 | 57.622436 | 22.482500 | 6.173255 | 28.200138 | 1.817009x | 0 |
| U2 | 8 | 116.085353 | 47.576786 | 24.928232 | 3.923332 | 17.716705 | 2.439958x | 0 |
| L1 | 2 | 4.182283 | 4.285251 | 1.257252 | 0.735958 | 2.188731 | 0.975972x | 0 |
| L1 | 4 | 4.328189 | 3.434453 | 1.954965 | 0.438698 | 0.968112 | 1.260227x | 0 |
| L1 | 8 | 3.960008 | 8.039647 | 6.560924 | 0.719490 | 0.649091 | 0.492560x | 0 |
| L2 | 2 | 118.723548 | 66.064154 | 7.539527 | 5.787619 | 51.695203 | 1.797095x | 0 |
| L2 | 4 | 101.269589 | 47.474876 | 11.057539 | 5.972956 | 29.618490 | 2.133120x | 0 |
| L2 | 8 | 107.742704 | 51.069537 | 31.519991 | 2.900380 | 15.869139 | 2.090144x | 0 |
| B1 | 2 | 3.401670 | 3.839478 | 1.287782 | 0.660564 | 1.821255 | 0.885972x | 0 |
| B1 | 4 | 3.768352 | 3.590779 | 2.064860 | 0.513348 | 0.927784 | 1.049453x | 0 |
| B1 | 8 | 4.027293 | 8.060664 | 6.816813 | 0.525661 | 0.622236 | 0.499623x | 0 |
| B2 | 2 | 99.932560 | 74.549710 | 15.318643 | 5.982635 | 52.327858 | 1.340482x | 0 |
| B2 | 4 | 127.104311 | 55.724947 | 15.258833 | 5.886794 | 33.330564 | 2.280923x | 0 |
| B2 | 8 | 114.111645 | 53.966385 | 31.784828 | 4.067025 | 17.164223 | 2.114495x | 0 |

### Correctness

Historical error measurements verify partitioning and reconstruction for the older implementation. Revalidate the Ascend C and HCCL path in the current NPU environment using the `< 1e-6` tolerance, exit codes, and rank logs.

### Small Matrices U1/L1/B1 (Historical Host-Local Results)

These matrices have 100,000 rows and 1,000,000 nnz. For U1, local compute fell from 1.784 ms with two devices to 0.695 ms with eight, but HCCL rose from 1.518 ms to 6.030 ms and the eight-device total reached 7.489 ms. L1 and B1 show the same trend.

Four devices performed best on small matrices: 1.148× for U1, 1.260× for L1, and 1.049× for B1. Two devices were close to baseline or slightly slower. Eight devices achieved 0.49× to 0.68× because the small local workload could not amortize collective and synchronization latency.

### Large Matrices U2/L2/B2

These matrices have 1,000,000 rows and 10,000,000 nnz. Their larger computational share makes multi-device execution more beneficial:

- U2 scaled from 1.472× on two devices to 1.817× on four and 2.440× on eight. On eight, local computation dropped to 17.717 ms, offsetting 24.928 ms of collective time.
- L2 peaked on four devices at 2.133×. Eight reduced local computation to 15.869 ms, but HCCL rose from 11.058 ms to 31.520 ms and total time increased from 47.475 ms to 51.070 ms.
- B2 reached 2.281× on four devices. With eight, compute fell again, but collective time doubled to 31.785 ms and speedup fell to 2.114×.

The best device count depends on whether partitioning the work by `nnz/world_size` saves more time than the collectives add. Each rank handles fewer CSR rows as device count increases, while communication still distributes all of `x` and reconstructs all of `y`.

### Communication Overhead

For FP32, `x` and final `y` are about 0.4 MB each on small matrices and 4 MB each on large ones. Each iteration needs at least one complete `x` Broadcast and one complete `y` AllGather. Compute work is roughly proportional to `1/N`, while message scheduling, synchronization, and exchange follow different scaling.

On eight devices HCCL took 6.0–6.8 ms for U1/L1/B1 versus 0.62–0.69 ms of local compute. For L2/B2 it took 31.5–31.8 ms, roughly twice local compute. U2 still benefited because its single baseline was higher and distribution saved enough compute time.

On large matrices, historical ACL transfers took about 2.9–7.0 ms. The old path copied the broadcast vector back to the host and uploaded local `y` for AllGather. The current path keeps both vectors on-device between Broadcast and AllGather, so those historical transfer costs describe a different implementation.

### Historical Conclusions for Host-Local SpMV with HCCL

The following observations apply to the historical records:

- The earlier implementation verified HCCL communicator setup, Broadcast, AllGather, collaboration across 2, 4, and 8 ranks, and result assembly.
- All matrix and device-count combinations returned zero error in the earlier implementation.
- Four devices performed best for small matrices. On eight, communication and synchronization dominated.
- U2 peaked at 2.440× on eight devices. L2 and B2 peaked at 2.133× and 2.281× on four.
- Six devices produced a parameter error during root-info communicator initialization on the historical host. The sweep used the supported 2-, 4-, and 8-device configurations.

The current implementation uses an Ascend C FP32 row-block kernel with device-resident CSR, broadcast `x`, and local `y`. Further tuning can target initialization transfers and overlap between computation and communication.

## Outputs and Reproduction

Rank 0 reports matrix dimensions, NPU count, critical-path distributed runtime (MAX), communication time, SpMV time, speedup, and error (required `<1e-6`). Per-rank logs in `results/rank_*.log` include `Local ...` summaries.

To run the lab, load CANN, check `npu-smi info`, prepare the rank table for the communicator size, build with `HCCL_SPMV_REQUIRE_REAL=1 bash scripts/build.sh`, and run `bash scripts/run.sh --npus N --rank-table FILE`. The table above provides historical context for interpreting new results.
