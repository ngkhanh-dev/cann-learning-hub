# Distributed SpMV with HCCL and Ascend C Lab Guide

## 1. Compute and Communication Backends

The project uses ACL and HCCL device buffers for Broadcast and AllGather, with an Ascend C RTC kernel on each rank computing local CSR SpMV. The path is host input → H2D → HCCL Broadcast on-device → local Ascend C SpMV on-device → HCCL AllGather on-device → D2H → CPU reference comparison. The results must show both `Actual Compute Backend=Ascend C FP32 RTC` and `Communication Backend=ACL+HCCL`.

## 2. Identifying Communication Addresses

Before using a rank table, identify the local server IP and each device's HCCN IP:

```bash
hostname -I
for d in 0 1 2 3; do hccn_tool -i "$d" -ip -g; done
export SERVER_IP="<ACTUAL_LOCAL_SERVER_IP>"
export DEVICE_IPS_2="<device0_ip> <device1_ip>"
export DEVICE_IPS_4="<device0_ip> <device1_ip> <device2_ip> <device3_ip>"
```

On a single node without `hccn_tool`, leave the three variables unset so the runner uses root-info initialization. If only some variables are set, the notebook ignores them and uses root-info.

## 3. Building and Running

```bash
cd src/hccl_spmv
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHCCL_SPMV_STUB=OFF
cmake --build build -j
python3 scripts/generate_rank_table.py \
  --server-ip <ACTUAL_MANAGEMENT_OR_SERVER_IP> \
  --device-ip <HCCN_DEVICE_IP_0> <HCCN_DEVICE_IP_1> \
  --output rank_table_2p.json
bash scripts/run_scaling.sh --rank-table rank_table_2p.json \
  --npus-list 2 --matrix U1 --warmup 3 --repeat 10
```

After configuring, verify that CMake reports `HCCL backend=1`. Missing dependencies cause the device build to fail. Explicit `-DHCCL_SPMV_STUB=ON` builds a host stub for workflow checks. For 2 or 4 NPUs, use the matching `rank_table_2p.json` or `rank_table_4p.json`, respectively. A single-node run can omit the table and use root-info. For scaling comparisons, keep the matrix, warm-up count, and repetition count fixed. Compare the maximum relative error with the single-rank CPU SpMV reference using `1e-6` as the tolerance.

## 4. Reporting and Analysis

Record the rank ID, device ID, and world size for each rank. Separate compute, HCCL communication, transfer, and total time. Report measurements from the current run.

| Ranks/Devices | Compute backend | Comm backend | Compute (ms) | HCCL (ms) | Transfer (ms) | Total (ms) | Error |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Ascend C RTC | | | | | | |
| 2 | Ascend C RTC | ACL+HCCL | | | | | |
| 4 | Ascend C RTC | ACL+HCCL | | | | | |

Exercise: Explain how HCCL communication, synchronization, and load imbalance can limit scaling as NPU count increases.
