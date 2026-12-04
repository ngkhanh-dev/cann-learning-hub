# 910B Platform Guide

## Target Platform

The lab targets Ascend 910B by default. After generating the operator project, `scripts/build_ops.sh` uses TARGET to set the host block dimension to 16 for 910B. The 310B build uses `BLOCK_DIM=8`. Both platforms have been verified on-device.

## Running the Lab

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
cd src/moe_sort_lab

# msopgen must be able to read the CANN vendor registry. Contact the administrator if access is restricted.
# Leave ownership and permissions on the shared CANN directory as configured.
test -r "${ASCEND_HOME_PATH}/opp/vendors/config.ini" || {
  echo "Cannot read ${ASCEND_HOME_PATH}/opp/vendors/config.ini" >&2
  exit 1
}

TARGET=ascend910b bash scripts/build_ops.sh
# Load the lab-specific custom OPP path
source scripts/env_custom_opp.sh
bash scripts/build_runner.sh

python3 scripts/gen_data.py \
  --num_tokens 1024 \
  --num_experts 64 \
  --hidden_size 128 \
  --top_k 2

aclnn_runner/build/main_benchmark data 1024 128 2
aclnn_runner/build/main_full_pipeline_benchmark data 1024 128 2
```

## 910B and 310B Differences

| Item | 310B | 910B |
|------|------|------|
| Build target | `ascend310b` | `ascend910b` |
| Example BLOCK_DIM | 8 | 16 |
| Build command | `TARGET=ascend310b bash scripts/build_ops.sh` | `TARGET=ascend910b bash scripts/build_ops.sh` |
| Kernel partitioning | Uses `tokensPerCore` and `rowsPerCore` from tiling | Same tiling parameters, with no processor-specific branches in the kernel |

The kernel reads its partitions from tiling data. The host calls `SetBlockDim` and assigns a token or row range to each core. Adapt 910B builds through the target configuration and host tiling.

## Implementation Notes

1. The lab fixes `top_k=2`. Use the same setting for test data generation and the runner.
2. `main_full_pipeline_benchmark` reports the time spent constructing `sortedOrder` on the host separately from AI Core kernel time.
3. The example uses identity data for `expertOut`, isolating routing and token movement from expert FFN computation.
4. The first build prepares the custom operator project automatically. Then build the runner and launch the benchmark.
5. The full pipeline marks the ACL executor as repeatable for the TopK timing loop. All other operators release their executors immediately after execution.

## Revalidation

Build and run from a regular development account using the lab-specific OPP path. Run the complete workflow three times and check that `main_benchmark` returns matching indices for all three routing methods and `verify_full_pipeline.py` reports `PASS` for topk, quicksort, and heapsort.
