# Reduction Operators and Priority Queues: 910B Platform Guide

## Requirements

| Component | Requirement |
|------|------|
| Processor | Huawei Ascend 910B (Ascend910B) |
| CANN SDK | 8.0+ / 9.0+ (ascend-toolkit / cann) |
| Python | 3.8 or later with NumPy |
| Build tools | CMake and GCC |

## Running the Lab

```bash
# 1. Load CANN using the actual installation path
source /home/developer/Ascend/cann-9.0.0/set_env.sh
# Alternatively
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# msopgen must be able to read the CANN vendor registry. Contact the administrator if access is restricted.
# Leave ownership and permissions on the shared CANN directory as configured.
test -r "${ASCEND_HOME_PATH}/opp/vendors/config.ini" || {
  echo "Cannot read ${ASCEND_HOME_PATH}/opp/vendors/config.ini" >&2
  exit 1
}

# 2. Enter the lab directory
cd src/reduce_lab

# 3. Build the operators (TARGET=ascend910b selects BLOCK_DIM=20 automatically)
TARGET=ascend910b bash scripts/build_ops.sh

# 4. Set the custom OPP path for this lab
source scripts/env_custom_opp.sh

# 5. Build the runner
bash scripts/build_runner.sh

# 6. Generate the test data
python3 scripts/gen_data.py --num_tokens 1024 --top_k 4

# 7. Run the benchmark
aclnn_runner/build/main_reduce_benchmark data 1024 4
```

## Expected Output

```
=== Reduce Operator Lab Benchmark ===
N=1024 K=4 BLOCK_DIM=20
Timing: aclrtEvent, 3 warmup + 10 timed iterations

[ReduceSum]  time=0.0XX ms  result=43.3495  ref=43.3750  error=0.0255  PASS
[ReduceMax]  time=0.0XX ms  result=4.0820   ref=4.0820   error=0.0000  PASS
[TopK]       time=0.0XX ms
  result values: 4.0820 3.6641 2.9141 2.9043
  result indices: 857 908 5 521
  ref values:    4.0820 3.6641 2.9141 2.9043
  ref indices:   857 908 5 521
  PASS

=== Done ===
```

## 910B and 310B Differences

| Item | 310B | 910B |
|------|------|------|
| AI Core count | 8 | 20+ |
| BLOCK_DIM | 8 | 20 |
| UB capacity | ~256 KB per core | ~512 KB per core |
| Cube Core | Absent | Present |
| Build command | `TARGET=ascend310b bash scripts/build_ops.sh` | `TARGET=ascend910b bash scripts/build_ops.sh` |

## Implementation Notes

1. **Automatic BLOCK_DIM**. `build_ops.sh` updates the host source based on TARGET: 8 for 310B and 20 for 910B.
2. **Cache-line isolation**. Each AI Core writes its partial Reduce or TopK result to a dedicated 64-byte slot. The host reads the first element of each slot to combine the results and avoid multicore DCache writeback contention.
3. **Python**. Use Python 3.8 or later and install NumPy with `pip3 install numpy`.
4. **First build**. Initial compilation of the kernel with TBE takes about 2–3 minutes.
5. **Numerical validation**. FP16 accumulation in ReduceSum can introduce a small error of about 0.025.

## Stability Check

After the first successful run, repeat the benchmark 50 times with identical input data. All three operators should report `PASS` on every run.

```bash
mkdir -p data/output
for i in $(seq 1 50); do
  aclnn_runner/build/main_reduce_benchmark data 1024 4 | tee "data/output/reduce_run_${i}.log"
done
! grep -R "FAIL" data/output/reduce_run_*.log
```

## Cleanup

```bash
cd src/reduce_lab
rm -rf custom_ops/generated aclnn_runner/build data/input data/output
```
