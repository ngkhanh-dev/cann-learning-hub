# acl-c: Calling Ascend Operator Libraries from C and C++

This project calls the installed ACL and ops-sparse libraries directly and requires no Python or custom kernel build. Build the two examples separately:

```text
acl-c/
├── SpMV-acl/                 # ops-sparse aclsparseSpMV（CSR）
│   ├── CMakeLists.txt
│   ├── include/acl_utils.hpp
│   ├── src/main.cpp
│   ├── scripts/{build,run}.sh
│   └── results/
└── GEMM-acl/                 # ACLNN aclnnGemm（FP32）
    ├── CMakeLists.txt
    ├── include/acl_utils.hpp
    ├── src/main.cpp
    ├── scripts/{build,run}.sh
    └── results/
```

## Local Build

Without CANN, the scripts build an explicitly labeled stub to check the CMake configuration and project layout. On an Ascend host, load CANN before building the device backend:

### Installing the Matching ops-sparse Package

`ops-sparse` is packaged separately. A CANNLab image may provide the source without installing headers or shared libraries. Check the common locations first:

```bash
for root in "${OPS_SPARSE_ROOT:-}" "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}"; do
  [[ -n "$root" ]] || continue
  [[ -f "$root/include/cann_ops_sparse.h" && -f "$root/lib64/libops_sparse.so" ]] && echo "OPS_SPARSE_ROOT=$root"
done
```

If no files are found, use the ops-sparse source matching the current CANNLab image. If it is unavailable, obtain the upstream branch or tag for your CANN release. Atlas A3 (Ascend910_9362) uses the build identifier `ascend910_93`:

```bash
source "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}/set_env.sh"
git clone https://gitcode.com/cann/ops-sparse.git
cd ops-sparse
bash build.sh --pkg --soc=ascend910_93 --ops=spmv
RUN_PKG="$(find build_out -maxdepth 1 -type f -name 'cann-A3-ops-sparse-*linux*.run' -print -quit)"
test -n "$RUN_PKG"
"$RUN_PKG" --install --install-path="$HOME/Ascend"
export OPS_SPARSE_ROOT="$HOME/Ascend/cann"
test -f "$OPS_SPARSE_ROOT/include/cann_ops_sparse.h"
test -f "$OPS_SPARSE_ROOT/lib64/libops_sparse.so"
```

Use matching source, headers, libraries, and CANN releases. Consult the upstream README for the correct tag. Set `OPS_SPARSE_ROOT` to the actual installation root.

```bash
source "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}/set_env.sh"
export OPS_SPARSE_ROOT=/path/to/ops-sparse   # Replace with the actual installation directory

cd SpMV-acl && bash scripts/build.sh
cd ../GEMM-acl && bash scripts/build.sh
```

You can also specify both directories explicitly: `cmake -S . -B build -DASCEND_HOME=/path/to/ascend-toolkit -DOPS_SPARSE_ROOT=/path/to/ops-sparse`.

## Testing on a Remote Ascend Host

```bash
git clone git@gitcode.com:maeveyixue/acl-c.git
cd acl-c
source "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}/set_env.sh"
export OPS_SPARSE_ROOT=/path/to/ops-sparse

cd SpMV-acl
bash scripts/build.sh
bash scripts/run.sh --warmup 10 --repeat 100

cd ../GEMM-acl
bash scripts/build.sh
bash scripts/run.sh --m 1024 --k 1024 --n 1024 --warmup 10 --repeat 100
```

SpMV defaults to U1 from the reference `SpMV` project (100,000 × 100,000 and 1,000,000 nnz). Use `--rows`, `--cols`, and `--nnz` for other sizes. The CPU generates the CSR arrays `row_offsets/col_indices/values` and vector `x`. The program copies them to the device, creates descriptors with `aclsparseCreateCsr` and `aclsparseCreateDnVec`, calls `aclsparseSpMV`, synchronizes, and reads `y` back. Passing `nullptr` as the last argument selects default workspace. The public ops-sparse entry point is `aclsparseSpMV`.

GEMM generates FP32 `A[M,K]` and `B[K,N]` with a fixed seed and computes a CPU reference. It queries workspace and obtains an executor with `aclnnGemmGetWorkspaceSize`, allocates the workspace, executes `aclnnGemm`, then reads C back and calculates relative L2 error.

The programs report:

```text
Actual Backend=ACL/CANN ops-sparse
Device ID=0
Workspace bytes=0 (API default workspace)
Timing scope=aclsparseSpMV launch + stream synchronize
Matrix:
rows = 100000
cols = 100000
nnz = 1000000

ACL SpMV:
time = ... ms

CPU Reference Error=...
Correctness=...

Actual Backend=ACL/CANN
Device ID=0
Workspace bytes=...
Timing scope=aclnnGemm launch + stream synchronize
ACL GEMM:
  time = ... ms
M=... K=... N=...
CPU Reference Error=...
Correctness=...
```

## Device, Version, and Linkage Checks

```bash
npu-smi info
cat "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}/version.info"
find "${OPS_SPARSE_ROOT}" -maxdepth 2 -type f \( -name 'cann_ops_sparse.h' -o -name 'libops_sparse.so' \)
ldd SpMV-acl/build/bin/spmv_acl | grep -E 'ops_sparse|ascendcl|c_sec'
ldd GEMM-acl/build/bin/gemm_acl | grep -E 'opapi|ascendcl'
nm -D "${OPS_SPARSE_ROOT}/lib64/libops_sparse.so" | grep aclsparseSpMV
nm -D "${ASCEND_HOME_PATH}/lib64/libopapi.so" | grep aclnnGemm
```

If `nm` cannot find the symbol, verify the library search paths under `OPS_SPARSE_ROOT` and `ASCEND_HOME_PATH` and confirm that you loaded `set_env.sh`. Use headers and libraries from the same CANN and ops-sparse installations.

## Historical Remote Results

An earlier Ascend run used CANN 9.0.0, a fixed seed, SpMV with 100,000 × 100,000 and 1,000,000 nnz, GEMM with M=K=N=1024, 10 warm-up runs, and 100 repetitions. Use these results only as historical reference and report measurements from your current device separately.

Historical SpMV results:

```text
ACL SpMV:
time = 76.679907 ms
Correctness:
error = 7.581571451e-08
```

The error was below `1e-6`. The average ACL SpMV call, including device synchronization, took about 76.68 ms in the historical remote environment.

GEMM ：

```text
ACL GEMM:
  time = 0.056814 ms
M=1024
K=1024
N=1024
Correctness:
  error = 6.409110591e-07
```

The historical GEMM run used `cubeMathType=0` (KEEP_DTYPE, strict FP32) and passed with error below `1e-6`.

## Git Commit

```bash
git status
git add .
git commit -m "Implement ACL C API SpMV and GEMM examples"
git push origin main
```
