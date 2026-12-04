# ACL C/C++ GEMM and SpMV Lab Guide

## 1. Objective and Required Backend

Run GEMM and sparse SpMV through ACL and CANN. Configure the device build with `-DACL_C_STUB=OFF`. That path fails if CANN, ops-sparse, or the device is missing. Report host stub runs separately from hardware runs.

The lifecycle is `aclInit` → `aclrtSetDevice` → `aclrtCreateStream` → device allocation and H2D transfer → tensor or sparse descriptors → workspace query and allocation (GEMM only) → execution → `aclrtSynchronizeStream` → D2H transfer → descriptor, memory, stream, device, and ACL cleanup.

GEMM calls `aclnnGemmGetWorkspaceSize`, allocates workspace, calls `aclnnGemm`, and synchronizes. SpMV creates descriptors with `aclsparseCreateCsr` and `aclsparseCreateDnVec`, calls `aclsparseSpMV`, synchronizes, reads back, and compares against `cpu_spmv`. Pass `nullptr` as the final SpMV argument for default workspace and expect `Workspace bytes=0 (API default workspace)`.

## 2. Installing the Matching ops-sparse Package

`ops-sparse` is distributed separately. A CANNLab image may provide the source without installing its headers and shared libraries. Check the usual locations first:

```bash
for root in "${OPS_SPARSE_ROOT:-}" "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}"; do
  [[ -n "$root" ]] || continue
  [[ -f "$root/include/cann_ops_sparse.h" && -f "$root/lib64/libops_sparse.so" ]] && echo "OPS_SPARSE_ROOT=$root"
done
```

If the check returns nothing, use the image's matching `ops-sparse` source if available. Otherwise, obtain the official branch or tag matching the running CANN version. Atlas A3 (Ascend910_9362) uses the official build identifier `ascend910_93`:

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

Keep the source, headers, libraries, and CANN release compatible. Follow the upstream README for the image's corresponding tag. Set `OPS_SPARSE_ROOT` to the actual ops-sparse installation root.

## 3. Building and Running the Examples

```bash
source "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}/set_env.sh"

cd src/acl_operator_calls/GEMM-acl
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DACL_C_STUB=OFF
cmake --build build -j
./build/bin/gemm_acl --m 512 --n 512 --k 512 --warmup 3 --repeat 10 --device 0

cd ../SpMV-acl
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DACL_C_STUB=OFF
cmake --build build -j
./build/bin/spmv_acl --rows 4096 --cols 4096 --nnz 65536 --warmup 3 --repeat 10 --device 0
```

## 4. Validation, Performance, and Exercise

For each run, record `Actual Backend` (`ACL/CANN ops-sparse` or `ACL/CANN`), device ID, `ACL SpMV time` or `ACL GEMM time` including stream synchronization, and relative L2 error against the CPU reference. Check the process exit code first and use the program's `1e-6` correctness tolerance.

| Operator | Actual backend | Device | ACL time (ms) | CPU reference error | Pass |
|---|---:|---:|---:|:---:|:---:|
| GEMM | | | | | |
| SpMV | | | | | |

Exercise: Explain why timing includes stream synchronization, why GEMM queries and allocates workspace through `aclnnGemmGetWorkspaceSize`, and why SpMV passes `nullptr` for default workspace. Solutions are in `answer/`.
