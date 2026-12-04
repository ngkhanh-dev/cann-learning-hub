# msSanitizer in a Standard Operator Project

The project contains `op_host`, `op_kernel`, an operator package, and an ACLNN host application. It runs the same four diagnostic cases as the standalone ASC example. It sets kernel compilation options through the CANN operator project APIs:

```cmake
if(COMMAND add_ops_compile_options)
  add_ops_compile_options(ALL OPTIONS -sanitizer)
elseif(COMMAND npu_op_kernel_options)
  npu_op_kernel_options(ascendc_kernels ALL OPTIONS -sanitizer)
endif()
```

## Build and Run Commands

```bash
MODE=memcheck
ROOT="$PWD"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/cann-debug-operator.XXXXXX")"
trap 'chmod -R u+rwX -- "$WORK" 2>/dev/null || true; rm -rf -- "$WORK"' EXIT
BUILD="$ROOT/build-$MODE"
INSTALL="$WORK/install-$MODE"
HOST="$ROOT/test/build-$MODE"
cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DLAB05_OPERATOR_FAULT_MODE="$MODE" -DLAB05_ENABLE_SANITIZER=ON
cmake --build "$BUILD" --target binary package -j
mkdir -p "$INSTALL"
"$BUILD"/custom_opp_*.run --install-path="$INSTALL"
cmake -S "$ROOT/test" -B "$HOST" -DCMAKE_SKIP_RPATH=TRUE \
  -DLAB05_CUSTOM_OPP_ROOT="$INSTALL"
cmake --build "$HOST" -j
export ASCEND_CUSTOM_OPP_PATH="$INSTALL/vendors/customize"
export LD_LIBRARY_PATH="$INSTALL/vendors/customize/op_api/lib:${LD_LIBRARY_PATH:-}"
set +e
timeout 300 mssanitizer --tool="$MODE" "$HOST/execute_add_msanitizer" 2>&1 | tee "$BUILD/mssanitizer.log"
RC="${PIPESTATUS[0]}"
set -e
echo "mssanitizer exit_code=$RC log=$BUILD/mssanitizer.log"
```

Set `MODE` to `memcheck`, `racecheck`, `initcheck`, or `synccheck`. The expected diagnostics are `illegal write`, `Potential RAW hazard`, `uninitialized read`, and `Unpaired set_flag`, respectively.
Record the exit code.
Report `EXPECTED_DIAGNOSTIC` only when the log also matches the expected diagnostic for the selected mode.

> The default build includes operator artifacts for 910B (`ascend910b`) and A3 (`ascend910_93`, the target identifier for Ascend910_9362).
> To build for a single target, override the default at configuration time with
> `-DASCEND_COMPUTE_UNIT=ascend910b` or `-DASCEND_COMPUTE_UNIT=ascend910_93`.
