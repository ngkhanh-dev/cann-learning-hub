# Debugging Lab Source Code

- `add_sanitizer.asc` and `CMakeLists.txt` form a standalone ASC executable.
- `operator_project_sanitizer/` contains a standard operator project with `op_host`, `op_kernel`, an operator package, and an ACLNN host application.
- `UPSTREAM.md` and `LICENSE.asc-devkit` document the sample's origin and license.

Run the standalone ASC example:

```bash
MODE=memcheck
cmake -S . -B build-$MODE -DLAB05_FAULT_MODE=$MODE -DLAB05_ENABLE_SANITIZER=ON
cmake --build build-$MODE -j
mssanitizer --tool=$MODE ./build-$MODE/lab05_add_sanitizer
```

Set `MODE` to `racecheck`, `initcheck`, or `synccheck` as needed. The fault-injection sample may return a nonzero exit code. Record the exit code and check for the diagnostic expected for the selected mode.
When the diagnostic matches, record `EXPECTED_DIAGNOSTIC`. The standard operator project commands are documented in
`operator_project_sanitizer/README.md`.

For msDebug, inspect `/proc/debug_switch` and `/dev/drv_debug` in read-only mode. Leave permissions, ownership, and the system debug switch as configured.
If access is insufficient, record `BLOCKED`.
