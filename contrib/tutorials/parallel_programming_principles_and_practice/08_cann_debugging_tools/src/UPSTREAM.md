# Sample Provenance

The standalone ASC sample is based on `cann/asc-devkit`:

- Repository: <https://gitcode.com/cann/asc-devkit>
- Path: `examples/01_simd_cpp_api/01_utilities/05_sanitizer/ms_sanitizer`
- Base commit: `ac600d5f72c72cb46cae60cfacd3f26c3bcb2491`
- License: [CANN Open Software License Agreement Version 2.0](LICENSE.asc-devkit)

The course adds five modes to the upstream Add example: baseline, memcheck, racecheck, initcheck, and synccheck.
The `operator_project_sanitizer/` project is based on this repository's standard AddCustom template. The course version adds the same four diagnostic cases and instrumentation through
`add_ops_compile_options` or `npu_op_kernel_options`.
