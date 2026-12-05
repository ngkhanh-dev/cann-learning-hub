# CMake Configuration Guide

## CMakePresets.json

### Basic Structure

```json
{
  "version": 3,
  "configurePresets": [...],
  "buildPresets": [...]
}
```

### Key Variables

| Variable | Description | Required |
|------|------|------|
| `ENABLE_BINARY_PACKAGE` | Enable binary packaging | Yes |
| `ASCEND_CANN_PACKAGE_PATH` | CANN installation path | Yes |
| `vendor_name` | Vendor name | Yes |
| `ASCEND_PRODUCT_TYPE` | Target processor model | No |

### Multiple Processor Targets

```json
{
  "cacheVariables": {
    "ASCEND_PRODUCT_TYPE": {
      "type": "STRING",
      "value": "ascend910b"
    }
  }
}
```

Supported processor targets:
- `ascend910b` - Atlas 800 training node
- `ascend310p` - Atlas 200I A2
- `ascend910c` - Atlas 900 A2

## CMakeLists.txt

### op_host CMakeLists.txt

```cmake
add_library({OPERATOR_NAME}_host SHARED
    {OPERATOR_NAME}.cpp
)

target_include_directories({OPERATOR_NAME}_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
)

target_link_libraries({OPERATOR_NAME}_host
    ${ASCEND_CANN_PACKAGE_PATH}/lib/libgraph.so
    ${ASCEND_CANN_PACKAGE_PATH}/lib/libge_runner.so
)
```

### op_kernel CMakeLists.txt

```cmake
add_library({OPERATOR_NAME}_kernel SHARED
    {OPERATOR_NAME}.cpp
)

target_include_directories({OPERATOR_NAME}_kernel PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
)

# Set compiler options
target_compile_options({OPERATOR_NAME}_kernel PRIVATE
    -fPIC
    -fno-stack-protector
)
```

## Troubleshooting

### 1. CANN Installation Missing

```
CMake Error: Could not find AscendC
```

Set the environment variable below.
```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
```

### 2. Unsupported Compiler Option

```
error: unrecognized command line option
```

Check that the compiler is GCC 7.3 or later.

### 3. Linker Error

```
undefined reference to `...`
```

Check that `target_link_libraries` lists all required libraries.
