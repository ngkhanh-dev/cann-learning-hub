#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LAB_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OPS_DIR="$LAB_DIR/custom_ops/generated/AttentionCustom"

echo "=== Building AttentionCustom operator ==="
echo "OPS_DIR: $OPS_DIR"

# ASC cmake layout detection: compatible with CANN 9.0.0 (compiler/tikcpp) and 8.5.0 (aarch64-linux/tikcpp)
# Online Notebook environments often lack ASC_DIR or do not have the tikcpp directory in CMAKE_PREFIX_PATH;
# auto-populate them here to ensure find_package(ASC REQUIRED) works.
ASC_HOME="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
ASC_CMAKE_DIR=""
for sub in compiler/tikcpp/ascendc_kernel_cmake \
           aarch64-linux/tikcpp/ascendc_kernel_cmake \
           arm64-linux/tikcpp/ascendc_kernel_cmake; do
    cand="$ASC_HOME/$sub"
    if [ -f "$cand/ASCConfig.cmake" ] || [ -f "$cand/asc-config.cmake" ]; then
        ASC_CMAKE_DIR="$cand"
        break
    fi
done
if [ -n "$ASC_CMAKE_DIR" ]; then
    export ASC_DIR="$ASC_CMAKE_DIR"
    case ":${CMAKE_PREFIX_PATH:-}:" in
        *":$ASC_CMAKE_DIR"*) : ;;
        *) export CMAKE_PREFIX_PATH="$ASC_CMAKE_DIR${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}" ;;
    esac
    echo "ASC_DIR=$ASC_CMAKE_DIR"
fi

cd "$OPS_DIR"

# Adapt the CANN installation path in CMakePresets.json to the current $ASCEND_HOME_PATH
if [ -f CMakePresets.json ]; then
    python3 "$SCRIPT_DIR/patch_cmakepresets.py" CMakePresets.json ascend910b
fi

# Clean previous build
rm -rf build_out

# Run the build (invoke cmake --preset directly to avoid relying on preset_parse.py from the generated build.sh,
# as its path varies across CANN version layouts)
cmake -S . -B build_out --preset=default
cmake --build build_out --target binary -j$(nproc)
cmake --build build_out --target package -j$(nproc)

echo ""
echo "=== Build completed ==="
ls -la build_out/

# Find and install the .run package
RUN_FILE=$(find build_out -maxdepth 1 -name "custom_opp_*.run" -type f | head -1)
if [ -z "$RUN_FILE" ]; then
    echo "ERROR: No .run file found in build_out"
    exit 1
fi

echo ""
echo "=== Installing operator package to \${HOME}/vendors/customize ==="
chmod +x "$RUN_FILE"
bash "$RUN_FILE" --install-path="${HOME}" --quiet

echo "=== Operator package installed ==="
