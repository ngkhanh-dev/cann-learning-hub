#!/bin/bash
# Build and run the MoeRouterFused correctness test
# Usage: bash run.sh <case_dir> [--device <id>] [--dump <prefix>] [--bench <iters>]
# case_dir supports relative paths (resolved against the caller's current directory and converted to an absolute path internally)
set -e

# Convert the case directory argument to an absolute path before cd-ing into test/
if [ -n "${1:-}" ]; then
    CASE_ARG="$(realpath -m "$1")"
    set -- "$CASE_ARG" "${@:2}"
fi

CUSTOM_OP_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_OUT="$CUSTOM_OP_ROOT/build_out"
TEST_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "[ERROR] ASCEND_HOME_PATH is not set" >&2
    exit 1
fi

# ---- Deploy operator package to build_out/opp_pkg as ASCEND_CUSTOM_OPP_PATH ----
PKG_SRC="$BUILD_OUT/_CPack_Packages/Linux/External/custom_opp_ubuntu_aarch64.run/packages/vendors/customize"
DEPLOY="$BUILD_OUT/opp_pkg"
if [ ! -d "$PKG_SRC/op_api" ]; then
    echo "[ERROR] package not found at $PKG_SRC, run build.sh first" >&2
    exit 1
fi
rm -rf "$DEPLOY"
mkdir -p "$DEPLOY"
cp -r "$PKG_SRC/." "$DEPLOY/"

export ASCEND_CUSTOM_OPP_PATH="$DEPLOY"
export LD_LIBRARY_PATH="$DEPLOY/op_api/lib:$DEPLOY/op_impl/ai_core/tbe/op_tiling:$DEPLOY/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$DEPLOY/op_proto/lib/linux/aarch64:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH}"

# ---- Build test program ----
mkdir -p "$TEST_DIR/build"
cd "$TEST_DIR/build"
cmake .. -DCMAKE_BUILD_TYPE=Release > /dev/null
make -j"$(nproc)" > /dev/null

# ---- Run ----
cd "$TEST_DIR"
./build/execute_moe_router_fused "$@"
