# ============================================================================
# Direct Ascend C Kernel Launch Script - rope_optimized
# Build -> Generate test data -> Run -> Accuracy verification
#
# Usage:
#   bash run.sh              # Full pipeline (including build)
#   bash run.sh --skip-build # Skip build and reuse existing artifacts
#   bash run.sh --torch      # Skip executable path and run PyTorch path only
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

OP_NAME="rope_optimized"

SKIP_BUILD=0
TORCH_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
        --torch)      TORCH_ONLY=1 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== [1/4] Configure CANN environment ==="
[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH is not set; please configure the CANN environment first"
source "${ASCEND_HOME_PATH}/set_env.sh" || die "Failed to execute set_env.sh"

if [ "${TORCH_ONLY}" -eq 1 ]; then
    echo "=== PyTorch path verification ==="
    mkdir -p build
    cd build
    python3 ../scripts/test_torch.py || die "PyTorch path verification failed"
    echo "=== Done ==="
    exit 0
fi

if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/${OP_NAME}" ] || die "--skip-build specified, but build/${OP_NAME} does not exist; please run a full build first"
    echo "=== [2/4] Skip build (reuse existing artifacts) ==="
else
    echo "=== [2/4] Build ==="
    mkdir -p build
    cd build
    cmake -DASC_DIR="${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake" .. || die "cmake configuration failed"
    make -j4  || die "make build failed"
    cd ..
fi

echo "=== [3/4] Generate test data ==="
cd build
# Uses small-scale FP32 data by default (B=2, S=8, H=2, D=64), matching defaults in main
# main also supports CLI overrides: ./rope_optimized <B> <S> <H> <D> <dtype>
python3 ../scripts/gen_data.py || die "gen_data.py execution failed"

echo "=== [4/4] Run Kernel ==="
rm -f output/output.bin
"./${OP_NAME}" || die "Kernel execution failed (exit code $?)"
[ -f output/output.bin ] || die "output.bin does not exist after kernel execution (silent failure)"

echo "=== Accuracy verification ==="
python3 ../scripts/verify_result.py output/output.bin output/golden.bin \
    || die "Accuracy verification failed (verify_result.py returned non-zero)"

echo "=== PyTorch path verification ==="
python3 ../scripts/test_torch.py \
    || die "PyTorch path verification failed (test_torch.py returned non-zero)"

echo "=== Done ==="
exit 0
