#!/bin/bash
# ============================================================================
# LeRobot Ascend NPU Environment Setup Script (Lab 4 Real-Robot Data Edition)
#
# Adapted from setup.sh in the official CANN sample cann-recipes-embodied-intelligence:
#   - Clones lerobot into src/npu_support/lerobot (instead of a three-level workspace)
#   - Checks out the officially verified pinned commit
#   - Applies the NPU training patch (enabling the ascend device in LeRobot)
#   - Installs ACT training dependencies (omits gym-aloha simulation package, unnecessary for real-robot data)
#   - Reuses torch / torch_npu from the active environment (no hardcoded download URLs)
#
# Prerequisites:
#   1. CANNLab CANN environment is activated (with mindspore or torch_npu)
#   2. CANN environment variables are sourced: source /usr/local/Ascend/ascend-toolkit/set_env.sh
#
# Usage:
#   bash src/npu_support/scripts/setup_lerobot_npu.sh
#   bash src/npu_support/scripts/setup_lerobot_npu.sh --skip-torch-check   # Skip torch check
# ============================================================================
set -euo pipefail

# ===== Paths =====
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"                # 04_vla_lerobot/src
LEROBOT_ROOT="$SRC_ROOT/npu_support/lerobot"
PATCH_PATH="$SCRIPT_DIR/../patches/lerobot_ascend_train_common.patch"

# Officially verified lerobot commit (the patch is authored against this commit)
LEROBOT_COMMIT="58f70b6bd370864139a3795ac3497a9eae8c42d5"

SKIP_TORCH_CHECK=false

# ===== ACT training dependencies (gym-aloha simulation package omitted for real-robot data) =====
BASE_DEPS=(
    "datasets>=4.0.0,<4.2.0"
    "diffusers>=0.27.2,<0.36.0"
    "huggingface-hub[hf-transfer,cli]>=0.34.2,<0.36.0"
    "accelerate>=1.10.0,<2.0.0"
    "setuptools>=71.0.0,<81.0.0"
    "cmake>=3.29.0.1,<4.2.0"
    "einops>=0.8.0,<0.9.0"
    "opencv-python-headless>=4.9.0,<4.13.0"
    "av>=15.0.0,<16.0.0"
    "jsonlines>=4.0.0,<5.0.0"
    "packaging>=24.2,<26.0"
    "pynput>=1.7.7,<1.9.0"
    "pyserial>=3.5,<4.0"
    "wandb>=0.20.0,<0.22.0"
    "draccus==0.10.0"
    "gymnasium>=1.1.1,<2.0.0"
    "rerun-sdk>=0.24.0,<0.27.0"
    "deepdiff>=7.0.1,<9.0.0"
    "imageio[ffmpeg]>=2.34.0,<3.0.0"
    "termcolor>=2.4.0,<4.0.0"
    "torchcodec>=0.1.0"          # Video decoding (also required for real-robot mp4 files)
)

# ===== Argument parsing =====
while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-torch-check) SKIP_TORCH_CHECK=true; shift ;;
        -h|--help)
            echo "Usage: $0 [--skip-torch-check]"
            echo "  --skip-torch-check  Skip the torch/torch_npu import verification at the end"
            exit 0 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

command -v git >/dev/null 2>&1 || { echo "Error: git is required"; exit 1; }
command -v python >/dev/null 2>&1 || { echo "Error: python is required"; exit 1; }
command -v pip >/dev/null 2>&1 || { echo "Error: pip is required"; exit 1; }

mkdir -p "$SRC_ROOT/npu_support"

# ===== 1. Fetch lerobot source (pinned commit 58f70b6b) =====
# GitHub can be unstable on CANNLab, so fetch from the lerobot-source branch of this course's GitCode repo
# (lerobot source has been pre-uploaded to the lerobot-source branch of gcw_rz2GAHA1/cann-learning-hub-zy)
GITCODE_LEROBOT_URL="https://gitcode.com/gcw_rz2GAHA1/cann-learning-hub-zy.git"
LEROBOT_BRANCH="lerobot-source"
# Path of lerobot source within the repo (for sparse checkout)
LEROBOT_REPO_PATH="contrib/tutorials/ascend_multimodal_practice/04_vla_lerobot/src/npu_support/lerobot"

cd "$SRC_ROOT/npu_support"

if [[ -d "$LEROBOT_ROOT/src/lerobot" ]]; then
    echo "[INFO] lerobot source already exists: $LEROBOT_ROOT"
else
    echo "[INFO] Downloading lerobot source from GitCode (commit $LEROBOT_COMMIT)"
    echo "[INFO] Using sparse checkout to fetch only the lerobot directory (~3MB, stable network on GitCode)"
    # Use a temporary directory for sparse checkout
    TMP_CLONE=$(mktemp -d)
    cd "$TMP_CLONE"
    git init -q
    git remote add origin "$GITCODE_LEROBOT_URL"
    git config core.sparseCheckout true
    echo "$LEROBOT_REPO_PATH" > .git/info/sparse-checkout
    if ! timeout 180 git fetch origin "$LEROBOT_BRANCH" --depth=1 2>&1; then
        echo "[ERROR] Failed to fetch from GitCode; please check network connectivity"
        rm -rf "$TMP_CLONE"
        exit 1
    fi
    git checkout -q "$LEROBOT_BRANCH"
    # Copy to target location
    mkdir -p "$LEROBOT_ROOT"
    cp -R "$LEROBOT_REPO_PATH"/* "$LEROBOT_ROOT"/ 2>/dev/null
    cp -R "$LEROBOT_REPO_PATH"/.[!.]* "$LEROBOT_ROOT"/ 2>/dev/null || true
    cd "$SRC_ROOT/npu_support"
    rm -rf "$TMP_CLONE"
    echo "[INFO] ✅ lerobot source downloaded to $LEROBOT_ROOT"
fi

# ===== 2. Apply NPU patch =====
# Enter lerobot directory to apply patch (patch paths are relative to lerobot root)
cd "$LEROBOT_ROOT"
if [[ ! -f "$PATCH_PATH" ]]; then
    echo "[ERROR] Patch file does not exist: $PATCH_PATH"
    exit 1
fi
# Use patch command (does not rely on .git; more portable than git apply)
# Check first whether it has already been applied (reverse dry-run)
if patch --dry-run -R -p1 < "$PATCH_PATH" >/dev/null 2>&1; then
    echo "[INFO] Patch already applied, skipping: $(basename "$PATCH_PATH")"
elif patch --dry-run -p1 < "$PATCH_PATH" >/dev/null 2>&1; then
    echo "[INFO] Applying NPU patch: $(basename "$PATCH_PATH")"
    patch -p1 < "$PATCH_PATH"
else
    echo "[ERROR] Patch cannot be applied cleanly. Please ensure lerobot source is intact and unmodified."
    exit 1
fi

# ===== 3. Install training dependencies (without modifying existing torch/torch_npu) =====
cd "$LEROBOT_ROOT"
echo "[INFO] Installing ACT training dependencies (preserving current torch stack)"
pip install "${BASE_DEPS[@]}"
pip install -e . --no-deps

# ===== 4. Verify torch / torch_npu =====
if [[ "$SKIP_TORCH_CHECK" == true ]]; then
    echo "[WARN] Skipping torch/torch_npu verification as requested"
elif python -c "import torch, torch_npu" >/dev/null 2>&1; then
    echo "[INFO] ✅ torch / torch_npu available"
else
    cat >&2 <<MSG
[ERROR] torch / torch_npu is still unavailable.

This script does not hardcode torch_npu download URLs because valid wheel combinations depend on host architecture, CANN version, and the Ascend software stack.

Two ways to resolve this:
  1. Activate a verified Ascend training environment first (CANNLab's cann_py311 kernel usually has it pre-installed), then re-run this script.
  2. Manually install matching torch / torch_npu wheels and re-run:
     pip install /path/to/torch.whl /path/to/torch_npu.whl

Once confirmed working, you may pass --skip-torch-check to skip this check.
MSG
    exit 1
fi

cat <<MSG

[SUCCESS] ✅ LeRobot Ascend NPU training environment is ready.

lerobot path:   $LEROBOT_ROOT
Pinned commit:  $LEROBOT_COMMIT
Patch file:     $PATCH_PATH
Python:         $(python -V 2>&1)

Next steps:
  1. If the machine has no internet access, pre-cache resnet18 weights (see SETUP_NPU.md)
  2. Run the smoke test to verify the pipeline:
     bash src/npu_support/scripts/run_train_npu.sh act_so101_smoke
  3. After the smoke test passes, run full training:
     bash src/npu_support/scripts/run_train_npu.sh act_so101
MSG
