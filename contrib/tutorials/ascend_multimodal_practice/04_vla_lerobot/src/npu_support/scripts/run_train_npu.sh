#!/bin/bash
# ============================================================================
# ACT SO-101 Real-Robot Data NPU Training Launch Script (trimmed from official CANN sample)
#
# This script trains an ACT policy on real SO-101 block-grasping data on Ascend NPU.
# Adapted from official CANN sample: cann-recipes-embodied-intelligence/manipulation/act/train
# Key differences: uses real-robot data (local/so101_block), single-card training, online simulation eval disabled.
#
# Prerequisites:
#   1. setup_lerobot_npu.sh has been executed (clones lerobot + applies NPU patch)
#   2. CANN environment with torch_npu is activated
#   3. resnet18 weights are cached (when offline, see SETUP_NPU.md)
#
# Usage:
#   bash src/npu_support/scripts/run_train_npu.sh act_so101_smoke   # 20-step quick verification
#   bash src/npu_support/scripts/run_train_npu.sh act_so101          # Full training
#   bash src/npu_support/scripts/run_train_npu.sh act_so101 --resume # Resume training
#   bash src/npu_support/scripts/run_train_npu.sh act_so101 --nproc 8 # Multi-card (if multiple NPUs available)
# ============================================================================
set -euo pipefail

# Ascend training performance environment variables
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ACLNN_CACHE_LIMIT=100000
export HOST_CACHE_CAPACITY=20

# ===== Path resolution (adapted to this course directory structure) =====
# Script location: src/npu_support/scripts/run_train_npu.sh
# Chapter root:    04_vla_lerobot/
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHAPTER_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"          # 04_vla_lerobot/
SRC_ROOT="$CHAPTER_ROOT/src"
CONFIG_DIR="$SCRIPT_DIR/../configs"

# lerobot source directory: defaults to src/npu_support/lerobot (cloned by setup script)
LEROBOT_ROOT="${LEROBOT_ROOT:-$SRC_ROOT/npu_support/lerobot}"

# Cache directories (avoid polluting HOME; easy to clean when CANNLab container disk is limited)
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SRC_ROOT/npu_support/.cache}"
export HF_HOME="${HF_HOME:-$SRC_ROOT/npu_support/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$SRC_ROOT/npu_support/.cache/huggingface/datasets}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$SRC_ROOT/npu_support/.cache/huggingface/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$SRC_ROOT/npu_support/.cache/huggingface/transformers}"
export TOKENIZERS_PARALLELISM=false

# ===== Argument parsing =====
NPROC=1                          # Default single card (CANNLab typically provides 1*NPU)
MASTER_PORT=29500
MODEL_TYPE=""
USE_RESUME=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --nproc)
            NPROC="$2"; shift 2 ;;
        --port)
            MASTER_PORT="$2"; shift 2 ;;
        --resume)
            USE_RESUME=true; shift ;;
        -h|--help)
            echo "Usage: $0 <config_name> [--nproc N] [--port P] [--resume]"
            echo "Examples:"
            echo "  $0 act_so101_smoke              # 20-step smoke test"
            echo "  $0 act_so101                    # Full training"
            echo "  $0 act_so101 --resume           # Resume from checkpoint"
            echo "Available configs: $(ls "$CONFIG_DIR" | sed 's/.yaml//' | tr '\n' ' ')"
            exit 0 ;;
        *)
            if [[ -z "$MODEL_TYPE" ]]; then MODEL_TYPE="$1"; shift
            else echo "Unknown argument: $1"; exit 1; fi ;;
    esac
done

if [[ -z "$MODEL_TYPE" ]]; then
    echo "Error: config name must be specified (e.g., act_so101_smoke or act_so101)"
    echo "Available configs: $(ls "$CONFIG_DIR" | sed 's/.yaml//' | tr '\n' ' ')"
    exit 1
fi

CONFIG_PATH="$CONFIG_DIR/${MODEL_TYPE}.yaml"
if [[ ! -f "$CONFIG_PATH" ]]; then
    echo "Config file does not exist: $CONFIG_PATH"
    exit 1
fi

# ===== Prerequisite checks =====
# Check if lerobot source exists (check pyproject.toml without relying on .git)
if [[ ! -f "$LEROBOT_ROOT/pyproject.toml" ]]; then
    echo "lerobot source not found: $LEROBOT_ROOT"
    echo "Please run first: bash src/npu_support/scripts/setup_lerobot_npu.sh"
    exit 1
fi

if ! python -c "import torch, torch_npu" 2>/dev/null; then
    echo "torch/torch_npu is unavailable; please ensure the CANN environment is activated and torch_npu is installed"
    exit 1
fi

if ! command -v accelerate >/dev/null 2>&1; then
    echo "accelerate is not installed; please run in the lerobot directory: pip install -e . --no-deps"
    exit 1
fi

# ===== Output directory (timestamped to avoid overwriting) =====
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="$SRC_ROOT/npu_support/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_${MODEL_TYPE}_${TIMESTAMP}.log"

RAW_OUTPUT_DIR=$(awk '/^[[:space:]]*output_dir:/{gsub(/^[[:space:]]*output_dir:[[:space:]]*/, ""); print; exit}' "$CONFIG_PATH")
RAW_JOB_NAME=$(awk '/^[[:space:]]*job_name:/{gsub(/^[[:space:]]*job_name:[[:space:]]*/, ""); print; exit}' "$CONFIG_PATH")
OUTPUT_DIR_FINAL="${RAW_OUTPUT_DIR}_${TIMESTAMP}"
JOB_NAME_FINAL="${RAW_JOB_NAME}_${TIMESTAMP}"

# ===== Construct training arguments =====
# Note: dataset.root in yaml is a relative path ../data_final resolved relative to lerobot root
# Therefore we override it with an absolute path pointing to real-robot data rather than symlinking/copying
TRAIN_ARGS=(--config_path="$CONFIG_PATH")
TRAIN_ARGS+=(--dataset.root="$SRC_ROOT/data_final")   # Point to real-robot data with an absolute path
if [[ "$USE_RESUME" == true ]]; then
    TRAIN_ARGS+=(--resume=true)
fi

# ===== accelerate launch arguments =====
ACCELERATE_ARGS=(--main_process_port "$MASTER_PORT" --num_processes "$NPROC")
if (( NPROC > 1 )); then
    ACCELERATE_ARGS+=(--multi_gpu)
fi

# ===== Launch training =====
cd "$LEROBOT_ROOT"
echo "============================================="
echo "ACT Training Launch (Ascend NPU, Real-Robot Data)"
echo "Config: $CONFIG_PATH"
echo "Data: $SRC_ROOT/data_final (local/so101_block)"
echo "Output: $OUTPUT_DIR_FINAL"
echo "Log: $LOG_FILE"
echo "NPU processes: $NPROC"
echo "Resume: $USE_RESUME"
echo "============================================="

nohup accelerate launch "${ACCELERATE_ARGS[@]}" \
    "$(command -v lerobot-train)" \
    "${TRAIN_ARGS[@]}" \
    --output_dir="$OUTPUT_DIR_FINAL" \
    --job_name="$JOB_NAME_FINAL" \
    > "$LOG_FILE" 2>&1 &
PID=$!

sleep 3
if ! ps -p "$PID" >/dev/null 2>&1; then
    echo "❌ Training failed to launch; check log: $LOG_FILE"
    tail -n 40 "$LOG_FILE" || true
    exit 1
fi

echo "✅ Training started, PID: $PID"
echo "💡 Monitor log in real time: tail -f $LOG_FILE"
echo "💡 Training artifacts saved to: $OUTPUT_DIR_FINAL"
