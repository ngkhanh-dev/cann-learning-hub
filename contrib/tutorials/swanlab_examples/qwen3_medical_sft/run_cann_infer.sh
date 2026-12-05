#!/usr/bin/env bash
# Launch the unified executor from the cann-recipes-infer repository root using the models/qwen working directory
#
# Usage:
#   bash run_cann_infer.sh <yaml_filename> [cann-recipes-infer_repo_path]
#
# Examples:
#   bash run_cann_infer.sh qwen3_custom_1tp.yaml
#   bash run_cann_infer.sh qwen3_custom_1tp.yaml /mnt/workspace/gitCode/cann/cann-recipes-infer

set -euo pipefail

YAML_FILE="${1:?Please provide the YAML filename as the first argument, e.g., qwen3_custom_1tp.yaml}"
REPO_PATH="${2:-cann-recipes-infer}"

if [ ! -d "$REPO_PATH" ]; then
  echo "Error: cann-recipes-infer repository path not found: $REPO_PATH"
  exit 1
fi

cd "$REPO_PATH"

# At runtime, the unified executor executor/scripts/infer.sh switches the working directory
# to the corresponding model subdirectory (e.g., models/qwen) to read configurations and resources
bash executor/scripts/infer.sh --model qwen --yaml "$YAML_FILE"
