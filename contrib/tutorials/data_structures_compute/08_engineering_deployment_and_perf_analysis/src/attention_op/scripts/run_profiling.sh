#!/bin/bash
# Run msProf on-device performance profiling for multiple seq_len values
# Usage: bash scripts/run_profiling.sh [seq_len ...] [--output DIR]
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LAB_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RUNNER="$LAB_DIR/aclnn_runner/build/main_attention_benchmark"
DATA_DIR="$LAB_DIR/data"

SEQ_LENS=()
OUTPUT_DIR="$LAB_DIR/prof"
while [ $# -gt 0 ]; do
    case "$1" in
        --output) OUTPUT_DIR="$2"; shift 2 ;;
        *) SEQ_LENS+=("$1"); shift ;;
    esac
done
if [ ${#SEQ_LENS[@]} -eq 0 ]; then SEQ_LENS=(512 1024 2048 4096); fi

if [ ! -f "$RUNNER" ]; then
    echo "runner is not built; please run bash scripts/build_runner.sh first"
    exit 1
fi

for seq_len in "${SEQ_LENS[@]}"; do
    echo "=== seq_len=$seq_len msprof profiling ==="
    out="$OUTPUT_DIR/prof_$seq_len"
    rm -rf "$out"; mkdir -p "$out"
    source "$SCRIPT_DIR/env_custom_opp.sh"
    msprof op --output="$out" "$RUNNER" "$DATA_DIR" "$seq_len" 2>&1 | tail -8
done
echo "Profiling completed; reports are in $OUTPUT_DIR"
