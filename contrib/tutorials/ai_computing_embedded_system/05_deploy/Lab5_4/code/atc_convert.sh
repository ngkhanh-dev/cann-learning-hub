#!/bin/bash
# ATC Model Conversion Script: ONNX -> OM
#
# Run on the Orange Pi development board to convert ONNX models under the models directory
# into OM models under the output directory.
# Target SoC: Ascend310B4 (Orange Pi)
#
# Usage:
#   bash atc_convert.sh              # Convert all ONNX models
#   bash atc_convert.sh fp32         # Convert FP32 model only
#   bash atc_convert.sh pruned       # Convert pruned model only

set -e

SOC_VERSION="Ascend310B4"
MODEL_DIR="../models"
OUTPUT_DIR="../output"

mkdir -p "$OUTPUT_DIR"

convert_model() {
    local name=$1
    local onnx_file="$MODEL_DIR/${name}.onnx"
    local output_prefix="$OUTPUT_DIR/${name}"

    echo "============================================================"
    echo "ATC Conversion: ${name}.onnx -> ${name}.om"
    echo "============================================================"

    if [ ! -f "$onnx_file" ]; then
        echo "[ERROR] ONNX file does not exist: $onnx_file"
        return 1
    fi

    atc \
        --framework=5 \
        --model="$onnx_file" \
        --output="$output_prefix" \
        --soc_version="$SOC_VERSION" \
        --input_format=NCHW \
        --input_shape="input:1,1,28,28" \
        --log=error

    local om_file="${output_prefix}.om"
    if [ -f "$om_file" ]; then
        local size=$(du -h "$om_file" | cut -f1)
        echo "[SUCCESS] OM model generated: $om_file (${size})"
    else
        echo "[FAILED] OM model was not generated"
        return 1
    fi
    echo ""
}

echo "============================================================"
echo "ATC Model Conversion (Target: ${SOC_VERSION})"
echo "============================================================"
echo "ONNX model directory: $MODEL_DIR"
echo "OM output directory:  $OUTPUT_DIR"
echo ""

TARGET=${1:-all}

if [ "$TARGET" = "all" ] || [ "$TARGET" = "fp32" ]; then
    convert_model "simplecnn_mnist_fp32"
fi

if [ "$TARGET" = "all" ] || [ "$TARGET" = "pruned" ]; then
    convert_model "simplecnn_mnist_pruned"
fi

echo "============================================================"
echo "All ATC conversions completed"
echo "============================================================"
ls -lh "$OUTPUT_DIR"/*.om 2>/dev/null || echo "No OM files found"
