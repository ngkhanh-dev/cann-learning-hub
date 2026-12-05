#!/bin/bash
# ============================================================
# export_om.sh - YOLOv8 ONNX -> OM Conversion Script on Ascend Orange Pi
# ============================================================
# Usage:
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   bash export_om.sh
#
# Notes:
#   1. Converts the YOLOv8n ONNX model to an OM model for Ascend 310B4
#   2. Generates both a pure OM (no AIPP) and an AIPP-OM (with AIPP preprocessing)
#   3. The SoC version of Orange Pi AIPro is Ascend310B4
# ============================================================

set -e

# === Configuration ===
ONNX_MODEL=${1:-"yolov8n.onnx"}
OUTPUT_DIR=${2:-"../output"}
AIPP_CFG="aipp_yolo.cfg"
SOC_VERSION="Ascend310B4"
INPUT_SHAPE="images:1,3,640,640"

mkdir -p "$OUTPUT_DIR"

echo "======================================================"
echo "  Ascend Orange Pi YOLOv8 OM Model Conversion"
echo "  SoC: $SOC_VERSION"
echo "  ONNX: $ONNX_MODEL"
echo "======================================================"

# === Check if ATC is available ===
if ! command -v atc &> /dev/null; then
    echo "[ERROR] atc command not found. Please source the CANN environment first:"
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

# === 1. Convert pure OM (no AIPP, float32 input) ===
echo ""
echo "[1/2] Converting pure OM (no AIPP)..."
atc \
    --model="$ONNX_MODEL" \
    --framework=5 \
    --output="$OUTPUT_DIR/yolov8n_pure" \
    --soc_version="$SOC_VERSION" \
    --input_format=NCHW \
    --input_shape="$INPUT_SHAPE" \
    --output_type=FP32 \
    --log=error

echo "[OK] Pure OM: $OUTPUT_DIR/yolov8n_pure.om"

# === 2. Convert AIPP-OM (with AIPP, uint8 input) ===
echo ""
echo "[2/2] Converting AIPP-OM (with AIPP preprocessing)..."
atc \
    --model="$ONNX_MODEL" \
    --framework=5 \
    --output="$OUTPUT_DIR/yolov8n_aipp" \
    --soc_version="$SOC_VERSION" \
    --input_format=NCHW \
    --input_shape="$INPUT_SHAPE" \
    --insert_op_conf="$AIPP_CFG" \
    --output_type=FP32 \
    --log=error

echo "[OK] AIPP-OM: $OUTPUT_DIR/yolov8n_aipp.om"

echo ""
echo "======================================================"
echo "  Conversion Complete!"
echo "  Pure OM:   $OUTPUT_DIR/yolov8n_pure.om  (float32 input, 4.69 MB)"
echo "  AIPP-OM:   $OUTPUT_DIR/yolov8n_aipp.om  (uint8 input, 1.17 MB)"
echo "======================================================"
