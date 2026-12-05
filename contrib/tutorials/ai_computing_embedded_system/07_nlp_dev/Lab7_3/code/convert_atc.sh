#!/bin/bash
# ============================================================
# Qwen1.5-0.5B-Chat ONNX -> OM Model Conversion Script (Ascend Orange Pi 310B)
# ============================================================
# Usage Instructions:
#   1. Ensure the full CANN 9.0 toolkit is installed (not runtime-only)
#   2. Ensure environment variables are configured: source ~/.bashrc (including CANN environment)
#   3. Run from the project root directory: bash convert_atc.sh
# ============================================================

# Configure CANN environment variables (adjust according to actual installation path)
# source /usr/local/Ascend/ascend-toolkit/set_env.sh

echo "============================================"
echo "  ATC Model Conversion: ONNX -> OM (Ascend310B)"
echo "============================================"

# Create output directory
mkdir -p ./om_export

# Inspect ONNX model information
echo "[1/2] ONNX Model Info:"
echo "  Path: ./onnx_export/qwen_merged.onnx"
ls -lh ./onnx_export/qwen_merged.onnx

# ============================================================
# Key Correction Notes:
#   The original command used --soc_version=Ascend910B3 (incorrect!)
#   Orange Pi uses the Ascend 310B SoC
#   Change to --soc_version=Ascend310B4
#
#   If the exported model includes position_ids as an input,
#   append position_ids:1,32 to --input_shape
# ============================================================

# Execute ATC conversion
echo ""
echo "[2/2] Starting ATC conversion..."
atc --framework=5 \
    --model='./onnx_export/qwen_merged.onnx' \
    --output='./om_export/qwen_merged' \
    --soc_version=Ascend310B4 \
    --input_shape='input_ids:1,32;attention_mask:1,32' \
    --log=error

# Check conversion result
if [ -f "./om_export/qwen_merged.om" ]; then
    echo ""
    echo "============================================"
    echo "  Conversion succeeded!"
    echo "============================================"
    ls -lh ./om_export/qwen_merged.om
    echo ""
    echo "You can now run: python3 qwen1.5-0.5b-chat.py"
else
    echo ""
    echo "============================================"
    echo "  Conversion failed; please check the error logs"
    echo "============================================"
    echo "Common issues:"
    echo "  1. Mismatched soc_version -> verify the SoC model (Ascend310B3 or Ascend310B4)"
    echo "  2. Missing position_ids in input_shape -> inspect the ONNX model input nodes"
    echo "  3. Out of memory -> increase swap space or reduce seq_len"
    echo "  4. CANN environment not configured -> run source set_env.sh"
fi
