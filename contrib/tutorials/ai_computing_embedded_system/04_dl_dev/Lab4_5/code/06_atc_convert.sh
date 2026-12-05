#!/bin/bash
# 06_atc_convert.sh - ATC Model Conversion Script
# Lab 4.5: Deep Learning Network Deployment on Ascend Orange Pi
#
# Uses the Ascend ATC (Ascend Tensor Compiler) tool to convert
# the ONNX model into an Ascend OM (Offline Model).
#
# OM is the native model format for Ascend NPUs, deployed to run on Orange Pi.
#
# Usage (in an environment with the CANN toolchain installed):
#   bash 06_atc_convert.sh
#
# Output:
#   models/student_model.om  - Ascend Offline Model

echo "======================================================"
echo "Step 6: ATC Model Conversion (ONNX -> OM)"
echo "======================================================"

# Environment variable setup (adjust according to actual CANN installation path)
# source /usr/local/Ascend/ascend-toolkit/set_env.sh

# Input and output paths
ONNX_MODEL="./models/student_model.onnx"
OM_MODEL="./models/student_model.om"

# Check if ONNX model exists
if [ ! -f "$ONNX_MODEL" ]; then
    echo "Error: ONNX model $ONNX_MODEL does not exist"
    echo "Please run first: python 05_export_onnx.py"
    exit 1
fi

echo "Input model:  $ONNX_MODEL"
echo "Output model: $OM_MODEL"

# ATC conversion command
# --framework=5: ONNX framework
# --soc_version: SoC chip version
#   - Ascend310B: Orange Pi AIPro (Ascend 310B)
#   - Ascend910B: Ascend 910B server
# --input_shape: input tensor shape (batch_size, channels, height, width)
atc --framework=5 \
    --model="$ONNX_MODEL" \
    --output="${OM_MODEL%.om}" \
    --soc_version=Ascend310B3 \
    --input_shape="input:1,3,224,224" \
    --input_format=NCHW \
    --log=info

# Check conversion result
if [ -f "$OM_MODEL" ]; then
    echo ""
    echo "Conversion succeeded!"
    echo "OM model: $OM_MODEL"
    ls -lh "$OM_MODEL"
    echo ""
    echo "Next step: deploy the OM model to Orange Pi for inference"
    echo "  Run: python 07_acl_inference.py"
else
    echo "Conversion failed; please check the ATC logs"
    exit 1
fi
