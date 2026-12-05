#!/bin/bash
# Orange Pi development board environment setup script
#
# Run this script to load CANN environment variables before ATC conversion and OM inference.
# Usage: source setup_env.sh

CANN_TOOLKIT_PATH="/usr/local/Ascend/ascend-toolkit"

if [ -f "${CANN_TOOLKIT_PATH}/set_env.sh" ]; then
    source "${CANN_TOOLKIT_PATH}/set_env.sh"
    echo "[OK] CANN environment loaded: ${CANN_TOOLKIT_PATH}"
else
    echo "[WARNING] CANN environment script not found: ${CANN_TOOLKIT_PATH}/set_env.sh"
    echo "          Please verify that CANN Toolkit is properly installed"
fi

export TE_PARALLEL_COMPILER=1
export MAX_COMPILE_CORE_NUMBER=1
echo "[OK] Single-process compilation configured (to prevent out-of-memory on the dev board)"

echo ""
echo "Environment Info:"
echo "  Python: $(python3 --version 2>&1)"
echo "  ATC:    $(which atc 2>/dev/null || echo 'Not found')"
echo "  NPU Info:"
npu-smi info 2>/dev/null || echo "  (Unable to retrieve NPU info)"
