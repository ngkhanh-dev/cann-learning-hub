#!/bin/bash
# One-click run script for Ascend Orange Pi 310B
# Usage: bash run_orangepi.sh [stage]
#   stage: 1=add 8-core, 2=add 32-core, 3=three-vector add, 4=mul, all=run all

cd "$(dirname "$0")"

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true

case "${1:-all}" in
    1)
        echo "===== Stage 1: Two-Vector Addition (8 Cores) ====="
        python3 add_8core_orangepi.py
        ;;
    2)
        echo "===== Stage 2: Two-Vector Addition (32 Cores) ====="
        python3 add_32core_orangepi.py
        ;;
    3)
        echo "===== Stage 3: Three-Vector Addition ====="
        python3 add3_orangepi.py
        ;;
    4)
        echo "===== Stage 4: Two-Vector Multiplication ====="
        python3 mul_orangepi.py
        ;;
    all)
        echo "===== Stage 1: Two-Vector Addition (8 Cores) ====="
        python3 add_8core_orangepi.py
        echo ""
        echo "===== Stage 2: Two-Vector Addition (32 Cores) ====="
        python3 add_32core_orangepi.py
        echo ""
        echo "===== Stage 3: Three-Vector Addition ====="
        python3 add3_orangepi.py
        echo ""
        echo "===== Stage 4: Two-Vector Multiplication ====="
        python3 mul_orangepi.py
        ;;
    *)
        echo "Usage: bash run_orangepi.sh [1|2|3|4|all]"
        exit 1
        ;;
esac
