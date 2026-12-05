#!/bin/bash
# One-click regression for moe_router_fused (M4): environment check + 8-case correctness + optional determinism check
# Usage:
#   bash tools/run_all.sh                # Run all cases once each
#   bash tools/run_all.sh --repeats 3    # Repeat each case 3 times (determinism check)
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Environment: ASCEND_HOME_PATH (allows externally sourced set_env.sh)
if [ -z "$ASCEND_HOME_PATH" ]; then
    for cand in /usr/local/Ascend/ascend-toolkit/latest "$HOME/Ascend/cann-9.0.0" /usr/local/Ascend/cann-9.0.0; do
        if [ -f "$cand/set_env.sh" ]; then
            # shellcheck disable=SC1091
            source "$cand/set_env.sh" >/dev/null 2>&1
            break
        fi
    done
fi
if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "[ERROR] CANN environment not found; please source \$ASCEND_HOME_PATH/set_env.sh first" >&2
    exit 1
fi
echo "[env] ASCEND_HOME_PATH=$ASCEND_HOME_PATH"

# Operator package: run.sh depends on build_out/_CPack_Packages/... having been generated
if [ ! -d "$ROOT/src/custom_op/build_out/_CPack_Packages" ]; then
    echo "[build] Operator package not built yet; running src/custom_op/build.sh first ..."
    bash "$ROOT/src/custom_op/build.sh" >/dev/null
fi

python3 "$ROOT/tools/test_moe_router.py" "$@"
