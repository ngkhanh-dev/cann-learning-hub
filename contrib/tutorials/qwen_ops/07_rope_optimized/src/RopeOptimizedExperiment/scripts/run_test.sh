#!/usr/bin/env bash
# QwenRoPeCustom — test runner script
# Automatically detect CANN environment and set LD_LIBRARY_PATH, then run tests
set -euo pipefail

QWEN_OPS_COURSE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
source "$QWEN_OPS_COURSE_ROOT/scripts/setup_cannlab_env.sh"

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

# ── CANN environment ───────────────────────────────────────
CANN_PATH=""
if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
    CANN_PATH="$ASCEND_HOME_PATH"
elif [[ -d "/usr/local/Ascend/ascend-toolkit/latest" ]]; then
    CANN_PATH="/usr/local/Ascend/ascend-toolkit/latest"
elif compgen -G "$HOME/CANN/cann-*" &>/dev/null; then
    CANN_PATH=$(ls -d "$HOME"/CANN/cann-* 2>/dev/null | sort -V | tail -1)
elif compgen -G "/usr/local/Ascend/cann-*" &>/dev/null; then
    CANN_PATH=$(ls -d /usr/local/Ascend/cann-* 2>/dev/null | sort -V | tail -1)
fi

if [[ -n "$CANN_PATH" ]]; then
    if [[ -f "$CANN_PATH/set_env.sh" ]]; then
        source "$CANN_PATH/set_env.sh"
    elif [[ -f "$CANN_PATH/bin/setenv.bash" ]]; then
        source "$CANN_PATH/bin/setenv.bash"
    fi
fi
[[ -f /usr/local/Ascend/driver/bin/setenv.bash ]] && source /usr/local/Ascend/driver/bin/setenv.bash

# ── Torch lib ──────────────────────────────────────────────
TORCH_LIB=$(python3 -c "import torch; print(torch.__path__[0]+'/lib')" 2>/dev/null || echo "")
if [[ -n "$TORCH_LIB" ]]; then
    export LD_LIBRARY_PATH="$TORCH_LIB:$LD_LIBRARY_PATH"
fi

# ── Project lib ────────────────────────────────────────────
export LD_LIBRARY_PATH="$ROOT_DIR/out/lib:$LD_LIBRARY_PATH"

# ── Run tests ──────────────────────────────────────────────
cd "$ROOT_DIR"
exec python3 "$@"
