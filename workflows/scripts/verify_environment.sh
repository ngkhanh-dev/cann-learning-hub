# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

#!/bin/bash
# verify_environment.sh - Verify Ascend C development environment and save results (JSON format)
# Usage: bash verify_environment.sh <operator_name>
# Example: bash verify_environment.sh softmax0309

set -e

# Parse arguments
OPERATOR_NAME=${1:-""}
if [ -z "$OPERATOR_NAME" ]; then
    echo "Usage: $0 <operator_name>"
    echo "Example: $0 softmax0309"
    exit 1
fi

# Set save path
SAVE_DIR="operators/${OPERATOR_NAME}/docs"
SAVE_FILE="${SAVE_DIR}/environment.json"

# Check whether the project has been initialized
if [ ! -d "$SAVE_DIR" ]; then
    echo "❌ Error: Project directory does not exist"
    echo ""
    echo "Please run project initialization first:"
    if [ -f "workflows/scripts/init_operator_project.sh" ]; then
        echo "  bash workflows/scripts/init_operator_project.sh ${OPERATOR_NAME}"
    else
        _script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
        echo "  bash ${_script_dir}/init_operator_project.sh ${OPERATOR_NAME}"
    fi
    exit 1
fi

echo "================================================================"
echo "Ascend C Development Environment Verification"
echo "================================================================"
echo ""
echo "Operator name: ${OPERATOR_NAME}"
echo "Output path: ${SAVE_FILE}"
echo ""

ERRORS=0
WARNINGS=0

# Color definitions
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Collect JSON data using an associative array
declare -A ENV_DATA

# Helper functions
error() {
    echo -e "${RED}❌ $1${NC}"
    ERRORS=$((ERRORS + 1))
}

warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
    WARNINGS=$((WARNINGS + 1))
}

success() {
    echo -e "${GREEN}✓ $1${NC}"
}

# JSON escaping helper
json_escape() {
    local str="$1"
    str="${str//\\/\\\\}"  # Backslash
    str="${str//\"/\\\"}"  # Double quote
    str="${str//$'\n'/\\n}" # Newline
    str="${str//$'\r'/\\r}" # Carriage return
    str="${str//$'\t'/\\t}" # Tab
    echo "$str"
}

# Collect environment information
collect_env_info() {
    # --- Auto-detect/correct ASCEND_HOME_PATH ---
    detect_ascend_home() {
        local _resolved=""
        _resolve_toolkit_path() {
            local base="$1"
            if [ -d "$base/compiler" ]; then
                echo "$base"
                return
            fi
            local toolkit_dir="$base/ascend-toolkit"
            if [ -d "$toolkit_dir" ]; then
                for d in $(ls -d "$toolkit_dir"/* 2>/dev/null | sort -r); do
                    if [ -d "$d/compiler" ]; then
                        echo "$d"
                        return
                    fi
                done
                if [ -L "$toolkit_dir/latest" ]; then
                    local real
                    real=$(readlink -f "$toolkit_dir/latest")
                    if [ -d "$real/compiler" ]; then
                        echo "$real"
                        return
                    fi
                fi
            fi
            for d in $(ls -d "$base"/cann-* 2>/dev/null | sort -r); do
                if [ -d "$d/compiler" ]; then
                    echo "$d"
                    return
                fi
            done
            echo ""
        }

        for var in ASCEND_HOME ASCEND_TOOLKIT_HOME ASCEND_HOME_PATH ASCEND_CANN_HOME; do
            local val
            eval "val=\$$var"
            if [ -n "$val" ] && [ -d "$val" ]; then
                _resolved=$(_resolve_toolkit_path "$val")
                if [ -n "$_resolved" ]; then
                    TOOLKIT_PATH="$_resolved"
                    return
                fi
            fi
        done

        if [ -d "/usr/local/Ascend" ]; then
            _resolved=$(_resolve_toolkit_path "/usr/local/Ascend")
            if [ -n "$_resolved" ]; then
                TOOLKIT_PATH="$_resolved"
                echo "  ✓ Auto-detected: Toolkit path=$TOOLKIT_PATH"
                return
            fi
        fi

        if [ -d "$HOME/Ascend" ]; then
            _resolved=$(_resolve_toolkit_path "$HOME/Ascend")
            if [ -n "$_resolved" ]; then
                TOOLKIT_PATH="$_resolved"
                echo "  ✓ Auto-detected: Toolkit path=$TOOLKIT_PATH"
                return
            fi
        fi
    }

    detect_ascend_home
    echo ""

    # 1. Check environment variables
    echo "[1/7] Checking environment variables..."
    echo "────────────────────────────────────────────────────────────────"

    if [ -z "$ASCEND_HOME_PATH" ] && [ -z "$TOOLKIT_PATH" ]; then
        error "ASCEND_HOME_PATH is not set and Toolkit could not be auto-detected"
        ENV_DATA[ascend_home_path]=""
        ENV_DATA[ascend_home_path_valid]="false"

        echo ""
        echo "  Resolution:"
        echo "  export ASCEND_HOME_PATH=/usr/local/Ascend"
        echo "  or"
        echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
        echo ""
    else
        if [ -n "$ASCEND_HOME_PATH" ]; then
            success "ASCEND_HOME_PATH = $ASCEND_HOME_PATH"
            ENV_DATA[ascend_home_path]="$(json_escape "$ASCEND_HOME_PATH")"
        else
            warning "ASCEND_HOME_PATH is not set"
            ENV_DATA[ascend_home_path]=""
        fi
        if [ -n "$TOOLKIT_PATH" ]; then
            success "Toolkit path = $TOOLKIT_PATH"
            ENV_DATA[toolkit_path]="$(json_escape "$TOOLKIT_PATH")"
        fi
        ENV_DATA[ascend_home_path_valid]="true"
    fi
    
    # 2. Check CANN installation
    echo ""
    echo "[2/7] Checking CANN installation..."
    echo "────────────────────────────────────────────────────────────────"
    
    if [ -d "$TOOLKIT_PATH" ]; then
        success "CANN Toolkit directory exists"
        ENV_DATA[cann_dir_exists]="true"

        CANN_VERSION=""
        if [ -f "$TOOLKIT_PATH/compiler/version.info" ]; then
            CANN_VERSION=$(grep '^Version=' "$TOOLKIT_PATH/compiler/version.info" | cut -d'=' -f2)
        fi
        if [ -z "$CANN_VERSION" ]; then
            CANN_VERSION=$(basename "$TOOLKIT_PATH" | sed 's/cann-//' | sed 's/-beta//')
        fi
        ENV_DATA[cann_version]="$(json_escape "$CANN_VERSION")"
    else
        error "CANN Toolkit directory does not exist"
        ENV_DATA[cann_dir_exists]="false"
    fi
    
    if [ -d "$TOOLKIT_PATH/aarch64-linux" ]; then
        success "aarch64-linux directory exists"
        ENV_DATA[arch_dir_exists]="true"
        ENV_DATA[arch_dir]="aarch64-linux"
    elif [ -d "$TOOLKIT_PATH/arm64-linux" ]; then
        success "arm64-linux directory exists"
        ENV_DATA[arch_dir_exists]="true"
        ENV_DATA[arch_dir]="arm64-linux"
    elif [ -d "$TOOLKIT_PATH/x86_64-linux" ]; then
        success "x86_64-linux directory exists"
        ENV_DATA[arch_dir_exists]="true"
        ENV_DATA[arch_dir]="x86_64-linux"
    else
        error "Architecture directory does not exist ($TOOLKIT_PATH)"
        ENV_DATA[arch_dir_exists]="false"
    fi
    
    # 3. Check compiler
    echo ""
    echo "[3/7] Checking Ascend C compiler..."
    echo "────────────────────────────────────────────────────────────────"
    
    ARCH_DIR="${ENV_DATA[arch_dir]:-aarch64-linux}"
    COMPILER_PATH="$TOOLKIT_PATH/$ARCH_DIR/ccec_compiler/bin/bisheng"
    
    if [ -f "$COMPILER_PATH" ]; then
        success "Compiler exists: bisheng"
        ENV_DATA[bisheng_path]="$(json_escape "$COMPILER_PATH")"
        ENV_DATA[bisheng_exists]="true"
        
        if [ -x "$COMPILER_PATH" ]; then
            success "Compiler is executable"
            ENV_DATA[bisheng_executable]="true"
        else
            error "Compiler is not executable"
            ENV_DATA[bisheng_executable]="false"
        fi
    else
        error "Compiler does not exist: bisheng"
        ENV_DATA[bisheng_path]=""
        ENV_DATA[bisheng_exists]="false"
    fi
    
    # 4. Check header files
    echo ""
    echo "[4/7] Checking header files..."
    echo "────────────────────────────────────────────────────────────────"
    
    HEADER_PATHS=(
        "$TOOLKIT_PATH/$ARCH_DIR/ascendc/include/basic_api/kernel_operator.h"
        "$TOOLKIT_PATH/$ARCH_DIR/asc/include/kernel_operator.h"
        "$TOOLKIT_PATH/$ARCH_DIR/include/ascendc/basic_api/kernel_operator.h"
        "$TOOLKIT_PATH/include/kernel_operator.h"
    )
    
    HEADER_FOUND=false
    HEADER_PATH=""
    
    for path in "${HEADER_PATHS[@]}"; do
        if [ -f "$path" ]; then
            HEADER_PATH="$path"
            HEADER_FOUND=true
            break
        fi
    done
    
    if [ "$HEADER_FOUND" = true ]; then
        success "Header file exists: kernel_operator.h"
        ENV_DATA[kernel_operator_h]="$(json_escape "$HEADER_PATH")"
        ENV_DATA[header_exists]="true"
    else
        error "Header file does not exist: kernel_operator.h"
        ENV_DATA[kernel_operator_h]=""
        ENV_DATA[header_exists]="false"
    fi
    
    # 5. Check library files
    echo ""
    echo "[5/7] Checking library files..."
    echo "────────────────────────────────────────────────────────────────"
    
    LIB_REGISTER="$TOOLKIT_PATH/lib64/libregister.so"
    LIB_ACL="$TOOLKIT_PATH/lib64/libascendcl.so"
    LIBS_OK=true
    
    if [ -f "$LIB_REGISTER" ]; then
        success "libregister.so exists"
        ENV_DATA[libregister_so]="$(json_escape "$LIB_REGISTER")"
    else
        error "libregister.so does not exist"
        ENV_DATA[libregister_so]=""
        LIBS_OK=false
    fi
    
    if [ -f "$LIB_ACL" ]; then
        success "libascendcl.so exists"
        ENV_DATA[libascendcl_so]="$(json_escape "$LIB_ACL")"
    else
        error "libascendcl.so does not exist"
        ENV_DATA[libascendcl_so]=""
        LIBS_OK=false
    fi
    
    ENV_DATA[all_libs_exist]="$LIBS_OK"
    
    # 6. Check Simulator availability
    echo ""
    echo "[6/7] Checking Simulator support..."
    echo "────────────────────────────────────────────────────────────────"

    KIRIN_PLATFORMS=(Kirin9030 KirinX90)
    SIM_PLATFORMS_JSON="{}"

    if [ -d "$ASCEND_HOME_PATH/x86_64-linux/simulator" ]; then
        _sim_root="$ASCEND_HOME_PATH/x86_64-linux/simulator"
    elif [ -d "$ASCEND_HOME_PATH/aarch64-linux/simulator" ]; then
        _sim_root="$ASCEND_HOME_PATH/aarch64-linux/simulator"
    else
        _sim_root=""
    fi

    if [ -n "$_sim_root" ]; then
        _entries=""
        for plat in "${KIRIN_PLATFORMS[@]}"; do
            if [ -f "$_sim_root/$plat/lib/libruntime_camodel.so" ]; then
                success "$plat: runnable"
                _entries+="\"$plat\": true,"
            elif [ -d "$_sim_root/$plat" ]; then
                warning "$plat: not runnable (directory exists, but libruntime_camodel.so is missing)"
                _entries+="\"$plat\": false,"
            fi
        done
        SIM_PLATFORMS_JSON="{${_entries%,}}"
    else
        warning "simulator directory not found"
    fi

    ENV_DATA[simulator_platforms]="$SIM_PLATFORMS_JSON"
    
    # 7. Check asc-devkit
    echo ""
    echo "[7/7] Checking asc-devkit..."
    echo "────────────────────────────────────────────────────────────────"
    
    # Auto-detect asc-devkit path
    detect_asc_devkit() {
        # Priority 1: Environment variable is set and directory exists
        if [ -n "$ASC_DEVKIT_DIR" ] && [ -d "$ASC_DEVKIT_DIR" ]; then
            echo "$ASC_DEVKIT_DIR"
            return
        fi
        
        # Priority 2: asc-devkit under current working directory
        if [ -d "$(pwd)/asc-devkit" ]; then
            echo "$(pwd)/asc-devkit"
            return
        fi
        
        # Priority 3: asc-devkit in the parent of the script's resolved real path directory
        # Use readlink -f to resolve symlinks and locate the true plugin root directory
        local script_real
        script_real="$(readlink -f "${BASH_SOURCE[0]}")"
        local script_dir
        script_dir="$(cd "$(dirname "$script_real")" && pwd)"
        local project_root
        project_root="$(dirname "$script_dir")"
        # The script resides in workflows/scripts/; project_root is workflows/, and its parent is the plugin root
        local plugin_root
        plugin_root="$(dirname "$project_root")"
        if [ -d "$plugin_root/asc-devkit" ]; then
            echo "$plugin_root/asc-devkit"
            return
        fi
        
        # Priority 4: ~/.config/opencode/asc-devkit in global mode
        local global_devkit="${HOME}/.config/opencode/asc-devkit"
        if [ -d "$global_devkit" ]; then
            echo "$global_devkit"
            return
        fi
        
        # Priority 5: ~/.claude/asc-devkit (Claude global mode)
        local claude_devkit="${HOME}/.claude/asc-devkit"
        if [ -d "$claude_devkit" ]; then
            echo "$claude_devkit"
            return
        fi
        
        # Priority 6: Environment variable is set but directory does not exist (return original value; error reported later)
        if [ -n "$ASC_DEVKIT_DIR" ]; then
            echo "$ASC_DEVKIT_DIR"
            return
        fi
        
        # Not found
        echo ""
    }
    
    ASC_DEVKIT_PATH=$(detect_asc_devkit)
    
    if [ -n "$ASC_DEVKIT_PATH" ] && [ -d "$ASC_DEVKIT_PATH" ]; then
        # Display discovered path if obtained via auto-detection
        if [ -z "$ASC_DEVKIT_DIR" ] || [ "$ASC_DEVKIT_DIR" != "$ASC_DEVKIT_PATH" ]; then
            echo "  ✓ Auto-detected: ASC_DEVKIT_PATH=$ASC_DEVKIT_PATH"
        fi
        success "asc-devkit directory exists"
        ENV_DATA[asc_devkit_path]="$(json_escape "$ASC_DEVKIT_PATH")"
        ENV_DATA[asc_devkit_exists]="true"
        
        # Check API documentation
        if [ -d "$ASC_DEVKIT_PATH/docs/api" ]; then
            success "API documentation directory exists"
            ENV_DATA[api_docs_exist]="true"
        else
            warning "API documentation directory does not exist"
            ENV_DATA[api_docs_exist]="false"
        fi
        
        # Check CMake configuration
        if [ -d "$ASC_DEVKIT_PATH/cmake" ]; then
            success "CMake configuration directory exists"
            ENV_DATA[cmake_config_exists]="true"
        else
            warning "CMake configuration directory does not exist"
            ENV_DATA[cmake_config_exists]="false"
        fi
        
        # Count example files
        EXAMPLES_COUNT=$(find "$ASC_DEVKIT_PATH/examples" -type f -name "*.asc" 2>/dev/null | wc -l)
        if [ "$EXAMPLES_COUNT" -gt 0 ]; then
            success "Found $EXAMPLES_COUNT examples"
            ENV_DATA[examples_count]="$EXAMPLES_COUNT"
        else
            warning "No example files found"
            ENV_DATA[examples_count]="0"
        fi
    else
        error "asc-devkit directory does not exist"
        ENV_DATA[asc_devkit_path]=""
        ENV_DATA[asc_devkit_exists]="false"
    fi
    
}

# Generate JSON file
generate_json() {
    cat > "$SAVE_FILE" << EOF
{
  "check_time": "$(date -Iseconds)",
  "operator": "${OPERATOR_NAME}",
  "environment": {
    "ascend_home_path": "${ENV_DATA[ascend_home_path]}",
    "ascend_home_path_valid": ${ENV_DATA[ascend_home_path_valid]},
    "toolkit_path": "${ENV_DATA[toolkit_path]}",
    "cann_dir_exists": ${ENV_DATA[cann_dir_exists]},
    "cann_version": "${ENV_DATA[cann_version]}",
    "simulator_platforms": ${ENV_DATA[simulator_platforms]},
    "arch_dir": "${ENV_DATA[arch_dir]}",
    "arch_dir_exists": ${ENV_DATA[arch_dir_exists]},
    "bisheng_path": "${ENV_DATA[bisheng_path]}",
    "bisheng_exists": ${ENV_DATA[bisheng_exists]},
    "bisheng_executable": ${ENV_DATA[bisheng_executable]},
    "kernel_operator_h": "${ENV_DATA[kernel_operator_h]}",
    "header_exists": ${ENV_DATA[header_exists]},
    "libregister_so": "${ENV_DATA[libregister_so]}",
    "libascendcl_so": "${ENV_DATA[libascendcl_so]}",
    "all_libs_exist": ${ENV_DATA[all_libs_exist]},
    "asc_devkit_path": "${ENV_DATA[asc_devkit_path]}",
    "asc_devkit_exists": ${ENV_DATA[asc_devkit_exists]},
    "api_docs_exist": ${ENV_DATA[api_docs_exist]},
    "cmake_config_exists": ${ENV_DATA[cmake_config_exists]},
    "examples_count": ${ENV_DATA[examples_count]}
  },
  "validation": {
    "all_passed": $([ $ERRORS -eq 0 ] && echo "true" || echo "false"),
    "error_count": $ERRORS,
    "warning_count": $WARNINGS
  }
}
EOF
}

# Main workflow
collect_env_info
generate_json

# Print summary
echo ""
echo "================================================================"
echo "Verification Results"
echo "================================================================"

if [ $ERRORS -eq 0 ]; then
    echo -e "${GREEN}✓ Environment verification passed!${NC}"
    echo ""
    echo "Environment check results saved to:"
    echo "  ${SAVE_FILE}"
    echo ""
    echo "Next steps:"
    echo "  1. Start Phase 1: Requirements Analysis and Solution Design"
    echo "  2. Generate design document: docs/DESIGN.md"
else
    echo -e "${RED}✗ Environment verification failed${NC}"
    echo ""
    echo "Errors: $ERRORS"
    echo "Warnings: $WARNINGS"
    echo ""
    echo "Please fix the environment configuration based on the errors above and retry."
    exit 1
fi
