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
# init_operator_project.sh - Initialize operator project directory structure
# Usage: bash init_operator_project.sh <operator_name>
# Example: bash init_operator_project.sh softmax0309

set -e

# Parse arguments
OPERATOR_NAME=${1:-""}
if [ -z "$OPERATOR_NAME" ]; then
    echo "Usage: $0 <operator_name>"
    echo "Example: $0 softmax0309"
    exit 1
fi

# Set project root directory
PROJECT_ROOT="operators/${OPERATOR_NAME}"

echo "================================================================"
echo "Operator Project Initialization"
echo "================================================================"
echo ""
echo "Operator name: ${OPERATOR_NAME}"
echo "Project path: ${PROJECT_ROOT}"
echo ""

# Check whether the directory already exists
if [ -d "$PROJECT_ROOT" ]; then
    echo "⚠️  Warning: Project directory already exists"
    if [ -t 0 ]; then
        # Interactive mode: prompt the user
        read -p "Do you want to continue? (y/n)" -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            echo "Canceled"
            exit 0
        fi
    else
        # Non-interactive mode (agent invocation): continue automatically
        echo "  Non-interactive mode, continuing automatically..."
    fi
fi

# Create directory structure
echo "[1/3] Creating directory structure..."
echo "────────────────────────────────────────────────────────────────"
mkdir -p "${PROJECT_ROOT}/docs"
mkdir -p "${PROJECT_ROOT}/build"
mkdir -p "${PROJECT_ROOT}/test"

echo "✓ docs/      - Documentation directory"
echo "✓ build/     - Build output directory"
echo "✓ test/      - Test data directory"
echo ""

# Create README
echo "[2/3] Creating README.md..."
echo "────────────────────────────────────────────────────────────────"
cat > "${PROJECT_ROOT}/README.md" << README_EOF
# ${OPERATOR_NAME} Operator

## Basic Information

- **Operator Name**: ${OPERATOR_NAME}
- **Created At**: $(date '+%Y-%m-%d %H:%M:%S')
- **Development Status**: In Progress

## Directory Structure

\`\`\`
${OPERATOR_NAME}/
├── docs/           # Design, plan, environment, review, and walkthrough documents
├── build/          # Build outputs
├── test/           # Test data
├── ${OPERATOR_NAME}.asc  # Kernel implementation (to be created)
├── CMakeLists.txt  # Build script (to be created)
├── gen_data.py  # Golden data generation (to be created)
└── run.sh          # Run script (to be created)
\`\`\`

## Development Progress

- [ ] Phase 0: Environment Preparation
- [ ] Phase 1: Requirements Analysis and Solution Design
- [ ] Phase 2: Operator Implementation
- [ ] Phase 3: Comprehensive Testing
- [ ] Phase 4-6: Issue Resolution, Summary, and Documentation

## References

- Design document: docs/DESIGN.md (to be generated)
- Environment check: docs/environment.md (to be generated)
README_EOF

echo "✓ README.md created"
echo ""

# Display next steps
echo "[3/3] Next steps..."
echo "────────────────────────────────────────────────────────────────"
echo ""
echo "✅ Project initialization complete!"
echo ""
echo "Next steps:"
echo "  1. Load the /ascendc-env-check skill and follow its instructions to complete the CANN environment and NPU device check"
echo "  2. Fill in workflows/templates/environment-template.md to generate"
echo "     ${PROJECT_ROOT}/docs/environment.md"
echo "  3. Start the design phase (Phase 1)"
echo ""
echo "================================================================"
