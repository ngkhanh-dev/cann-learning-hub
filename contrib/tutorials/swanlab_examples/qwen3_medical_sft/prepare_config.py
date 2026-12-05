#!/usr/bin/env python3
"""
Write the trained checkpoint path into the model_path field of the unified runner runtime YAML.

Usage:
    python3 prepare_config.py <absolute_checkpoint_path> [target_yaml_path]

Example:
    python3 prepare_config.py /home/project/qwen3_medical_sft/output_qwen3_medical/final \
        cann-recipes-infer/models/qwen/config/qwen3_custom_1tp.yaml
"""

import re
import sys
import os


def main():
    if len(sys.argv) < 2:
        print("Error: please provide the absolute checkpoint path as the first argument")
        print(__doc__)
        sys.exit(1)

    checkpoint_path = sys.argv[1]
    yaml_path = sys.argv[2] if len(sys.argv) > 2 else \
        "cann-recipes-infer/models/qwen/config/qwen3_custom_1tp.yaml"

    if not os.path.isfile(yaml_path):
        print(f"Error: YAML file not found: {yaml_path}")
        print("Please run first: cp cann-recipes-infer/models/qwen/config/qwen3_8b_1tp.yaml "
              f"{yaml_path}")
        sys.exit(1)

    with open(yaml_path, "r", encoding="utf-8") as f:
        content = f.read()

    new_content = re.sub(
        r'model_path:\s*".*"',
        f'model_path: "{checkpoint_path}"',
        content,
    )

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(new_content)

    print(f"Updated model_path in {yaml_path} to: {checkpoint_path}")
    for line in new_content.splitlines():
        if "model_path" in line:
            print(line.strip())


if __name__ == "__main__":
    main()
