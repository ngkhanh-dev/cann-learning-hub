"""
Stage 2: Two-Vector Addition (32 Cores) — Running on Ascend Orange Pi 310B
Operator: z = x + y
Input shape: (32, 2048), 65,536 elements in total
Input x filled with 2.2, input y filled with 2.3
Expected output z filled with 4.5 (2.2 + 2.3)
Usage: python3 add_32core_orangepi.py
"""

import torch
import torch_npu


def verify_result(output, golden):
    """Accuracy verification: element-wise comparison between output and golden values."""
    print(f"Output: {' '.join(f'{v:.1f}' for v in output[:20].tolist())}...")
    print(f"Golden: {' '.join(f'{v:.1f}' for v in golden[:20].tolist())}...")
    if torch.allclose(output, golden, rtol=1e-6, atol=1e-6):
        print("[Success] Accuracy verification passed!")
        return 0
    else:
        print("[Failed] Accuracy verification failed!")
        return 1


def main():
    # ===== Data Parameter Definitions =====
    # Difference from Stage 1: core count 8 -> 32, total elements 16,384 -> 65,536
    # Elements processed per core remain unchanged: 2048 elements
    use_core_num = 32
    block_length = 2048
    total_length = use_core_num * block_length  # 65536
    value_x = 2.2  # Distinguished from 1.2 in Stage 1
    value_y = 2.3

    # ===== NPU Device Initialization =====
    device = torch.device('npu:0')
    print(f"Compute device: {device}")

    # ===== Input Data Generation (Host Side) =====
    x = torch.full((total_length,), value_x, dtype=torch.float32)
    y = torch.full((total_length,), value_y, dtype=torch.float32)

    # ===== Data Transfer to NPU (Host -> Device) =====
    x_npu = x.to(device)
    y_npu = y.to(device)

    # ===== Execute Vector Addition on NPU =====
    # 32 AI Cores process in parallel, with each core handling 2048 elements
    z_npu = x_npu + y_npu

    # ===== Transfer Result Back to Host (Device -> Host) =====
    z = z_npu.cpu()

    # ===== Golden Computation and Accuracy Verification =====
    golden = torch.full((total_length,), value_x + value_y, dtype=torch.float32)
    return verify_result(z, golden)


if __name__ == '__main__':
    main()
