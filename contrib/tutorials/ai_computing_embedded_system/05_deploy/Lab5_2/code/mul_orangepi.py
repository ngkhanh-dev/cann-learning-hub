"""
Stage 4: Two-Vector Multiplication -- Running on Ascend Orange Pi 310B
Operator: z = x * y
Input shape: (8, 2048), 16384 elements in total
Input x is filled with 1.2; input y is filled with 2.3
Expected output z is all 2.76 (1.2 * 2.3)
Usage: python3 mul_orangepi.py
"""

import torch
import torch_npu


def verify_result(output, golden):
    """Accuracy verification: compare output and golden values element-wise"""
    print(f"Output: {' '.join(f'{v:.2f}' for v in output[:20].tolist())}...")
    print(f"Golden: {' '.join(f'{v:.2f}' for v in golden[:20].tolist())}...")
    if torch.allclose(output, golden, rtol=1e-5, atol=1e-5):
        print("[Success] Accuracy verification passed!")
        return 0
    else:
        print("[Failed] Accuracy verification failed!")
        return 1


def main():
    # ===== Data Parameter Definitions =====
    # Difference from Stage 1: compute instruction Add -> Mul, golden calculation + -> *
    use_core_num = 8
    block_length = 2048
    total_length = use_core_num * block_length  # 16384
    value_x = 1.2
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

    # ===== Execute Vector Multiplication on NPU =====
    # Corresponds to Mul(zLocal, xLocal, yLocal, tileLength) in the Ascend C Compute function
    # Key change: Add instruction replaced with Mul instruction
    z_npu = x_npu * y_npu

    # ===== Transfer Results Back to Host (Device -> Host) =====
    z = z_npu.cpu()

    # ===== Golden Computation and Accuracy Verification =====
    # Key change: golden changed from value_x + value_y to value_x * value_y
    golden = torch.full((total_length,), value_x * value_y, dtype=torch.float32)
    return verify_result(z, golden)


if __name__ == '__main__':
    main()
