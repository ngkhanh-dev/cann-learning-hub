"""
Stage 3: Three-Vector Addition — Running on Ascend Orange Pi 310B
Operator: z = x + y + w
Input shape: (8, 2048), 16,384 elements in total
Input x filled with 1.2, y filled with 2.3, w filled with 3.4
Expected output z filled with 6.9 (1.2 + 2.3 + 3.4)
Usage: python3 add3_orangepi.py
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
    # Difference from Stage 1: input count 2 -> 3, formula z = x + y -> z = x + y + w
    use_core_num = 8
    block_length = 2048
    total_length = use_core_num * block_length  # 16384
    value_x = 1.2
    value_y = 2.3
    value_w = 3.4

    # ===== NPU Device Initialization =====
    device = torch.device('npu:0')
    print(f"Compute device: {device}")

    # ===== Input Data Generation (Host Side) =====
    # Add the third input vector w
    x = torch.full((total_length,), value_x, dtype=torch.float32)
    y = torch.full((total_length,), value_y, dtype=torch.float32)
    w = torch.full((total_length,), value_w, dtype=torch.float32)

    # ===== Data Transfer to NPU (Host -> Device) =====
    x_npu = x.to(device)
    y_npu = y.to(device)
    w_npu = w.to(device)

    # ===== Execute Three-Vector Addition on NPU =====
    # Corresponds to two Add calls in the Ascend C Compute function:
    #   1st call: Add(zLocal, xLocal, yLocal, tileLength) -> z = x + y = 3.5
    #   2nd call: Add(zLocal, zLocal, wLocal, tileLength) -> z = z + w = 6.9
    # In PyTorch this can be written directly as x + y + w, executed as two underlying add instructions
    z_npu = x_npu + y_npu + w_npu

    # ===== Transfer Result Back to Host (Device -> Host) =====
    z = z_npu.cpu()

    # ===== Golden Computation and Accuracy Verification =====
    golden = torch.full((total_length,), value_x + value_y + value_w, dtype=torch.float32)
    return verify_result(z, golden)


if __name__ == '__main__':
    main()
