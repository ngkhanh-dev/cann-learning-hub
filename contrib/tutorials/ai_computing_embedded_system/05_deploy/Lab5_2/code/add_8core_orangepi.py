"""
Stage 1: Two-Vector Addition (8 Cores) -- Running on Ascend Orange Pi 310B
Operator: z = x + y
Input shape: (8, 2048), 16384 elements in total
Input x is filled with 1.2; input y is filled with 2.3
Expected output z is all 3.5 (1.2 + 2.3)
Usage: python3 add_8core_orangepi.py
"""

import torch
import torch_npu


def verify_result(output, golden):
    """Accuracy verification: compare output and golden values element-wise"""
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
    # Corresponds to constant definitions in the Ascend C operator
    # totalLength = 8 * 2048 = 16384, evenly distributed across 8 cores (2048 elements per core)
    use_core_num = 8
    block_length = 2048
    total_length = use_core_num * block_length  # 16384
    value_x = 1.2
    value_y = 2.3

    # ===== NPU Device Initialization =====
    # Orange Pi 310B uses the npu device, corresponding to aclrtSetDevice in Ascend C
    device = torch.device('npu:0')
    print(f"Compute device: {device}")

    # ===== Input Data Generation (Host Side) =====
    # Corresponds to std::vector<float> x(totalLength, valueX) in the Ascend C main function
    x = torch.full((total_length,), value_x, dtype=torch.float32)
    y = torch.full((total_length,), value_y, dtype=torch.float32)

    # ===== Data Transfer to NPU (Host -> Device) =====
    # Corresponds to aclrtMemcpy(xDevice, ..., xHost, ..., ACL_MEMCPY_HOST_TO_DEVICE) in Ascend C
    x_npu = x.to(device)
    y_npu = y.to(device)

    # ===== Execute Vector Addition on NPU =====
    # Corresponds to Add(zLocal, xLocal, yLocal, tileLength) in the Ascend C kernel function
    # Executed in parallel by 8 AI Cores underneath, 2048 elements per core
    z_npu = x_npu + y_npu

    # ===== Transfer Results Back to Host (Device -> Host) =====
    # Corresponds to aclrtMemcpy(zHost, ..., zDevice, ..., ACL_MEMCPY_DEVICE_TO_HOST) in Ascend C
    z = z_npu.cpu()

    # ===== Golden Computation and Accuracy Verification =====
    golden = torch.full((total_length,), value_x + value_y, dtype=torch.float32)
    return verify_result(z, golden)


if __name__ == '__main__':
    main()
