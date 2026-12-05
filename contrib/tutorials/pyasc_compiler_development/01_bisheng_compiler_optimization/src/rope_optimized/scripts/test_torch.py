# ============================================================================
# PyTorch Path Test Script - rope_optimized
# ============================================================================
#
# Verifies accuracy of torch.ops.npu.rope_optimized(x, cos, sin) against the golden reference

import sys
import os
import math

import torch
import torch_npu
import numpy as np

from golden import compute_golden

# Operator configuration
SO_NAME = "librope_optimized_ops.so"
OP_NAME = "rope_optimized"


def gen_rope_cos_sin(S, D, dtype):
    """Generate standard RoPE cos/sin lookup tables."""
    position = torch.arange(S, dtype=torch.float32).unsqueeze(1)  # [S, 1]
    div_term = torch.exp(torch.arange(0, D, 2, dtype=torch.float32) * (-math.log(10000.0) / D))
    angles = position * div_term  # [S, D/2]

    cos = torch.zeros(S, D, dtype=dtype)
    sin = torch.zeros(S, D, dtype=dtype)
    # halves layout: second half duplicates values of the first half (matches kernel rotate_half, see Section 11.1.1)
    cos[:, : D // 2] = torch.cos(angles)
    cos[:, D // 2 :] = torch.cos(angles)
    sin[:, : D // 2] = torch.sin(angles)
    sin[:, D // 2 :] = torch.sin(angles)
    return cos, sin


def run_test(name, B, S, H, D, dtype):
    """Run a single test case and return (name, passed, max_diff)."""
    torch.manual_seed(42)

    dt_str = "FP32" if dtype == torch.float32 else "FP16"
    atol = 1e-5 if dtype == torch.float32 else 1e-3
    rtol = 1e-5 if dtype == torch.float32 else 1e-3

    x = torch.randn(B, S, H, D, dtype=dtype)
    cos, sin = gen_rope_cos_sin(S, D, dtype)

    op_fn = getattr(torch.ops.npu, OP_NAME)
    y = op_fn(x.npu(), cos.npu(), sin.npu())

    golden = compute_golden(x, cos, sin).npu()
    max_diff = torch.max(torch.abs(y - golden)).item()
    passed = torch.allclose(y.cpu(), golden.cpu(), atol=atol, rtol=rtol)

    full_name = f"{name} [{B},{S},{H},{D}] {dt_str}"
    return full_name, passed, max_diff


def main():
    # Infer build directory from script location (script is under scripts/, build is in parent dir)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    so_path = os.path.join(project_root, "build", SO_NAME)

    # If project_root/build does not exist, try resolving from current working directory
    if not os.path.exists(so_path):
        so_path = os.path.join("build", SO_NAME)

    # If current working directory is already build, look up directly
    if not os.path.exists(so_path):
        so_path = SO_NAME

    if not os.path.exists(so_path):
        print(f"ERROR: {SO_NAME} not found. Run 'cmake .. && make' first.")
        print(f"  Searched: {os.path.join(project_root, 'build', SO_NAME)}, build/{SO_NAME}, ./{SO_NAME}")
        sys.exit(1)
    torch.ops.load_library(so_path)

    results = []

    # === Level 0: Small-scale basic verification ===
    results.append(run_test("L0 basic", 2, 8, 2, 64, torch.float32))

    # === Level 1: Typical scenarios ===
    results.append(run_test("L1 typical", 2, 128, 4, 64, torch.float32))
    results.append(run_test("L1 typical D128", 2, 128, 4, 128, torch.float32))

    # === Level 2: Edge cases ===
    results.append(run_test("L2 minimal", 1, 1, 1, 64, torch.float32))
    results.append(run_test("L2 zeros", 1, 8, 1, 64, torch.float32))  # cos/sin will not be 0

    # === FP16 tests ===
    results.append(run_test("L0 basic FP16", 2, 8, 2, 64, torch.float16))
    results.append(run_test("L1 typical FP16", 2, 128, 4, 64, torch.float16))
    results.append(run_test("L1 typical D128 FP16", 2, 128, 4, 128, torch.float16))

    # === Large-scale tests ===
    results.append(run_test("L2 large FP32", 4, 2048, 8, 64, torch.float32))
    results.append(run_test("L2 large FP16", 4, 2048, 8, 64, torch.float16))

    # Summary
    total = len(results)
    passed = sum(r[1] for r in results)
    failed = total - passed
    print(f"\n{'='*60}")
    print(f"PyTorch test results ({OP_NAME})")
    print(f"{'='*60}")
    for name, ok, diff in results:
        status = "PASSED" if ok else "FAILED"
        print(f"  {name}: {status} (Max diff={diff:.6e})")
    print(f"{'='*60}")
    print(f"Total: {total}, Passed: {passed}, Failed: {failed}")
    print(f"Status: {'PASSED' if failed == 0 else 'FAILED'}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
