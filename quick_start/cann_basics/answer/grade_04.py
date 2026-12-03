"""grade_04.py — CANN Basics NPU Practice Grading Script

Reference answers and verification logic for the four practice exercises:
  Exercise 1 (Basic): z = x² + y, verify all elements equal 7.0
  Exercise 2 (Intermediate): CPU vs. NPU matrix multiplication performance comparison
  Exercise 3 (Challenge): Batched matrix multiplication vs. looped single matrix multiplication performance comparison
  Exercise 4 (Challenge): NPU image Gaussian blur (convolution operation)
"""

import time
import torch


def grade(user_globals):
    print("=" * 60)
    print("  CANN Basics Practice Exercises — Grading Results")
    print("=" * 60)

    results = []
    results.append(_check_practice_1(user_globals))
    results.append(_check_practice_2(user_globals))
    results.append(_check_practice_3(user_globals))
    results.append(_check_practice_4(user_globals))

    print("\n" + "=" * 60)
    passed = sum(results)
    total = len(results)
    for i, ok in enumerate(results):
        tag = "✓ Passed" if ok else "✗ Failed (or incomplete)"
        print(f"  Exercise {i+1}: {tag}")
    print("=" * 60)
    if passed == total:
        print(f"🎉 All {total} exercises passed!")
    else:
        print(f"Score: {passed}/{total}")
    print()
    _print_reference_answers()


def _check_practice_1(g):
    """Exercise 1: z = x² + y, verify all elements equal 7.0"""
    print("\n--- Exercise 1 (Basic): z = x² + y ---")
    try:
        z = g.get("z")
        if z is None:
            print("  ✗ Variable z not found; please complete the code and run it.")
            return False
        expected = torch.full((1000,), 7.0)
        ok = torch.allclose(z, expected)
        z_npu = g.get("z_npu")
        on_npu = z_npu is not None and "npu" in str(z_npu.device)
        print(f"  z shape: {tuple(z.shape)}, dtype: {z.dtype}")
        print(f"  First 5 elements of z: {z[:5].tolist()}")
        print(f"  Executed on NPU: {'✓' if on_npu else '✗'}")
        print(f"  All elements equal 7.0: {'✓' if ok else '✗'}")
        return ok and on_npu
    except Exception as e:
        print(f"  ✗ Verification exception: {e}")
        return False


def _check_practice_2(g):
    """Exercise 2: CPU vs. NPU matrix multiplication performance comparison"""
    print("\n--- Exercise 2 (Intermediate): CPU vs. NPU Matrix Multiplication Performance ---")
    try:
        c_cpu = g.get("c_cpu")
        c_npu = g.get("c_npu")
        if c_cpu is None or c_npu is None:
            print("  ✗ Variables c_cpu / c_npu not found; please complete the code and run it.")
            return False

        # Check the result of the last iteration (N=2048)
        consistent = torch.allclose(c_cpu, c_npu.cpu(), atol=1e-1)
        print(f"  c_cpu shape: {tuple(c_cpu.shape)}")
        print(f"  c_npu device: {c_npu.device}")
        print(f"  Results consistent: {'✓' if consistent else '✗'}")

        # Also run a reference benchmark to verify the concept
        for N in [128, 512, 2048]:
            a_cpu = torch.randn(N, N, dtype=torch.float32)
            b_cpu = torch.randn(N, N, dtype=torch.float32)
            t0 = time.time()
            _ = torch.matmul(a_cpu, b_cpu)
            t_cpu = time.time() - t0
            a_npu, b_npu = a_cpu.npu(), b_cpu.npu()
            torch.npu.synchronize()
            t0 = time.time()
            _ = torch.matmul(a_npu, b_npu)
            torch.npu.synchronize()
            t_npu = time.time() - t0
            print(f"  N={N:>4}: CPU={t_cpu*1000:>8.2f}ms  NPU={t_npu*1000:>8.2f}ms  Speedup={t_cpu/t_npu:>6.2f}x")

        return consistent
    except Exception as e:
        print(f"  ✗ Verification exception: {e}")
        return False


def _check_practice_3(g):
    """Exercise 3: Batched matrix multiplication vs. looped single matrix multiplication performance comparison"""
    print("\n--- Exercise 3 (Challenge): Batched MatMul vs. Looped Single MatMul ---")
    try:
        c_bmm = g.get("c_bmm")
        c_loop = g.get("c_loop")
        if c_bmm is None or c_loop is None:
            print("  ✗ Variables c_bmm / c_loop not found; please complete the code and run it.")
            return False

        # Check the result of the last iteration (B=128)
        consistent = torch.allclose(c_bmm, c_loop, atol=1e-1)
        print(f"  c_bmm shape: {tuple(c_bmm.shape)}")
        print(f"  c_loop shape: {tuple(c_loop.shape)}")
        print(f"  Results consistent: {'✓' if consistent else '✗'}")

        # Also run a reference benchmark to verify the concept
        B, M, K, N = 128, 256, 256, 256
        a = torch.randn(B, M, K, dtype=torch.float32).npu()
        b = torch.randn(B, K, N, dtype=torch.float32).npu()
        for _ in range(3): torch.bmm(a, b)
        torch.npu.synchronize()
        t0 = time.time()
        for _ in range(20): _ = torch.bmm(a, b)
        torch.npu.synchronize(); t_bmm = (time.time()-t0)/20*1000
        t0 = time.time()
        for _ in range(20): _ = torch.stack([torch.matmul(a[i], b[i]) for i in range(B)])
        torch.npu.synchronize(); t_loop = (time.time()-t0)/20*1000
        print(f"  B=128: bmm={t_bmm:.2f}ms loop={t_loop:.2f}ms speedup={t_loop/t_bmm:.1f}x")

        return consistent
    except Exception as e:
        print(f"  ✗ Verification exception: {e}")
        return False


def _check_practice_4(g):
    """Exercise 4: NPU image Gaussian blur (convolution)"""
    print("\n--- Exercise 4 (Challenge): NPU Image Gaussian Blur (Convolution) ---")
    try:
        result = g.get("result")
        blur_cpu = g.get("blur_cpu")
        if result is None or blur_cpu is None:
            print("  ✗ Variables result / blur_cpu not found; please complete the code and run it.")
            return False

        # Check output shape
        print(f"  result shape: {tuple(result.shape)}")
        if result.shape != (1, 3, 512, 512):
            print(f"  ✗ Output shape does not match expected (1, 3, 512, 512)")
            return False

        # Check consistency between CPU and NPU results
        diff = (blur_cpu - result).abs().max().item()
        consistent = diff < 1e-3
        print(f"  Max difference between CPU and NPU: {diff:.6f}")
        print(f"  Results consistent: {'✓' if consistent else '✗'}")

        # Check whether executed on NPU
        npu_time = g.get("npu_time")
        cpu_time = g.get("cpu_time")
        if npu_time and cpu_time:
            speedup = cpu_time / npu_time
            print(f"  CPU: {cpu_time*1000:.2f} ms, NPU: {npu_time*1000:.2f} ms, Speedup: {speedup:.1f}x")

        return consistent
    except Exception as e:
        print(f"  ✗ Verification exception: {e}")
        return False


def _print_reference_answers():
    print("\n  Reference answers are saved in answer/grade_04.py; please view the source file directly.")


# ── Reference Answers (for reference only; not printed during grading) ────
#
# Exercise 1:
#   x = torch.full((1000,), 2.0, dtype=torch.float32)
#   y = torch.full((1000,), 3.0, dtype=torch.float32)
#   z_npu = x.npu() * x.npu() + y.npu()
#   z = z_npu.cpu()
#
# Exercise 2:
#   for N in [128, 512, 2048]:
#       a_cpu = torch.randn(N, N, dtype=torch.float32)
#       b_cpu = torch.randn(N, N, dtype=torch.float32)
#       c_cpu = torch.matmul(a_cpu, b_cpu)
#       a_npu, b_npu = a_cpu.npu(), b_cpu.npu()
#       torch.npu.synchronize()
#       c_npu = torch.matmul(a_npu, b_npu)
#       torch.npu.synchronize()
#       consistent = torch.allclose(c_cpu, c_npu.cpu(), atol=1e-1)
#
# Exercise 3:
#   for B in [8,2, 32, 128]:
#       a = torch.randn(B, 256, 256, dtype=torch.float32).npu()
#       b = torch.randn(B, 256, 256, dtype=torch.float32).npu()
#       c_bmm = torch.bmm(a, b)
#       c_loop = torch.stack([torch.matmul(a[i], b[i]) for i in range(B)])
#       consistent = torch.allclose(c_bmm, c_loop, atol=1e-1)
#
# Exercise 4:
#   blur_cpu = F.conv2d(img_tensor, weight, padding=2, groups=3)
#   img_npu = img_tensor.npu()
#   weight_npu = weight.npu()
#   torch.npu.synchronize()
#   blur_npu = F.conv2d(img_npu, weight_npu, padding=2, groups=3)
#   torch.npu.synchronize()
#   result = blur_npu.cpu()
