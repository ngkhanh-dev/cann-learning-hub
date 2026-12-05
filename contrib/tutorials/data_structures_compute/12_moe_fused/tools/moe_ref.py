"""PyTorch reference implementation (ground truth) for the MoE Router path and numerical example of a full MoE layer.

Router path (reference for the moe_router_fused operator in this experiment):
    scores      = x @ W_gate                 # [N, D] x [D, E] -> [N, E]
    gate_scores = softmax(scores, dim=-1)    # row-wise normalization
    topk_scores, topk_idx = topk(gate_scores, K, dim=-1, sorted=True)
    topk_weights = topk_scores / sum(topk_scores, dim=-1)

Tie-break rule (documented for M1 acceptance criteria):
    - Inputs follow a continuous random distribution (randn quantized to FP16), so the probability of ties under FP32 reference computation is ~0;
    - torch.topk(sorted=True) outputs values in descending order; both this reference and the operator align on descending value order;
    - If a tie occurs, the return order of equal values in torch.topk is implementation-defined; test data is designed to avoid this case.

Full MoE layer reference (used only for numerical examples in theoretical report analysis, not for operator testing):
    Each expert is a standard FFN: out = (silu(x @ W1_e)) @ W2_e
    y[n] = sum_k topk_weights[n, k] * expert_{topk_idx[n,k]}(x[n])

Usage:
    python tools/moe_ref.py --cpu            # CPU reference + self-consistency check
    python tools/moe_ref.py --npu            # NPU reference + CPU/NPU consistency check
    python tools/moe_ref.py --npu --bench    # Additionally output 4-operator sequence baseline latency
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

torch.manual_seed(42)
np.random.seed(42)


# ---------------------------------------------------------------------------
# Router Path Reference
# ---------------------------------------------------------------------------
def moe_router(x, W_gate, K, compute_dtype=torch.float32):
    """MoE Router: matmul -> softmax -> topk -> renorm.

    Args:
        x: [N, D] input tokens (FP16-quantized values carried in a float32 tensor)
        W_gate: [D, E] gating weights
        K: K in top-K
        compute_dtype: computation precision (reference implementation uniformly uses FP32)

    Returns:
        topk_idx:    [N, K] int32
        topk_weights:[N, K] float32 (normalized, row sum equals 1)
        gate_scores: [N, E] float32 (softmax output, for debugging)
    """
    x = x.to(compute_dtype)
    W_gate = W_gate.to(compute_dtype)
    scores = torch.matmul(x, W_gate)                       # [N, E]
    gate_scores = F.softmax(scores, dim=-1)                # [N, E]
    topk_scores, topk_idx = torch.topk(gate_scores, K, dim=-1, sorted=True)
    topk_weights = topk_scores / topk_scores.sum(dim=-1, keepdim=True)
    return topk_idx.to(torch.int32), topk_weights, gate_scores


def moe_layer_ref(x, W_gate, experts, K):
    """Full MoE layer reference (expert FFN + weighted sum), used only for numerical examples in the report.

    Args:
        x: [N, D]
        W_gate: [D, E]
        experts: (W1, W2), where W1: [E, D, F], W2: [E, F, D]
        K: top-K
    Returns:
        y: [N, D]
    """
    topk_idx, topk_weights, _ = moe_router(x, W_gate, K)
    W1, W2 = experts
    E_exp, D_in, F_hid = W1.shape
    N = x.shape[0]
    y = torch.zeros_like(x, dtype=torch.float32)
    for e in range(E_exp):
        sel = (topk_idx == e)                      # [N, K] bool
        tok_ids, k_ids = torch.nonzero(sel, as_tuple=True)
        if tok_ids.numel() == 0:
            continue
        xe = x[tok_ids].to(torch.float32)          # [m, D]
        he = F.silu(xe @ W1[e].to(torch.float32))  # [m, F]
        oe = he @ W2[e].to(torch.float32)          # [m, D]
        w = topk_weights[tok_ids, k_ids].to(torch.float32).unsqueeze(1)
        y.index_add_(0, tok_ids, w * oe)
    return y


# ---------------------------------------------------------------------------
# Data Generation (shares the exact logic with gen_test_data.py to ensure consistent criteria)
# ---------------------------------------------------------------------------
def make_inputs(N, D, E, K, seed=42):
    """Generate FP16-quantized (x, W_gate) and return float32 tensors (carrying FP16 values).

    Reason for choosing FP16 over BF16 (simplified design consistent with Chapter 08 attention_custom):
    Vector Cast instructions on Ascend 910B + CANN 9.0.0 do not support BF16<->FP32 conversion
    (compilation fails with "not support bf16 type cast"), whereas FP16<->FP32 is a verified working path;
    moreover, FP16's 10-bit mantissa exceeds BF16's 8-bit mantissa, leaving more margin for reference comparison.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, D, generator=g)
    W_gate = torch.randn(D, E, generator=g) / (D ** 0.5)
    # Quantize to FP16: the operator consumes FP16 values, so the reference must use the same quantized values
    x = x.half().float()
    W_gate = W_gate.half().float()
    return x, W_gate


def check_cpu_self_consistency(N=256, D=512, E=16, K=2):
    """CPU reference self-consistency: reproducible topk indices, row weight sums equal to 1, and match with NumPy reference."""
    x, W_gate = make_inputs(N, D, E, K)
    idx, w, gate = moe_router(x, W_gate, K)
    assert w.sum(dim=-1).abs().sub(1).max().item() < 1e-5, "Row weight sum is not 1"

    # NumPy reference (independent implementation)
    scores = x.numpy() @ W_gate.numpy()
    scores = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(scores)
    gate_np = e / e.sum(axis=1, keepdims=True)
    # Descending value order; ties broken by smaller index first (equivalent to the "no ties" assumption)
    order = np.argsort(-gate_np, axis=1, kind="stable")
    idx_np = order[:, :K].astype(np.int32)
    w_np = gate_np[np.arange(N)[:, None], idx_np]
    w_np = (w_np / w_np.sum(axis=1, keepdims=True)).astype(np.float32)

    idx_match = (idx.numpy() == idx_np).mean()
    w_close = np.allclose(w.numpy(), w_np, rtol=1e-3, atol=1e-3)
    print(f"[CPU self-check] N={N} D={D} E={E} K={K}")
    print(f"  topk_idx match rate with NumPy reference: {idx_match:.4%}")
    print(f"  topk_weights allclose(rtol=1e-3, atol=1e-3): {w_close}")
    assert idx_match == 1.0 and w_close, "CPU self-consistency check failed"
    return True


def check_cpu_npu(N=256, D=512, E=16, K=2, device_id=0):
    """Consistency between CPU and NPU reference implementations (torch_npu 4-operator sequence vs. CPU reference).

    Precision note: the NPU-side router reference uniformly computes in FP32 (inputs are FP16-quantized values;
    near-ties in softmax may cause index ordering differences, which are expected numerical variations rather than bugs).
    Index comparison uses a tie-aware rule: differing indices whose corresponding softmax scores on both sides differ by < 1e-4
    are counted as "tie differences" (torch.topk order is not guaranteed under near-ties) and reported separately.
    """
    import torch_npu  # noqa: F401

    x, W_gate = make_inputs(N, D, E, K)
    idx_cpu, w_cpu, gate_cpu = moe_router(x, W_gate, K)

    x_npu = x.float().npu(device_id)
    W_npu = W_gate.float().npu(device_id)
    scores = torch.matmul(x_npu, W_npu)
    gate = F.softmax(scores, dim=-1)
    topk_v, topk_i = torch.topk(gate, K, dim=-1, sorted=True)
    topk_w = topk_v / topk_v.sum(dim=-1, keepdim=True)
    torch.npu.synchronize(device_id)

    idx_npu = topk_i.cpu().to(torch.int32)
    w_npu = topk_w.float().cpu()
    gate_npu = gate.cpu()

    diff_mask = (idx_cpu != idx_npu)
    n_diff = int(diff_mask.sum().item())
    # tie-aware: differing indices where both sides' selected scores are nearly identical (near-tie)
    tie_diff = 0
    for n, k in zip(*torch.nonzero(diff_mask, as_tuple=True)):
        v_cpu = gate_cpu[n, idx_cpu[n, k]].item()
        v_npu = gate_npu[n, idx_npu[n, k]].item()
        if abs(v_cpu - v_npu) < 1e-4:
            tie_diff += 1
    n_real_diff = n_diff - tie_diff

    idx_match = 1.0 - n_diff / (N * K)
    w_ok = torch.allclose(w_cpu, w_npu, rtol=1e-3, atol=1e-3)
    print(f"[CPU vs NPU] N={N} D={D} E={E} K={K} (NPU-side FP32 reference)")
    print(f"  topk_idx match rate: {idx_match:.4%}  (mismatches: {n_diff}, "
          f"of which near-tie diffs: {tie_diff}, real diffs: {n_real_diff})")
    print(f"  topk_weights allclose(rtol=1e-3, atol=1e-3): {w_ok}")
    assert n_real_diff == 0 and w_ok, "Real inconsistency found between CPU and NPU references"
    return True


def bench_baseline(N, D, E, K, device_id=0, warmup=50, repeat=200):
    """Baseline latency of the unfused 4-operator sequence (torch_npu), used in M5.

    Sequence: matmul -> softmax -> topk -> div, with FP16 inputs (matching the fused operator interface).
    """
    import torch_npu  # noqa: F401

    x, W_gate = make_inputs(N, D, E, K)
    x_npu = x.half().npu(device_id)
    W_npu = W_gate.half().npu(device_id)

    def four_ops():
        scores = torch.matmul(x_npu, W_npu)
        gate = F.softmax(scores, dim=-1)
        topk_v, _ = torch.topk(gate, K, dim=-1, sorted=True)
        return topk_v / topk_v.sum(dim=-1, keepdim=True)

    for _ in range(warmup):
        four_ops()
    torch.npu.synchronize(device_id)

    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        four_ops()
        torch.npu.synchronize(device_id)
        times.append((time.perf_counter() - t0) * 1e3)  # ms

    times = np.array(times)
    print(f"[baseline 4-op] N={N} D={D} E={E} K={K}: "
          f"mean={times.mean():.4f} ms  median={np.median(times):.4f} ms  "
          f"p99={np.percentile(times, 99):.4f} ms")
    return times


def demo_full_moe():
    """Numerical example of a full MoE layer (referenced in Chapter 2 of the report)."""
    N, D, E_exp, F_hid, K = 8, 64, 8, 128, 2
    g = torch.Generator().manual_seed(0)
    x = torch.randn(N, D, generator=g).half().float()
    W_gate = torch.randn(D, E_exp, generator=g).half().float()
    W1 = torch.randn(E_exp, D, F_hid, generator=g).half().float()
    W2 = torch.randn(E_exp, F_hid, D, generator=g).half().float()

    y = moe_layer_ref(x, W_gate, (W1, W2), K)

    # Naive per-token computation comparison
    idx, w, _ = moe_router(x, W_gate, K)
    y2 = torch.zeros_like(y)
    for n in range(N):
        for k in range(K):
            e = idx[n, k].item()
            h = F.silu(x[n] @ W1[e])
            y2[n] += w[n, k] * (h @ W2[e])
    ok = torch.allclose(y, y2, rtol=1e-4, atol=1e-4)
    print(f"[full MoE layer demo] vectorized reference vs per-token reference match: {ok}")
    print(f"  y[:2, :4] =\n{y[:2, :4]}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--npu", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    if not (args.cpu or args.npu):
        args.cpu = True

    ok = True
    if args.cpu:
        ok &= check_cpu_self_consistency()
        ok &= demo_full_moe()
    if args.npu:
        if not torch_npu_available():
            print("torch_npu is unavailable; skipping NPU check")
            return 1
        ok &= check_cpu_npu(device_id=args.device)
    if args.bench:
        if not args.npu:
            print("--bench requires --npu")
            return 1
        for (N, D, E, K) in [(128, 512, 16, 2), (1024, 1024, 32, 4), (4096, 2048, 8, 2)]:
            bench_baseline(N, D, E, K, device_id=args.device)
    print("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    return 0 if ok else 1


def torch_npu_available():
    try:
        import torch_npu  # noqa: F401
        return torch_npu.npu.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    sys.exit(main())