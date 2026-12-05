"""Generate fixed-seed MoE Router test data and persist to disk for the C++ test program and Python cases.

Each case has a directory data/<case_name>/ containing:
    x_f32.npy            float32 tensor (carrying FP16-quantized values), [N, D]
    wgate_f32.npy        float32 tensor (carrying FP16-quantized values), [D, E]
    x_fp16.bin           raw FP16 bytes (loaded directly on the C++ side), [N, D]
    wgate_fp16.bin       raw FP16 bytes, [D, E]
    ref_topk_idx.npy     int32 reference indices, [N, K]
    ref_topk_weights.npy float32 reference weights, [N, K]
    meta.json            metadata including N/D/E/K/seed

Notes:
    - Interface data type is FP16 (simplified design consistent with Chapter 08 attention_custom;
      vector Cast on Ascend 910B + CANN 9.0.0 does not support BF16<->FP32, see moe_ref.make_inputs comments).
    - The naive vector implementation has no Cube/TopK high-level library alignment constraints, so w_gate is no longer
      zero-padded; its second dimension equals the actual expert count E (E_pad in meta.json always equals E and is kept for compatibility).
    - Covers boundary shapes: N not a multiple of 32, minimal scale N=16, E=4 boundary, large N, etc.

Usage:
    python tools/gen_test_data.py [--out data]
"""

import argparse
import json
import os

import numpy as np
import torch

from moe_ref import make_inputs, moe_router

# (case_name, N, D, E, K)
CASES = [
    ("case_128_512_16_2", 128, 512, 16, 2),    # Standard shape
    ("case_100_512_16_2", 100, 512, 16, 2),    # N not a multiple of 32
    ("case_16_256_8_2", 16, 256, 8, 2),        # Minimal scale
    ("case_256_1024_4_4", 256, 1024, 4, 4),    # E=4 boundary
    ("case_1024_1024_32_4", 1024, 1024, 32, 4),
    ("case_4096_2048_8_2", 4096, 2048, 8, 2),  # Large N
    ("case_512_512_8_2", 512, 512, 8, 2),      # Multi-core partitioning
    ("case_129_256_16_2", 129, 256, 16, 2),    # N not a multiple of 32 and > 32
]


def fp16_bytes(t_f32: torch.Tensor) -> bytes:
    """float32 tensor (FP16 values) -> raw FP16 bytes (little-endian, row-major)."""
    return t_f32.half().view(torch.int16).contiguous().numpy().tobytes()


def gen_case(case_name, N, D, E, K, out_dir, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    x, W_gate = make_inputs(N, D, E, K, seed=seed)
    idx, w, _ = moe_router(x, W_gate, K)  # FP32 reference (actual E columns)

    np.save(os.path.join(out_dir, "x_f32.npy"), x.numpy())
    np.save(os.path.join(out_dir, "wgate_f32.npy"), W_gate.numpy())
    with open(os.path.join(out_dir, "x_fp16.bin"), "wb") as f:
        f.write(fp16_bytes(x))
    with open(os.path.join(out_dir, "wgate_fp16.bin"), "wb") as f:
        f.write(fp16_bytes(W_gate))
    np.save(os.path.join(out_dir, "ref_topk_idx.npy"), idx.numpy())
    np.save(os.path.join(out_dir, "ref_topk_weights.npy"), w.numpy())
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"name": case_name, "N": N, "D": D, "E": E, "E_pad": E, "K": K, "seed": seed},
                  f, indent=2)
    print(f"[gen] {case_name}: N={N} D={D} E={E} K={K} -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    for name, N, D, E, K in CASES:
        gen_case(name, N, D, E, K, os.path.join(args.out, name))
    print(f"[gen] done, {len(CASES)} cases under {args.out}/")


if __name__ == "__main__":
    main()
