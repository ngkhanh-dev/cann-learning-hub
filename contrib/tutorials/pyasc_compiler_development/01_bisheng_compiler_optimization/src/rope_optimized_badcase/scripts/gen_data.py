# ============================================================================
# Test Data Generation Script - rope_optimized
# ============================================================================
#
# Generates Level 0 test data by default (B=2, S=8, H=2, D=64, FP32)
# Can be overridden via command-line arguments

import numpy as np
import os
import sys
import math

from golden import compute_golden

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# Default parameters: Level 0 small-scale data
B = 2
S = 8
H = 2
D = 64
DTYPE = np.float32

# Override via command-line arguments
if len(sys.argv) >= 5:
    B = int(sys.argv[1])
    S = int(sys.argv[2])
    H = int(sys.argv[3])
    D = int(sys.argv[4])
if len(sys.argv) >= 6:
    dtype_str = sys.argv[5].lower()
    if dtype_str in ("half", "fp16", "float16"):
        DTYPE = np.float16
    elif dtype_str in ("float", "fp32", "float32"):
        DTYPE = np.float32

# Set random seed for reproducibility
np.random.seed(42)

# Generate x: [B, S, H, D]
x = np.random.randn(B, S, H, D).astype(DTYPE)

# Generate cos/sin: [S, D]
# Use standard RoPE positional encoding formula
position = np.arange(S, dtype=np.float32).reshape(-1, 1)  # [S, 1]
div_term = np.exp(np.arange(0, D, 2, dtype=np.float32) * (-math.log(10000.0) / D))  # [D/2]
angles = position * div_term  # [S, D/2]

cos = np.zeros((S, D), dtype=DTYPE)
sin = np.zeros((S, D), dtype=DTYPE)
# Halves layout: second half duplicates first half values (matches kernel's rotate_half, see Section 11.1.1)
cos[:, : D // 2] = np.cos(angles).astype(DTYPE)
cos[:, D // 2 :] = np.cos(angles).astype(DTYPE)
sin[:, : D // 2] = np.sin(angles).astype(DTYPE)
sin[:, D // 2 :] = np.sin(angles).astype(DTYPE)

# Save inputs
x.tofile("input/input_x.bin")
cos.tofile("input/input_cos.bin")
sin.tofile("input/input_sin.bin")

# Compute golden reference
golden = compute_golden(x, cos, sin)
golden.tofile("output/golden.bin")

print(f"Generated test data: B={B}, S={S}, H={H}, D={D}, dtype={DTYPE}")
print(f"  input/input_x.bin:   shape={x.shape}, dtype={x.dtype}, bytes={x.nbytes}")
print(f"  input/input_cos.bin: shape={cos.shape}, dtype={cos.dtype}, bytes={cos.nbytes}")
print(f"  input/input_sin.bin: shape={sin.shape}, dtype={sin.dtype}, bytes={sin.nbytes}")
print(f"  output/golden.bin:   shape={golden.shape}, dtype={golden.dtype}, bytes={golden.nbytes}")
