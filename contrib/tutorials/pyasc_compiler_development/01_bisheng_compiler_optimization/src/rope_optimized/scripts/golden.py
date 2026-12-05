# ============================================================================
# Golden Reference Computation (Shared by Both Paths) - RoPE Optimized
# ============================================================================
#
# Implements HuggingFace-style RoPE:
#   output = x * cos + rotate_half(x) * sin
#
# where rotate_half(x) splits x into two halves [x1, x2] along the last dimension and returns [-x2, x1]
#
# This file is imported by both gen_data.py and test_torch.py.

import numpy as np
import torch


def rotate_half(x):
    """Split x into two halves along the last dimension and return [-x2, x1].

    x1 = x[..., :D//2]
    x2 = x[..., D//2:]
    return cat([-x2, x1], dim=-1)
    """
    if isinstance(x, np.ndarray):
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return np.concatenate([-x2, x1], axis=-1)
    else:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat([-x2, x1], dim=-1)


def compute_golden(x, cos, sin):
    """Compute the reference output for RoPE.

    Args:
        x: [B, S, H, D] numpy array or torch.Tensor
        cos: [S, D] numpy array or torch.Tensor
        sin: [S, D] numpy array or torch.Tensor

    Returns:
        [B, S, H, D] reference output
    """
    if isinstance(x, np.ndarray):
        # Broadcast cos/sin from [S, D] to [B, S, H, D]
        cos_expanded = cos[np.newaxis, :, np.newaxis, :]  # [1, S, 1, D]
        sin_expanded = sin[np.newaxis, :, np.newaxis, :]  # [1, S, 1, D]
    else:
        cos_expanded = cos.unsqueeze(0).unsqueeze(2)  # [1, S, 1, D]
        sin_expanded = sin.unsqueeze(0).unsqueeze(2)  # [1, S, 1, D]

    output = x * cos_expanded + rotate_half(x) * sin_expanded
    return output
