# -*- coding: utf-8 -*-
"""
Phase 1: Generate baseline results directly from pretrained ProGAN.

Loads celebaCropped 128×128 pretrained weights, fixes 16 latent vectors,
generates outputs/baseline/baseline_grid.png, and saves fixed_latent/fixed_z.pt
for subsequent fine-tuning comparison.

Device-adaptive: NPU > CUDA > CPU. Can be smoke-tested on CPU locally when no NPU is available.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure _common in the same directory can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    PROJECT_DIR,
    OUTPUT_DIR,
    setup_device,
    load_pgans,
    get_or_create_fixed_z,
    generate_grid,
    DEFAULT_NUM_FIXED,
    DEFAULT_NROW,
    log,
)


def main() -> int:
    dev = setup_device()
    model = load_pgans(base_lr=1e-5, useGPU=dev["useGPU"])
    fixed_z = get_or_create_fixed_z(model, n=DEFAULT_NUM_FIXED)

    out_dir = OUTPUT_DIR / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    generate_grid(model, fixed_z, out_dir / "baseline_grid.png", nrow=DEFAULT_NROW)

    # Also save a full pre-fine-tuning checkpoint (step_0000)
    step0 = OUTPUT_DIR / "step_0000"
    step0.mkdir(parents=True, exist_ok=True)
    torch_save_step0(model, step0 / "progan_finetuned.pth")
    log("baseline done.")
    return 0


def torch_save_step0(model, path: Path) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.getStateDict(), path)
    log(f"saved step_0000 checkpoint -> {path}")


if __name__ == "__main__":
    import torch  # noqa: F401
    sys.exit(main())
