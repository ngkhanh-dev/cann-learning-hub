# -*- coding: utf-8 -*-
"""
Prepare data/aigibench_128/: read 256×256 facial images from the constructed
AIGIBench-WFIR-ProGAN-1K dataset, resize to 128×128, and save as PNG.

Default input: ../../dataset/AIGIBench-WFIR-ProGAN-1K/images/  (overridable via --src)
Output:        data/aigibench_128/face_000001.png, face_000002.png, ...

Pure Pillow, no NPU/GPU required; runs locally.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
OUT_DIR = SRC_DIR / "data" / "aigibench_128"
OUT_SIZE = 128

SRC_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=None,
                    help="Source image directory (256×256 facial images); errors if not provided.")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="Output directory")
    ap.add_argument("--size", type=int, default=OUT_SIZE)
    args = ap.parse_args()

    if args.src is None:
        print("[prepare] ERROR: --src must be specified for the source image directory.")
        print("        data/aigibench_128 is already provided with the project; re-running this script is usually unnecessary.")
        return 2
    if not args.src.exists():
        print(f"[prepare] ERROR: src not found: {args.src}")
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in args.src.iterdir() if p.suffix.lower() in SRC_EXTS)
    if not files:
        print(f"[prepare] ERROR: no images in {args.src}")
        return 2

    print(f"[prepare] src={args.src}  count={len(files)}  out={args.out}  size={args.size}")

    n_ok = 0
    for i, p in enumerate(files, start=1):
        try:
            with Image.open(p) as img:
                img = img.convert("RGB").resize((args.size, args.size), Image.LANCZOS)
                img.save(args.out / f"face_{i:06d}.png", format="PNG")
            n_ok += 1
        except Exception as e:
            print(f"[prepare] WARN skip {p.name}: {e}")

    print(f"[prepare] done. wrote {n_ok} images to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
