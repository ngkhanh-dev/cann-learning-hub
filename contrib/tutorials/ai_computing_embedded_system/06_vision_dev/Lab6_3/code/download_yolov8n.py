#!/usr/bin/env python3
"""Prepare the YOLOv8n ONNX model.

This repository no longer bundles model files such as yolov8n.onnx or mini_yolo.onnx
(ONNX files are not permitted in the repository).
This script prioritizes downloading the pre-exported yolov8n.onnx from a direct URL;
if the direct download fails, it falls back to fetching the official yolov8n.pt weights
via ultralytics and exporting them as yolov8n.onnx in the current directory.

Usage:
    python3 download_yolov8n.py            # Default output: yolov8n.onnx in current directory
    python3 download_yolov8n.py --out /path/yolov8n.onnx

Direct download requires no extra dependencies; the ultralytics fallback requires:
    pip install ultralytics onnx
"""
import argparse, os, sys, urllib.request

DEFAULT_OUT = "yolov8n.onnx"
DIRECT_URL = "https://www.qmpan.com/f/1LXkCp/yolov8n.onnx"


def download_direct(out_path):
    print(f"[INFO] Downloading yolov8n.onnx from direct URL: {DIRECT_URL}")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    urllib.request.urlretrieve(DIRECT_URL, out_path)
    print(f"[OK] Downloaded: {out_path} ({os.path.getsize(out_path)/1024/1024:.2f} MB)")


def export_via_ultralytics(out_path):
    from ultralytics import YOLO
    print("[INFO] Direct download failed; falling back to ultralytics export...")
    weight = "yolov8n.pt"
    model = YOLO(weight)
    model.export(format="onnx", imgsz=640, simplify=True, opset=12)
    exported = "yolov8n.onnx"
    if exported != out_path and os.path.exists(exported):
        os.replace(exported, out_path)
    print(f"[OK] Exported ONNX model: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT, help="Output ONNX file path")
    args = ap.parse_args()

    if os.path.exists(args.out):
        print(f"[SKIP] {args.out} already exists, skipping download.")
        return

    try:
        download_direct(args.out)
        return
    except Exception as e:
        print(f"[WARN] Direct download failed: {e}")

    try:
        export_via_ultralytics(args.out)
    except ImportError:
        print("[ERROR] Direct download failed and ultralytics fallback dependency is not installed.", file=sys.stderr)
        print("        Please run `pip install ultralytics onnx` and retry, or download manually from:",
              file=sys.stderr)
        print(f"        {DIRECT_URL}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
