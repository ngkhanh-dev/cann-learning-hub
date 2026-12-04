# Lab 6.3 Source Code

This directory contains the YOLOv8 image and video detection examples for Orange Pi AI Pro with an Ascend 310B4 NPU. It includes hardware-accelerated preprocessing with DVPP and AIPP and a CPU preprocessing path with OpenCV.

## Files

| File | Description |
| --- | --- |
| `export_om.sh` | Uses ATC to convert YOLOv8 from ONNX to OM for Ascend 310B4 |
| `aipp_yolo.cfg` | Static AIPP preprocessing configuration (RGB888_U8, 640 × 640 input) |
| `yolo_postprocess.py` | YOLOv8 utilities for letterbox preprocessing, output decoding, NMS, coordinate remapping, and visualization |
| `yolo_image_detect.py` | Image detection with DVPP and AIPP: DVPP JPEG decoding, VPC resize, and NPU inference |
| `yolo_image_detect_opencv.py` | Image detection with CPU-side OpenCV decoding and resize followed by NPU inference |
| `yolo_video_detect.py` | Video detection with DVPP and AIPP, using DVPP decoding and VPC resize per frame |
| `yolo_video_detect_opencv.py` | Video detection with CPU-side OpenCV letterbox resizing per frame |
| `yolo_usb_camera_detect.py` | Real-time USB video capture, NPU detection, and HDMI output |
| `benchmark_compare.py` | Compares OpenCV with plain OM, OpenCV with AIPP-enabled OM, and DVPP with AIPP-enabled OM |
| `download_yolov8n.py` | Obtains `yolov8n.onnx`. It tries a direct download, then falls back to an Ultralytics export. |
| `yolov8n.onnx` | YOLOv8n ONNX model. Obtain separately with `python3 download_yolov8n.py`. |
| `fusion_result.json` | Operator fusion results |

## Obtaining the Model

Run the following command to obtain `yolov8n.onnx` in this directory:

```bash
python3 download_yolov8n.py
```

The script first tries to download a pre-exported `yolov8n.onnx`. If the download fails, install Ultralytics to enable the export fallback:

```bash
pip install ultralytics onnx
python3 download_yolov8n.py
```

Once the model is available, run `bash export_om.sh yolov8n.onnx ../output` to convert it with ATC.
