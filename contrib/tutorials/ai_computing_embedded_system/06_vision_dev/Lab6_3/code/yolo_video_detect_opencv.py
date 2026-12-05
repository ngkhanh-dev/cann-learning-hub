# -*- coding: utf-8 -*-
"""
yolo_video_detect_opencv.py - Ascend Orange Pi Video YOLO Object Detection (OpenCV Pure CPU Path)
====================================================================================================
Runtime Environment: Ascend Orange Pi AIPro (Ascend 310B4 NPU)
Dependencies: CANN Toolkit, AscendCL (acl), OpenCV, NumPy

Features:
  1. Read video frames using OpenCV VideoCapture
  2. Frame-by-frame OpenCV letterbox resizing (CPU)
  3. Run pure OM model inference (float32 input, no AIPP)
  4. YOLOv8 postprocessing (decoding + NMS)
  5. Draw detection results and write annotated video to output/

Purpose: Compare against yolo_video_detect.py (DVPP+AIPP) to verify hardware acceleration gains.

Usage:
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  python3 yolo_video_detect_opencv.py [video_path]

  Default video: ../images/dog.mp4
"""

import os
import sys
import time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yolo_postprocess import (
    letterbox, yolov8_decode, yolov8_decode_raw, scale_boxes, draw_detections, COCO_NAMES
)

try:
    import acl
except ImportError:
    print("[ERROR] Failed to import acl module. Please source the CANN environment first:")
    print("  source /usr/local/Ascend/ascend-toolkit/set_env.sh")
    sys.exit(1)

ACL_MEM_MALLOC_NORMAL_ONLY = 2
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2

MODEL_PATH = "../output/yolov8n_pure.om"
VIDEO_PATH = sys.argv[1] if len(sys.argv) > 1 else "../images/dog.mp4"
OUTPUT_DIR = "../output"
INPUT_SIZE = 640
CONF_THRES = 0.25
IOU_THRES = 0.45
NUM_CLASSES = 80


class OpenCVVideoDetector:
    """
    OpenCV + Pure OM Video YOLO Detector (no DVPP, no AIPP)

    Frame-by-Frame Processing Pipeline:
      Video frame (BGR) -> letterbox resize (CPU) -> BGR->RGB (CPU) -> normalize /255 (CPU)
      -> HWC->CHW (CPU) -> float32 -> pure OM inference -> YOLO postprocessing -> Draw results

    Comparison Notes:
      - Full CPU preprocessing, float32 input (4 bytes)
      - vs. DVPP+AIPP: Hardware preprocessing on NPU, uint8 input (1 byte)
    """

    def __init__(self, model_path, device_id=0):
        self.device_id = device_id
        self.model_path = model_path
        self._init_acl()
        self._load_model()

    def _init_acl(self):
        ret = acl.init()
        assert ret in (0, 100002)
        acl.rt.set_device(self.device_id)
        self.context, _ = acl.rt.create_context(self.device_id)
        self.stream, _ = acl.rt.create_stream()
        print(f"[OK] ACL initialized successfully")

    def _load_model(self):
        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        assert ret == 0
        self.model_desc = acl.mdl.create_desc()
        acl.mdl.get_desc(self.model_desc, self.model_id)
        self.input_size = acl.mdl.get_input_size_by_index(self.model_desc, 0)
        self.num_outputs = acl.mdl.get_num_outputs(self.model_desc)
        self.output_sizes = []
        self.output_dims_list = []
        for i in range(self.num_outputs):
            sz = acl.mdl.get_output_size_by_index(self.model_desc, i)
            self.output_sizes.append(sz)
            dr = acl.mdl.get_output_dims(self.model_desc, i)
            if isinstance(dr, tuple) and isinstance(dr[0], dict):
                dims = tuple(dr[0]['dims'])
            elif isinstance(dr, dict):
                dims = tuple(dr['dims'])
            else:
                dims = tuple(dr)
                if dims[0] == len(dims) - 1:
                    dims = dims[1:]
            self.output_dims_list.append(dims)
        self.input_dev, _ = acl.rt.malloc(self.input_size, ACL_MEM_MALLOC_NORMAL_ONLY)
        self.in_dataset = acl.mdl.create_dataset()
        acl.mdl.add_dataset_buffer(self.in_dataset,
            acl.create_data_buffer(self.input_dev, self.input_size))
        self.output_devs = []
        self.out_bufs = []
        self.out_dataset = acl.mdl.create_dataset()
        for i in range(self.num_outputs):
            dev, _ = acl.rt.malloc(self.output_sizes[i], ACL_MEM_MALLOC_NORMAL_ONLY)
            buf = acl.create_data_buffer(dev, self.output_sizes[i])
            acl.mdl.add_dataset_buffer(self.out_dataset, buf)
            self.output_devs.append(dev)
            self.out_bufs.append(buf)
        print(f"[OK] Pure OM model loaded successfully: {self.model_path}")

    def detect_frame(self, frame):
        """OpenCV preprocessing + pure OM inference"""
        orig_h, orig_w = frame.shape[:2]

        # letterbox (CPU)
        img640, ratio, (dw, dh) = letterbox(frame, (INPUT_SIZE, INPUT_SIZE))

        # BGR->RGB + normalization + HWC->CHW + float32 (full CPU)
        rgb = cv2.cvtColor(img640, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype(np.float32) / 255.0
        chw = normalized.transpose(2, 0, 1).reshape(1, 3, INPUT_SIZE, INPUT_SIZE)
        input_data = np.ascontiguousarray(chw)

        # Pure OM inference
        acl.rt.memcpy(self.input_dev, self.input_size,
                      input_data.ctypes.data, self.input_size,
                      ACL_MEMCPY_HOST_TO_DEVICE)
        ret = acl.mdl.execute(self.model_id, self.in_dataset, self.out_dataset)
        assert ret == 0
        acl.rt.synchronize_stream(self.stream)

        # Postprocessing (read all outputs)
        all_outputs = []
        for i in range(self.num_outputs):
            out_np = np.zeros(self.output_sizes[i], dtype=np.uint8)
            acl.rt.memcpy(out_np.ctypes.data, self.output_sizes[i],
                          self.output_devs[i], self.output_sizes[i],
                          ACL_MEMCPY_DEVICE_TO_HOST)
            out_data = out_np.view(np.float32)
            out_count = 1
            for d in self.output_dims_list[i]:
                out_count *= d
            out_data = out_data[:out_count].reshape(self.output_dims_list[i])
            all_outputs.append(out_data)
        detections = yolov8_decode_raw(all_outputs, CONF_THRES, IOU_THRES)
        scaled_dets = scale_boxes(detections, ratio, dw, dh, orig_w, orig_h)
        return scaled_dets

    def cleanup(self):
        for buf in self.out_bufs:
            acl.destroy_data_buffer(buf)
        acl.mdl.destroy_dataset(self.in_dataset)
        acl.mdl.destroy_dataset(self.out_dataset)
        acl.rt.free(self.input_dev)
        for dev in self.output_devs:
            acl.rt.free(dev)
        acl.mdl.destroy_desc(self.model_desc)
        acl.mdl.unload(self.model_id)
        acl.rt.destroy_stream(self.stream)
        acl.rt.destroy_context(self.context)
        acl.rt.reset_device(self.device_id)
        acl.finalize()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Ascend Orange Pi Video YOLO Object Detection (OpenCV Pure CPU Path)")
    print("  Hardware: Ascend 310B4 NPU (NPU for inference only, full CPU preprocessing)")
    print("=" * 60)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"Failed to open video: {VIDEO_PATH}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {VIDEO_PATH}")
    print(f"  Frames: {total}, Resolution: {orig_w}x{orig_h}, Frame rate: {fps:.1f} fps")

    detector = OpenCVVideoDetector(MODEL_PATH)

    result_path = os.path.join(OUTPUT_DIR, "opencv_video_result.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(result_path, fourcc, fps if fps > 0 else 25,
                             (orig_w, orig_h))

    frame_idx = 0
    total_time = 0
    print("\nStarting frame-by-frame detection...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        t0 = time.time()
        detections = detector.detect_frame(frame)
        infer_ms = (time.time() - t0) * 1000
        total_time += infer_ms

        result_frame = draw_detections(frame, detections)
        cur_fps = 1000.0 / infer_ms if infer_ms > 0 else 0
        cv2.putText(result_frame, f"Frame {frame_idx}/{total}  {infer_ms:.1f}ms  {cur_fps:.1f}fps",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        writer.write(result_frame)

        if frame_idx % 50 == 0 or frame_idx == total:
            print(f"  Frame {frame_idx}/{total}: {infer_ms:.2f} ms, "
                  f"{len(detections)} objects, {cur_fps:.1f} fps")

    cap.release()
    writer.release()

    avg_ms = total_time / frame_idx if frame_idx > 0 else 0
    avg_fps = frame_idx / (total_time / 1000) if total_time > 0 else 0
    print(f"\n{'=' * 60}")
    print(f"  Video detection complete!")
    print(f"  Total frames:    {frame_idx}")
    print(f"  Average latency: {avg_ms:.2f} ms/frame")
    print(f"  Average FPS:     {avg_fps:.1f} fps")
    print(f"  Output video:    {result_path} ({os.path.getsize(result_path)//1024} KB)")
    print(f"{'=' * 60}")

    detector.cleanup()


if __name__ == '__main__':
    main()
