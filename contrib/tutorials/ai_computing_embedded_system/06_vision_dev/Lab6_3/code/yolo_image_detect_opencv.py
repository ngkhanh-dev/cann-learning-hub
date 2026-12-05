# -*- coding: utf-8 -*-
"""
yolo_image_detect_opencv.py - Ascend Orange Pi Image YOLO Object Detection (OpenCV Pure CPU Path)
====================================================================================================
Runtime Environment: Ascend Orange Pi AIPro (Ascend 310B4 NPU)
Dependencies: CANN Toolkit, AscendCL (acl), OpenCV, NumPy

Features:
  1. Software-decode images with OpenCV (CPU)
  2. Resize to 640x640 with OpenCV letterbox (CPU)
  3. Run pure OM model inference (float32 input, no AIPP)
  4. YOLOv8 postprocessing (decoding + NMS)
  5. Draw detection results and save to output/

Purpose: Compare against yolo_image_detect.py (DVPP+AIPP) to verify hardware acceleration gains.

Usage:
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  python3 yolo_image_detect_opencv.py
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

# === Constants ===
ACL_MEM_MALLOC_NORMAL_ONLY = 2
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2

MODEL_PATH = "../output/yolov8n_pure.om"   # Pure OM model (no AIPP)
IMAGE_DIR = "../images"
OUTPUT_DIR = "../output"
INPUT_SIZE = 640
CONF_THRES = 0.25
IOU_THRES = 0.45
NUM_CLASSES = 80

TEST_IMAGES = [
    "dog1.jpg", "dog2.jpg", "cat1.jpg", "cat2.jpg",
]


class OpenCVDetector:
    """
    OpenCV + Pure OM YOLO Detector (no DVPP, no AIPP)

    Processing Pipeline:
      Image -> OpenCV decode (BGR) -> letterbox resize -> BGR->RGB -> normalize /255
      -> HWC->CHW -> float32 -> pure OM inference -> YOLO postprocessing -> Draw results

    Comparison Notes:
      - Decoding: OpenCV CPU (vs. DVPP hardware)
      - Resizing: OpenCV CPU (vs. DVPP VPC hardware)
      - Normalization: NumPy CPU (vs. AIPP hardware)
      - Input type: float32, 4 bytes (vs. AIPP uint8, 1 byte; 4x bandwidth)
    """

    def __init__(self, model_path, device_id=0):
        self.device_id = device_id
        self.model_path = model_path
        self._init_acl()
        self._load_model()

    def _init_acl(self):
        ret = acl.init()
        assert ret in (0, 100002), f"acl.init failed: {ret}"
        ret = acl.rt.set_device(self.device_id)
        assert ret == 0
        self.context, ret = acl.rt.create_context(self.device_id)
        assert ret == 0
        self.stream, ret = acl.rt.create_stream()
        assert ret == 0
        print(f"[OK] ACL initialized successfully (device {self.device_id})")

    def _load_model(self):
        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        assert ret == 0, f"load model failed: {ret}"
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
        self.in_buf = acl.create_data_buffer(self.input_dev, self.input_size)
        acl.mdl.add_dataset_buffer(self.in_dataset, self.in_buf)

        self.output_devs = []
        self.out_bufs = []
        self.out_dataset = acl.mdl.create_dataset()
        for i in range(self.num_outputs):
            dev, _ = acl.rt.malloc(self.output_sizes[i], ACL_MEM_MALLOC_NORMAL_ONLY)
            buf = acl.create_data_buffer(dev, self.output_sizes[i])
            acl.mdl.add_dataset_buffer(self.out_dataset, buf)
            self.output_devs.append(dev)
            self.out_bufs.append(buf)

        print(f"[OK] Model loaded successfully: {self.model_path}")
        print(f"     Input size: {self.input_size} bytes ({self.input_size/1024/1024:.2f} MB, float32)")
        print(f"     Outputs: {self.num_outputs}")

    def detect(self, image_path):
        """
        OpenCV pure CPU preprocessing + pure OM inference

        All preprocessing runs on CPU:
          1. OpenCV imread decoding (CPU Huffman decoding + IDCT)
          2. letterbox resizing (CPU bilinear interpolation)
          3. BGR -> RGB color conversion (CPU)
          4. Normalization /255 (CPU floating-point division)
          5. HWC -> CHW transpose (CPU memory layout permutation)
          6. float32 type casting (CPU)
        """
        timing = {}

        # Step 1: OpenCV decoding (CPU)
        t0 = time.time()
        orig_img = cv2.imread(image_path)
        if orig_img is None:
            raise FileNotFoundError(f"Failed to read image: {image_path}")
        orig_h, orig_w = orig_img.shape[:2]
        timing['opencv_decode'] = (time.time() - t0) * 1000

        # Step 2: letterbox resizing (CPU)
        t0 = time.time()
        img640, ratio, (dw, dh) = letterbox(orig_img, (INPUT_SIZE, INPUT_SIZE))
        timing['letterbox'] = (time.time() - t0) * 1000

        # Step 3: BGR->RGB + normalization + HWC->CHW + float32 (full CPU)
        t0 = time.time()
        rgb = cv2.cvtColor(img640, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype(np.float32) / 255.0
        chw = normalized.transpose(2, 0, 1).reshape(1, 3, INPUT_SIZE, INPUT_SIZE)
        input_data = np.ascontiguousarray(chw)
        timing['preprocess'] = (time.time() - t0) * 1000

        # Step 4: Pure OM inference (float32 input)
        t0 = time.time()
        acl.rt.memcpy(self.input_dev, self.input_size,
                      input_data.ctypes.data, self.input_size,
                      ACL_MEMCPY_HOST_TO_DEVICE)
        ret = acl.mdl.execute(self.model_id, self.in_dataset, self.out_dataset)
        assert ret == 0, f"execute failed: {ret}"
        acl.rt.synchronize_stream(self.stream)
        timing['inference'] = (time.time() - t0) * 1000

        # Step 5: Postprocessing (read all outputs)
        t0 = time.time()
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
        timing['postprocess'] = (time.time() - t0) * 1000

        result_img = draw_detections(orig_img.copy(), scaled_dets)
        return result_img, scaled_dets, timing

    def cleanup(self):
        acl.destroy_data_buffer(self.in_buf)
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
        print("[OK] All resources released")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Ascend Orange Pi Image YOLO Object Detection (OpenCV Pure CPU Path)")
    print("  Hardware: Ascend 310B4 NPU (NPU for inference only, full CPU preprocessing)")
    print("=" * 60)

    detector = OpenCVDetector(MODEL_PATH)

    all_results = []
    for img_name in TEST_IMAGES:
        img_path = os.path.join(IMAGE_DIR, img_name)
        if not os.path.exists(img_path):
            print(f"[SKIP] {img_path} does not exist")
            continue

        print(f"\n--- Processing: {img_name} ---")
        result_img, detections, timing = detector.detect(img_path)

        total_ms = sum(timing.values())
        print(f"  OpenCV decode: {timing['opencv_decode']:.2f} ms")
        print(f"  letterbox:     {timing['letterbox']:.2f} ms")
        print(f"  Preprocess:    {timing['preprocess']:.2f} ms")
        print(f"  Inference:     {timing['inference']:.2f} ms")
        print(f"  Postprocess:   {timing['postprocess']:.2f} ms")
        print(f"  Total time:    {total_ms:.2f} ms")
        print(f"  Detected {len(detections)} objects:")
        for det in detections:
            x1, y1, x2, y2, score, cls_id = det
            print(f"    {COCO_NAMES[cls_id]}: {score:.2f}  [{x1},{y1},{x2},{y2}]")

        out_path = os.path.join(OUTPUT_DIR, f"opencv_{img_name}")
        cv2.imwrite(out_path, result_img)
        print(f"  Result saved: {out_path}")
        all_results.append({'name': img_name, 'timing': timing,
                            'detections': detections, 'total': total_ms})

    print("\n" + "=" * 60)
    print("  OpenCV Image Detection Summary")
    print("=" * 60)
    for r in all_results:
        print(f"  {r['name']}: {r['total']:.2f} ms, {len(r['detections'])} objects")
    if all_results:
        avg_ms = sum(r['total'] for r in all_results) / len(all_results)
        print(f"  Average latency: {avg_ms:.2f} ms/image")
    print("[OK] OpenCV image detection complete!")

    detector.cleanup()


if __name__ == '__main__':
    main()
