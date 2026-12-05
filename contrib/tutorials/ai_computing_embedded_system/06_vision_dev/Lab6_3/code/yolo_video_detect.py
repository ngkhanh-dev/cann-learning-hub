# -*- coding: utf-8 -*-
"""
yolo_video_detect.py - Ascend Orange Pi Video YOLO Object Detection (DVPP + AIPP Hardware Acceleration Path)
=============================================================================================================
Runtime Environment: Ascend Orange Pi AIPro (Ascend 310B4 NPU)
Dependencies: CANN Toolkit, AscendCL (acl), OpenCV, NumPy

Features:
  1. Read video frames using OpenCV VideoCapture
  2. Frame-by-frame DVPP hardware decoding + VPC resizing
  3. Run AIPP-OM model inference (uint8 input)
  4. YOLOv8 postprocessing (decoding + NMS)
  5. Draw detection results and write annotated video to output/

Usage:
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  python3 yolo_video_detect.py [video_path]

  Default video: ../images/dog.mp4
"""

import os
import sys
import time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yolo_postprocess import (
    letterbox, yolov8_decode, yolov8_decode_raw, scale_boxes, draw_detections,
    COCO_NAMES, align_up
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
PIXEL_FORMAT_YUV_SEMIPLANAR_420 = 1

MODEL_PATH = "../output/yolov8n_aipp.om"
VIDEO_PATH = sys.argv[1] if len(sys.argv) > 1 else "../images/dog.mp4"
OUTPUT_DIR = "../output"
INPUT_SIZE = 640
CONF_THRES = 0.25
IOU_THRES = 0.45
NUM_CLASSES = 80


class DVPPAIPPVideoDetector:
    """
    DVPP + AIPP Video YOLO Detector

    Frame-by-Frame Processing Pipeline:
      Video frame (BGR) -> JPEG encode -> DVPP hardware decode -> DVPP VPC resize
      -> AIPP-OM inference -> YOLO postprocessing -> Draw results -> Write output video

    Note: Video frames are decoded from mp4 as BGR by OpenCV, then encoded as JPEG
    and fed into DVPP for hardware decoding + resizing.
    In production systems, Ascend hardware video decoder (VDEC) can decode H.264/H.265
    directly; this script demonstrates the DVPP image processing pipeline on video frames.
    """

    def __init__(self, model_path, device_id=0):
        self.device_id = device_id
        self.model_path = model_path
        self._init_acl()
        self._load_model()
        self._init_dvpp()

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
        print(f"[OK] AIPP-OM model loaded successfully: {self.model_path}")

    def _init_dvpp(self):
        self.dvpp_desc = acl.media.dvpp_create_channel_desc()
        ret = acl.media.dvpp_create_channel(self.dvpp_desc)
        assert ret == 0
        print("[OK] DVPP channel created successfully")

    def _dvpp_decode_and_resize(self, jpeg_data):
        """DVPP hardware JPEG decoding + VPC resizing to 640x640"""
        jpeg_ptr = acl.util.bytes_to_ptr(jpeg_data)
        width, height, _, ret = acl.media.dvpp_jpeg_get_image_info(
            jpeg_ptr, len(jpeg_data))
        assert ret == 0

        # JPEG -> Device
        dev_jpeg, ret = acl.media.dvpp_malloc(len(jpeg_data))
        assert ret == 0
        acl.rt.memcpy(dev_jpeg, len(jpeg_data), jpeg_ptr,
                      len(jpeg_data), ACL_MEMCPY_HOST_TO_DEVICE)

        # Decode JPEG -> YUV420SP
        aw, ah = align_up(width, 128), align_up(height, 16)
        yuv_size = (aw * ah * 3) // 2
        dev_yuv, ret = acl.media.dvpp_malloc(yuv_size)
        assert ret == 0
        yuv_desc = acl.media.dvpp_create_pic_desc()
        acl.media.dvpp_set_pic_desc_data(yuv_desc, dev_yuv)
        acl.media.dvpp_set_pic_desc_format(yuv_desc, PIXEL_FORMAT_YUV_SEMIPLANAR_420)
        acl.media.dvpp_set_pic_desc_width(yuv_desc, width)
        acl.media.dvpp_set_pic_desc_height(yuv_desc, height)
        acl.media.dvpp_set_pic_desc_width_stride(yuv_desc, aw)
        acl.media.dvpp_set_pic_desc_height_stride(yuv_desc, ah)
        acl.media.dvpp_set_pic_desc_size(yuv_desc, yuv_size)
        ret = acl.media.dvpp_jpeg_decode_async(
            self.dvpp_desc, dev_jpeg, len(jpeg_data), yuv_desc, self.stream)
        assert ret == 0
        acl.rt.synchronize_stream(self.stream)

        # VPC resize to 640x640
        dst_aw, dst_ah = align_up(INPUT_SIZE, 16), align_up(INPUT_SIZE, 2)
        dst_size = (dst_aw * dst_ah * 3) // 2
        dst_desc = acl.media.dvpp_create_pic_desc()
        dev_out, ret = acl.media.dvpp_malloc(dst_size)
        assert ret == 0
        acl.media.dvpp_set_pic_desc_data(dst_desc, dev_out)
        acl.media.dvpp_set_pic_desc_format(dst_desc, PIXEL_FORMAT_YUV_SEMIPLANAR_420)
        acl.media.dvpp_set_pic_desc_width(dst_desc, INPUT_SIZE)
        acl.media.dvpp_set_pic_desc_height(dst_desc, INPUT_SIZE)
        acl.media.dvpp_set_pic_desc_width_stride(dst_desc, dst_aw)
        acl.media.dvpp_set_pic_desc_height_stride(dst_desc, dst_ah)
        acl.media.dvpp_set_pic_desc_size(dst_desc, dst_size)
        resize_cfg = acl.media.dvpp_create_resize_config()
        ret = acl.media.dvpp_vpc_resize_async(
            self.dvpp_desc, yuv_desc, dst_desc, resize_cfg, self.stream)
        assert ret == 0
        acl.rt.synchronize_stream(self.stream)

        # YUV -> RGB (copy back to Host for AIPP-OM uint8 input)
        yuv_np = np.zeros(dst_size, dtype=np.uint8)
        acl.rt.memcpy(yuv_np.ctypes.data, dst_size, dev_out,
                      dst_size, ACL_MEMCPY_DEVICE_TO_HOST)
        # NV12: first dst_ah rows are Y, remaining dst_ah/2 rows are interleaved UV
        yuv_buf = yuv_np.reshape(dst_ah * 3 // 2, dst_aw)
        yuv420 = yuv_buf[:INPUT_SIZE * 3 // 2, :INPUT_SIZE]
        bgr = cv2.cvtColor(yuv420, cv2.COLOR_YUV420sp2BGR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Release resources
        acl.media.dvpp_free(dev_jpeg)
        acl.media.dvpp_free(dev_yuv)
        acl.media.dvpp_free(dev_out)
        acl.media.dvpp_destroy_pic_desc(yuv_desc)
        acl.media.dvpp_destroy_pic_desc(dst_desc)
        acl.media.dvpp_destroy_resize_config(resize_cfg)

        return rgb

    def detect_frame(self, frame):
        """Run DVPP+AIPP detection on a single frame"""
        orig_h, orig_w = frame.shape[:2]

        # BGR -> JPEG (DVPP requires JPEG)
        _, jpeg_bytes = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        jpeg_data = jpeg_bytes.tobytes()

        # DVPP decoding + resizing
        rgb640 = self._dvpp_decode_and_resize(jpeg_data)

        # Prepare uint8 input (AIPP-OM expects RGB888 HWC interleaved layout)
        input_data = np.ascontiguousarray(rgb640.astype(np.uint8))

        # AIPP-OM inference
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

        # Coordinate rescaling
        ratio_w, ratio_h = orig_w / INPUT_SIZE, orig_h / INPUT_SIZE
        scaled_dets = []
        for det in detections:
            x1 = int(det[0] * ratio_w)
            y1 = int(det[1] * ratio_h)
            x2 = int(det[2] * ratio_w)
            y2 = int(det[3] * ratio_h)
            scaled_dets.append([x1, y1, x2, y2, det[4], det[5]])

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
        acl.media.dvpp_destroy_channel(self.dvpp_desc)
        acl.media.dvpp_destroy_channel_desc(self.dvpp_desc)
        acl.rt.destroy_stream(self.stream)
        acl.rt.destroy_context(self.context)
        acl.rt.reset_device(self.device_id)
        acl.finalize()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Ascend Orange Pi Video YOLO Object Detection (DVPP + AIPP Path)")
    print("  Hardware: Ascend 310B4 NPU")
    print("=" * 60)

    # Open video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"Failed to open video: {VIDEO_PATH}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {VIDEO_PATH}")
    print(f"  Frames: {total}, Resolution: {orig_w}x{orig_h}, Frame rate: {fps:.1f} fps")

    # Create detector
    detector = DVPPAIPPVideoDetector(MODEL_PATH)

    # Create output video writer
    result_path = os.path.join(OUTPUT_DIR, "dvpp_aipp_video_result.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(result_path, fourcc, fps if fps > 0 else 25,
                             (orig_w, orig_h))

    # Frame-by-frame detection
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

        # Overlay FPS info on frame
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
