# -*- coding: utf-8 -*-
"""
yolo_usb_camera_detect.py - Ascend Orange Pi USB Camera Real-Time YOLO Object Detection + HDMI Display
======================================================================================================
Runtime Environment: Ascend Orange Pi AIPro (Ascend 310B4 NPU)
Hardware Connections:
  - USB camera -> Orange Pi USB port (video capture)
  - HDMI cable -> Orange Pi HDMI port -> Monitor (result display)

Dependencies: CANN Toolkit, AscendCL (acl), OpenCV, NumPy

Features:
  1. Read camera frames via USB port (OpenCV VideoCapture)
  2. Frame-by-frame DVPP hardware decoding + VPC resizing (NPU hardware acceleration)
  3. Run AIPP-OM model inference (uint8 input, hardware normalization)
  4. YOLOv8 postprocessing (decoding + NMS)
  5. Draw bounding boxes + FPS info
  6. Display in real time over HDMI to monitor (OpenCV imshow / DRM direct display)

Data Flow:
  USB camera -> USB port -> Orange Pi memory -> DVPP hardware decoding -> DVPP VPC resizing
  -> AIPP-OM inference (NPU) -> YOLO postprocessing -> Draw bounding boxes -> HDMI port -> Monitor

Usage:
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  python3 yolo_usb_camera_detect.py [camera_index] [display_mode]

  Arguments:
    camera_index: Default 0 (first USB camera)
    display_mode: "opencv" (default, requires desktop environment) or "drm" (direct display, headless)

Examples:
  python3 yolo_usb_camera_detect.py 0 opencv    # Display using OpenCV window
  python3 yolo_usb_camera_detect.py 0 drm       # Display using DRM direct output (headless)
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
OUTPUT_DIR = "../output"
INPUT_SIZE = 640
CONF_THRES = 0.25
IOU_THRES = 0.45
NUM_CLASSES = 80

# Camera parameters
CAMERA_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 0
DISPLAY_MODE = sys.argv[2] if len(sys.argv) > 2 else "opencv"
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720


class USBCameraYOLODetector:
    """
    USB Camera Real-Time YOLO Detector (DVPP + AIPP Hardware Acceleration)

    End-to-End Data Flow:
      USB camera --(USB port)--> Orange Pi memory (Host)
        -> OpenCV captures BGR frame
        -> Encode to JPEG
        -> DVPP hardware decoding (JPEG->YUV420SP) [NPU]
        -> DVPP VPC hardware resizing (->640x640)    [NPU]
        -> AIPP-OM inference (uint8 input)           [NPU AI Core]
        -> YOLOv8 postprocessing (decoding + NMS)    [CPU]
        -> Draw bounding boxes + FPS                 [CPU]
        --(HDMI port)--> Real-time monitor display

    Comparison of Three Implementations:
      1. DVPP+AIPP (this script): Hardware decoding + resizing + normalization, fastest, uint8 input
      2. OpenCV+AIPP: Software decoding & resizing, hardware normalization, moderate speed
      3. Pure OpenCV + pure OM: Full software preprocessing, float32 input, slowest
    """

    def __init__(self, model_path, device_id=0):
        self.device_id = device_id
        self.model_path = model_path
        self._init_acl()
        self._load_model()
        self._init_dvpp()

    def _init_acl(self):
        """Initialize AscendCL framework"""
        ret = acl.init()
        assert ret in (0, 100002), f"acl.init failed: {ret}"
        ret = acl.rt.set_device(self.device_id)
        assert ret == 0
        self.context, _ = acl.rt.create_context(self.device_id)
        self.stream, _ = acl.rt.create_stream()
        print(f"[OK] ACL initialized successfully (device {self.device_id})")

    def _load_model(self):
        """Load AIPP-OM model"""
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
        print(f"[OK] AIPP-OM model loaded: {self.model_path}")
        print(f"     Input: {self.input_size} bytes ({self.input_size/1024/1024:.2f} MB, uint8)")

    def _init_dvpp(self):
        """Initialize DVPP channel"""
        self.dvpp_desc = acl.media.dvpp_create_channel_desc()
        ret = acl.media.dvpp_create_channel(self.dvpp_desc)
        assert ret == 0
        print("[OK] DVPP channel created successfully")

    def _dvpp_process(self, jpeg_data):
        """
        DVPP hardware processing: JPEG decoding -> YUV420SP -> VPC resize to 640x640 -> RGB

        Returns:
            rgb640: 640x640 RGB uint8 image (for AIPP-OM inference input)
            decode_ms: Decoding latency
            resize_ms: Resizing latency
        """
        jpeg_ptr = acl.util.bytes_to_ptr(jpeg_data)
        width, height, _, ret = acl.media.dvpp_jpeg_get_image_info(
            jpeg_ptr, len(jpeg_data))
        assert ret == 0

        # JPEG -> Device
        dev_jpeg, ret = acl.media.dvpp_malloc(len(jpeg_data))
        assert ret == 0
        acl.rt.memcpy(dev_jpeg, len(jpeg_data), jpeg_ptr,
                      len(jpeg_data), ACL_MEMCPY_HOST_TO_DEVICE)

        # DVPP JPEG decoding -> YUV420SP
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

        t0 = time.time()
        ret = acl.media.dvpp_jpeg_decode_async(
            self.dvpp_desc, dev_jpeg, len(jpeg_data), yuv_desc, self.stream)
        assert ret == 0
        acl.rt.synchronize_stream(self.stream)
        decode_ms = (time.time() - t0) * 1000

        # DVPP VPC resize -> 640x640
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

        t0 = time.time()
        ret = acl.media.dvpp_vpc_resize_async(
            self.dvpp_desc, yuv_desc, dst_desc, resize_cfg, self.stream)
        assert ret == 0
        acl.rt.synchronize_stream(self.stream)
        resize_ms = (time.time() - t0) * 1000

        # YUV420SP -> BGR -> RGB (copy back to Host)
        yuv_np = np.zeros(dst_size, dtype=np.uint8)
        acl.rt.memcpy(yuv_np.ctypes.data, dst_size, dev_out,
                      dst_size, ACL_MEMCPY_DEVICE_TO_HOST)
        yuv_buf = yuv_np.reshape(dst_ah * 3 // 2, dst_aw)
        yuv420 = yuv_buf[:INPUT_SIZE * 3 // 2, :INPUT_SIZE]
        bgr = cv2.cvtColor(yuv420, cv2.COLOR_YUV420sp2BGR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Release
        acl.media.dvpp_free(dev_jpeg)
        acl.media.dvpp_free(dev_yuv)
        acl.media.dvpp_free(dev_out)
        acl.media.dvpp_destroy_pic_desc(yuv_desc)
        acl.media.dvpp_destroy_pic_desc(dst_desc)
        acl.media.dvpp_destroy_resize_config(resize_cfg)

        return rgb, decode_ms, resize_ms

    def detect_frame(self, frame):
        """
        Execute complete detection on a single frame:
          BGR frame -> JPEG encode -> DVPP decode -> DVPP resize -> AIPP inference -> postprocess

        Returns:
            detections: List of detections [x1, y1, x2, y2, score, cls_id]
            timing: Latency of each stage
        """
        timing = {}
        orig_h, orig_w = frame.shape[:2]

        # BGR -> JPEG (DVPP requires JPEG input)
        t0 = time.time()
        _, jpeg_bytes = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        jpeg_data = jpeg_bytes.tobytes()
        timing['jpeg_encode'] = (time.time() - t0) * 1000

        # DVPP hardware decoding + resizing
        rgb640, timing['dvpp_decode'], timing['dvpp_resize'] = \
            self._dvpp_process(jpeg_data)

        # Prepare uint8 input (AIPP-OM expects RGB888 HWC interleaved layout; AIPP hardware normalizes)
        input_data = np.ascontiguousarray(rgb640.astype(np.uint8))

        # AIPP-OM inference
        t0 = time.time()
        acl.rt.memcpy(self.input_dev, self.input_size,
                      input_data.ctypes.data, self.input_size,
                      ACL_MEMCPY_HOST_TO_DEVICE)
        ret = acl.mdl.execute(self.model_id, self.in_dataset, self.out_dataset)
        assert ret == 0
        acl.rt.synchronize_stream(self.stream)
        timing['inference'] = (time.time() - t0) * 1000

        # Postprocessing (read all outputs)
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
        timing['postprocess'] = (time.time() - t0) * 1000

        # Rescale coordinates back to original image
        ratio_w, ratio_h = orig_w / INPUT_SIZE, orig_h / INPUT_SIZE
        scaled_dets = []
        for det in detections:
            x1 = int(det[0] * ratio_w)
            y1 = int(det[1] * ratio_h)
            x2 = int(det[2] * ratio_w)
            y2 = int(det[3] * ratio_h)
            scaled_dets.append([x1, y1, x2, y2, det[4], det[5]])

        return scaled_dets, timing

    def cleanup(self):
        """Release all resources"""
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
        acl.media.dvpp_destroy_channel(self.dvpp_desc)
        acl.media.dvpp_destroy_channel_desc(self.dvpp_desc)
        acl.rt.destroy_stream(self.stream)
        acl.rt.destroy_context(self.context)
        acl.rt.reset_device(self.device_id)
        acl.finalize()
        print("[OK] All resources released")


class DRMDisplay:
    """
    DRM Direct Display Module: Outputs directly to monitor over HDMI without a desktop environment.
    Suitable for Orange Pi headless mode (no X11 desktop).

    Principle:
      Uses the Linux DRM (Direct Rendering Manager) subsystem to operate directly on the
      HDMI display framebuffer, making it suitable for real-time display on embedded devices
      without a desktop environment.

    Note: Requires pydrm or direct access to /dev/dri/card0.
    This class is a reference implementation; install pydrm or use a C extension for production use.
    """

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self._init_drm()

    def _init_drm(self):
        """Initialize DRM display"""
        try:
            import pydrm
            self.drm = pydrm.DRM()
            self.drm.open("/dev/dri/card0")
            print(f"[OK] DRM initialized successfully: {self.width}x{self.height}")
        except ImportError:
            print("[WARN] pydrm is not installed; DRM direct display is unavailable")
            print("       Install via: pip3 install pydrm")
            print("       Or use OpenCV display mode: python3 yolo_usb_camera_detect.py 0 opencv")
            self.drm = None

    def show(self, frame):
        """Display one frame over HDMI"""
        if self.drm is not None:
            self.drm.display(frame)

    def close(self):
        if self.drm is not None:
            self.drm.close()


def main():
    global DISPLAY_MODE
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 65)
    print("  Ascend Orange Pi USB Camera Real-Time YOLO Detection + HDMI Display")
    print("  Hardware: Ascend 310B4 NPU")
    print("  Data Flow: USB Camera -> DVPP+AIPP (NPU) -> HDMI Monitor")
    print("=" * 65)
    print(f"  Camera index: {CAMERA_INDEX}")
    print(f"  Display mode: {DISPLAY_MODE}")
    print(f"  Model:        {MODEL_PATH}")
    print()

    # === Step 1: Open USB camera ===
    print("[Step 1] Opening USB camera...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Failed to open camera {CAMERA_INDEX}")
        print("  Please check:")
        print("  1. USB camera is plugged into an Orange Pi USB port")
        print("  2. Camera device node: ls /dev/video*")
        print("  3. Camera permissions: sudo chmod 666 /dev/video*")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cam_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"  Camera resolution: {cam_w}x{cam_h}, Frame rate: {cam_fps:.1f} fps")

    # === Step 2: Initialize detector (DVPP + AIPP) ===
    print("\n[Step 2] Initializing DVPP + AIPP detector...")
    detector = USBCameraYOLODetector(MODEL_PATH)

    # === Step 3: Initialize display module ===
    print(f"\n[Step 3] Initializing HDMI display (mode: {DISPLAY_MODE})...")
    drm_display = None
    if DISPLAY_MODE == "drm":
        drm_display = DRMDisplay(cam_w, cam_h)
        if drm_display.drm is None:
            print("  Falling back to OpenCV display mode")
            DISPLAY_MODE = "opencv"
    if DISPLAY_MODE == "opencv":
        cv2.namedWindow("YOLO Detection (Orange Pi)", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("YOLO Detection (Orange Pi)", cam_w, cam_h)
        print("  OpenCV display window created (outputting to monitor via HDMI)")

    # === Step 4: Real-time detection loop ===
    print("\n[Step 4] Starting real-time detection (press 'q' to quit, 's' to save snapshot)...")
    print("  Data Flow: USB Camera -> DVPP Decode -> DVPP Resize -> AIPP Inference -> HDMI Display")

    frame_count = 0
    fps_history = []
    fps_avg = 0
    last_time = time.time()

    # For recording detection video
    record = False
    writer = None

    try:
        while True:
            # Read one frame from USB camera
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Camera read failed, retrying...")
                continue

            frame_count += 1

            # YOLO detection (DVPP + AIPP hardware acceleration)
            detections, timing = detector.detect_frame(frame)

            # Draw detection results
            result_frame = draw_detections(frame, detections)

            # Compute FPS
            now = time.time()
            instant_fps = 1.0 / (now - last_time) if (now - last_time) > 0 else 0
            last_time = now
            fps_history.append(instant_fps)
            if len(fps_history) > 30:
                fps_history.pop(0)
            fps_avg = np.mean(fps_history)

            # Overlay telemetry info on frame
            total_ms = sum(timing.values())
            info_lines = [
                f"FPS: {fps_avg:.1f}  Frame: {frame_count}",
                f"DVPP decode: {timing['dvpp_decode']:.1f}ms  resize: {timing['dvpp_resize']:.1f}ms",
                f"Inference: {timing['inference']:.1f}ms  Post: {timing['postprocess']:.1f}ms",
                f"Total: {total_ms:.1f}ms  Objects: {len(detections)}",
            ]
            for i, line in enumerate(info_lines):
                cv2.putText(result_frame, line, (10, 25 + i * 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Print detected objects
            if detections:
                det_str = ", ".join(
                    f"{COCO_NAMES[d[5]]}:{d[4]:.2f}" for d in detections)
                print(f"\r  Frame {frame_count}: {det_str}", end="", flush=True)

            # Record video
            if record and writer is not None:
                writer.write(result_frame)

            # === HDMI Display ===
            if DISPLAY_MODE == "opencv":
                cv2.imshow("YOLO Detection (Orange Pi)", result_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n  User pressed 'q', exiting")
                    break
                elif key == ord('s'):
                    snap_path = os.path.join(OUTPUT_DIR, f"usb_camera_snap_{frame_count}.jpg")
                    cv2.imwrite(snap_path, result_frame)
                    print(f"\n  Snapshot saved: {snap_path}")
                elif key == ord('r'):
                    record = not record
                    if record:
                        rec_path = os.path.join(OUTPUT_DIR, "usb_camera_record.mp4")
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        writer = cv2.VideoWriter(rec_path, fourcc, 30, (cam_w, cam_h))
                        print(f"\n  Recording started: {rec_path}")
                    else:
                        if writer:
                            writer.release()
                            writer = None
                        print("\n  Recording stopped")
            elif DISPLAY_MODE == "drm":
                drm_display.show(result_frame)

    except KeyboardInterrupt:
        print("\n  Interrupted by user (Ctrl+C)")

    # === Cleanup Resources ===
    print("\n\n[Cleanup] Releasing resources...")
    cap.release()
    if writer is not None:
        writer.release()
    if DISPLAY_MODE == "opencv":
        cv2.destroyAllWindows()
    elif DISPLAY_MODE == "drm" and drm_display:
        drm_display.close()
    detector.cleanup()

    print(f"\n{'=' * 65}")
    print(f"  USB Camera Real-Time Detection Finished")
    print(f"  Total frames: {frame_count}")
    print(f"  Average FPS:  {fps_avg:.1f}")
    print(f"{'=' * 65}")


if __name__ == '__main__':
    main()
