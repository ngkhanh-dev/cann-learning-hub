"""
Camera debugging module - live preview, detection, and grasp command handling
"""
import cv2
import threading
import time
import os

# Detection cache threshold
DETECTION_THRESHOLD = 10

# Fruit name mapping: display name -> model class name
FRUIT_MAP = {
    'avocado': 'cavocado',     # class 0 -> basket 1
    'lemon': 'lemon',          # class 1 -> basket 2
    'pear': 'pear',            # class 2 -> basket 3
    'mango': 'mango',          # class 3 -> basket 4
    'persimmon': 'persimmon'   # class 4 -> basket 5
}

# Reverse mapping: model class name -> display name
FRUIT_MAP_REVERSE = {v: k for k, v in FRUIT_MAP.items()}


class DetectionCache:
    """Detection cache manager."""
    
    def __init__(self, threshold=DETECTION_THRESHOLD):
        self.cache = {}
        self.threshold = threshold
        self.ready_fruits = []  # Confirmed fruits list (in confirmation order)
    
    def update(self, detections):
        """Update detection cache.
        detections: list of dict, each dict has 'class', 'bbox', 'conf', etc.
        """
        # Count detections per class
        detected_classes = set()
        for det in detections:
            class_name = det['class']
            detected_classes.add(class_name)
            
            if class_name not in self.cache:
                self.cache[class_name] = {
                    'count': 0,
                    'last_position': None,
                    'last_confidence': None
                }
            
            self.cache[class_name]['count'] += 1
            self.cache[class_name]['last_position'] = det['bbox']  # [center_x, center_y]
            self.cache[class_name]['last_confidence'] = det['conf']
            
            # Check if threshold was just reached (first confirmation)
            if self.cache[class_name]['count'] == self.threshold:
                if class_name not in self.ready_fruits:
                    self.ready_fruits.append(class_name)
                    chinese_name = FRUIT_MAP_REVERSE.get(class_name, class_name)
                    print(f"\n🍎 Detection confirmed: {chinese_name}")
                    self._print_ready_list()
    
    def _print_ready_list(self):
        """Print list of fruits ready to grasp."""
        if self.ready_fruits:
            print("=" * 40)
            print("🍎 Graspable fruits:")
            for i, fruit in enumerate(self.ready_fruits):
                chinese_name = FRUIT_MAP_REVERSE.get(fruit, fruit)
                print(f"  Press {i+1} to grab {chinese_name}")
            print("=" * 40)
    
    def is_ready(self, class_name):
        """Check whether a class has reached the detection threshold."""
        if class_name in self.cache:
            return self.cache[class_name]['count'] >= self.threshold
        return False
    
    def get_ready_fruit_by_index(self, index):
        """Get confirmed fruit by index."""
        if 0 <= index < len(self.ready_fruits):
            return self.ready_fruits[index]
        return None
    
    def get_position(self, class_name):
        """Get cached position for a class."""
        if class_name in self.cache and self.cache[class_name]['last_position']:
            return self.cache[class_name]['last_position']
        return None
    
    def get_info(self, class_name):
        """Get full cached info for a class."""
        return self.cache.get(class_name, None)
    
    def clear(self):
        """Clear cache."""
        self.cache = {}
        self.ready_fruits = []


def draw_detections(frame, detections, detection_cache):
    """Draw detection results on the frame."""
    if detections:
        for det in detections:
            class_name = det['class']
            bbox = det['bbox']  # [center_x, center_y]
            conf = det['conf']
            width = det.get('width', 100)
            height = det.get('height', 100)
            
            # Compute bounding box
            center_x, center_y = int(bbox[0]), int(bbox[1])
            xmin = int(center_x - width / 2)
            ymin = int(center_y - height / 2)
            xmax = int(center_x + width / 2)
            ymax = int(center_y + height / 2)
            
            # Green for confirmed fruits, yellow for unconfirmed
            is_ready = detection_cache.is_ready(class_name)
            color = (0, 255, 0) if is_ready else (0, 255, 255)
            
            # Draw bounding box
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
            
            # Draw center point
            cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
            
            # Display class and confidence
            label_text = f"{class_name} ({conf:.2f})"
            cv2.putText(frame, label_text, (xmin, ymin - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Draw detection progress (top right)
    y_offset = 60
    for class_name, cache_info in detection_cache.cache.items():
        count = cache_info['count']
        if count >= DETECTION_THRESHOLD:
            status = f"[OK] {class_name}: {count}"
            color = (0, 255, 0)
        else:
            status = f"[..] {class_name}: {count}/{DETECTION_THRESHOLD}"
            color = (0, 255, 255)
        
        cv2.putText(frame, status, (frame.shape[1] - 200, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        y_offset += 20
    
    # Draw graspable list (bottom left) - ASCII/English only to avoid font rendering issues
    if detection_cache.ready_fruits:
        y_offset = frame.shape[0] - 30 - len(detection_cache.ready_fruits) * 25
        cv2.putText(frame, "Press number to grab:", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 25
        
        for i, fruit in enumerate(detection_cache.ready_fruits):
            text = f"{i+1}: {fruit}"
            cv2.putText(frame, text, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y_offset += 25
    
    return frame


def open_camera_with_detection(camera, detector, agent, asr=None):
    """
    Open camera for live detection.
    
    Args:
        camera: Camera object
        detector: YoloDetector object
        agent: TaskAgent object
        asr: Speech recognition object (optional)
    """
    print("=" * 50)
    print("🎥 Camera Detection Mode")
    print("=" * 50)
    print("Controls:")
    print("  'd' - Start/stop continuous detection")
    print("  's' - Single detection")
    print("  '1-9' - Grab corresponding numbered fruit")
    print("  'r' - Clear detection cache and re-detect")
    print("  'q' / ESC - Quit")
    print()
    print(f"Detection confirmation threshold: {DETECTION_THRESHOLD} frames")
    print("Numbers appear once confirmed; press the corresponding number key to grab")
    print("=" * 50)
    
    # State variables
    continuous_detect = False
    frame_count = 0
    last_detections = []
    detection_cache = DetectionCache()
    running = True
    
    print("[SYSTEM] Camera feed opened. Press 'd' to start detection...")
    
    # Main loop
    while running:
        # Grab frame
        frame = camera.get_frame()
        if frame is None:
            print("[ERROR] Failed to read frame")
            time.sleep(0.1)
            continue
        
        frame_count += 1
        display_frame = frame.copy()
        
        # Continuous detection mode - run every 2 frames
        if continuous_detect and frame_count % 2 == 0:
            try:
                detections = detector.detect(frame)
                last_detections = detections
                detection_cache.update(detections)
            except Exception as e:
                print(f"[ERROR] Detection failed: {e}")
        
        # Draw detection results
        display_frame = draw_detections(display_frame, last_detections, detection_cache)
        
        # Display status bar (English to avoid font encoding issues)
        status_text = f"Detect: {'ON' if continuous_detect else 'OFF'} | 'd'=detect 's'=single 'r'=reset 'q'=quit"
        cv2.putText(display_frame, status_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Display frame
        cv2.imshow('Camera Detection', display_frame)
        
        # Handle key presses
        key = cv2.waitKey(30) & 0xFF
        
        # Quit
        if key == ord('q') or key == 27:
            print("[SYSTEM] Exiting camera mode")
            running = False
            break
        
        # Start/stop detection
        elif key == ord('d'):
            continuous_detect = not continuous_detect
            if continuous_detect:
                detection_cache.clear()
                print("[SYSTEM] ▶ Starting continuous detection...")
            else:
                print("[SYSTEM] ⏸ Stopped continuous detection")
                if detection_cache.ready_fruits:
                    detection_cache._print_ready_list()
        
        # Single detection
        elif key == ord('s'):
            print("[SYSTEM] Running single detection...")
            try:
                detections = detector.detect(frame)
                last_detections = detections
                detection_cache.update(detections)
                if detections:
                    detected_classes = [d['class'] for d in detections]
                    print(f"[SYSTEM] Detected: {set(detected_classes)}")
                else:
                    print("[SYSTEM] No objects detected")
            except Exception as e:
                print(f"[ERROR] Detection failed: {e}")
        
        # Reset detection cache
        elif key == ord('r'):
            detection_cache.clear()
            last_detections = []
            print("[SYSTEM] 🔄 Detection cache cleared")
        
        # Number keys 1-9 to grab corresponding fruit
        elif ord('1') <= key <= ord('9'):
            fruit_index = key - ord('1')  # 0-8
            print(f"[DEBUG] Number key {fruit_index+1} pressed, ready_fruits={detection_cache.ready_fruits}")
            fruit_english = detection_cache.get_ready_fruit_by_index(fruit_index)
            
            if fruit_english:
                fruit_chinese = FRUIT_MAP_REVERSE.get(fruit_english, fruit_english)
                position = detection_cache.get_position(fruit_english)
                
                if position:
                    print(f"\n[SYSTEM] 🎯 Grasping {fruit_index+1}: {fruit_english} ({fruit_chinese})")
                    print(f"[SYSTEM] Position: ({position[0]:.1f}, {position[1]:.1f})")
                    
                    # Check if robotic arm is initialized
                    if agent.arm is None:
                        print("[ERROR] Robotic arm not initialized! Please check the arm connection.")
                        continue
                    
                    # Stop detection
                    continuous_detect = False
                    cv2.destroyWindow('Camera Detection')
                    
                    # Execute pick-and-place (integrated pipeline)
                    try:
                        success = agent.pick_and_place(position, fruit_english)
                        if success:
                            # Return to HOME
                            agent.reset_arm()
                            print(f"\n[SYSTEM] ✅ {fruit_chinese} completed!")
                        else:
                            print(f"[ERROR] Grasp failed")
                    except Exception as e:
                        print(f"[ERROR] Error during grasping: {e}")
                        import traceback
                        traceback.print_exc()
                    
                    # Clear cache after grasping for next detection round
                    detection_cache.clear()
                    last_detections = []
                    print("\n[SYSTEM] Press 'd' to continue detecting, or 'q' to quit")
            else:
                print(f"[WARN] Index {fruit_index+1} is invalid; currently graspable: {len(detection_cache.ready_fruits)}")
    
    # Cleanup
    cv2.destroyAllWindows()
    print("[SYSTEM] Camera closed")