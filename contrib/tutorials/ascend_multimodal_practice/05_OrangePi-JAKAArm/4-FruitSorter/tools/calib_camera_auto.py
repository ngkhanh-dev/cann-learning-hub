# file: tools/calib_camera_auto.py

import cv2
import numpy as np
import csv
import os
import time

def show_detected_circles(frame, circles, title="Detected Circles"):
    """Display detected circles for debugging."""
    display = frame.copy()
    
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for i, (x, y, r) in enumerate(circles):
            # Draw circles
            cv2.circle(display, (x, y), r, (0, 255, 0), 2)  # Green circle
            cv2.circle(display, (x, y), 2, (0, 0, 255), 3)  # Red center
            
            # Display index
            cv2.putText(display, str(i+1), (x-10, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            # Display coordinates and radius
            info = f"({x},{y}) r={r}"
            cv2.putText(display, info, (x-30, y+r+20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    
    # Display summary info
    count = len(circles[0]) if circles is not None else 0
    cv2.putText(display, f"Detected: {count} circles", 
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    cv2.imshow(title, display)
    return display

def auto_detect_and_sort_debug(frame):
    """Automatic detection with debug output."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Preprocessed image
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    
    print("\n=== Starting Detection ===")
    print(f"Image dimensions: {frame.shape}")
    
    # Very permissive parameters
    params = {
        'dp': 1.1,
        'minDist': 50,
        'param1': 30,
        'param2': 18,  # Lower value yields more detected circles
        'minRadius': 10,
        'maxRadius': 50
    }
    
    print(f"Using parameters: {params}")
    
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=params['dp'],
        minDist=params['minDist'],
        param1=params['param1'],
        param2=params['param2'],
        minRadius=params['minRadius'],
        maxRadius=params['maxRadius']
    )
    
    # Display detection results
    if circles is not None:
        circles_rounded = np.round(circles[0, :]).astype("int")
        print(f"Detected {len(circles_rounded)} circles:")
        
        for i, (x, y, r) in enumerate(circles_rounded):
            print(f"  Circle {i+1}: center ({x}, {y}), radius {r}")
        
        # Show image
        display = show_detected_circles(frame, circles, "All Detected Circles")
        
        # Prompt whether to continue
        print("\nPress 'c' to filter to 9 circles, or 'q' to quit")
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == ord('c'):
                # Filter for the best 9 circles
                best_circles = select_best_9_circles(circles_rounded, blurred)
                print(f"\nRemaining {len(best_circles)} circles after filtering:")
                
                for i, (x, y, r) in enumerate(best_circles):
                    print(f"  Circle {i+1}: center ({x}, {y}), radius {r}")
                
                # Show filtered results
                best_circles_array = np.array([best_circles], dtype=np.float32)
                show_detected_circles(frame, best_circles_array, "Best 9 Circles")
                
                # Sort
                if len(best_circles) == 9:
                    sorted_points = sort_circles(best_circles)
                    return True, sorted_points
                else:
                    print(f"Only {len(best_circles)} circles remained after filtering (fewer than 9)")
                    return False, None
                    
            elif key == ord('q'):
                cv2.destroyAllWindows()
                return False, None
    else:
        print("No circles detected")
        return False, None
    
    cv2.destroyAllWindows()
    return False, None

def select_best_9_circles(circles, gray_image):
    """Select the best 9 circles from detected candidates."""
    if len(circles) <= 9:
        return circles
    
    print(f"\nSelecting the best 9 circles out of {len(circles)}...")
    
    scores = []
    for (x, y, r) in circles:
        # Create a mask
        mask = np.zeros(gray_image.shape[:2], dtype="uint8")
        cv2.circle(mask, (x, y), r, 255, -1)
        
        # Compute edge strength within the masked region
        edges = cv2.Canny(gray_image, 50, 150)
        edge_in_mask = cv2.bitwise_and(edges, edges, mask=mask)
        
        # Score: edge strength / circumference (an ideal circle has strong edges)
        edge_strength = np.sum(edge_in_mask) / (2 * np.pi * r) if r > 0 else 0
        
        # Additional score: circularity (perimeter-to-area ratio)
        area = np.pi * r * r
        perimeter = 2 * np.pi * r
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        
        # Combined score
        total_score = edge_strength * 0.7 + circularity * 0.3
        scores.append(total_score)
        
        print(f"  Circle ({x},{y}) r={r}: edge_score={edge_strength:.2f}, circularity={circularity:.2f}, total={total_score:.2f}")
    
    # Select the top 9 circles by score
    circles_with_scores = list(zip(circles, scores))
    circles_with_scores.sort(key=lambda x: x[1], reverse=True)
    
    print("\nScore ranking:")
    for i, ((x, y, r), score) in enumerate(circles_with_scores):
        print(f"  Rank {i+1}: Circle ({x},{y}) r={r}, score={score:.2f}")
    
    best_circles = [c for c, s in circles_with_scores[:9]]
    
    # Sort by coordinates
    best_circles = sorted(best_circles, key=lambda x: (x[1], x[0]))
    
    return best_circles

def sort_circles(circles):
    """Sort the 9 circular markers."""
    # Group into 3 rows by y-coordinate
    circles_sorted_by_y = sorted(circles, key=lambda x: x[1])
    
    # Compute row spacing
    y_coords = [c[1] for c in circles_sorted_by_y]
    row_gap = (y_coords[-1] - y_coords[0]) / 2  # Approximate row spacing
    
    rows = [[], [], []]
    current_row = 0
    current_y = circles_sorted_by_y[0][1]
    
    for circle in circles_sorted_by_y:
        if abs(circle[1] - current_y) > row_gap * 0.5:
            current_row += 1
            current_y = circle[1]
        
        if current_row < 3:
            rows[current_row].append(circle)
    
    # Sort by x within each row
    for i in range(3):
        rows[i] = sorted(rows[i], key=lambda x: x[0])
    
    # Merge
    sorted_circles = rows[0] + rows[1] + rows[2]
    points = [[int(c[0]), int(c[1])] for c in sorted_circles]
    
    print("\nSorted results:")
    for i, (x, y) in enumerate(points):
        row = i // 3 + 1
        col = i % 3 + 1
        print(f"  Point {i+1} (Row {row}, Col {col}): [{x}, {y}]")
    
    return points

def run_camera_calib():
    """
    Camera 9-point calibration - live preview + mouse click
    """
    os.makedirs("data", exist_ok=True)

    # Open camera
    cap = cv2.VideoCapture('/dev/video0', cv2.CAP_V4L2)
    if not cap.isOpened():
        print("Trying index 1...")
        cap = cv2.VideoCapture('/dev/video1', cv2.CAP_V4L2)
    
    if not cap.isOpened():
        print("[ERROR] Unable to open camera")
        return

    # Configure camera
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Warmup
    for _ in range(5):
        cap.read()
        time.sleep(0.1)

    print("=== Camera 9-Point Calibration (Live Preview Mode) ===")
    print("Instructions:")
    print("  - Live camera preview")
    print("  - Press 'c' to capture the current frame for calibration")
    print("  - Press 'q' to quit calibration")
    print()

    manual_points = []
    captured_frame = None
    is_capturing = False
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal manual_points
        if event == cv2.EVENT_LBUTTONDOWN and is_capturing:
            if len(manual_points) < 9:
                manual_points.append([x, y])
                print(f"Clicked point {len(manual_points)}: [{x}, {y}]")
                
                if len(manual_points) == 9:
                    print("\n9 points clicked. Press 's' to save, 'r' to recapture, or 'q' to cancel")
    
    cv2.namedWindow("Camera Calibration")
    cv2.setMouseCallback("Camera Calibration", mouse_callback)
    
    while True:
        if not is_capturing:
            # Live preview mode
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read frame")
                time.sleep(0.1)
                continue
            
            display = frame.copy()
            cv2.putText(display, "Press 'c' to capture, 'q' to quit",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Camera Calibration", display)
        else:
            # Calibration mode - display captured frame
            display = captured_frame.copy()
            
            # Draw clicked points
            for i, (px, py) in enumerate(manual_points):
                cv2.circle(display, (px, py), 15, (0, 255, 255), -1)
                cv2.putText(display, str(i+1), (px-15, py-25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)
            
            # Display status
            status = f"Points: {len(manual_points)}/9 | 's'=save, 'r'=recapture, 'q'=quit"
            cv2.putText(display, status, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Camera Calibration", display)
        
        k = cv2.waitKey(30) & 0xFF
        
        if k == ord('q') or k == 27:  # Exit on q or ESC
            print("Calibration canceled")
            break
        elif k == ord('c') and not is_capturing:
            # Capture current frame
            ret, captured_frame = cap.read()
            if ret:
                is_capturing = True
                manual_points = []
                print("\nFrame captured. Click the 9 circle centers in row-major order (1-2-3, 4-5-6, 7-8-9)")
        elif k == ord('r') and is_capturing:
            # Recapture
            is_capturing = False
            manual_points = []
            print("\nReturning to live preview; press 'c' to capture again")
        elif k == ord('s') and is_capturing and len(manual_points) == 9:
            save_points(manual_points, captured_frame)
            print("[SUCCESS] Camera calibration complete!")
            break

    cap.release()
    cv2.destroyAllWindows()

def save_points(points, frame):

    csv_path = "data/cam_point.csv"
    img_path = "data/cam_point_review.jpg"
    

    height = frame.shape[0]
    corrected_points = []
    
    
    for i, (x, y) in enumerate(points):

        y_corrected = y
        corrected_points.append([x, y_corrected])
        
        print(f"  Point {i+1}: ({x:.0f}, {y:.0f}) -> ({x:.0f}, {y_corrected:.0f})")
    
    # Save corrected coordinates
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(corrected_points)
    
    print(f"\n[CAMERA] 9-point coordinates saved to {csv_path}")
    
    # Save review image (displaying original coordinates)
    disp = frame.copy()
    for i, (x, y) in enumerate(points):  # Display using original coordinates
        cv2.circle(disp, (int(x), int(y)), 15, (0, 255, 0), 5)
        cv2.putText(disp, str(i+1), (int(x)-15, int(y)-25),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
    
    cv2.imwrite(img_path, disp)
    
    print("\nSaved point coordinates:")
    for i, (x, y_corrected) in enumerate(corrected_points):
        row = i // 3 + 1
        col = i % 3 + 1
        print(f"  Point {i+1} (Row {row}, Col {col}): [{x:.0f}, {y_corrected:.0f}]")

# Test function
def test_calibration():
    """Test calibration."""
    print("Testing calibration...")
    run_camera_calib()

if __name__ == "__main__":
    test_calibration()