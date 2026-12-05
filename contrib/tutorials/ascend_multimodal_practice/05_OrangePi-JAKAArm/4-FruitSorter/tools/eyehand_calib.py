# file: tools/eyehand_calib.py
import numpy as np
import csv
import os

def run_eyehand_calib():
    """
    Compute the eye-hand affine transformation matrix (following the reference project's method)
    """
    print("[EYEHAND] Computing eye-hand affine matrix (reference method)")
    print("=" * 60)
    
    # Ensure the data directory exists
    os.makedirs("data", exist_ok=True)
    
    # Check required files
    cam_file = "data/cam_point.csv"
    arm_file = "data/arm_point.csv"
    
    if not os.path.exists(cam_file):
        print(f"[ERROR] Camera coordinate file does not exist: {cam_file}")
        print("Please run camera calibration first")
        return
    
    if not os.path.exists(arm_file):
        print(f"[ERROR] Robotic arm coordinate file does not exist: {arm_file}")
        print("Please run robotic arm calibration first")
        return
    
    try:
        # Load camera pixel coordinates
        print("Loading camera coordinates...")
        with open(cam_file, "r") as f:
            cam_points = np.array(list(csv.reader(f)), dtype=np.float32)
        
        # Load robotic arm coordinates
        print("Loading robotic arm coordinates...")
        with open(arm_file, "r") as f:
            arm_points = np.array(list(csv.reader(f)), dtype=np.float32)
        
        # Validate data
        if len(cam_points) != 9 or len(arm_points) != 9:
            print(f"[ERROR] 9 points required; camera: {len(cam_points)}, arm: {len(arm_points)}")
            return
        
        print(f"Camera coordinates (first 3):")
        for i in range(3):
            print(f"  Point {i+1}: [{cam_points[i,0]:.0f}, {cam_points[i,1]:.0f}]")
        
        print(f"Robotic arm coordinates (first 3):")
        for i in range(3):
            print(f"  Point {i+1}: [{arm_points[i,0]:.3f}, {arm_points[i,1]:.3f}]")
        
        # Reference project method: solve affine transformation via least squares
        # Construct augmented matrix [x, y, 1]
        A = np.hstack([cam_points, np.ones((9, 1))])
        
        # Solve X and Y transformations separately
        # Formulas: arm_x = a1*cam_x + a2*cam_y + a3
        #           arm_y = b1*cam_x + b2*cam_y + b3
        coeff_x, residuals_x, rank_x, s_x = np.linalg.lstsq(A, arm_points[:, 0], rcond=None)
        coeff_y, residuals_y, rank_y, s_y = np.linalg.lstsq(A, arm_points[:, 1], rcond=None)
        
        # Build transformation matrix (3x2 format, matching reference project)
        affine_matrix = np.column_stack((coeff_x, coeff_y))
        
        print("\nComputed affine transformation matrix (reference 3x2 format):")
        print(affine_matrix)
        
        # Save matrix as CSV (reference project format)
        csv_path = "data/config_relation_matrix.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            for row in affine_matrix:
                writer.writerow(row)
        print(f"\n[SAVED] Affine matrix saved to {csv_path} (3x2 format)")
        
        # Save in 3x3 format for other uses
        affine_matrix_3x3 = np.eye(3)
        affine_matrix_3x3[0, :2] = coeff_x[:2]
        affine_matrix_3x3[0, 2] = coeff_x[2]
        affine_matrix_3x3[1, :2] = coeff_y[:2]
        affine_matrix_3x3[1, 2] = coeff_y[2]
        
        npy_path = "data/eyehand_matrix.npy"
        np.save(npy_path, affine_matrix_3x3)
        print(f"[SAVED] Affine matrix saved as {npy_path} (3x3 format)")
        
        # ===== Error Verification =====
        print("\n=== Calibration Accuracy Verification ===")
        total_error = 0
        max_error = 0
        error_points = []
        
        for i in range(9):
            # Compute using 3x2 matrix (reference project method)
            cam_x, cam_y = cam_points[i]
            pred_x = cam_x * affine_matrix[0,0] + cam_y * affine_matrix[1,0] + affine_matrix[2,0]
            pred_y = cam_x * affine_matrix[0,1] + cam_y * affine_matrix[1,1] + affine_matrix[2,1]
            
            real_x, real_y = arm_points[i]
            error = np.sqrt((pred_x - real_x)**2 + (pred_y - real_y)**2)
            
            total_error += error
            max_error = max(max_error, error)
            error_points.append(error)
            
            print(f"Point {i+1}: predicted [{pred_x:.3f}, {pred_y:.3f}], "
                  f"actual [{real_x:.3f}, {real_y:.3f}], "
                  f"error {error:.3f} mm")
        
        avg_error = total_error / 9
        std_error = np.std(error_points)
        
        print(f"\nError statistics:")
        print(f"  Mean error: {avg_error:.3f} mm")
        print(f"  Max error: {max_error:.3f} mm")
        print(f"  Std dev: {std_error:.3f} mm")
        
        # Rate calibration quality based on error magnitude
        if avg_error < 3.0:
            print("  ✅ Excellent calibration result! (<3mm)")
        elif avg_error < 10.0:
            print("  ✅ Good calibration result (3-10mm)")
        else:
            print("  ❌ Poor calibration result (>10mm); recalibration recommended")
        
        # Display physical interpretation of matrix
        print("\n=== Matrix Parameter Interpretation ===")
        print(f"  Transformation formulas:")
        print(f"    X_arm = {affine_matrix[0,0]:.6f} * X_cam + {affine_matrix[1,0]:.6f} * Y_cam + {affine_matrix[2,0]:.6f}")
        print(f"    Y_arm = {affine_matrix[0,1]:.6f} * X_cam + {affine_matrix[1,1]:.6f} * Y_cam + {affine_matrix[2,1]:.6f}")
        
        # Test a few sample points
        print("\n=== Test Point Verification ===")
        test_points = [
            (320, 240),  # Center
            (100, 100),  # Top-left
            (540, 380),  # Bottom-right
        ]
        
        for px, py in test_points:
            pred_x = px * affine_matrix[0,0] + py * affine_matrix[1,0] + affine_matrix[2,0]
            pred_y = px * affine_matrix[0,1] + py * affine_matrix[1,1] + affine_matrix[2,1]
            print(f"  Pixel ({px}, {py}) -> Arm ({pred_x:.1f}, {pred_y:.1f})")
        
    except Exception as e:
        print(f"[ERROR] Eye-hand calibration failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("=" * 60)
    print("Eye-hand calibration finished")