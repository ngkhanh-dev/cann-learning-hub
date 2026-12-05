#!/usr/bin/env python3
"""
Grasp test script - minimal test
Directly uses joint moves, referencing 5.move_with_gripper.py
"""
import jkrc
import time
import wiringpi
import numpy as np
import csv
import os

ABS = 0  # Absolute position

# Gripper control
GRIPPER_PIN = 19
DUTY_OPEN = 21
DUTY_CLOSE = 30

def init_gripper():
    wiringpi.wiringPiSetup()
    wiringpi.pinMode(GRIPPER_PIN, 1)
    wiringpi.softPwmCreate(GRIPPER_PIN, 10, 100)

def open_gripper():
    print("[GRIPPER] Opening gripper")
    wiringpi.softPwmWrite(GRIPPER_PIN, DUTY_OPEN)

def close_gripper():
    print("[GRIPPER] Closing gripper")
    wiringpi.softPwmWrite(GRIPPER_PIN, DUTY_CLOSE)

def load_calibration_matrix():
    """Load hand-eye calibration matrix."""
    matrix_file = 'data/config_relation_matrix.csv'
    if os.path.exists(matrix_file):
        with open(matrix_file, 'r') as f:
            reader = csv.reader(f)
            rows = [row for row in reader if row]  # Filter empty rows
            matrix = np.array([[float(x) for x in row] for row in rows])
            print(f"[CALIB] Calibration matrix shape: {matrix.shape}")
            print(f"[CALIB] Calibration matrix:\n{matrix}")
            return matrix
    else:
        print("[CALIB] Calibration matrix file does not exist!")
        return None

def pixel_to_arm(pixel_x, pixel_y, matrix):
    """Convert pixel coordinates to robotic arm coordinates (3x2 matrix)."""
    # matrix is 3x2: [[a, b], [c, d], [e, f]]
    # x = px*a + py*c + e
    # y = px*b + py*d + f
    x = pixel_x * matrix[0, 0] + pixel_y * matrix[1, 0] + matrix[2, 0]
    y = pixel_x * matrix[0, 1] + pixel_y * matrix[1, 1] + matrix[2, 1]
    return x, y

def move_to_xyz(rc, x, y, z, speed=0.25):
    """Move to specified XYZ position (preserving current orientation)."""
    # Get current joint angles and TCP pose
    ret = rc.get_joint_position()
    if ret[0] != 0:
        print("Failed to get joint positions")
        return False
    current_joint = ret[1]
    
    ret = rc.get_tcp_position()
    if ret[0] != 0:
        print("Failed to get TCP position")
        return False
    current_tcp = ret[1]
    
    # Preserve current orientation
    target_pose = [x, y, z, current_tcp[3], current_tcp[4], current_tcp[5]]
    print(f"Target: ({x:.1f}, {y:.1f}, {z:.1f}), Orientation: ({current_tcp[3]:.2f}, {current_tcp[4]:.2f}, {current_tcp[5]:.2f})")
    
    # Inverse kinematics
    ret = rc.kine_inverse(current_joint, target_pose)
    if ret[0] != 0:
        print(f"Inverse kinematics failed: {ret[0]}")
        return False
    
    # Joint move
    ret = rc.joint_move(ret[1], ABS, True, speed)
    if ret[0] != 0:
        print(f"Move failed: {ret[0]}")
        return False
    
    print("Move succeeded")
    return True

def main():
    print("=" * 50)
    print("Grasp Test Script (Minimal)")
    print("=" * 50)
    
    # Initialize gripper
    init_gripper()
    
    # Connect to robotic arm
    print("\n[1] Connecting to robotic arm...")
    rc = jkrc.RC("10.5.5.100")
    ret = rc.login()
    print(f"    Login: {ret}")
    if ret[0] != 0:
        print("Login failed!")
        return
    
    ret = rc.power_on()
    print(f"    Power on: {ret}")
    
    ret = rc.enable_robot()
    print(f"    Enable: {ret}")
    
    # Get current position
    print("\n[2] Current position...")
    ret = rc.get_tcp_position()
    if ret[0] == 0:
        pos = ret[1]
        print(f"    TCP position: ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})")
        print(f"    Orientation: ({pos[3]:.2f}, {pos[4]:.2f}, {pos[5]:.2f})")
    
    ret = rc.get_joint_position()
    if ret[0] == 0:
        joint = ret[1]
        print(f"    Joint angles: {[f'{j:.3f}' for j in joint]}")
    
    # Load calibration matrix
    print("\n[3] Loading calibration matrix...")
    matrix = load_calibration_matrix()
    
    # Test coordinate transformation
    print("\n[4] Testing coordinate transformation...")
    pixel_x, pixel_y = 401.5, 236.5  # Persimmon position
    if matrix is not None:
        arm_x, arm_y = pixel_to_arm(pixel_x, pixel_y, matrix)
        print(f"    Pixel: ({pixel_x}, {pixel_y})")
        print(f"    Arm: ({arm_x:.1f}, {arm_y:.1f})")
    
    # Define joint positions (referencing 5.move_with_gripper.py)
    # These are preset safe positions; adjust according to actual setup
    print("\n[5] Defining move positions...")
    
    # HOME position (joint angles)
    home_joint = [0, 0, 1.57, 0, 1.57, 0]  # Approximate HOME position
    
    # Get current joints as starting point
    ret = rc.get_joint_position()
    current_joint = ret[1] if ret[0] == 0 else home_joint
    
    print("\nPlease select a test mode:")
    print("  1. Test gripper open/close")
    print("  2. Test joint move (using positions from 5.move_with_gripper.py)")
    print("  3. Test Cartesian move (near current position)")
    print("  4. Manual teach-and-grasp test")
    print("  5. Test grasping (select pixel position)")
    print("  6. Show current position")
    print("  7. Move to workspace (using preset joint angles)")
    print("  q. Quit")
    
    while True:
        choice = input("\nSelect: ").strip()
        
        if choice == '1':
            print("\nTesting gripper...")
            open_gripper()
            time.sleep(2)
            close_gripper()
            time.sleep(2)
            open_gripper()
            print("Gripper test completed")
            
        elif choice == '2':
            print("\nTesting joint move...")
            # Use positions from reference code
            pos_1 = [1.5272618380704825, -0.06282712377329037, 1.4938506502674533, -0.03254433684272177, 1.6331557989724899, 1.8475597429984356]
            pos_2 = [1.5353991266175793, 0.5577759504703221, 0.8695564348272197, -0.03253235261805742, 1.6500415715245655, 1.8475597429984356]
            
            print(f"Moving to pos_1...")
            ret = rc.joint_move(pos_1, 0, True, 0.25)
            print(f"Result: {ret}")
            time.sleep(1)
            
            print(f"Moving to pos_2...")
            ret = rc.joint_move(pos_2, 0, True, 0.25)
            print(f"Result: {ret}")
            
        elif choice == '3':
            print("\nTesting Cartesian move (near current position)...")
            ret = rc.get_tcp_position()
            if ret[0] == 0:
                pos = ret[1]
                # 50 mm above current position
                target = [pos[0], pos[1], pos[2] + 50, pos[3], pos[4], pos[5]]
                print(f"Current: ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})")
                print(f"Target: ({target[0]:.1f}, {target[1]:.1f}, {target[2]:.1f})")
                
                ret = rc.linear_move(target, 0, True, 50)
                print(f"linear_move result: {ret}")
                
                if ret[0] != 0:
                    print("linear_move failed, trying inverse kinematics + joint_move...")
                    ret_joint = rc.get_joint_position()
                    if ret_joint[0] == 0:
                        ret_ik = rc.kine_inverse(ret_joint[1], target)
                        print(f"Inverse kinematics result: {ret_ik}")
                        if ret_ik[0] == 0:
                            ret_move = rc.joint_move(ret_ik[1], 0, True, 0.25)
                            print(f"joint_move result: {ret_move}")
            
        elif choice == '4':
            print("\nFull grasp test...")
            print("Please manually teach joint angles for the following positions:")
            print("  - Above-object position")
            print("  - Grasp position")
            print("  - Place position")
            
            # Get current position as reference
            ret = rc.get_joint_position()
            if ret[0] == 0:
                print(f"\nCurrent joint angles: {ret[1]}")
            
            input("Move arm [above the object] and press Enter to record...")
            ret = rc.get_joint_position()
            pos_above = ret[1] if ret[0] == 0 else None
            print(f"Recorded: {pos_above}")
            
            input("Move arm to [grasp position] and press Enter to record...")
            ret = rc.get_joint_position()
            pos_grab = ret[1] if ret[0] == 0 else None
            print(f"Recorded: {pos_grab}")
            
            input("Move arm to [place position] and press Enter to record...")
            ret = rc.get_joint_position()
            pos_place = ret[1] if ret[0] == 0 else None
            print(f"Recorded: {pos_place}")
            
            if pos_above and pos_grab and pos_place:
                print("\nStarting grasp execution...")
                
                # 1. Open gripper
                open_gripper()
                time.sleep(1)
                
                # 2. Move above object
                print("Moving above object...")
                rc.joint_move(pos_above, 0, True, 0.25)
                time.sleep(0.5)
                
                # 3. Descend to grasp
                print("Descending to grasp...")
                rc.joint_move(pos_grab, 0, True, 0.25)
                time.sleep(0.5)
                
                # 4. Close gripper
                close_gripper()
                time.sleep(2)
                
                # 5. Lift
                print("Lifting...")
                rc.joint_move(pos_above, 0, True, 0.25)
                time.sleep(0.5)
                
                # 6. Move to place position
                print("Moving to place position...")
                rc.joint_move(pos_place, 0, True, 0.25)
                time.sleep(0.5)
                
                # 7. Open gripper
                open_gripper()
                time.sleep(1)
                
                print("Grasp test completed!")
            
        elif choice == '5':
            print("\nTesting grasp...")
            if matrix is None:
                print("Calibration matrix not loaded!")
                continue
            
            # Test with center point within calibration range (more reliable)
            # Calibration range: pixel X=[223-378], Y=[87-240]
            # Center point approx (300, 160)
            print("Select test position:")
            print("  a. Calibration center (300, 160) - recommended first test")
            print("  b. Persimmon position (401.5, 236.5) - may be out of range")
            print("  c. Enter pixel coordinates manually")
            sub = input("Select: ").strip().lower()
            
            if sub == 'a':
                pixel_x, pixel_y = 300, 160
            elif sub == 'b':
                pixel_x, pixel_y = 401.5, 236.5
            elif sub == 'c':
                try:
                    pixel_x = float(input("Pixel X: "))
                    pixel_y = float(input("Pixel Y: "))
                except Exception:
                    print("Invalid input")
                    continue
            else:
                continue
            
            arm_x, arm_y = pixel_to_arm(pixel_x, pixel_y, matrix)
            print(f"Pixel: ({pixel_x}, {pixel_y}) -> Arm: ({arm_x:.1f}, {arm_y:.1f})")
            
            # Height parameters
            safe_z = 250
            grab_z = 180
            place_y_offset = 100  # Y-direction offset when placing
            
            print(f"\nThe following actions will be executed:")
            print(f"  1. Open gripper")
            print(f"  2. Move to ({arm_x:.1f}, {arm_y:.1f}, {safe_z})")
            print(f"  3. Descend to ({arm_x:.1f}, {arm_y:.1f}, {grab_z})")
            print(f"  4. Close gripper")
            print(f"  5. Lift to ({arm_x:.1f}, {arm_y:.1f}, {safe_z})")
            print(f"  6. Translate to ({arm_x:.1f}, {arm_y + place_y_offset:.1f}, {safe_z})")
            print(f"  7. Open gripper")
            
            confirm = input("\nConfirm execution? (y/n): ").strip().lower()
            if confirm != 'y':
                print("Cancelled")
                continue
            
            # Execute grasp
            print("\n[1] Open gripper")
            open_gripper()
            time.sleep(1.5)
            
            print(f"\n[2] Move above object ({arm_x:.1f}, {arm_y:.1f}, {safe_z})")
            if not move_to_xyz(rc, arm_x, arm_y, safe_z):
                print("Move failed!")
                continue
            time.sleep(0.5)
            
            print(f"\n[3] Descend to grasp height ({arm_x:.1f}, {arm_y:.1f}, {grab_z})")
            if not move_to_xyz(rc, arm_x, arm_y, grab_z):
                print("Descent failed!")
                continue
            time.sleep(0.5)
            
            print("\n[4] Close gripper")
            close_gripper()
            time.sleep(2.5)
            
            print(f"\n[5] Lift ({arm_x:.1f}, {arm_y:.1f}, {safe_z})")
            if not move_to_xyz(rc, arm_x, arm_y, safe_z):
                print("Lift failed!")
            time.sleep(0.5)
            
            print(f"\n[6] Translate to place position ({arm_x:.1f}, {arm_y + place_y_offset:.1f}, {safe_z})")
            if not move_to_xyz(rc, arm_x, arm_y + place_y_offset, safe_z):
                print("Translation failed!")
            time.sleep(0.5)
            
            print("\n[7] Open gripper to release")
            open_gripper()
            time.sleep(1.5)
            
            print("\nGrasp test completed!")
            
        elif choice == '6':
            print("\nCurrent position:")
            ret = rc.get_tcp_position()
            if ret[0] == 0:
                pos = ret[1]
                print(f"  TCP: ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})")
                print(f"  Orientation: ({pos[3]:.4f}, {pos[4]:.4f}, {pos[5]:.4f})")
            ret = rc.get_joint_position()
            if ret[0] == 0:
                print(f"  Joints: {[f'{j:.4f}' for j in ret[1]]}")
        
        elif choice == '7':
            print("\nMoving to workspace...")
            print("Using pos_1 from 5.move_with_gripper.py")
            # This is the first position from reference code, should be within workspace
            work_pos = [1.5272618380704825, -0.06282712377329037, 1.4938506502674533, 
                       -0.03254433684272177, 1.6331557989724899, 1.8475597429984356]
            
            print(f"Target joint angles: {[f'{j:.3f}' for j in work_pos]}")
            confirm = input("Confirm move? (y/n): ").strip().lower()
            if confirm == 'y':
                ret = rc.joint_move(work_pos, ABS, True, 0.25)
                print(f"Move result: {ret}")
                if ret[0] == 0:
                    # Display new position
                    ret = rc.get_tcp_position()
                    if ret[0] == 0:
                        pos = ret[1]
                        print(f"New TCP position: ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})")
            
        elif choice == 'q':
            break
        else:
            print("Invalid selection")
    
    print("\nTest finished")

if __name__ == "__main__":
    main()