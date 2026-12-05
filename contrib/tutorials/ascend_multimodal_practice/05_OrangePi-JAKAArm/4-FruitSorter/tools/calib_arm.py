# file: calib_arm.py
import sys
import os
import time
import csv


def parse_direction_input(direction):
    """Parse a direction input string (e.g., x15z-10y30) and return the coordinate delta list [dx, dy, dz]."""
    x_y_z = {"x": 0, "y": 1, "z": 2}
    direc = ["0", "0", "0"]
    now_i = 0
    
    for char in direction:
        if char in x_y_z:
            now_i = x_y_z[char]
        else:
            if direc[now_i][0] == "0":
                direc[now_i] = direc[now_i][1:]
            direc[now_i] += char
    
    return list(map(float, direc))


def refer_move(robot, distances):
    """Move the robotic arm incrementally."""
    try:
        now_pos = robot.get_tcp_position()[1]
        now_pos2 = robot.get_joint_position()[1]
        
        # Compute target position
        new_pos = now_pos.copy()
        new_pos[0] += distances[0]
        new_pos[1] += distances[1]
        new_pos[2] += distances[2]
        
        way_to_new = robot.kine_inverse(now_pos2, new_pos)[1]
        robot.joint_move(way_to_new, 0, True, 3)  # ABS=0
        print(f"Move completed: dx={distances[0]}, dy={distances[1]}, dz={distances[2]}")
    except Exception as e:
        print(f"Failed to move to target position: {e}")


def run_arm_calib(arm):
    """
    Robotic arm 9-point calibration - supports keyboard-driven coordinate jogging
    arm: JakaArm object
    """
    print("[ARM_CALIB] Starting arm 9-point calibration")
    print("=" * 60)
    
    # Ensure execution runs relative to the project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    
    try:
        import jkrc
    except ImportError as e:
        print(f"[ERROR] Failed to import jkrc: {e}")
        print("Please install jkrc library")
        return
    
    print("=== Robotic Arm 9-Point Calibration Coordinate Collection ===")
    print("Instructions:")
    print("  Option 1: Manually drag the robotic arm to the target point")
    print("  Option 2: Enter coordinate increments to move, e.g., x30 or x10y-5z20")
    print()
    print("Commands:")
    print("  x30      - Move +30 mm along the X-axis")
    print("  x-20     - Move -20 mm along the X-axis")
    print("  x10y5z-3 - Move multiple axes simultaneously")
    print("  p        - Record current point")
    print("  pos      - Display current position")
    print("  quit     - Exit calibration")
    print()
    print("Record in the same 9-point order as the camera! (1-2-3, 4-5-6, 7-8-9)")
    print("=" * 60)

    points = []
    recorded_count = 0
    
    try:
        # Use the passed-in arm object (already initialized)
        robot = arm.robot
        
        print(f"\nCurrently recorded 0/9 points; ready to record point 1")
        
        while recorded_count < 9:
            try:
                cmd = input(f"[Point {recorded_count+1}/9] Enter command: ").strip().lower()
                
                if cmd == 'quit' or cmd == 'q':
                    print("User exited calibration")
                    break
                    
                elif cmd == 'p' or cmd == 'point' or cmd == '':
                    # Record current point
                    ret1 = robot.get_tcp_position()
                    if ret1[0] == 0:
                        x, y = ret1[1][0], ret1[1][1]
                        print(f"✅ Point {recorded_count+1}: [{x:.3f}, {y:.3f}]")
                        points.append([x, y])
                        recorded_count += 1
                        
                        if recorded_count < 9:
                            print(f"Progress: {recorded_count}/9; ready to record point {recorded_count+1}...")
                        else:
                            print("✅ All 9 points recorded!")
                    else:
                        print("❌ Failed to get TCP position")
                        
                elif cmd == 'pos':
                    # Display current position
                    ret1 = robot.get_tcp_position()
                    if ret1[0] == 0:
                        pos = ret1[1]
                        print(f"Current TCP position: X={pos[0]:.2f}, Y={pos[1]:.2f}, Z={pos[2]:.2f}")
                    else:
                        print("Failed to get position")
                        
                elif cmd == 'hand':
                    # Manual mode prompt
                    print("Please manually drag the robotic arm to the target position, then enter 'p' to record")
                    
                else:
                    # Try parsing as a movement command
                    try:
                        distances = parse_direction_input(cmd)
                        if any(d != 0 for d in distances):
                            refer_move(robot, distances)
                        else:
                            print("Invalid command; please enter e.g. x30 or p")
                    except Exception as e:
                        print(f"Invalid command format: {e}")
                        print("Examples: x30, y-10, x5y10z-3, p (record point)")
                    
            except KeyboardInterrupt:
                print("\nCalibration interrupted by user")
                break
            except Exception as e:
                print(f"Error: {e}")
                time.sleep(0.5)
        
    except Exception as e:
        print(f"Robotic arm connection error: {e}")
        return
    
    if len(points) == 9:
        # Ensure the data directory exists
        os.makedirs("data", exist_ok=True)
        
        # Save to CSV
        csv_path = "data/arm_point.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(points)
        
        print(f"\n[SUCCESS] Robotic arm 9-point coordinates saved to {csv_path}")
        print("Point coordinates:")
        for i, (x, y) in enumerate(points):
            row = i // 3 + 1
            col = i % 3 + 1
            print(f"  Point {i+1} (Row {row}, Col {col}): [{x:.3f}, {y:.3f}]")
        
        # Verify file
        if os.path.exists(csv_path):
            print(f"File check: {csv_path} exists, size: {os.path.getsize(csv_path)} bytes")
        else:
            print("Warning: failed to save file")
            
    else:
        print(f"\n[WARNING] Only {len(points)} point(s) collected; calibration incomplete!")
        if len(points) > 0:
            # Save partial points
            os.makedirs("data", exist_ok=True)
            csv_path = "data/arm_point_partial.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerows(points)
            print(f"Partial coordinates saved to {csv_path}")
    
    print("=" * 60)
    print("Robotic arm calibration finished")