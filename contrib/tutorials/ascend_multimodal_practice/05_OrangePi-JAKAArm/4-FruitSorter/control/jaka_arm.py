# control/jaka_arm.py
import jkrc
import numpy as np
import os
import csv
import time
from collections import deque

ABS = 0

class JakaArm:
    def __init__(self, ip="10.5.5.100", data_dir="data"):
        self.ip = ip
        self.data_dir = data_dir
        
        # Grasping parameters
        self.safe_z = 250           # Safe height
        self.grasp_height = 180     # Grasp height (raised to avoid colliding with tabletop)
        self.approach_height = 250  # Approach height
        self.place_height = 220     # Place height
        
        # HOME position
        self.home_x = 182.615
        self.home_y = -6.000
        self.home_z = 250
        
        # Path memory
        self.path_to_target = deque(maxlen=20)  # Record path to target
        self.is_returning = False  # Whether currently returning
        
        # Hand-eye matrix must be loaded
        self.eyehand_matrix = self._load_eyehand_matrix()
        if self.eyehand_matrix is None:
            print("[JAKA] Warning: hand-eye calibration matrix not found; falling back to simple mapping")
            print("[JAKA] Recommended: 1. Camera calibration  2. Arm calibration  3. Hand-eye calibration")
            # Create default simple mapping matrix
            self.eyehand_matrix = np.array([
                [0.3, 0.0],   # x = px*0.3
                [0.0, 0.3],   # y = py*0.3
                [150, 150]    # Offset
            ], dtype=np.float32)
        
        # Connect to robotic arm
        self.robot = jkrc.RC(ip)
        self._init_robot()
        
        # Move directly to HOME position after startup
        self._go_to_home_position()
        
        print(f"[JAKA] Initialization complete")
        print(f"[JAKA] HOME position: ({self.home_x:.1f}, {self.home_y:.1f}, {self.home_z}mm)")
        print(f"[JAKA] Safe height: {self.safe_z}mm")

    def _init_robot(self):
        """Initialize robotic arm."""
        ret = self.robot.login()
        if ret[0] != 0:
            raise RuntimeError("JAKA login failed")

        ret = self.robot.power_on()
        if ret[0] != 0:
            raise RuntimeError("Power on failed")
            
        ret = self.robot.enable_robot()
        if ret[0] != 0:
            raise RuntimeError("Enable robot failed")
            
        print("[JAKA] Robotic arm ready")
        
        # Display current position
        self._show_current_position()

    def _go_to_home_position(self):
        """Move to HOME position."""
        print("[JAKA] ========== Moving to HOME position ==========")
        
        try:
            # Get current position
            ret = self.robot.get_tcp_position()
            if ret[0] != 0:
                print("[JAKA] Failed to get current position")
                return
            current = ret[1]
            print(f"[JAKA] Current position: ({current[0]:.1f}, {current[1]:.1f}, {current[2]:.1f})")
            
            # Get current joint angles
            ret_joint = self.robot.get_joint_position()
            if ret_joint[0] != 0:
                print("[JAKA] Failed to get joint angles")
                return
            joint = ret_joint[1]
            
            # 1. Lift directly to HOME Z height (keep current XY)
            print(f"[JAKA] Step 1: Lift to Z={self.home_z}mm")
            pose1 = [current[0], current[1], self.home_z, -np.pi, 0, -np.pi]
            print(f"[JAKA] Target pose 1: {pose1}")
            ret = self.robot.kine_inverse(joint, pose1)
            print(f"[JAKA] Inverse kinematics result: {ret[0]}")
            if ret[0] == 0:
                print(f"[JAKA] Executing joint move...")
                move_ret = self.robot.joint_move(ret[1], ABS, True, 5)
                print(f"[JAKA] Move result: {move_ret}")
            else:
                print(f"[JAKA] Lift inverse kinematics failed, error code: {ret[0]}")
            
            # 2. Translate to HOME XY position
            print(f"[JAKA] Step 2: Translate to XY=({self.home_x:.1f}, {self.home_y:.1f})")
            ret_joint = self.robot.get_joint_position()
            if ret_joint[0] == 0:
                joint = ret_joint[1]
                pose2 = [self.home_x, self.home_y, self.home_z, -np.pi, 0, -np.pi]
                print(f"[JAKA] Target pose 2: {pose2}")
                ret = self.robot.kine_inverse(joint, pose2)
                print(f"[JAKA] Inverse kinematics result: {ret[0]}")
                if ret[0] == 0:
                    print(f"[JAKA] Executing joint move...")
                    move_ret = self.robot.joint_move(ret[1], ABS, True, 8)
                    print(f"[JAKA] Move result: {move_ret}")
                else:
                    print(f"[JAKA] Translation inverse kinematics failed, error code: {ret[0]}")
            
            # 3. Open gripper
            print("[JAKA] Step 3: Open gripper")
            try:
                from control.gripper_pwm import open_gripper
                open_gripper()
            except Exception:
                print("[JAKA] Gripper control failed, continuing...")
            
            # Display final position
            ret = self.robot.get_tcp_position()
            if ret[0] == 0:
                final = ret[1]
                print(f"[JAKA] Final position: ({final[0]:.1f}, {final[1]:.1f}, {final[2]:.1f})")
                
            print("[JAKA] ========== HOME position setup complete ==========")
            
        except Exception as e:
            print(f"[JAKA] HOME position setup failed: {e}")
            import traceback
            traceback.print_exc()

    def _load_eyehand_matrix(self):
        """Load hand-eye calibration matrix."""
        path = os.path.join(self.data_dir, "config_relation_matrix.csv")
        if not os.path.exists(path):
            print(f"[JAKA] Error: calibration matrix not found at {path}")
            return None
            
        try:
            with open(path, "r") as f:
                reader = csv.reader(f)
                matrix_data = list(reader)
                if matrix_data:
                    matrix = np.array(matrix_data, dtype=np.float32)
                    print(f"[JAKA] Hand-eye matrix loaded")
                    return matrix
        except Exception as e:
            print(f"[JAKA] Failed to load matrix: {e}")
            return None

    def pixel_to_arm_xy(self, px, py):
        """Convert pixel coordinates to robotic arm coordinates."""
        if self.eyehand_matrix is None:
            raise RuntimeError("No hand-eye matrix available; cannot convert coordinates")
        
        # Calibration range check (based on 9-point calibration range)
        # Camera calibration range approx: X=223-378, Y=87-240
        CAM_X_MIN, CAM_X_MAX = 200, 450
        CAM_Y_MIN, CAM_Y_MAX = 50, 300
        
        if not (CAM_X_MIN <= px <= CAM_X_MAX and CAM_Y_MIN <= py <= CAM_Y_MAX):
            print(f"[JAKA] ⚠️ Warning: pixel coordinates ({px:.1f}, {py:.1f}) exceed calibration range")
            print(f"[JAKA] Calibration range: X=[{CAM_X_MIN}-{CAM_X_MAX}], Y=[{CAM_Y_MIN}-{CAM_Y_MAX}]")
            print(f"[JAKA] Conversion result may be inaccurate!")
            
        try:
            # Using 3x2 matrix format
            if self.eyehand_matrix.shape[1] == 2:
                x = px * self.eyehand_matrix[0, 0] + \
                    py * self.eyehand_matrix[1, 0] + \
                    self.eyehand_matrix[2, 0]
                y = px * self.eyehand_matrix[0, 1] + \
                    py * self.eyehand_matrix[1, 1] + \
                    self.eyehand_matrix[2, 1]
            else:
                # 3x3 format
                p_h = np.array([float(px), float(py), 1.0])
                result = self.eyehand_matrix @ p_h
                x, y = float(result[0]), float(result[1])
            
            # Arm workspace range check (based on calibration points)
            ARM_X_MIN, ARM_X_MAX = -150, 100
            ARM_Y_MIN, ARM_Y_MAX = -450, -200
            
            if not (ARM_X_MIN <= x <= ARM_X_MAX and ARM_Y_MIN <= y <= ARM_Y_MAX):
                print(f"[JAKA] ⚠️ Warning: arm coordinates ({x:.1f}, {y:.1f}) may exceed workspace range")
                print(f"[JAKA] Recommended range: X=[{ARM_X_MIN}-{ARM_X_MAX}], Y=[{ARM_Y_MIN}-{ARM_Y_MAX}]")
            
            print(f"[JAKA] Pixel ({px:.1f}, {py:.1f}) -> Arm ({x:.1f}, {y:.1f})")
            return x, y
            
        except Exception as e:
            print(f"[JAKA] Coordinate conversion failed: {e}")
            raise

    def _record_path_point(self):
        """Record current waypoint."""
        try:
            pos = self.get_current_position()
            if pos:
                # Record XY only; Z height is fixed
                point = (pos[0], pos[1])
                if len(self.path_to_target) == 0 or self._distance(point, self.path_to_target[-1]) > 10.0:
                    # Only record when distance exceeds 10 mm to avoid duplicate points
                    self.path_to_target.append(point)
                    print(f"[JAKA] Recorded waypoint: ({point[0]:.1f}, {point[1]:.1f})")
                    print(f"[JAKA] Current waypoint count: {len(self.path_to_target)}")
        except:
            pass

    def _distance(self, point1, point2):
        """Compute Euclidean distance between two points."""
        x1, y1 = point1
        x2, y2 = point2
        return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    def _move_to_xyz(self, x=None, y=None, z=None, speed=10, max_step=100.0, record_path=True):
        """Internal move method."""
        try:
            # Get current position
            ret = self.robot.get_tcp_position()
            if ret[0] != 0:
                print(f"[JAKA] Failed to get current position")
                return False
                
            current = ret[1]
            current_x = float(current[0])
            current_y = float(current[1])
            current_z = float(current[2])
            
            # Set target position
            target_x = float(x) if x is not None else current_x
            target_y = float(y) if y is not None else current_y
            target_z = float(z) if z is not None else current_z
            
            # Compute total distance
            total_dist = np.sqrt((target_x-current_x)**2 + 
                               (target_y-current_y)**2 + 
                               (target_z-current_z)**2)
            
            print(f"[JAKA] Target position: ({target_x:.1f}, {target_y:.1f}, {target_z:.1f})")
            print(f"[JAKA] Current position: ({current_x:.1f}, {current_y:.1f}, {current_z:.1f})")
            print(f"[JAKA] Total distance: {total_dist:.1f}mm")
            
            # Record start point if not returning and path recording is enabled
            if record_path and not self.is_returning:
                self._record_path_point()
            
            # Split into steps if distance exceeds max_step
            if total_dist > max_step:
                print(f"[JAKA] Distance too large ({total_dist:.1f}mm > {max_step}mm), splitting into steps")
                
                # Compute intermediate waypoint (linear interpolation)
                ratio = max_step / total_dist
                mid_x = current_x + (target_x - current_x) * ratio
                mid_y = current_y + (target_y - current_y) * ratio
                mid_z = current_z + (target_z - current_z) * ratio
                
                print(f"[JAKA] Step 1: move to intermediate point ({mid_x:.1f}, {mid_y:.1f}, {mid_z:.1f})")
                
                # Move to intermediate point first
                if not self._move_direct_to_point(mid_x, mid_y, mid_z, speed, record_path):
                    print(f"[JAKA] Failed to move to intermediate point")
                    return False
                
                # Record intermediate point if not returning and path recording is enabled
                if record_path and not self.is_returning:
                    self._record_path_point()
                
                # Then move from intermediate point to target point
                print(f"[JAKA] Step 2: move from intermediate point to target")
                return self._move_direct_to_point(target_x, target_y, target_z, speed, record_path)
            else:
                # Direct move
                return self._move_direct_to_point(target_x, target_y, target_z, speed, record_path)
                
        except Exception as e:
            print(f"[JAKA] Move exception: {e}")
            return False

    def _move_direct_to_point(self, x, y, z, speed, record_path=True):
        """Move directly to the specified point."""
        try:
            # Try multiple candidate orientations
            poses_to_try = [
                [x, y, z, -np.pi, 0, -np.pi],      # Pose 1
                [x, y, z, -np.pi, 0, 0],           # Pose 2
                [x, y, z, 0, 0, -np.pi],           # Pose 3
                [x, y, z, -np.pi/2, 0, -np.pi/2],  # Pose 4
                [x, y, z, np.pi, 0, 0],            # Pose 5
                [x, y, z, 0, -np.pi/2, 0],         # Pose 6
            ]
            
            # Get current joint angles
            ret = self.robot.get_joint_position()
            if ret[0] != 0:
                print(f"[JAKA] Failed to get joint angles")
                return False
            joint = ret[1]
            
            for i, pose in enumerate(poses_to_try):
                print(f"[JAKA] Trying pose {i+1}")
                
                ret = self.robot.kine_inverse(joint, pose)
                if ret[0] == 0:
                    print(f"[JAKA] Pose {i+1} inverse kinematics succeeded")
                    
                    # Execute joint move
                    ret = self.robot.joint_move(ret[1], ABS, True, speed)
                    if ret[0] == 0:
                        # Record reached point if not returning and path recording is enabled
                        if record_path and not self.is_returning:
                            self._record_path_point()
                        
                        # Estimate duration based on distance
                        dist = np.sqrt((x-float(joint[0]))**2 + (y-float(joint[1]))**2 + (z-float(joint[2]))**2)
                        est_time = max(0.5, dist / 100.0)
                        print(f"[JAKA] Moving, estimated time {est_time:.1f}s")
                        return True
                    else:
                        print(f"[JAKA] Joint move failed: {ret[0]}")
                        continue
                else:
                    print(f"[JAKA] Pose {i+1} inverse kinematics failed: {ret[0]}")
            
            print("[JAKA] All poses failed")
            return False
            
        except Exception as e:
            print(f"[JAKA] Direct move exception: {e}")
            return False

    def move_xyz(self, x=None, y=None, z=None, speed=10):
        """Public move interface."""
        return self._move_to_xyz(x, y, z, speed)

    def move_to_target_above(self, x, y, z):
        """
        Simplified move: translate at safe height directly above target XY.
        Trajectory: current position → safe height → above target XY → descend to height z.
        """
        print(f"[JAKA] Moving above target ({x:.1f}, {y:.1f}, z={z:.1f})")
        
        # 1. Lift vertically to safe height first
        print("[JAKA] Step 1: lifting to safe height")
        if not self._simple_move_z(self.safe_z):
            print("[JAKA] Lift failed")
            return False
        
        # 2. Translate horizontally at safe height to target XY
        print(f"[JAKA] Step 2: translating horizontally to target ({x:.1f}, {y:.1f})")
        if not self._simple_move_xy(x, y):
            print("[JAKA] Horizontal move failed")
            return False
        
        # 3. Descend vertically to target height
        print(f"[JAKA] Step 3: descending to height {z:.1f}")
        if not self._simple_move_z(z):
            print("[JAKA] Descent failed")
            self._simple_move_z(self.safe_z)
            return False
        
        print(f"[JAKA] ✅ Reached target position")
        return True
    
    def _simple_move_z(self, z, speed=0.25):
        """Simple vertical move (changing Z only)."""
        current = self.get_current_position()
        if current is None:
            return False
        return self.move_to_position(current[0], current[1], z, speed)
    
    def _simple_move_xy(self, x, y, speed=0.25):
        """Simple horizontal move (changing XY only, keeping current Z)."""
        current = self.get_current_position()
        if current is None:
            return False
        return self.move_to_position(x, y, current[2], speed)

    def move_to_position(self, x, y, z, speed=0.25):
        """
        Move to specified position (using current orientation for inverse kinematics + joint move).
        """
        print(f"[JAKA] Moving to ({x:.1f}, {y:.1f}, {z:.1f})")
        try:
            # Get current joint angles
            ret = self.robot.get_joint_position()
            if ret[0] != 0:
                print(f"[JAKA] Failed to get joint angles")
                return False
            current_joint = ret[1]
            
            # Get current TCP orientation (keep orientation unchanged)
            ret = self.robot.get_tcp_position()
            if ret[0] != 0:
                print(f"[JAKA] Failed to get TCP position")
                return False
            current_tcp = ret[1]
            
            # Keep current orientation, modify position only
            rx, ry, rz = current_tcp[3], current_tcp[4], current_tcp[5]
            target_pose = [x, y, z, rx, ry, rz]
            
            print(f"[JAKA] Target pose: pos=({x:.1f}, {y:.1f}, {z:.1f}), rot=({rx:.2f}, {ry:.2f}, {rz:.2f})")
            
            # Inverse kinematics
            ret = self.robot.kine_inverse(current_joint, target_pose)
            if ret[0] == 0:
                target_joint = ret[1]
                print(f"[JAKA] Inverse kinematics succeeded, executing joint move...")
                ret2 = self.robot.joint_move(target_joint, ABS, True, speed)
                if ret2[0] == 0:
                    print(f"[JAKA] ✓ Reached")
                    return True
                else:
                    print(f"[JAKA] ✗ Joint move failed: {ret2[0]}")
            else:
                print(f"[JAKA] ✗ Inverse kinematics failed: {ret[0]}; target may be out of workspace")
            
            return False
            
        except Exception as e:
            print(f"[JAKA] Move exception: {e}")
            import traceback
            traceback.print_exc()
            return False

    def move_safe_z(self):
        """Move vertically to safe height."""
        print(f"[JAKA] Lifting vertically to safe height {self.safe_z}mm")
        return self._simple_move_z(self.safe_z)

    def return_to_home(self):
        """
        Return to HOME position.
        """
        print("[JAKA] Returning to HOME position")
        
        try:
            # Get current position
            current = self.get_current_position()
            if current is None:
                return False
            
            # 1. Lift to safe height first (keep current XY)
            print("[JAKA] Step 1: lifting to safe height")
            self.move_to_position(current[0], current[1], self.safe_z)
            
            # 2. Move to HOME position
            print(f"[JAKA] Step 2: moving to HOME ({self.home_x:.1f}, {self.home_y:.1f}, {self.home_z})")
            self.move_to_position(self.home_x, self.home_y, self.home_z)
            
            print("[JAKA] ✅ Returned to HOME position")
            return True
            
        except Exception as e:
            print(f"[JAKA] Return to HOME exception: {e}")
            return False

    def _show_current_position(self):
        """Display current position."""
        try:
            pos = self.robot.get_tcp_position()[1]
            print(f"[JAKA] Current position: ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})")
        except:
            pass

    def get_current_position(self):
        """Get current position."""
        try:
            ret = self.robot.get_tcp_position()
            if ret[0] == 0:
                return [float(ret[1][0]), float(ret[1][1]), float(ret[1][2])]
        except:
            pass
        return None

    def record_point(self):
        """Record current point."""
        try:
            ret = self.robot.get_tcp_position()
            if ret[0] == 0:
                pos = ret[1]
                print(f"[JAKA] Recorded point: ({pos[0]:.1f}, {pos[1]:.1f})")
                return [float(pos[0]), float(pos[1])]
        except Exception as e:
            print(f"[JAKA] Failed to record point: {e}")
        return None


if __name__ == "__main__":
    print("Testing JakaArm")
    try:
        arm = JakaArm()
        print("Initialization succeeded")
        
        # Test move and return
        print("\nTesting move and return along path:")
        print("1. Moving to target position")
        success = arm.move_to_target_above(100, 100, 250)
        print(f"Move result: {'Succeeded' if success else 'Failed'}")
        
        if success:
            print("\n2. Returning to HOME")
            success = arm.return_to_home()
            print(f"Return result: {'Succeeded' if success else 'Failed'}")
        
    except Exception as e:
        print(f"Test failed: {e}")