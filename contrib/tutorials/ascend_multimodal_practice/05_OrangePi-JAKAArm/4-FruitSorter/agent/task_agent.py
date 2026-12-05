# agent/task_agent.py
from tools.eyehand_calib import run_eyehand_calib
from tools.calib_camera_auto import run_camera_calib
from tools.calib_arm import run_arm_calib
from control.gripper_pwm import open_gripper, close_gripper
import csv
import time
import os

ABS = 0  # Absolute position mode

class TaskAgent:
    def __init__(self, camera, detector, arm, gripper=None):
        self.camera = camera
        self.detector = detector
        self.arm = arm
        self.gripper = gripper
        
        # Fruit category mapping
        self.fruit_category_map = {
            "cavocado": 1, "avocado": 1,
            "lemon": 2,
            "pear": 3,
            "mango": 4,
            "persimmon": 5
        }
        
        # Grasping parameters
        self.safe_z = 250           # Safe height
        self.grasp_height = 170     # Grasp height (lowered by 20 mm, referencing 5.move_with_gripper.py)
        self.place_height = 220     # Place height
        
        # Joint angles of fixed place position (from pos_4 in 5.move_with_gripper.py)
        self.place_joint_pos = [-0.058011400530368226, 0.2004662921025842, 1.3684597076043092, 
                                0.005553513365262088, 1.5503807592157914, 1.8257005172106524]
        
        # Target area coordinates
        self.target_area = self._load_target_area()
        
        print(f"[AGENT] Initialization complete, grasp height: {self.grasp_height}mm")

    def _load_target_area(self):
        path = "data/target_area.csv"
        if os.path.exists(path):
            with open(path, "r") as f:
                reader = csv.reader(f)
                positions = [[float(x) for x in row] for row in reader]
                return positions if len(positions) >= 5 else self._default_target_area()
        return self._default_target_area()

    def _default_target_area(self):
        return [[100, 100, 250], [200, 100, 250], [100, 200, 250], [200, 200, 250], [300, 200, 250]]

    def get_basket_for_fruit(self, fruit_name):
        return self.fruit_category_map.get(fruit_name.lower(), 1)

    def pick_and_place(self, position, fruit_name="fruit"):
        """
        Streamlined pick-and-place pipeline (referencing 5.move_with_gripper.py):
        1. Move above object + open gripper
        2. Descend to grasp
        3. Close gripper
        4. Lift + move to fixed place position (using joint angles)
        5. Open gripper to release
        """
        print(f"\n[AGENT] ========== Grasping {fruit_name} ==========")
        
        try:
            if self.arm is None:
                print("[AGENT] Error: robotic arm is not initialized!")
                return False
            
            # Convert pixel coordinates to robotic arm coordinates
            pixel_x = float(position[0])
            pixel_y = float(position[1])
            arm_x, arm_y = self.arm.pixel_to_arm_xy(pixel_x, pixel_y)
            print(f"[AGENT] Pixel: ({pixel_x:.0f}, {pixel_y:.0f}) → Arm: ({arm_x:.1f}, {arm_y:.1f})")
            
            # 1. Move above object + open gripper
            print(f"[1] Moving above object")
            self.arm.move_to_position(arm_x, arm_y, self.safe_z)
            open_gripper()
            time.sleep(3)
            
            # 2. Descend to grasp
            print(f"[2] Descending to grasp")
            self.arm.move_to_position(arm_x, arm_y, self.grasp_height)
            time.sleep(1)
            
            # 3. Close gripper
            print("[3] Closing gripper")
            close_gripper()
            time.sleep(3)
            
            # 4. Lift and move to fixed place position (direct joint move)
            print(f"[4] Lifting and moving to place position")
            self.arm.move_to_position(arm_x, arm_y, self.safe_z)
            time.sleep(1)
            
            # Move directly to place position using joint angles (from pos_4 in 5.move_with_gripper.py)
            print(f"[4.1] Moving to fixed place position")
            ret = self.arm.robot.joint_move(self.place_joint_pos, ABS, True, 0.25)
            if ret[0] != 0:
                print(f"[AGENT] Failed to move to place position: {ret[0]}")
            time.sleep(1)
            
            # 5. Open gripper to release
            print("[5] Opening gripper to release")
            open_gripper()
            time.sleep(3)
            
            print(f"\n[AGENT] ✅ {fruit_name} completed!")
            return True
            
        except Exception as e:
            print(f"[AGENT] Grasp failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    def pick_fruit_to_safe_height(self, position, fruit_name="fruit"):
        """Legacy interface compatibility; delegates directly to pick_and_place."""
        return self.pick_and_place(position, fruit_name)

    def place_fruit_simple(self):
        """Legacy interface compatibility; already completed inside pick_and_place."""
        print("[AGENT] Placement already completed in pick-and-place pipeline")
        return True

    def place_fruit_to_basket(self, fruit_name="fruit"):
        """Legacy interface compatibility; already completed inside pick_and_place."""
        print("[AGENT] Placement already completed in pick-and-place pipeline")
        return True

    def reset_arm(self):
        """Reset robotic arm to HOME."""
        print("\n[AGENT] Resetting robotic arm...")
        try:
            self.arm.return_to_home()
            print("[AGENT] Reset complete")
            return True
        except Exception as e:
            print(f"[AGENT] Reset failed: {e}")
            return False


if __name__ == "__main__":
    print("TaskAgent module")