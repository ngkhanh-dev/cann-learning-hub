#!/usr/bin/env python3
"""
Gripper calibration script
Used to test and tune the PWM parameters of the gripper
"""

import wiringpi
import time
import sys

GRIPPER_PIN = 19

def calibrate_gripper():
    """Gripper calibration function."""
    print("Gripper Calibration Program")
    print("=" * 50)
    
    # Initialize wiringpi
    wiringpi.wiringPiSetup()
    wiringpi.pinMode(GRIPPER_PIN, 1)  # OUTPUT mode
    
    # Create software PWM
    wiringpi.softPwmCreate(GRIPPER_PIN, 0, 100)
    
    try:
        while True:
            print("\nCurrent PWM range: 0-100")
            print("Common reference values:")
            print("  10-15: Fully open")
            print("  20-25: Fully closed")
            print("  0: Minimum")
            print("  100: Maximum")
            
            try:
                value = int(input("\nEnter PWM value (0-100), or -1 to exit: "))
                if value == -1:
                    break
                
                if 0 <= value <= 100:
                    print(f"Setting PWM value to: {value}")
                    wiringpi.softPwmWrite(GRIPPER_PIN, value)
                    time.sleep(1)
                else:
                    print("Error: PWM value must be between 0 and 100")
            except ValueError:
                print("Error: Please enter a valid number")
                
    except KeyboardInterrupt:
        print("\nCalibration program interrupted")
    
    # Set to open state at the end
    wiringpi.softPwmWrite(GRIPPER_PIN, 10)
    print("\nCalibration complete; gripper set to open state")

if __name__ == "__main__":
    print("Note: This program requires root privileges to run")
    print("Please run: sudo python3 calibrate_gripper.py")
    calibrate_gripper()