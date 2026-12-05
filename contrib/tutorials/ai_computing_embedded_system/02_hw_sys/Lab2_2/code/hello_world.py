"""
Hello World Program
Function: Minimal Python program to verify that the environment runs properly
Target Platform: Orange Pi AIpro (Ascend 310B4)
Usage: python3 code/hello_world.py
"""

import sys
import platform

print("Hello World!")
print("Hello Ascend NPU!")
print("Welcome to Orange Pi AIpro!")

print(f"\n--- Environment Info ---")
print(f"Python  : {sys.version.split()[0]}")
print(f"Platform: {platform.machine()}")
print(f"OS      : {platform.platform()}")
