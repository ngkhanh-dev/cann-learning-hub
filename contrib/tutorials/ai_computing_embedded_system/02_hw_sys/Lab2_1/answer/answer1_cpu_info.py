# -*- coding: utf-8 -*-
"""
Question 1 (⭐ Beginner): Retrieve and print CPU model and core count
Solution file
"""
import os
import platform
import subprocess

# Method 1: Using the Python standard library
print("=== CPU Information ===")
print(f"Architecture : {platform.machine()}")
print(f"Processor    : {platform.processor()}")
print(f"Core Count   : {os.cpu_count()}")

# Method 2: Using lscpu for more detailed information
print()
r = subprocess.run("lscpu", shell=True, capture_output=True, text=True)
for line in r.stdout.split("\n"):
    if any(k in line for k in ["Architecture", "CPU(s):", "Model name", "CPU max MHz"]):
        print(f"  {line}")
