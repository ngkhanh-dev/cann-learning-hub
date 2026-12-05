# -*- coding: utf-8 -*-
"""
Question 2 (⭐ Beginner): Retrieve and print NPU model and health status
Solution file
"""
import subprocess

r = subprocess.run("npu-smi info", shell=True, capture_output=True, text=True)
print("=== NPU Information ===")
print(r.stdout)
