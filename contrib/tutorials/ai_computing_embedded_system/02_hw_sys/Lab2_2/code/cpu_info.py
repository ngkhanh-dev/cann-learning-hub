"""
System Hardware Information - CPU Information
Function: Retrieve detailed CPU information such as architecture, core count, and clock frequency
Supported Platform: Orange Pi AIpro (Ascend 310B4)
Usage: python3 code/cpu_info.py

Includes three retrieval methods:
  1. lscpu command - formatted CPU information output
  2. os.cpu_count() / multiprocessing.cpu_count() / nproc - retrieve core count
  3. /proc/cpuinfo - raw detailed CPU information
"""

import os
import subprocess
import multiprocessing

print("=" * 60)
print("CPU Information (lscpu)")
print("=" * 60)
result = subprocess.run(['lscpu'], capture_output=True, text=True)
print(result.stdout)

print("=" * 60)
print("Comparison of CPU Core Count Retrieval Methods")
print("=" * 60)
print(f"  os.cpu_count()              = {os.cpu_count()}")
print(f"  multiprocessing.cpu_count() = {multiprocessing.cpu_count()}")
result = subprocess.run(['nproc'], capture_output=True, text=True)
print(f"  nproc                       = {result.stdout.strip()}")
result = subprocess.run(['bash', '-c', 'grep -c processor /proc/cpuinfo'], capture_output=True, text=True)
print(f"  /proc/cpuinfo core count    = {result.stdout.strip()}")

print()
print("=" * 60)
print("/proc/cpuinfo (first 30 lines)")
print("=" * 60)
result = subprocess.run(['bash', '-c', 'cat /proc/cpuinfo | head -30'], capture_output=True, text=True)
print(result.stdout)
