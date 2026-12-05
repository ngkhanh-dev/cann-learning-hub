"""
System Hardware Information - Disk Information
Function: Inspect system disk space and block device information using df and lsblk
Supported Platform: Orange Pi AIpro (Ascend 310B4)
Usage: python3 code/disk_info.py
"""

import subprocess

print("=" * 60)
print("Disk Usage (df -h)")
print("=" * 60)
result = subprocess.run(['df', '-h'], capture_output=True, text=True)
print(result.stdout)

print("=" * 60)
print("Block Device Information (lsblk)")
print("=" * 60)
result = subprocess.run(['lsblk'], capture_output=True, text=True)
print(result.stdout)
