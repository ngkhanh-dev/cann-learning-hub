"""
System Hardware Info - Memory Information
Function: Check system memory usage using free and /proc/meminfo
Target Platform: Orange Pi AIpro (Ascend 310B4)
Usage: python3 code/memory_info.py
"""

import subprocess

print("=" * 60)
print("Memory Info (free -h)")
print("=" * 60)
result = subprocess.run(['free', '-h'], capture_output=True, text=True)
print(result.stdout)

print("=" * 60)
print("/proc/meminfo (First 10 Lines)")
print("=" * 60)
result = subprocess.run(['bash', '-c', 'cat /proc/meminfo | head -10'], capture_output=True, text=True)
print(result.stdout)
