# -*- coding: utf-8 -*-
"""
Question 3 (⭐⭐ Basic): Retrieve total memory and utilization
Solution file
"""
import subprocess

# Method 1: Using the free command
print("=== Memory Information (free -h) ===")
r = subprocess.run("free -h", shell=True, capture_output=True, text=True)
print(r.stdout)

# Method 2: Parsing /proc/meminfo
print("=== /proc/meminfo Parsing ===")
r2 = subprocess.run("cat /proc/meminfo", shell=True, capture_output=True, text=True)
meminfo = {}
for line in r2.stdout.split("\n"):
    parts = line.split(":")
    if len(parts) == 2:
        key = parts[0].strip()
        val = parts[1].strip().split()[0]
        meminfo[key] = int(val)

total = meminfo.get("MemTotal", 0) / 1024  # MB -> GB
free = meminfo.get("MemFree", 0) / 1024
available = meminfo.get("MemAvailable", 0) / 1024
used = total - available
usage_pct = used / total * 100 if total > 0 else 0

print(f"Total Memory : {total:.2f} GB")
print(f"Used         : {used:.2f} GB")
print(f"Available    : {available:.2f} GB")
print(f"Utilization  : {usage_pct:.1f}%")

swap_total = meminfo.get("SwapTotal", 0) / 1024
swap_free = meminfo.get("SwapFree", 0) / 1024
print(f"Total Swap   : {swap_total:.2f} GB")
print(f"Free Swap    : {swap_free:.2f} GB")
