"""
Operating System Information
Function: Retrieve OS distribution, kernel version, uptime, and related system info
Target Platform: Orange Pi AIpro (Ascend 310B4)
Usage: python3 code/os_info.py

Retrieved Items:
  1. /etc/os-release - OS distribution info
  2. uname -a       - Kernel version, hostname, architecture
  3. /proc/version  - Kernel build info
  4. uptime         - System uptime and load average
  5. who -b         - System boot time
"""

import subprocess

print("=" * 60)
print("Operating System Info")
print("=" * 60)

print("\n--- /etc/os-release ---")
result = subprocess.run(['cat', '/etc/os-release'], capture_output=True, text=True)
print(result.stdout)

print("--- uname -a ---")
result = subprocess.run(['uname', '-a'], capture_output=True, text=True)
print(result.stdout)

print("--- Kernel Version (/proc/version) ---")
result = subprocess.run(['cat', '/proc/version'], capture_output=True, text=True)
print(result.stdout)

print("--- System Uptime and Load Average (uptime) ---")
result = subprocess.run(['uptime'], capture_output=True, text=True)
print(result.stdout)

print("--- System Boot Time (who -b) ---")
result = subprocess.run(['who', '-b'], capture_output=True, text=True)
print(result.stdout)
