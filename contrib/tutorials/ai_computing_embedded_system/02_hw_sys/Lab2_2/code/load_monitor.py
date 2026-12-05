"""
System Hardware Info - CPU and NPU Load Monitoring
Function: Monitor CPU utilization and NPU resource usage in real time
Target Platform: Orange Pi AIpro (Ascend 310B4)
Usage: python3 code/load_monitor.py

Monitored Items:
  1. Real-time CPU utilization (top snapshot)
  2. Detailed NPU resource usage (npu-smi info -t usages)
"""

import subprocess

print("=" * 60)
print("CPU Load Monitoring (top snapshot)")
print("=" * 60)
result = subprocess.run(['bash', '-c', 'top -bn1 | head -20'], capture_output=True, text=True)
print(result.stdout)

# NPU load monitoring
print("=" * 60)
print("NPU Load Monitoring (npu-smi info -t usages)")
print("=" * 60)

result = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True)
card_ids = set()
for line in result.stdout.split("\n"):
    parts = line.split()
    if len(parts) >= 2 and parts[0].isdigit():
        card_ids.add(int(parts[0]))

if card_ids:
    for cid in sorted(card_ids):
        print(f"--- NPU Card {cid} Resource Usage Details ---")
        r = subprocess.run(['npu-smi', 'info', '-t', 'usages', '-i', str(cid)],
                           capture_output=True, text=True, timeout=10)
        if r.stdout.strip():
            print(r.stdout)
        if r.stderr.strip():
            print(f"(Detailed info unavailable: {r.stderr.strip()})")
else:
    print("No NPU device detected")
