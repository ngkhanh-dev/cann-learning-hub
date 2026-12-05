"""
System Hardware Info - NPU (Ascend AI Processor) Information
Function: Use npu-smi to inspect NPU model, status, utilization, device memory, etc.
Target Platform: Orange Pi AIpro (Ascend 310B4)
Usage: python3 code/npu_info.py

Common Commands:
  npu-smi info            - NPU overview
  npu-smi info -l         - NPU device list / topology info
  npu-smi info -t board   - Detailed board info
  npu-smi info -t usages  - Resource usage
"""

import subprocess

print("=" * 60)
print("[1] NPU Overview (npu-smi info)")
print("=" * 60)
result = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True, timeout=10)
print(result.stdout)

print("=" * 60)
print("[2] NPU Device List (npu-smi info -l)")
print("=" * 60)
result = subprocess.run(['npu-smi', 'info', '-l'], capture_output=True, text=True, timeout=10)
print(result.stdout)

# Automatically parse Card IDs to retrieve detailed board info and resource usage
result = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True)
card_ids = set()
for line in result.stdout.split("\n"):
    parts = line.split()
    if len(parts) >= 2 and parts[0].isdigit():
        card_ids.add(int(parts[0]))

for cid in sorted(card_ids):
    print("=" * 60)
    print(f"[3] Card ID {cid} Board Info (npu-smi info -t board -i {cid})")
    print("=" * 60)
    r = subprocess.run(['npu-smi', 'info', '-t', 'board', '-i', str(cid)],
                       capture_output=True, text=True, timeout=10)
    if r.stdout.strip():
        print(r.stdout)
    if r.stderr.strip():
        print(f"(board info unavailable: {r.stderr.strip()})")

    print("=" * 60)
    print(f"[4] Card ID {cid} Resource Usage (npu-smi info -t usages -i {cid})")
    print("=" * 60)
    r2 = subprocess.run(['npu-smi', 'info', '-t', 'usages', '-i', str(cid)],
                        capture_output=True, text=True, timeout=10)
    if r2.stdout.strip():
        print(r2.stdout)
    if r2.stderr.strip():
        print(f"(usages info unavailable: {r2.stderr.strip()})")
