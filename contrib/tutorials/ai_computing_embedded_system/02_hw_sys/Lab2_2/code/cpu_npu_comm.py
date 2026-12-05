"""
CPU-NPU Communication
Function: Demonstrate basic tensor data transfer operations between CPU and NPU
Supported Platform: Orange Pi AIpro (Ascend 310B4)
Usage: python3 code/cpu_npu_comm.py

Dependencies: torch, torch_npu
If not installed, run:
    pip install torch
    pip install torch_npu

Workflow: Create tensor on CPU -> Transfer to NPU -> Transfer back to CPU
"""

import ctypes
import ctypes.util
import os

# Preload libgomp to avoid the "cannot allocate memory in static TLS block" error
try:
    _gomp = ctypes.util.find_library('gomp')
    if _gomp:
        ctypes.CDLL(_gomp, mode=ctypes.RTLD_GLOBAL)
    else:
        for _p in ['/usr/lib/aarch64-linux-gnu/libgomp.so.1',
                    '/lib64/libgomp.so.1',
                    '/usr/lib64/libgomp.so.1']:
            if os.path.exists(_p):
                ctypes.CDLL(_p, mode=ctypes.RTLD_GLOBAL)
                break
except Exception:
    pass

import torch
import torch_npu

print(f"NPU available: {torch.npu.is_available()}")
print()

# Step 1: Create a tensor on the CPU
x = torch.tensor([1.0, 2.0, 3.0])
print(f"Step 1 - Tensor on CPU: {x}")
print(f"         Device: {x.device}")
print()

# Step 2: Transfer data from CPU to NPU
x_npu = x.npu()
print(f"Step 2 - Transferred to NPU: {x_npu}")
print(f"         Device: {x_npu.device}")
print()

# Step 3: Transfer data from NPU back to CPU
x_back = x_npu.cpu()
print(f"Step 3 - Transferred back to CPU: {x_back}")
print(f"         Device: {x_back.device}")
print()

print("Summary: Data successfully completed a round trip from CPU -> NPU -> CPU!")
