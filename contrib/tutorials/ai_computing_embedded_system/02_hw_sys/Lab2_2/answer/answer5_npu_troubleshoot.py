"""
Review Question 5 Reference Answer: How should you troubleshoot if NPU utilization stays at 0% while the CPU is at full load?

Troubleshooting Steps:
    1. Check whether environment variables are configured properly
       - Run `echo $ASCEND_TOOLKIT_HOME` to verify the path
       - Run `source set_env.sh` to reconfigure

    2. Check whether the model is successfully loaded onto the NPU
       - Verify that `.npu()` is used in the code to transfer the model and data to the NPU
       - Verify that `torch.npu.is_available()` returns True

    3. Check for CPU fallback
       - Certain operators may not be supported on the NPU and automatically fall back to CPU execution
       - Check the logs for fallback warning messages

    4. Use `npu-smi info` to monitor NPU status
       - Observe whether AICore(%) changes
       - Observe whether Memory-Usage shows device memory consumption

    5. Check whether the CANN version matches the chip model
       - Verify that SOC_VERSION is set correctly
"""

import subprocess

print("Review Question 5 Answer: Troubleshooting steps when NPU utilization is 0%")
print()

steps = [
    "1. Check environment variables: echo $ASCEND_TOOLKIT_HOME",
    "2. Check NPU availability: python3 -c \"import torch_npu; print(torch.npu.is_available())\"",
    "3. Check model device: verify .npu() is used to transfer the model and data",
    "4. Monitor NPU status: npu-smi info",
    "5. Verify compatibility between the CANN version and chip model",
]

for step in steps:
    print(f"  {step}")

print()
print("Current NPU status:")
try:
    result = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True, timeout=5)
    print(result.stdout)
except Exception as e:
    print(f"  Unable to retrieve NPU information: {e}")
