"""
Python Version Information
Function: Retrieve the Python interpreter version and path to verify the active Python environment
Target Platform: Orange Pi AIpro (Ascend 310B4)
Usage: python3 code/python_info.py
"""

import sys
import platform

print("=" * 60)
print("Python Environment Info")
print("=" * 60)
print(f"  Python Version   : {sys.version}")
print(f"  Python Path      : {sys.executable}")
print(f"  Platform ID      : {sys.platform}")
print(f"  Machine Arch     : {platform.machine()}")
print(f"  Processor        : {platform.processor()}")
print(f"  Operating System : {platform.platform()}")
print(f"  Byte Order       : {sys.byteorder}")
