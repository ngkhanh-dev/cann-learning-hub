# 01.02 Environment and Project Exercise Solution

`environment_check.py` uses `shutil.which` to find tools on the current `PATH`. It converts a match to an absolute path and returns `MISSING` when a tool is unavailable.

The reference implementation discovers installation paths at runtime so it works across CANNLab instances and images. Locating an executable confirms its presence. Check the CMake configuration results and `npu-smi info` to verify that ASC loads properly and that the NPU is available.
