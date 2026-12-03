# 2.5 Static Tensor Exercise Reference Solution

See [sub_static.asc](./sub_static.asc) for the complete implementation. This source file uses the same single-buffer tiling and explicit synchronization as the in-class Add example, replacing the compute instruction with `AscendC::Sub` and computing the Host-side Golden reference via `x - y`.

Three LocalTensors are linearly allocated through a single UB `LocalMemAllocator`, without using TPipe, TQue, or TBuf.

You can compile and run it directly from this chapter directory (source the CANN environment first; adjust the device ID as appropriate):

```bash
cmake -S src/02.04 -B build/02.04_answer -DKERNEL_SOURCE="$PWD/answer/02.04/sub_static.asc"
cmake --build build/02.04_answer -j2
./build/02.04_answer/demo 0
```

The test case is fixed to 8 cores and 8 tiles per core, totaling 16,384 float elements. Expected output:

```text
[PASS] Sub blocks=8 tiles/core=8 elements=16384 max_error=0
```

`sub_static.asc` contains both the Device and Host code, and the CMake configuration is sourced from `src/02.04`.
