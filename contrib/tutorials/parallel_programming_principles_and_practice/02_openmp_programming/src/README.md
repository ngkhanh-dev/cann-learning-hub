# Source Code

This directory contains the CPU and OpenMP subset of the original `Ascend-SpMV` project, selected for this course. The migration copied the selected files from the original project. Git metadata, build outputs, matrix caches, generated logs, and the simulated NPU backend are omitted.

For controlled experiments, the course copy includes these host-side changes:

- Remove the simulated NPU backend references from shared headers and build targets.
- Rename `CpuOpenMp16Backend` to `CpuOpenMpBackend`.
- Select the Kunpeng BiSheng host compiler `clang++` explicitly in the build script.
- Expose the thread count and scheduling policy via `OMP_NUM_THREADS` and `OMP_SCHEDULE`. Both default to the original settings of 16 threads and static scheduling.

The CSR data structures and SpMV calculations follow the original implementation. Run the lab to generate measurements for your environment. Generated benchmark files are excluded from the repository.
