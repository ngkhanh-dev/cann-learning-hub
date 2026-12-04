This lab replaces the Ascend C kernel and reuses the baseline (`03_swiglu_baseline`) for ACL host-side validation, allocation, and tiling.
The benchmarks and PyTorch tests use comparable inputs, layouts, and launch parameters across both implementations.
