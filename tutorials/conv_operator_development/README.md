# Chapter 1: Convolution Operator Development

## Chapter Overview
This chapter explains the core workflow of AscendC convolution operator development, from the mathematical principles of convolution to kernel implementations of forward Conv2D and backward Conv3D Backprop Filter, covering the NPU on-chip memory hierarchy, tiling parameter computation, and the collaboration among im2col (`Load3D`), `Mmad`, and `Fixpipe`.

## Chapter Contents

| Notebook | Content |
|--|--|
| 1.1 Chapter Introduction | Prerequisites, learning objectives, and chapter navigation |
| 1.2 Background and Mathematical Principles of Convolution | Convolution application scenarios, CNN architecture evolution, gradient computation and the chain rule, im2col transformation, and forward/backward convolution principles |
| 1.3 Conv2D V2 Kernel Development | Operator analysis (mathematical formulation, I/O specifications, on-chip memory hierarchy), tiling design, buffer management, im2col + Mmad + Fixpipe pipeline, and Host-side invocation, compilation, and execution |
| 1.4 Conv3D Backprop Filter V2 Kernel Development | Weight gradient operator analysis, `Load2D` (transpose) and `Load3D` (LEFT Fmatrix), backward convolution kernel implementation, and Host-side invocation, compilation, and execution |
- **Note:**
- This tutorial is currently verified only on Ascend 950PR/Ascend 950DT series products. Issues may occur on other products; developers are welcome to submit issues or PRs to co-build and improve it.
## Prerequisites
- AscendC Basics (Ascend C Operator Development Tutorial Series, Chapters 1–2)
- Matrix Operator Development (Ascend C Operator Development Tutorial Series, Chapter 4)
