# Sana-Video Inference Optimization

This tutorial runs and profiles `Sana-Video` on an Ascend NPU, then integrates a fused `RMSNorm` operator and measures the end-to-end performance gains.

The tutorial includes:

- Notebooks for environment setup, the baseline run, profiling, and validation of end-to-end optimizations. Run them in a lightweight notebook on GitCode or in a local Jupyter environment.
- Source files with the minimal compatibility changes, an inference entry point, and sample data.

> **Notes**
>
> - This tutorial depends on the upstream `Sana` repository. The notebook checks out the specified commit in the working directory and replaces the files needed for minimal NPU compatibility.
> - The host must have at least 16 GB of memory. For notebooks, use the recommended NPU 910B and CPU 32 GB configuration with the `ubuntu22-cann8.5-py3.11-jupyter-notebook` container image.

## Notebooks

| Notebook | Status |
|--|--|
| [1. Chapter Introduction](./01_chapter_intro.ipynb) | ✅ Published |
| [2. Baseline Run](./02_baseline_run.ipynb) | ✅ Published |
| [3. Profiling](./03_profiling_analysis.ipynb) | ✅ Published |
| [4. Fused RMSNorm Integration and Performance Validation](./04_rmsnorm_fusion_optimization.ipynb) | ✅ Published |
