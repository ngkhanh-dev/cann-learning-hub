[![alt text](./images/image2.png)](https://e.huawei.com/cn/talent/learning/#/zone?customizedZoneId=n3CkUWeurIQ9mwSHKkeOo9abFL8)
---
## Lab Overview

This directory contains 12 Jupyter lab manuals on five key Qwen2.5 operators: RMSNorm, RoPE, SwiGLU, GEMM, and grouped-query attention (GQA). The labs start with baseline operator implementations, then cover data movement, Unified Buffer (UB) tiling, vectorization, and pipeline optimization. The final labs integrate all five operators into Qwen2.5 and evaluate correctness and performance.

## Lab Contents

### Stage 1. Baseline Operators

1. **Baseline RMSNorm**. Implement root mean square normalization and learn the I/O specification, work partitioning, kernel implementation, PyTorch registration, and validation against a reference.
2. **Baseline RoPE**. Implement rotary positional embeddings and study `rotate_half`, tiling, model component replacement, and device-side timing.
3. **Baseline SwiGLU**. Implement scalar FP32 SwiGLU and call the Ascend C kernel from PyTorch.
4. **Baseline GEMM**. Implement matrix multiplication with three nested loops and verify matrix indexing, work partitioning, and the registration interface.
5. **Baseline GQA**. Implement grouped-query attention and study the Q/K/V layouts, causal masking, and numerically stable softmax.

### Stage 2. Optimized Operators

6. **Optimized RMSNorm**. Reduce global memory access overhead through tiled data transfers, on-chip buffering, and vector operations.
7. **Optimized RoPE**. Profile the operator to locate bottlenecks, then apply dynamic tiling, UB tiling, and vectorization.
8. **Optimized SwiGLU**. Transfer input tiles into UB and use vector APIs for activation and elementwise operations.
9. **Optimized GEMM**. Tile the M, N, and K dimensions, adjust matrix layouts, and implement vector multiplication and reduction.
10. **Optimized GQA**. Use `TPipe`, `TQue`, and `TBuf` to manage UB and optimize QK dot products, softmax, and accumulation over V.

### Stage 3. Model Integration

11. **Integrate all five baseline operators**. Load the five shared libraries, replace the corresponding Qwen2.5 modules, and compare the results against the original model output.
12. **Integrate all five optimized operators**. Evaluate correctness, the number of replacements, and end-to-end performance.

## Prerequisites

You should be familiar with:

- C and C++ programming, pointers, memory layout, and shared libraries.
- Python, PyTorch tensor operations, and custom operator calls.
- The Linux command line, shell scripting, CMake, and basic build debugging.
- Transformer architecture and the computations behind normalization, positional encoding, activation functions, matrix multiplication, and attention.
- Ascend C concepts including host and device execution, AI Core, GM, UB, tiling, kernel launches, and multicore work partitioning.
- Performance measurement fundamentals including warm-up, repeated timing, throughput, latency, and independent correctness and performance checks.

## Environment Requirements

The manuals use the following environment:

| Component | Recommended configuration |
| -------- | ----------------------------------------------------------- |
| Hardware | Ascend 910B4 NPU |
| Toolchain | CANN 8.5.x. The API descriptions primarily use 8.5.0. |
| Programming environment | Ascend C, C/C++, and Python |
| Framework | PyTorch and the corresponding NPU integration |
| Build tools | CMake, GCC/G++, and the CANN compiler toolchain |
| Model | Qwen2.5-0.5B for model component replacement and validation |

Confirm the CANN installation path on your server:

```bash
export ASCEND_HOME_PATH=/path/to/Ascend/cann
source ./scripts/setup_cannlab_env.sh
```

Use matching major and minor versions of `torch` and `torch_npu` and follow the official compatibility matrix for your CANN version. For the four GEMM and SwiGLU extensions that directly include `NPUStream.h`, use the ACL headers bundled with `torch_npu` and launch kernels on the current PyTorch NPU stream. Creating a private ACL stream to work around header conflicts can introduce cross-stream races between the kernel and upstream asynchronous operations such as `.contiguous()`.

After entering the directory for a lab project, check the environment and build it as follows:

```bash
cd "$QWEN_OPS_CODE_ROOT/09_gemm_optimized/src/GemmOptimizedExperiment"

bash scripts/check_env.sh
bash scripts/build.sh

export LD_LIBRARY_PATH="$PWD/out/lib:${LD_LIBRARY_PATH}"
```

After building, run the single-operator correctness test:

```bash
python3 tests/test_torch_op.py
```

See the corresponding lab manual for the exact parameters, script names, and model paths.

## Verified Online Lab Environment

The tutorial was verified in the following online environment:

| Lab environment | Image template / Version | Python kernel | Notes |
| --- | --- | --- | --- |
| CANNLab cloud development environment | `cann_8.5.2-py3.11-A2-arm` | Python 3.11.4 | `1*NPU 910B3`, PyTorch 2.7.1, and torch_npu 2.7.1.post4. Follow the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create the environment and run the notebooks. |

The tables below link to the notebooks in this repository. The maintainers will configure the GitCode online lab links when the course is released.

## Recommended Lab Sequence

1. Complete Labs 1–5 to implement the baseline operators. Verify the mathematical semantics, interfaces, and test workflow.
2. In Labs 6–10, use each baseline as a reference. Profile before optimizing and use the same test protocol for both versions.
3. Complete Labs 11–12 to practice loading shared libraries, replacing model modules, adapting tensors at interfaces, and conducting end-to-end validation.

Study each baseline alongside its optimized counterpart, such as Labs 1 and 6 or Labs 2 and 7.

## Lab Manuals

| Lab | Notebook |
| :--- | :--- |
| Lab 1. Baseline RMSNorm | [Open the lab](./01_rmsnorm_baseline/01.01_rmsnorm_baseline.ipynb) |
| Lab 2. Baseline RoPE | [Open the lab](./02_rope_baseline/02.01_rope_baseline.ipynb) |
| Lab 3. Baseline SwiGLU | [Open the lab](./03_swiglu_baseline/03.01_swiglu_baseline.ipynb) |
| Lab 4. Baseline GEMM | [Open the lab](./04_gemm_baseline/04.01_gemm_baseline.ipynb) |
| Lab 5. Baseline GQA | [Open the lab](./05_gqa_attention_baseline/05.01_gqa_attention_baseline.ipynb) |
| Lab 6. Optimized RMSNorm | [Open the lab](./06_rmsnorm_optimized/06.01_rmsnorm_optimized.ipynb) |
| Lab 7. Optimized RoPE | [Open the lab](./07_rope_optimized/07.01_rope_optimized.ipynb) |
| Lab 8. Optimized SwiGLU | [Open the lab](./08_swiglu_optimized/08.01_swiglu_optimized.ipynb) |
| Lab 9. Optimized GEMM | [Open the lab](./09_gemm_optimized/09.01_gemm_optimized.ipynb) |
| Lab 10. Optimized GQA | [Open the lab](./10_gqa_attention_optimized/10.01_gqa_attention_optimized.ipynb) |
| Lab 11. Integration of the Five Baseline Operators | [Open the lab](./11_baseline_ops_integration/11.01_five_baseline_ops_integration.ipynb) |
| Lab 12. Integration of the Five Optimized Operators | [Open the lab](./12_optimized_ops_integration/12.01_five_optimized_ops_integration.ipynb) |

## Model Installation
- The download cells in Labs 11 and 12 share `Models/Qwen2.5-0.5B`, which they create under the course root at runtime. You can also download the model with `modelscope download --model Qwen/Qwen2.5-0.5B --local_dir ./Models/Qwen2.5-0.5B`, or set `QWEN_OPS_MODEL_PATH` to an existing model.
![alt text](./images/image.png)
- Place the downloaded model in `cann-learning-hub/contrib/tutorials/qwen_ops/Models/Qwen2.5-0.5B`.
![alt text](./images/image-1.png)

## Validation Guidelines

- Validate correctness against a PyTorch, NumPy, or independent C++ reference implementation.
- Warm up before benchmarking, repeat the measurements, and prefer ACL events for device-side kernel timing.
- Use the same input shapes, data types, core counts, warm-up counts, and repetition counts when comparing baseline and optimized operators.
- Baseline and optimized implementations may register identical or similar `torch.library` namespaces. Run them in separate Python processes to avoid duplicate registration or loading a stale shared library.
- Rebuild after making code changes and confirm that `LD_LIBRARY_PATH` points to the current lab's `out/lib`.
- For model-level validation, record the maximum and mean error, the `allclose` result, and the actual number of replaced modules.
- Pass the single-operator tests before integrating operators into the model. When errors occur, investigate operators in the following order: GEMM, RMSNorm, SwiGLU, RoPE, and GQA.

## Directory Map

- `01`–`05`: Baseline labs for the five operators.
- `06`–`10`: Optimization labs for the five operators.
- `11`: Integration of the five baseline operators.
- `12`: Integration of the five optimized operators.

Each lab notebook (`.ipynb`) contains implementation steps, code snippets, test parameters, and acceptance criteria. The supporting project is in the lab's `src/` directory. Course-wide setup, build, and validation scripts are in `scripts/`.

## Integrating All Five Operators

Labs 11 and 12 run the original Qwen forward pass, then load the five shared libraries and replace the corresponding Linear, RMSNorm, SwiGLU, RoPE, and GQA computations. Record the maximum and mean error, the `allclose` result, and the number of modules replaced. This end-to-end measurement includes the model forward pass and copies between the NPU and CPU.

```bash
source ./scripts/setup_cannlab_env.sh
python3 11_baseline_ops_integration/src/Qwen2.5BaselineIntegrationExperiment/qwen2_5_five_ops_benchmark.py \
  --model "$QWEN_OPS_MODEL_PATH" --repeat 1
python3 12_optimized_ops_integration/src/Qwen2.5OptimizedIntegrationExperiment/qwen2_5_five_ops_benchmark.py \
  --model "$QWEN_OPS_MODEL_PATH" --repeat 1
```
