# NPU Practice Exercises Appendix: Detailed Explanations & Key Concepts

> This document is the companion appendix to `04_npu_practice.ipynb`, providing background knowledge, detailed solutions, and in-depth explanations of the key concepts for all four practice exercises.

---

## Table of Contents

- [Hello NPU: Environment Check and First NPU Program](#hello-npu-environment-check-and-first-npu-program)
- [Exercise 1 (Basic): Compute z = x² + y on NPU](#exercise-1-basic-compute-z--x²--y-on-npu)
- [Exercise 2 (Intermediate): CPU vs. NPU Matrix Multiplication Performance Comparison](#exercise-2-intermediate-cpu-vs-npu-matrix-multiplication-performance-comparison)
- [Exercise 3 (Challenge): Batched Matrix Multiplication vs. Looped Single Matrix Multiplication](#exercise-3-challenge-batched-matrix-multiplication-vs-looped-single-matrix-multiplication)
- [Exercise 4 (Challenge): Accelerating Image Gaussian Blur on NPU](#exercise-4-challenge-accelerating-image-gaussian-blur-on-npu)

---

## Hello NPU: Environment Check and First NPU Program

### Background

Before starting the practice exercises, you must verify that the NPU environment is ready. Similar to GPUs, PyTorch manages heterogeneous computing resources through device backends:

- **CPU (Host)**: Runs Python code, creates tensors, and schedules tasks
- **NPU (Device)**: Executes tensor computations with its own dedicated HBM memory

`torch_npu` is the PyTorch adaptation layer for Ascend NPUs. Importing it automatically registers the `npu` device, enabling all standard PyTorch operations to migrate seamlessly to NPU execution.

### Code Walkthrough

```python
import torch
import torch_npu

# ① Check if NPU is available
print(f"NPU available: {torch.npu.is_available()}")
print(f"NPU device: {torch.npu.get_device_name(0)}")

# ② Perform a simple addition on NPU
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])
c = (a.npu() + b.npu()).cpu()  # Transfer to NPU for computation, then transfer back to CPU

print(f"a + b = {c.tolist()}  (Hello, we are running on NPU.)")
```

**Three Key Steps**:

| Step | API | Description |
|:-----|:----|:-----|
| Data transfer Host → Device | `tensor.npu()` | Copies tensor from CPU memory to NPU HBM |
| NPU computation | `a + b` | Automatically dispatches the addition operator to the NPU Vector Unit |
| Result transfer Device → Host | `tensor.cpu()` | Copies the result from NPU HBM back to CPU memory |

### Key Concept: Heterogeneous Computing Model

```
CPU (Host)                          NPU (Device)
┌──────────────┐                   ┌──────────────────┐
│ Python code  │  ──.npu()──→      │ HBM (Device Mem) │
│ Create a, b  │                   │ a_npu, b_npu     │
│              │                   │                  │
│ Wait result  │  ←─.cpu()──       │ Vector Unit: a+b │
│ c = result   │                   │                  │
└──────────────┘                   └──────────────────┘
```

The CPU is responsible for dispatching tasks, transferring data, and collecting results, while the NPU focuses on high-throughput computation. Data transfer between the two is performed via `.npu()` and `.cpu()`.

---

## Exercise 1 (Basic): Compute z = x² + y on NPU

### Background

A **tensor** is the most fundamental data structure in deep learning, characterized by its `shape` and `dtype` (data type). This exercise uses 1D tensors (vectors) of shape `(1000,)`, i.e., vectors with 1000 elements.

**FP32 (single-precision floating-point)** is the most commonly used data type in deep learning, occupying 4 bytes per element. The NPU's Vector Unit is highly optimized for FP32/FP16.

An **element-wise operation** computes each element of a tensor independently without cross-element data dependencies:
- Addition `a + b`: `c[i] = a[i] + b[i]`
- Multiplication `a * b`: `c[i] = a[i] * b[i]`
- Squaring `x * x`: `c[i] = x[i] * x[i]`

These operations are executed on the NPU's **Vector Unit** (rather than the Cube Unit, which is specialized for matrix multiplication).

### Detailed Solution

```python
import torch
import torch_npu

# Step 1: Create x and y (on CPU, FP32, shape (1000,))
x = torch.full((1000,), 2.0, dtype=torch.float32)
y = torch.full((1000,), 3.0, dtype=torch.float32)

# Step 2: Transfer to NPU
x_npu = x.npu()
y_npu = y.npu()

# Step 3: Compute z = x² + y on NPU
z_npu = x_npu * x_npu + y_npu

# Step 4: Transfer back to CPU
z = z_npu.cpu()

# Verification
expected = torch.full((1000,), 7.0)
print(f"First 5 elements of z: {z[:5].tolist()}")
print(f"Device of z: {z_npu.device}")
print(f"Verification: {'✓ Passed' if torch.allclose(z, expected) else '✗ Failed'}")
```

**Expected Output**:
```
First 5 elements of z: [7.0, 7.0, 7.0, 7.0, 7.0]
Device of z: npu:0
Verification: ✓ Passed
```

### Key Concepts Explained

#### 1. `torch.full` vs. `torch.ones` / `torch.zeros`

```python
torch.full((1000,), 2.0)   # Creates a tensor filled with 2.0
torch.ones(1000) * 2.0      # Equivalent, but performs an extra multiplication
```

`torch.full` directly fills the tensor with the specified value and is more efficient.

#### 2. Computation Graph and Operators

The computation graph corresponding to `z = x² + y`:

```
x ──→ Square ──→ ──→ Add ──→ z
                    ↑
y ──────────────────┘
```

It contains two operators:
- **Square** (element-wise squaring): `x * x`, executed on the Vector Unit
- **Add** (element-wise addition): `sq + y`, executed on the Vector Unit

#### 3. Verification with `torch.allclose`

```python
torch.allclose(z, expected)  # Default: atol=1e-8, rtol=1e-5
```

Checks element-wise whether `|z[i] - expected[i]| ≤ atol + rtol × |expected[i]|`. Due to floating-point precision limitations, exact equality (`==`) is rarely used; instead, `allclose` allows a small numerical error tolerance.

---

## Exercise 2 (Intermediate): CPU vs. NPU Matrix Multiplication Performance Comparison

### Background

**Matrix multiplication (MatMul)** is the core operation of deep learning. Fully connected layers, attention mechanisms, and convolutions (after `im2col` transformation) all rely on matrix multiplication under the hood.

For `C = A × B`, where A is `M×K`, B is `K×N`, and C is `M×N`:
- Compute volume: `2×M×N×K` FLOPs (K multiply-adds per output element)
- Data volume: `(M×K + K×N + M×N) × 4` Bytes (FP32)

The **NPU Cube Unit** is purpose-built for matrix multiplication, capable of executing a 16×16 (FP16) or similar-scale matrix multiply tile in a single clock cycle. Large matrix multiplication is where NPUs excel most.

**Asynchronous execution**: NPU computation is asynchronous—calling `torch.matmul` only dispatches the task without waiting for completion. For accurate timing, you must call `torch.npu.synchronize()` to wait until all NPU tasks have finished.

### Detailed Solution

```python
import time
import torch
import torch_npu

sizes = [128, 512, 2048]

print(f"{'Size':>8} | {'CPU Time':>12} | {'NPU Time':>12} | {'Speedup':>8} | {'Match':>8}")
print("-" * 65)

for N in sizes:
    # Step 1: Create two N×N random matrices (on CPU)
    a_cpu = torch.randn(N, N, dtype=torch.float32)
    b_cpu = torch.randn(N, N, dtype=torch.float32)

    # Step 2: Time CPU matrix multiplication
    t0 = time.time()
    c_cpu = torch.matmul(a_cpu, b_cpu)
    t_cpu = time.time() - t0

    # Step 3: Time NPU matrix multiplication
    a_npu = a_cpu.npu()
    b_npu = b_cpu.npu()
    torch.npu.synchronize()  # Ensure data transfer is complete
    t0 = time.time()
    c_npu = torch.matmul(a_npu, b_npu)
    torch.npu.synchronize()  # Wait for computation to finish
    t_npu = time.time() - t0

    # Step 4: Verify numerical consistency
    consistent = torch.allclose(c_cpu, c_npu.cpu(), atol=1e-1)

    # Print results
    speedup = t_cpu / t_npu
    print(f"{N:>8} | {t_cpu*1000:>10.2f}ms | {t_npu*1000:>10.2f}ms | {speedup:>7.1f}x | {'✓' if consistent else '✗':>8}")
```

**Expected Output** (exact values vary by environment):
```
     128 |       0.51ms |       0.23ms |     2.2x |        ✓
     512 |       1.32ms |       0.21ms |     6.3x |        ✓
    2048 |     128.16ms |       0.44ms |   289.8x |        ✓
```

### Key Concepts Explained

#### 1. Why Is the Speedup Low at N=128?

The smaller the matrix, the larger the proportion of overhead spent on data transfer and launch latency. An N=128 matrix is only `128×128×4 = 64KB`, so transferring it to the NPU can take longer than the computation itself.

**Arithmetic Intensity** = FLOPs / Bytes:

**FLOPs Calculation** (matrix multiplication `C = A × B`, A: `N×N`, B: `N×N`, C: `N×N`):
- Each output element `C[i][j]` requires N multiplications and N additions = `2N` FLOPs
- Total of `N×N` output elements
- Total FLOPs = `2N × N × N = 2N³`

**Bytes Calculation** (FP32, 4 bytes per element):
- Read matrix A: `N×N×4` bytes
- Read matrix B: `N×N×4` bytes
- Write matrix C: `N×N×4` bytes
- Total Bytes = `3 × N² × 4`

**Arithmetic Intensity** = `2N³ / (3 × N² × 4)` = `N / 6`

| N | FLOPs (`2N³`) | Bytes (`3N²×4`) | Arithmetic Intensity (`N/6`) | Bottleneck |
|---|-------|-------|---------|------|
| 128 | 4M | 196KB | 21 | Memory-leaning |
| 512 | 268M | 3MB | 85 | Compute-bound |
| 2048 | 17G | 50MB | 341 | Compute-bound |

The higher the arithmetic intensity, the more effectively the NPU's compute advantage is utilized.

#### 2. Why `atol=1e-1` Tolerance Is Needed

CPUs and NPUs use different math libraries (OpenBLAS/MKL on CPU vs. CANN operator libraries on NPU) with different floating-point reduction orders, leading to small numerical differences. An absolute tolerance of `1e-1` is reasonable for random matrix multiplication.

#### 3. First-Execution Compilation Overhead on NPU

The first time an NPU executes a given operator, CANN must compile and generate kernel instructions (JIT compilation), which inflates the first timing measurement. To measure pure compute performance, run a warmup pass first:

```python
# Warmup (excluded from timing)
_ = torch.matmul(a_npu, b_npu)
torch.npu.synchronize()

# Timed run
t0 = time.time()
c_npu = torch.matmul(a_npu, b_npu)
torch.npu.synchronize()
t_npu = time.time() - t0
```

---

## Exercise 3 (Challenge): Batched Matrix Multiplication vs. Looped Single Matrix Multiplication

### Background

**Batched Matrix Multiplication (BMM)** computes B independent matrix multiplications in a single operation:

```
C[i] = A[i] × B[i],  i = 0, 1, ..., B-1
```

Input shapes: `A: (B, M, K)`, `B: (B, K, N)`; output shape: `C: (B, M, N)`.

**Comparison of the Two Approaches**:

| Approach | API | Call Count | NPU Kernel Launches |
|:-----|:----|:---------|:-------------------|
| Batched | `torch.bmm(a, b)` | 1 | 1 |
| Looped | `for i: torch.matmul(a[i], b[i])` | B | B |

Every NPU kernel launch incurs a fixed overhead (task dispatch, scheduling, synchronization), analogous to function-call overhead. When B is large, the cumulative kernel launch overhead in the looped approach causes significant performance degradation.

### Detailed Solution

```python
import torch
import torch_npu
import time

batch_sizes = [8, 32, 128]
M, K, N = 256, 256, 256
reps = 20

print(f"{'B':>6} | {'bmm Time':>12} | {'Loop Time':>12} | {'Speedup':>8} | {'Match':>8}")
print("-" * 65)

for B in batch_sizes:
    # Step 1: Create (B, M, K) and (B, K, N) random matrices and transfer to NPU
    a = torch.randn(B, M, K, dtype=torch.float32).npu()
    b = torch.randn(B, K, N, dtype=torch.float32).npu()

    # Step 2: Warmup
    _ = torch.bmm(a, b)
    _ = torch.stack([torch.matmul(a[i], b[i]) for i in range(B)])
    torch.npu.synchronize()

    # Step 3: Time torch.bmm
    torch.npu.synchronize()
    t0 = time.time()
    for _ in range(reps):
        c_bmm = torch.bmm(a, b)
    torch.npu.synchronize()
    t_bmm = (time.time() - t0) / reps * 1000

    # Step 4: Time looped torch.matmul
    torch.npu.synchronize()
    t0 = time.time()
    for _ in range(reps):
        c_loop = torch.stack([torch.matmul(a[i], b[i]) for i in range(B)])
    torch.npu.synchronize()
    t_loop = (time.time() - t0) / reps * 1000

    # Step 5: Verify numerical consistency
    consistent = torch.allclose(c_bmm, c_loop, atol=1e-1)

    # Step 6: Print results
    speedup = t_loop / t_bmm
    print(f"{B:>6} | {t_bmm:>10.2f}ms | {t_loop:>10.2f}ms | {speedup:>7.1f}x | {'✓' if consistent else '✗':>8}")
```

**Expected Output** (exact values vary by environment):
```
     8 |       0.04ms |       0.55ms |    12.5x |        ✓
     32 |       0.20ms |       1.98ms |    45.3x |        ✓
   128 |       0.07ms |       7.71ms |   107.8x |        ✓
```

### Key Concepts Explained

#### 1. Role of `torch.stack`

```python
c_loop = torch.stack([torch.matmul(a[i], b[i]) for i in range(B)])
```

The list comprehension produces B matrix multiplication results of shape `(M, N)`, and `torch.stack` concatenates them along a new dimension (`dim=0`) into a `(B, M, N)` batched tensor matching the output shape of `torch.bmm`.

```
a[0] @ b[0] → (M, N)     ┐
a[1] @ b[1] → (M, N)     ├─ torch.stack ─→ (B, M, N)
...                      │
a[B-1] @ b[B-1] → (M, N) ┘
```

#### 2. Kernel Launch Overhead

Each call to `torch.matmul` traverses the following pipeline in the CANN software stack:

```
Python call → torch_npu adaptation → CANN operator library → GE Graph Engine → Runtime task dispatch → NPU Kernel launch
```

This path incurs a fixed overhead (~0.05–0.1 ms per call) independent of matrix size. At B=128, the looped approach accumulates 128× this overhead, whereas `bmm` pays it only once.

#### 3. Discussion Question Answers

**Why does the looped approach get slower as B increases?**
- Each loop iteration incurs a kernel launch overhead (~0.05 ms), accumulating to ~6.4 ms at B=128.
- `bmm` launches only 1 kernel with a fixed overhead of ~0.07 ms.

**Under what circumstances is the disadvantage of the looped approach less noticeable?**
- When the matrices themselves are very large (e.g., 4096×4096), where single-MatMul compute time far exceeds kernel launch overhead, making the launch overhead negligible.
- When B is very small (e.g., B=1), where the loop executes only once and behaves identically to `bmm`.

**How can you avoid unnecessary looped operator calls during model development?**
- Replace looped `torch.matmul` with `torch.bmm`.
- Use `torch.vmap` for automatic vectorization.
- Apply operator fusion to merge multiple operators into a single kernel.

---

## Exercise 4 (Challenge): Accelerating Image Gaussian Blur on NPU

### Background

#### Gaussian Blur

Gaussian blur is one of the most fundamental image processing operations in computer vision, used for denoising, smoothing, and preprocessing. It blurs an image by replacing each center pixel's value with a weighted average of its surrounding pixels.

**Mathematical Definition**: 2D Gaussian function

$$G(x, y) = \frac{1}{2\pi\sigma^2} e^{-\frac{x^2 + y^2}{2\sigma^2}}$$

where $\sigma$ controls the degree of blur: a larger $\sigma$ produces a stronger blur.

#### Convolution

The underlying operation of Gaussian blur is **convolution**: sliding a small matrix (convolution kernel / filter) across the image and computing an element-wise multiply-accumulate at each position:

```
output_pixel = Σ (kernel[i,j] × input_pixel[i,j])
```

For a 5×5 convolution kernel, each output pixel requires 25 multiply-accumulate operations (MACs). A 512×512 RGB image has `512×512×3 = 786,432` output pixels, totaling roughly 20 million MACs.

**Convolution is a core acceleration target for the NPU Cube Unit**—the Cube Unit is specifically designed for matrix and convolution workloads.

#### Grouped Convolution (`groups=3`)

An RGB image has 3 color channels. `groups=3` convolves each channel independently without mixing cross-channel information. The kernel shape is `[3, 1, 5, 5]`: 3 groups, 1 input channel per group, 5×5 kernel.

```
R channel → kernel[0] → R output
G channel → kernel[1] → G output
B channel → kernel[2] → B output
```

### Detailed Solution

```python
import torch, torch_npu, torch.nn.functional as F
from PIL import Image
import numpy as np, matplotlib.pyplot as plt, time

# Step 1: Load image and convert to tensor [1, 3, H, W]
img = Image.open('./images/lena.jpg').convert('RGB')
img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
print(f"Image tensor shape: {img_tensor.shape}")

# Display input image
plt.figure(figsize=(6, 5))
plt.imshow(img)
plt.title('Input: Lena (512x512)')
plt.axis('off')
plt.show()

# Step 2: Construct 5×5 Gaussian convolution kernel
size, sigma = 5, 1.0
coords = torch.arange(size, dtype=torch.float32) - size // 2  # [-2, -1, 0, 1, 2]
g1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))            # 1D Gaussian
kernel2d = g1d.unsqueeze(1) * g1d.unsqueeze(0)                 # Outer product for 2D Gaussian
kernel2d = kernel2d / kernel2d.sum()                           # Normalize (weights sum to 1)
weight = kernel2d.unsqueeze(0).unsqueeze(0).repeat(3, 1, 1, 1) # [3, 1, 5, 5]

# Step 3: Time CPU convolution
start = time.time()
blur_cpu = F.conv2d(img_tensor, weight, padding=2, groups=3)
cpu_time = time.time() - start

# Step 4: Time NPU convolution
img_npu = img_tensor.npu()
weight_npu = weight.npu()
torch.npu.synchronize()
start = time.time()
blur_npu = F.conv2d(img_npu, weight_npu, padding=2, groups=3)
torch.npu.synchronize()
npu_time = time.time() - start
result = blur_npu.cpu()

# Step 5: Print elapsed time and speedup
print(f"CPU convolution time: {cpu_time*1000:.2f} ms")
print(f"NPU convolution time: {npu_time*1000:.2f} ms")
print(f"Speedup: {cpu_time/npu_time:.1f}x")

# Step 6: Display output image
blur_img = Image.fromarray((result.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8))
plt.figure(figsize=(6, 5))
plt.imshow(blur_img)
plt.title(f'Gaussian Blur (NPU, {npu_time*1000:.1f} ms)')
plt.axis('off')
plt.show()
```

**Expected Output** (exact values vary by environment):
```
Image tensor shape: torch.Size([1, 3, 512, 512])
CPU convolution time: 6.77 ms
NPU convolution time: 51.35 ms
Speedup: 0.1x
```

### Key Concepts Explained

#### 1. Image-to-Tensor Dimension Transformation

```python
img = Image.open('lena.jpg')          # PIL Image: (H, W, C) = (512, 512, 3)
arr = np.array(img)                   # numpy: (H, W, C)
t = torch.from_numpy(arr)             # tensor: (H, W, C)
t = t.permute(2, 0, 1)                # tensor: (C, H, W) = (3, 512, 512)  ← PyTorch format
t = t.unsqueeze(0)                    # tensor: (1, C, H, W) = (1, 3, 512, 512)  ← add batch dim
t = t.float() / 255.0                 # normalize to [0, 1]
```

PyTorch convolution layers expect inputs in **NCHW** format: `N`=batch, `C`=channels, `H`=height, `W`=width.

#### 2. Constructing the Gaussian Kernel

```python
coords = torch.arange(5) - 2          # [-2, -1, 0, 1, 2]
g1d = torch.exp(-(coords**2) / 2)     # 1D Gaussian: [0.135, 0.607, 1.000, 0.607, 0.135]
kernel2d = g1d.unsqueeze(1) * g1d.unsqueeze(0)  # Outer product → 5×5 2D Gaussian
kernel2d = kernel2d / kernel2d.sum()  # Normalize
```

A 2D Gaussian can be decomposed into the outer product of two 1D Gaussians—a property known as **separable convolution**. The resulting 5×5 kernel is:

```
[[0.003, 0.013, 0.022, 0.013, 0.003],
 [0.013, 0.060, 0.098, 0.060, 0.013],
 [0.022, 0.098, 0.162, 0.098, 0.022],
 [0.013, 0.060, 0.098, 0.060, 0.013],
 [0.003, 0.013, 0.022, 0.013, 0.003]]
```

The center weight is largest (0.162) and decays toward the edges, forming the characteristic bell shape of a Gaussian distribution.

#### 3. Purpose of `padding=2`

The center of a 5×5 kernel is at index 2 (the 3rd position). Without padding, the output dimensions shrink to `512 - 5 + 1 = 508`. Setting `padding=2` adds a 2-pixel border of zeros around the image, preserving the spatial size: `512 + 2×2 - 5 + 1 = 512`.

#### 4. Why Is NPU Slower for a Single Image?

The convolution workload for a single 512×512 image is very small (~20M FLOPs), whereas data transfer requires copying the image and kernel from CPU to NPU (~3MB) and copying the result back (~3MB).

**Arithmetic Intensity Analysis**:

**FLOPs and Bytes for 4096² Matrix Multiplication**:
- FLOPs = `2 × 4096³` ≈ 137G
- Bytes = `3 × 4096² × 4` ≈ 201MB
- Arithmetic Intensity = `137G / 201MB` ≈ **683 FLOPs/byte**

**FLOPs and Bytes for 5×5 Convolution** (per output pixel):
- FLOPs: each output pixel requires `5×5 = 25` multiply-adds = `2 × 25` = 50 FLOPs
- Bytes: read `5×5 = 25` input pixels + write 1 output pixel = `(25 + 1) × 4` = 104 Bytes
- Arithmetic Intensity = `50 / 104` ≈ **0.48 FLOPs/byte**

| | 4096² MatMul | 5×5 Convolution |
|:---|:---:|:---:|
| FLOPs | 2×4096³ ≈ 137G | 2×25 = 50 (per pixel) |
| Bytes | 3×4096²×4 ≈ 201MB | (25+1)×4 = 104 (per pixel) |
| Arithmetic Intensity | ~683 FLOPs/byte | ~0.48 FLOPs/byte |
| Bottleneck | Compute-bound | Memory-bound |
| Speedup | ~300x+ | ~0.1x (single image) |

**Intuitive Analogy**:
- **Matrix Multiplication**: Carry 1 load of bricks, build 683 wall blocks → NPU compute power is fully utilized
- **5×5 Convolution**: Carry 1 load of bricks, build only 0.48 wall blocks → most time is spent on data movement

**With batch processing** (e.g., 32 images), compute scales by 32× while transfer occurs in a single batched copy, boosting speedup to ~30x.

> **In Real CNNs**: Networks like ResNet have 64–256 convolution channels, dramatically increasing arithmetic intensity (from 0.48 to 10–50+), where NPU speedups typically reach **50x–200x**. The 3-channel RGB image in this tutorial is simply a minimal illustrative example.

#### 5. `F.conv2d` Parameters Explained

```python
F.conv2d(input, weight, bias=None, stride=1, padding=0, groups=3)
```

| Parameter | Value in Exercise | Meaning |
|:-----|:-------|:-----|
| `input` | `(1, 3, 512, 512)` | Input tensor in NCHW format |
| `weight` | `(3, 1, 5, 5)` | Convolution kernel: `(out_channels, in_channels/groups, kH, kW)` |
| `padding` | `2` | Zero-padding border width on all sides to preserve output size |
| `groups` | `3` | Grouped convolution; each of the 3 channels is convolved independently |

---

## Summary: Progression Across the Four Exercises

```
Exercise 1: Tensor → .npu() → Element-wise ops → .cpu() verification
             ↓
Exercise 2: Matrix multiplication → CPU vs. NPU benchmark → Async synchronization
             ↓
Exercise 3: Batched ops → bmm vs. loop → Kernel launch overhead
             ↓
Exercise 4: Convolution → Image processing → Arithmetic intensity analysis
```

**Key Takeaways**:
1. **`.npu()` / `.cpu()`** are the fundamental operations of heterogeneous computing—data transfer.
2. **`synchronize`** is essential for asynchronous NPU timing—waiting for computation to complete.
3. **Arithmetic intensity** determines the upper bound on speedup—compute-bound workloads benefit greatly, while memory-bound workloads benefit less.
4. **Batched operations** outperform looped calls—reducing kernel launch overhead.
5. The **Cube Unit** excels at matrix multiplication and convolution, while the **Vector Unit** excels at element-wise operations.
