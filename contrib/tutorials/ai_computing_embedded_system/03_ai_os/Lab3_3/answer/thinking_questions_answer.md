# Lab 3.3. Ascend CANN Fundamentals: Review Question Solutions

> Reference answers for the review questions in Step 9 of `lab3.3_cann_os_driver.ipynb`.

---

## Question 1. Why Deploy Firmware, Driver, and CANN in That Order?

**Reference answer**

The Ascend environment has three layers with bottom-up dependencies:

- **Firmware** provides low-level control of the NPU and may already be flashed on the device.
- **The driver** runs in the operating system kernel and relies on firmware interfaces to discover and manage the NPU.
- **CANN** runs in user space and calls driver interfaces to schedule NPU resources.

Installing CANN before the driver can cause several problems:

1. The CANN installer may fail to find the NPU because the driver has not created device nodes such as `/dev/davinci0`.
2. If installation proceeds anyway, `aclrtSetDevice()` may fail at runtime because the OS cannot submit work to the NPU without the loaded driver.
3. Environment setup may leave driver library paths out of `LD_LIBRARY_PATH`.

Verify firmware, then install or verify the driver, and verify that the OS recognizes the device before setting up CANN.

---

## Question 2. Which CANN Software Layer Do Application Developers Use Most?

**Reference answer**

The application development and programming interface layer, including AscendCL, GE, and ATC, is the most visible to developers.

Typical usage:

| Component | Typical Usage | Reason |
|---|---|---|
| **AscendCL** | ⭐⭐⭐⭐⭐ | Applications call APIs for device management, memory, and model execution directly. |
| **ATC** | ⭐⭐⭐⭐ | Deployment converts ONNX or framework models into offline .om models. |
| **GE** | ⭐⭐ | Framework integrations usually invoke it automatically. |
| **AOL/AOE/TBE** | ⭐⭐ | Built-in operator workflows use them automatically; custom operator development can involve direct use. |
| **Runtime/HCCL** | ⭐⭐ | AscendCL accesses runtime services indirectly, and distributed training can call HCCL directly. |
| **HAL/SVM/HDC** | ⭐ | These low-level modules typically operate behind the application interface. |

The computation and compiler optimization, runtime and execution, and foundation and hardware abstraction layers work together behind the APIs that application developers use.

---

## Question 3. What Do AscendCL and ATC Do?

**Reference answer**

| Aspect | AscendCL | ATC |
|---|---|---|
| **Role** | Runtime API | Compile-time model conversion tool |
| **Function** | Device and memory management, model and operator loading and execution | Compiles and optimizes ONNX or framework models into offline .om models |
| **Stage** | Runtime, during inference or computation | Before deployment, during compilation or conversion |
| **Typical Use** | Load a .om model and run inference | Convert a trained PyTorch or ONNX model to Ascend .om format |
| **Analogy** | CUDA Runtime API | nvcc compiler |

**Typical workflow**

```
Train in PyTorch → export ONNX → compile with ATC → obtain an offline .om model → load and run with AscendCL → read results
```

- **ATC** prepares an offline model for the target Ascend hardware, including graph optimization and operator fusion.
- **AscendCL** loads the model at runtime, manages the NPU and memory, runs inference, and retrieves results.

---

## Question 4. What Is the Role of HAL?

**Reference answer**

The Hardware Abstraction Layer (HAL) presents a common driver interface to higher layers while encapsulating hardware-specific details.

**Responsibilities**

1. **Encapsulate differences** in AI Core architectures, core counts, and instruction sets across processors such as 310B4, 910B3, and 910P3.
2. **Enable code reuse** across models where the application and its operators are supported.
3. **Simplify higher layers**. AscendCL and Runtime can access common interfaces instead of implementing processor details in each application.
4. **Support new hardware** by adapting the HAL implementation without changing every higher-level interface.

**Architecture**

```
AscendCL / Runtime / HCCL  ← Higher layers use a common interface
        ↑
      HAL  ← Encapsulates hardware-specific details
        ↑
   ┌────┴────┬─────────┐
  310B4    910B3     910P3  ← Ascend processor models
```

This abstraction helps port the lab's CANNLab 910B3 code to an Orange Pi 310B4. Build for the correct target, such as `Ascend310B4`, and verify the workload on the board.
