# Computer Organization and Architecture

## Course Overview

Computer Organization and Architecture is a core course that connects theory, engineering, and practical implementation across the computing curriculum. It examines how a computer is organized, including data representation, arithmetic and logic units, control units, memory, and input/output systems. Students study how individual components operate and how they are designed and implemented. The course develops a system-level understanding of hardware–software co-design and the integration of general-purpose and AI computing.

## Core Skills

- Identify hardware–software co-design considerations in computer components and system design.
- Allocate work across general-purpose and AI processors to complete heterogeneous computing tasks on representative hardware.
- Model, analyze, and evaluate the performance of CPUs, cache memory, virtual memory, and heterogeneous systems.
- Design ALUs, control units, memory components, and CPUs to meet functional requirements using hardware–software co-design.

## Intended Audience

This material can be used in a computer organization course for computing majors.

## Learning Objective

The course connects CPUs and NPUs with the heterogeneous software stack. Case studies on Huawei Ascend instruction sets and task scheduling help students understand how hardware and software work together across general-purpose and AI computing workloads.

## Lab Environments

The course supports an **online lab environment** and an **offline hardware environment**.

### Online Lab Environment (CANNLab)

**Hardware and software requirements**

| Component | Requirement |
| --- | --- |
| Supported hardware | Atlas A2 training and inference products |
| CANN version | 8.5.2 or later |
| Python | 3.11 |

**Online environment configuration**

| Lab environment | Image template / Version | Python kernel | Notes |
| --- | --- | --- | --- |
| CANNLab cloud development environment | `cann_8.5.2_py3.11-A2-arm` | Python 3.11 | Use the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create an environment and run the notebooks. |

> **Running the labs**. Use the notebooks for reading and chapter exercises. Hands-on ATC compilation and ACL or GeSession execution require a server with an Ascend NPU or an Ascend cloud environment. The introductory concepts chapter can run without an NPU.

### Offline Lab Environment (OrangePi AIPro Development Board)

**Hardware configuration**

| Component | Specification |
|------|----------|
| Development board | OrangePi AIPro (8 TOPS) with a Huawei Ascend AI processor (64-bit, four-core CPU and AI accelerator) |
| Storage | 32 MB onboard SPI flash, microSD slot, and an SD card of at least 32 GB |
| Memory | 8 GB or 16 GB LPDDR4X |
| System image | openEuler 22.03 or Ubuntu 22.04 (factory installed) |
| Network connectivity | Ethernet or Wi-Fi with internet access from the board |
| Host PC | x86_64 computer for remote access to the board over SSH |

**Software configuration**

| Software component | Version or description |
|----------|-----------|
| Operating system | Ubuntu 22.04 or openEuler 22.03 on the board |
| CANN Toolkit | Ascend CANN Community Edition 8.0.RC1 or later |
| ATC | Model conversion tool bundled with CANN Toolkit |
| AscendCL (ACL) | CANN runtime API library with Python (pyACL) and C++ interfaces |
| Deep learning frameworks | ONNX Runtime or PyTorch ≥ 1.10 for model export |
| Programming language | Python 3.8 or later |

> **Installing CANN**. See the [CANN Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/600alpha003/softwareinstall/instg/atlasdeploy_03_0001.html) if you need to install it manually.

**Hardware setup**
1. Insert the SD card into the board's card slot. For preparation instructions, see the OrangePi AIPro Ascend user manual.
2. Connect a USB Type-C cable to power the board from a 5 V/4 A adapter or power supply.
3. Connect a monitor using a Mini HDMI-to-HDMI cable, or connect remotely over SSH.
4. Connect a keyboard and mouse. Wired peripherals use USB ports, while Bluetooth peripherals require pairing in the desktop environment.
5. Connect an Ethernet cable or configure Wi-Fi in the graphical interface. A wired network is recommended for reliable downloads.
6. Power on the board and wait for it to boot. Ubuntu Desktop opens the graphical desktop, while openEuler may start at a command prompt. Use the board's IP address to connect over SSH.


## Course Chapters and Labs

### Chapter 1. Introduction to Computer Systems

1.1 Organization and operation of modern computers

1.2 Computer system hierarchy

1.3 Performance evaluation metrics

### Chapter 2. Data Representation

2.1 Fixed-point representation

2.2 Floating-point representation

2.3 Tensor representation

2.4 Error-detecting codes

Lab 2. [Verifying a Heterogeneous CPU and CANN Environment](./02_representation_of_data/02.01_cpu_cann_heterogeneous_environment_verification.ipynb)

Lab 3. [Comparing Single- and Half-Precision Floating-Point Correctness](./02_representation_of_data/02.02_fp16_vs_fp32.ipynb)

Lab 4. [CANN Operator Development](./02_representation_of_data/02.03_cann_operator_develop.ipynb)

### Chapter 3. Arithmetic Methods and Units

3.1 Fixed-point addition and subtraction

3.2 Fixed-point multiplication

3.3 Fixed-point division

3.4 Floating-point arithmetic

3.5 Arithmetic unit organization and AI operator design

Lab 1. [Designing a General-Purpose Arithmetic Logic Unit](./03_computational_methods_and_units/03.01_mips_alu_design.ipynb)

### Chapter 4. Memory Systems

4.1 Introduction to memory

4.2 Main memory

4.3 Cache memory

4.4 Virtual memory

Lab 5. [Register File Design](./04_storage_system/04.01_mips_register_file_design.ipynb)

Lab 6. [Developing an Application with AscendCL (ACL)](./04_storage_system/04.02_ascend_acl_application.ipynb)

### Chapter 5. Instruction Set Architecture

5.1 Instruction formats

5.2 Addressing modes

5.3 Instruction design

Lab 7. [Exploring x86 and CANN Instructions and Verifying Heterogeneous Execution](./05_instruction_set_architecture/05.01_x86_and_cann_heterogeneous_instruction.ipynb)

### Chapter 6. Central Processing Unit

6.1 CPU functions

6.2 Instruction cycles and timing

6.3 Datapath

6.4 Control unit design

6.5 Single-cycle CPU design

6.6 Multi-cycle CPU design

6.7 Datapaths and control for heterogeneous computing

Lab 8. [Single- and Multi-Cycle CPU Design](./06_central_processing_unit/06.01_cpu_design.ipynb)

Lab 9. [Setting Up CANN and Running Offline Model Inference](./06_central_processing_unit/06.02_cann_development_environment_and_inference.ipynb)

Lab 10. [Profiling AI Models with CANN Tools](./06_central_processing_unit/06.03_cann_performance_analysis.ipynb)
