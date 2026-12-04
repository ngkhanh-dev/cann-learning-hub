# Chapter 3. Operating Systems for Intelligent Devices

This chapter covers embedded operating systems, the full Ascend software stack, and driver and application development. Use PyTorch and torch_npu to run a heterogeneous computing workload on Ascend.

## Lectures

| Lecture | Overview | Link |
| --- | --- | --- |
| Lecture 3. Operating Systems for Intelligent Devices | Embedded operating systems, the four-layer Ascend software architecture, the dual-track OS strategy, Linux boot and kernel customization, three driver development approaches, wiringOP interfaces, NPU-SMI, system builds, application development, Git, and heterogeneous computing with PyTorch and torch_npu. | [Open](./Lecture3/Lecture3_what_is_embedded_os.ipynb) |

### Lecture Outline

- 1. Embedded operating systems
- 2. The layered Ascend software stack
- 3. Exploring the Ascend software environment with code
- 4. Ascend's dual-track operating system strategy
- 5. Embedded Linux boot process
- 6. The customized Ascend Linux kernel
- 7. Comparing three approaches to Linux driver development
- 8. Programming Ascend board interfaces with wiringOP
- 9. The Ascend NPU-SMI management tool
- 10. Building a Linux system
- 11. Application development from Hello World to remote development
- 12. Version control with Git
- 13. Heterogeneous computing with PyTorch and torch_npu

## Labs

| Lab | Overview | Environment | Link |
| --- | --- | --- | --- |
| Lab 3.1 Simulating Coordinated GPIO Driver and CANN Runtime Control | Control GPIO peripherals with libgpiod and use the CANN Runtime API for AI computation. Practice scheduling and coordinating hardware resources in simulation. | CANNLab | [Open](./Lab3_1/lab3.1_cann_gpio_control_sim.ipynb) |
| Lab 3.2 Orange Pi GPIO Driver and SPI Loopback Testing | Develop a GPIO driver and test SPI loopback on an Orange Pi AI Pro. | Development board | [Open](./Lab3_2/lab3.2_orange_pi_driver.ipynb) |
| Lab 3.3 CANN Fundamentals | Examine how CANN, the operating system, and drivers interact and study the four-layer CANN stack. Identify the NPU, verify the environment, use ACL, and check the Orange Pi software version. | CANNLab and development board | [Open](./Lab3_3/lab3.3_cann_os_driver.ipynb) |

## Slides

- [Chapter 3. Operating Systems for Intelligent Devices (PDF)](https://www.qmpan.com/f/bwL5F0/Chapter3_Intelligent_Software_Operating_System.pdf)
