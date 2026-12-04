[![NearLink Short-Range Communication System Simulation](./images/readmeimage.png)](https://e.huawei.com/cn/talent/learning/#/zone?customizedZoneId=RP3jalJZGJ3jm-T0hbGiDqzQ8iE)

# Nearlink SDR Simulation Course

A course on simulating NearLink communication links under the TXS-10002-2025 SparkLink SLE standard.

## Course Overview

Six chapters introduce the NearLink SLE protocol stack. They start with physical-layer GFSK modulation and demodulation, then cover polar channel coding, MAC frame structures, and link reliability mechanisms including HARQ, AMC, and QoS. The final lab uses SleNode to simulate secure end-to-end communication between two nodes. The course supports CPUs, 910B3 NPUs, and 950 NPUs and was verified in the GitCode online notebook environment.

## Prerequisites

Before starting, review:
- Basic Python syntax, including functions, loops, conditionals, and object-oriented programming.
- Complex arithmetic, Euler's formula, Fourier transforms, probability and statistics, and decibels.
- Sampling and sample rates, modulation and demodulation, baseband signals, and carriers.
- The Nyquist sampling theorem, basic filtering, bit error rate (BER), and signal-to-noise ratio (SNR).

## Learning Objectives

- Implement a complete GFSK modulation and demodulation chain between bits and I/Q samples.
- Explain channel polarization and successive cancellation (SC) decoding in polar codes. Measure coding gain and analyze the effects of code rate and block length.
- Identify the three NearLink SLE MAC frame types and their uses. Perform frame-level end-to-end simulations and analyze frame error rate (FER) and throughput.
- Explain HARQ retransmission, AMC-based selection of modulation and coding schemes (MCS), and QoS backpressure.
- Apply frequency-hopping diversity, access and link establishment, and adaptive power control. Assess their benefits under fading.
- Build an end-to-end G/T two-node system that establishes a link, exchanges data, secures communication using ECDH and AES, and adapts its MCS.
- Simulate the full NearLink link from physical-layer waveforms and channel coding to MAC frame exchange and system integration.

## Hardware and Software Requirements

| Component | Requirement |
| --- | --- |
| Supported hardware | CPU, 910B3 NPU, or 950 NPU |
| Python | 3.14 or later |
| Dependencies | NumPy, Matplotlib, SciPy, and supporting packages |

## Online Lab Environment

The course supports the following online environment:

| Lab environment | Image template / Version | Python kernel | Notes |
| --- | --- | --- | --- |
| cann-learning-hub online notebooks | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.15 | Use the online links in the notebook tables to open and run each lab. |

## Recommended Learning Sequence

Complete Labs 01–02 on GFSK modulation and polar coding. Focus on modulation and channel-coding fundamentals and the simulation interfaces.
Use Labs 03–04 to study MAC frames and link reliability with HARQ, AMC, and QoS. Connect these to the physical-layer results from the first two chapters using consistent simulation parameters.
Use Lab 05 to study frequency hopping, access, and adaptive power control, and measure each feature's contribution against the baseline link.
Complete the two-node end-to-end simulation in Lab 06. Use FER measurements, secure communication, and adaptive MCS to validate the full link.
Within each chapter, complete the introduction, theory, experiment, and chapter test in that order. Pass the chapter test before moving on.

## NearLink Link Simulation (Beginner)

### Chapter 1. GFSK Modulation, Demodulation, and BER Analysis

| Notebook | Link | Status |
| --- | --- | --- |
| 1.1 Chapter Introduction | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/01_gfsk_basics/01.01_chapter_intro.ipynb) | ✅ Published |
| 1.2 End-to-End GFSK Modulation and Demodulation | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/01_gfsk_basics/01.02_gfsk.ipynb) | ✅ Published |
| 1.3 BER Parameter Sweeps and Analysis | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/01_gfsk_basics/01.03_param_sweep.ipynb) | ✅ Published |
| 1.4 Chapter Exercise | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/01_gfsk_basics/01.04_chapter_test.ipynb) | ✅ Published |

## NearLink Link Simulation (Intermediate)

### Chapter 2. Polar Coding and Performance Comparison

| Notebook | Link | Status |
| --- | --- | --- |
| 2.1 Chapter Introduction | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/02_polar_coding/02.01_chapter_intro.ipynb) | ✅ Published |
| 2.2 Channel Coding and Polar Code Fundamentals | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/02_polar_coding/02.02_polar_theory.ipynb) | ✅ Published |
| 2.3 BER Sweep for Uncoded BPSK | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/02_polar_coding/02.03_uncoded_bpsk.ipynb) | ✅ Published |
| 2.4 Polar Coding Performance Comparison and Analysis | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/02_polar_coding/02.04_polar_compare.ipynb) | ✅ Published |
| 2.5 Chapter Exercise | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/02_polar_coding/02.05_chapter_test.ipynb) | ✅ Published |

### Chapter 3. Transmission of MAC Frame Types

| Notebook | Link | Status |
| --- | --- | --- |
| 3.1 Chapter Introduction | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/03_mac_frames/03.01_chapter_intro.ipynb) | ✅ Published |
| 3.2 MAC Frame Structure and Frame Selection | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/03_mac_frames/03.02_mac_theory.ipynb) | ✅ Published |
| 3.3 Transmitting Different MAC Frame Types | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/03_mac_frames/03.03_frame.ipynb) | ✅ Published |
| 3.4 MAC Frame Error Rate Sweeps and Throughput Analysis | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/03_mac_frames/03.04_fer_scan.ipynb) | ✅ Published |
| 3.5 Chapter Exercise | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/03_mac_frames/03.05_chapter_test.ipynb) | ✅ Published |

## NearLink Link Simulation (Advanced)

### Chapter 4. HARQ Retransmission, AMC, and Flow Control

| Notebook | Link | Status |
| --- | --- | --- |
| 4.1 Chapter Introduction | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/04_link_reliability/04.01_chapter_intro.ipynb) | ✅ Published |
| 4.2 HARQ, AMC, and Flow Control Fundamentals | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/04_link_reliability/04.02_reliability_theory.ipynb) | ✅ Published |
| 4.3 HARQ Retransmission Simulation | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/04_link_reliability/04.03_harq.ipynb) | ✅ Published |
| 4.4 AMC Tracking and QoS Flow Control | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/04_link_reliability/04.04_amc_and_qos_flow.ipynb) | ✅ Published |
| 4.5 Chapter Exercise | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/04_link_reliability/04.05_chapter_test.ipynb) | ✅ Published |

### Chapter 5. Frequency Hopping, Channel Access, and Power Control

| Notebook | Link | Status |
| --- | --- | --- |
| 5.1 Chapter Introduction | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/05_advanced_features/05.01_chapter_intro.ipynb) | ✅ Published |
| 5.2 Frequency Hopping, Access, and Adaptive Power Control Fundamentals | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/05_advanced_features/05.02_advanced_theory.ipynb) | ✅ Published |
| 5.3 Frequency-Hopping Diversity Simulation | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/05_advanced_features/05.03_hopping.ipynb) | ✅ Published |
| 5.4 Access and Link Establishment Simulation | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/05_advanced_features/05.04_access.ipynb) | ✅ Published |
| 5.5 Adaptive Power Control Simulation | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/05_advanced_features/05.05_power_adapt.ipynb) | ✅ Published |
| 5.6 Chapter Exercise | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/05_advanced_features/05.06_chapter_test.ipynb) | ✅ Published |

### Chapter 6. End-to-End Two-Node Communication with SleNode

| Notebook | Link | Status |
| --- | --- | --- |
| 6.1 Chapter Introduction | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/06_dual_node/06.01_chapter_intro.ipynb) | ✅ Published |
| 6.2 Baseline Two-Node FER and BER Sweeps | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/06_dual_node/06.02_dual_node_fer.ipynb) | ✅ Published |
| 6.3 Secure Communication Simulation | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/06_dual_node/06.03_secure_link.ipynb) | ✅ Published |
| 6.4 Adaptive MCS Tracking | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/06_dual_node/06.04_mcs_adapt.ipynb) | ✅ Published |
| 6.5 Chapter Exercise | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/nearlink_sdr_sim&scanFilePath=contrib/tutorials/nearlink_sdr_sim/06_dual_node/06.05_chapter_test.ipynb) | ✅ Published |
