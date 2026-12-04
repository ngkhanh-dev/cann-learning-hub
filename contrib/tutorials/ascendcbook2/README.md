[![Ascend C Heterogeneous Parallel Programming (Second Edition)](https://raw.gitcode.com/HIT1920/AscendCBook/blobs/7209d62989a5e2c52f3829c1ac16a81dcc804f74/docs/images/readme/cover.png)](https://gitcode.com/HIT1920/AscendCBook.git)

# AscendCBook2: Ascend C Heterogeneous Parallel Programming (Second Edition)

## Textbook Overview

*Ascend C Heterogeneous Parallel Programming: A Guide to Ascend Operator Programming (Second Edition)* is intended for Ascend operator developers, AI systems engineers, and students of heterogeneous parallel computing. It covers the full operator development lifecycle, including heterogeneous computing and its hardware and software foundations, Ascend AI processors, the CANN software stack, Ascend C SIMD and SIMT programming, compilation and execution, functional debugging, performance optimization, and engineering integration.

The book comprises 20 chapters in four parts covering operator programming principles, fundamentals, case studies, and advanced topics. Using operators such as Softmax, RoPE, Batch MatMul, FlashAttention, and Gather, it takes readers from analyzing computational characteristics and building a baseline implementation through profiling, designing optimizations, and verifying their effects. It also covers hybrid programming, AI framework integration, communication programming, development assisted by large models, extension libraries, and the Python development ecosystem.

Written by a team at Harbin Institute of Technology, this edition includes the revised manuscript, example code, and chapter exercises. The material progresses from hardware architecture to practical high-performance operator development.

## Intended Audience

- Developers with a background in C or C++ who want to learn Ascend C operator development systematically
- Engineers working with Ascend AI processors, the CANN software stack, or AI systems
- University students and instructors studying heterogeneous computing and parallel programming in computer science, software engineering, and related disciplines

## Learning Objectives

- Understand heterogeneous computing, host–device coordination, operator classification, and parallel computing models, and explain how Ascend AI hardware and software work together.
- Use the CANN software stack, Ascend C SIMD and SIMT programming models, memory hierarchy, synchronization mechanisms, and common programming interfaces.
- Compile, load, run, and functionally debug Ascend C operators, and apply performance analysis and optimization techniques.
- Design and implement parallel algorithms and verify their performance using operators such as Softmax, RoPE, Batch MatMul, FlashAttention, and Gather.
- Become familiar with hybrid SIMD and SIMT programming, AI framework integration, communication programming, development assisted by large models, extension libraries, and the Python development ecosystem.

## Table of Contents

### Part I. Operator Programming Principles

| Chapter | Topic |
| --- | --- |
| Chapter 1 | Introduction to Heterogeneous Computing and Operators |
| Chapter 2 | Ascend AI Processor Architecture |
| Chapter 3 | CANN, the Compute Architecture for Neural Networks |

### Part II. Operator Programming Fundamentals

| Chapter | Topic |
| --- | --- |
| Chapter 4 | Getting Started with Ascend C |
| Chapter 5 | Ascend C SIMD Programming Model |
| Chapter 6 | Ascend C SIMT Programming Model |
| Chapter 7 | Compiling and Running Ascend C Operators |
| Chapter 8 | Functional Debugging of Ascend C Operators |
| Chapter 9 | Performance Debugging and Optimization of Ascend C Operators |

### Part III. Operator Programming Case Studies

| Chapter | Topic |
| --- | --- |
| Chapter 10 | Register-Based SIMD Vector Programming and Softmax Best Practices |
| Chapter 11 | Memory-Based SIMD Vector Programming and RoPE Best Practices |
| Chapter 12 | SIMD Matrix Programming and Batch MatMul Best Practices |
| Chapter 13 | SIMD Cube–Vector (CV) Fusion Programming and FlashAttention Best Practices |
| Chapter 14 | SIMT Programming and Gather Best Practices |

### Part IV. Advanced Operator Programming

| Chapter | Topic |
| --- | --- |
| Chapter 15 | Hybrid SIMT and SIMD Programming |
| Chapter 16 | Integrating Operators into AI Frameworks and Computation Graphs |
| Chapter 17 | Communication Programming |
| Chapter 18 | Operator Development Assisted by Large Models |
| Chapter 19 | Ascend C Extension Development Methods |
| Chapter 20 | Common Python Development Tools for Ascend C |

## Official Repository

[Official AscendCBook Repository](https://gitcode.com/HIT1920/AscendCBook.git)
