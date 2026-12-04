# Chapter 4. Pthreads Multithreading

## Overview

This chapter introduces thread-level parallelism. Threads share an address space and run on multiple cores, so code must manage synchronization and data consistency. Topics include fork–join execution, Pthreads APIs, data races, critical sections, mutexes and the Coffman conditions for deadlock, semaphores, condition variables, barriers, reader–writer locks, false sharing, and C11 atomics.

Ten labs progress from launching threads to diagnosing defects and choosing synchronization mechanisms. Hello World illustrates nondeterminism, GEMV covers work decomposition and thread arguments, π estimation shows races and lock granularity, and dining philosophers covers deadlock, livelock, and resource ordering. Compare four synchronization approaches in message passing and producer–consumer exercises, then apply barriers to vector normalization and choose locks for a read-heavy concurrent list. Examine false sharing before implementing a reusable thread pool with mutexes, condition variables, and a producer–consumer queue to render the Mandelbrot set.

The thread pool lab compares a configuration without a pool with a dynamic queue and compares coarse and fine task granularity. Two diagnostic cases illustrate failure modes: using `if` for condition waiting and reversing shutdown semantics so that queued tasks are lost.

## Audience and Prerequisites

You should know C, function pointers, and structs. Complete Chapter 2 first. The false-sharing lab uses the cache line size measured there.

This chapter focuses on CPU threading. Chapter 5 revisits several exercises with OpenMP so you can compare the two levels of abstraction.

## Learning Objectives

- Create, pass arguments to, and join Pthreads and partition the workload.
- Identify data races and explain their nondeterministic effects.
- Protect shared data with mutexes and use the Coffman conditions to analyze and prevent deadlock.
- Use semaphores for synchronization and resource counting in a bounded producer–consumer buffer.
- Use a condition variable in a predicate-checking loop and understand three barrier implementations and when to use reader–writer locks.
- Eliminate false sharing and choose between atomic operations and mutexes.
- Implement a reusable thread pool. Measure load imbalance and vary task size to study granularity trade-offs.

## Lab Outline

The notebooks are in this directory, with reference implementations in `answer/`.

| Section | Description | Difficulty | Estimated Time | Notebook |
| --------- | ----------------------------------- | -------- | -------- | ------------------------------------------------------ |
| 4.1 Lab 1 | Hello World: fork–join and nondeterminism | ⭐ | 10–20 min | [04.01_helloworld.ipynb](./04.01_helloworld.ipynb) |
| 4.2 Lab 2 | Matrix–vector multiplication: data decomposition and thread arguments | ⭐⭐ | 20–30 min | [04.02_gemv.ipynb](./04.02_gemv.ipynb) |
| 4.3 Lab 3 | Estimating π: data races and lock granularity | ⭐⭐⭐ | 20–30 min | [04.03_pi.ipynb](./04.03_pi.ipynb) |
| 4.4 Lab 4 | Dining philosophers: deadlock, livelock, and resource ordering | ⭐⭐⭐ | 20–30 min | [04.04_philosophers.ipynb](./04.04_philosophers.ipynb) |
| 4.5 Lab 5 | Message passing with four synchronization strategies | ⭐⭐⭐ | 20–30 min | [04.05_sendmsg.ipynb](./04.05_sendmsg.ipynb) |
| 4.6 Lab 6 | Producer–consumer with four bounded buffer implementations | ⭐⭐⭐⭐ | 40–50 min | [04.06_prodcons.ipynb](./04.06_prodcons.ipynb) |
| 4.7 Lab 7 | Vector normalization and barriers | ⭐⭐⭐⭐ | 20–30 min | [04.07_normalize.ipynb](./04.07_normalize.ipynb) |
| 4.8 Lab 8 | Concurrent lists and locking for read-heavy workloads | ⭐⭐⭐⭐ | 30–40 min | [04.08_linkedlist.ipynb](./04.08_linkedlist.ipynb) |
| 4.9 Lab 9 | False sharing in a correct program | ⭐⭐⭐⭐ | 20–30 min | [04.09_falsesharing.ipynb](./04.09_falsesharing.ipynb) |
| 4.10 Lab Project | Pthreads thread pool and Mandelbrot rendering | ⭐⭐⭐⭐⭐ | 60–90 min | [04.10_threadpool.ipynb](./04.10_threadpool.ipynb) |

Reference implementation: [answer/threadpool2_ref.c](./answer/threadpool2_ref.c).

## Verified Online Lab Environments
| Lab Environment | Image Template | Python Kernel | Details |
| --- | --- | --- | --- |
| cann-learning-hub online notebooks | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.15 | Use the online links where provided to open and run the notebooks. |
| CANNLab cloud development environment | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.4 | Follow the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create an environment and run the notebooks. |

> For local use, install the required CANN release using the corresponding version of the [CANN Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/600alpha003/softwareinstall/instg/atlasdeploy_03_0001.html).

## Running the Labs

- Use `nproc` to check the available cores and reduce thread counts if necessary for meaningful speedup measurements.
- The notebooks generate source files with `%%writefile`. Run cells from top to bottom using Shift+Enter.
- Thread interleavings vary across runs. Observe changes in Hello World output order and the incorrect values in the π race example.
- The fault examples intentionally produce incorrect results or crash. Follow the notebook and observe them before running the corrected versions.
- Compare relative changes and their causes. Timings depend on core count, compiler version, and system load.
- Attempt the hands-on exercises and review questions before continuing.
- The maintainers configure online lab links. Entries without a link currently show `-`.
