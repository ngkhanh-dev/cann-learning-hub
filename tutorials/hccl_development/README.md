# HCCL Collective Communication Tutorial Series

This tutorial series is designed for beginners learning the Ascend collective communication library, HCCL (Huawei Collective Communication Library). Starting from the bottlenecks of single-card training, it helps readers understand the motivation behind collective communication and the role of HCCL; then introduces commonly used collective communication operators and explains the differences and applicable scenarios of the Ring, Mesh, and Halving-Doubling algorithms; finally, it guides readers to run the HCCL-VM virtual communication platform in a **standard CPU environment** (no Ascend NPU required), execute communication tests hands-on, interpret results, and complete an end-to-end "Issue Diagnosis → Modification & Verification" workflow. Upcoming chapters will cover the HCCL software architecture and programming model, the AICPU_TS / CCU / AIV engines, and HCCL troubleshooting in AI clusters.

The tutorial is organized by chapter, with each chapter containing:

- Notebooks: Course concepts and in-class exercises suitable for self-study or instructor-led teaching; runnable in the cannlab environment or in a self-hosted JupyterLab environment.
- images: Conceptual diagrams, algorithm animations, and execution screenshots referenced by the Notebooks.
- answer: Reference solutions for chapter exercises.

## Related Repositories

| Repository | URL |
| --- | --- |
| HCCL | https://gitcode.com/cann/hccl |
| HCOMM | https://gitcode.com/cann/hcomm |

The collective communication operators, algorithms, and `hccl_test` benchmarking tool covered in this course all come from the two repositories above. Developers are welcome to explore them, file issues, or contribute.

## Course Structure

### HCCL Introduction and Collective Communication Fundamentals (Beginner)

| Notebook | Link | Status |
| --- | --- | --- |
| 1.1 Chapter Introduction | [View Notebook](./01_hccl_intro_collective_comm/01.01_chapter_intro.ipynb) | ✅ Published |
| 1.2 Introduction to Cluster Communication | [View Notebook](./01_hccl_intro_collective_comm/01.02_cluster_comm_intro.ipynb) | ✅ Published |
| 1.3 HCCL | [View Notebook](./01_hccl_intro_collective_comm/01.03_hccl_intro.ipynb) | ✅ Published |

### HCCL Core Operators and Algorithms (Beginner)

| Notebook | Link | Status |
| --- | --- | --- |
| 2.1 Chapter Introduction | [View Notebook](./02_hccl_operators_algorithms/02.01_chapter_intro.ipynb) | ✅ Published |
| 2.2 HCCL Operators Overview | [View Notebook](./02_hccl_operators_algorithms/02.02_operators.ipynb) | ✅ Published |
| 2.3 HCCL Algorithms Overview | [View Notebook](./02_hccl_operators_algorithms/02.03_algorithms.ipynb) | ✅ Published |

### Polaris Tool HCCL-VM: Installation and Usage (Beginner)

| Notebook | Link | Status |
| --- | --- | --- |
| 3.1 Chapter Introduction | [View Notebook](./03_hccl_vm_guide/03.01_chapter_intro.ipynb) | ✅ Published |
| 3.2 Platform Background and Principles | [View Notebook](./03_hccl_vm_guide/03.02_hccl_vm_platform_overview.ipynb) | ✅ Published |
| 3.3 Downloading and Extracting the Portable HCCL-VM Package | [View Notebook](./03_hccl_vm_guide/03.03_cloud_pack_setup.ipynb) | ✅ Published |
| 3.4 Understanding Test Cases: `hccl_test` Usage and Result Interpretation | [View Notebook](./03_hccl_vm_guide/03.04_test_cases.ipynb) | ✅ Published |
| 3.5 Running Your First Communication Test and Interpreting Results | [View Notebook](./03_hccl_vm_guide/03.05_first_comm_test.ipynb) | ✅ Published |
| 3.6 Configuring Custom Communication Tests: Clusters, Communication Domains, and Rank Mapping | [View Notebook](./03_hccl_vm_guide/03.06_configure_tests.ipynb) | ✅ Published |
| 3.7 Communication Test Cases in Practice: Four End-to-End Cases | [View Notebook](./03_hccl_vm_guide/03.07_communication_cases.ipynb) | ✅ Published |
| 3.8 Troubleshooting: Step-by-Step Diagnosis and Log Analysis | [View Notebook](./03_hccl_vm_guide/03.08_debug_and_verify.ipynb) | ✅ Published |
| 3.9 Local WSL Environment and Building a Custom Portable Package (Optional) | [View Notebook](./03_hccl_vm_guide/03.09_appendix_local_env.ipynb) | ✅ Published |

### Upcoming Chapters (Coming Soon)

PDF slides for the following chapters are available in the accompanying `slides` directory. Notebook versions are being transcribed chapter by chapter under the same standard ("section headings + verified execution"); section breakdowns and links will be added as each chapter is completed.

| Chapter | Notebook | Status |
| --- | --- | --- |
| 4. HCCL Software Architecture and Programming Model | — | 🔄 Coming Soon |
| 5. AICPU_TS Engine | — | 🔄 Coming Soon |
| 6. CCU Engine | — | 🔄 Coming Soon |
| 7. AIV Engine | — | 🔄 Coming Soon |
| 8. HCCL Troubleshooting in AI Clusters | — | 🔄 Coming Soon |

## Hardware & Software Requirements

| Item | Requirement |
| --- | --- |
| Supported Hardware | Chapters 1–2 are theoretical and require no hardware; Chapter 3 runs on the HCCL-VM communication simulation platform using a standard CPU, **no Ascend NPU required** |
| Cloud Environment (Recommended) | **cannlab environment**: CPU, aarch64 architecture; pre-installed with CANN 9.0.0 (**the package does not depend on it**, see below) |
| Local Environment (Optional) | Windows 11 + WSL2 + Ubuntu 24.04 (x86_64), requires manual CANN installation |
| Portable Package | `hccl_vm_pack.tar.gz`, ~82 MB, available in the repository Release attachments |
| Python | 3.x (Notebooks use the `python3` kernel) |

## Chapter 3 HCCL-VM Online Experience Notes

Chapter 3 offers **two paths**:
- **Cloud (Main Path)**: Download an 82 MB portable package in the cannlab environment and run it directly — **no CANN installation and no compilation required**, producing results in about 5 minutes;
- **Local (Optional)**: Install CANN and compile HCCL-VM inside WSL on your local machine, allowing source code modification and repackaging; see [3.9](./03_hccl_vm_guide/03.09_appendix_local_env.ipynb).

> **Note:**
> - The Chapter 3 cloud path has been fully tested in the **cannlab environment (aarch64 + CANN 9.0.0)**; the local path has been tested on **x86_64**.
>   Other architectures or versions may encounter issues; developers are welcome to submit issues or PRs to contribute.
> - The portable package is bound to the **architecture** (aarch64 only) and is independent of the host CANN version — it bundles its own libraries with RPATH taking strict precedence.

Start from [3.3 Downloading and Extracting the Portable HCCL-VM Package](./03_hccl_vm_guide/03.03_cloud_pack_setup.ipynb) to download and set up the portable package,
then run through [3.5 Running Your First Communication Test and Interpreting Results](./03_hccl_vm_guide/03.05_first_comm_test.ipynb) in order.
Seeing `CHECKER_RUN_SUMMARY  All Success` confirms a successful run.
