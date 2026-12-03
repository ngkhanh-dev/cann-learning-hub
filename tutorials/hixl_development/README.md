# HIXL Development Tutorial Series

This tutorial series is designed for beginners learning HIXL (Huawei Xfer Library), the Ascend one-sided communication library. It covers fundamentals of one-sided communication, HIXL core APIs, multiple HIXL transfer modes, troubleshooting, and performance analysis.

The tutorial is organized by chapters, and each chapter contains the following contents:

- Notebooks: Contains course concepts and hands-on exercises, suitable for self-study or instructor-led teaching. They can be run on the lightweight Notebook environment provided by GitCode or in a self-hosted JupyterLab environment.
- images: Contains flowcharts, architecture diagrams, and performance analysis screenshots referenced by the Notebooks.
- answer: Contains reference solutions for the chapter exercises.

## Hardware and Software Requirements

| Item | Requirement |
| --- | --- |
| Supported Hardware | Atlas A2 Training/Inference Series, Atlas A3 Training/Inference Series |
| CANN Version | 9.0.0 and above |
| Python | 3.11 |

> - **Note:**
> - This tutorial has currently only been verified on Atlas A2/A3 series products. If you encounter issues on other products, developers are welcome to submit an issue or PR to contribute.

## Online Experience Environment

This tutorial supports the following online experience environment:

| Environment | Image Template / Version | Python Kernel | Description |
| --- | --- | --- | --- |
| cann-learning-hub Online Experience Notebook | cann_9.0.0_py3.11-A2-arm | Python 3.11.15 | Click the "Try Online" links in each Notebook table to open and run directly |

## Notebooks

### HIXL Basic Overview

| Notebook | Link | Status |
| --- | --- | --- |
| 1.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/01_basic_overview/01.01_chapter_intro.ipynb&npuCnt=2) | ✅ Published |
| 1.2 Basic Concepts of One-Sided Communication | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/01_basic_overview/01.02_one_sided_comm_basic_concepts.ipynb&npuCnt=2) | ✅ Published |
| 1.3 Introduction to HIXL | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/01_basic_overview/01.03_hixl_introduction.ipynb&npuCnt=2) | ✅ Published |
| 1.4 HIXL Overall Development Workflow | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/01_basic_overview/01.04_hixl_development_flow.ipynb&npuCnt=2)  | ✅ Published |
| 1.5 Chapter Exercises | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/01_basic_overview/01.05_chapter_practice.ipynb&npuCnt=2) | ✅ Published |

### HIXL Core API Usage

| Notebook | Link | Status |
| --- | --- | --- |
| 2.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/02_core_api_development/02.01_chapter_intro.ipynb&npuCnt=2) | ✅ Published |
| 2.2 HIXL Resource Management | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/02_core_api_development/02.02_hixl_resource_management.ipynb&npuCnt=2) | ✅ Published |
| 2.3 HIXL Memory Management | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/02_core_api_development/02.03_hixl_memory_management.ipynb&npuCnt=2) | ✅ Published |
| 2.4 HIXL Link Management | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/02_core_api_development/02.04_hixl_link_management.ipynb&npuCnt=2) | ✅ Published |
| 2.5 HIXL Data Transfer | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/02_core_api_development/02.05_hixl_data_transfer.ipynb&npuCnt=2) | ✅ Published |
| 2.6 Chapter Exercises | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/02_core_api_development/02.06_chapter_practice.ipynb&npuCnt=2) | ✅ Published |

### HIXL Transfer Modes

| Notebook | Link | Status |
| --- | --- | --- |
| 3.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/03_multi_transfer_mode/03.01_chapter_intro.ipynb&npuCnt=2) | ✅ Published |
| 3.2 Direct Transfer Mode | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/03_multi_transfer_mode/03.02_direct_transfer_mode.ipynb&npuCnt=2) | ✅ Published |
| 3.3 Buffer Transfer Mode | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/03_multi_transfer_mode/03.03_buffer_transfer_mode.ipynb&npuCnt=2) | ✅ Published |
| 3.4 FabricMem Mode | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/03_multi_transfer_mode/03.04_fabricmem_mode.ipynb&npuCnt=2) | ✅ Published |
| 3.5 Chapter Exercises | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/03_multi_transfer_mode/03.05_chapter_practice.ipynb&npuCnt=2) | ✅ Published |

### HIXL Troubleshooting and Performance Optimization

| Notebook | Link | Status |
| --- | --- | --- |
| 4.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/04_troubleshooting_and_perf_optimization/04.01_chapter_intro.ipynb&npuCnt=2) | ✅ Published |
| 4.2 HIXL Typical Issue Troubleshooting | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/04_troubleshooting_and_perf_optimization/04.02_typical_issue_troubleshoot.ipynb&npuCnt=2) | ✅ Published |
| 4.3 HIXL Performance Analysis | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/04_troubleshooting_and_perf_optimization/04.03_performance_analysis.ipynb&npuCnt=2) | ✅ Published |
| 4.4 Chapter Exercises | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/04_troubleshooting_and_perf_optimization/04.04_chapter_practice.ipynb&npuCnt=2) | ✅ Published |

### PD Disaggregation and KV Cache Transfer in Practice

| Notebook | Link | Status |
| --- | --- | --- |
| 5.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/05_pd_separation_kv_cache_transfer/05.01_chapter_intro.ipynb&npuCnt=2) | 🔄 Coming Soon |
| 5.2 Overview of PD Disaggregation Technology | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/05_pd_separation_kv_cache_transfer/05.02_pd_separation_overview.ipynb&npuCnt=2) | 🔄 Coming Soon |
| 5.3 Detailed Guide to HIXL llm-datadist APIs | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/05_pd_separation_kv_cache_transfer/05.03_llm_datadist_api.ipynb&npuCnt=2) | 🔄 Coming Soon |
| 5.4 Overview of Mooncake TE | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/05_pd_separation_kv_cache_transfer/05.04_mooncake_transfer_engine_overview.ipynb&npuCnt=2) | 🔄 Coming Soon |
| 5.5 Chapter Exercises | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/05_pd_separation_kv_cache_transfer/05.05_chapter_practice.ipynb&npuCnt=2) | 🔄 Coming Soon |

### KV Cache Pooling Technology

| Notebook | Link | Status |
| --- | --- | --- |
| 6.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/06_kv_cache_pooling/06.01_chapter_intro.ipynb&npuCnt=2) | 🔄 Coming Soon |
| 6.2 Overview of KV Cache Pooling Technology | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/06_kv_cache_pooling/06.02_kv_cache_pooling_overview.ipynb&npuCnt=2) | 🔄 Coming Soon |
| 6.3 Introduction to Mooncake Store | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/06_kv_cache_pooling/06.03_mooncake_store_intro.ipynb&npuCnt=2) | 🔄 Coming Soon |
| 6.4 Using Mooncake Store on Ascend NPUs | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/06_kv_cache_pooling/06.04_mooncake_npu_usage.ipynb&npuCnt=2) | 🔄 Coming Soon |
| 6.5 Chapter Exercises | [Try Online](https://ai.gitcode.com/user/username/notebookcann?imageId=ubuntu22-cann9.0-python3.11-jupyter%3Av1.0.4-hixl-notebook&repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/hixl_development&scanFilePath=tutorials/hixl_development/06_kv_cache_pooling/06.05_chapter_practice.ipynb&npuCnt=2) | 🔄 Coming Soon |
