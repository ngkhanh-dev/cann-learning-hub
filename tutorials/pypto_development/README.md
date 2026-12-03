# PyPTO Operator Development Tutorial Series

This tutorial series is designed for developers who want to learn Ascend NPU operator development with PyPTO. It provides a progressive set of Notebook tutorials covering CANN, chip fundamentals, the PyPTO programming paradigm, beginner operator practice, intermediate-to-advanced operator practice, and AI Coding Agent-assisted operator development.

The curriculum progresses from establishing an overall conceptual foundation, running Hello World, and understanding APIs and computation graphs, to foundational practice with elementwise, matmul, reduction, and tiling / shape / slice / transpose operations, and then advances to normalization, FFN, dynamic shapes, Attention, and Transformer composition. Finally, it demonstrates how to leverage an AI Coding Agent (OpenCode) to complete operator development and verification, helping developers build a systematic learning path for PyPTO operator development.

The tutorial is organized by chapter, with each chapter containing:

- Notebooks (`.ipynb` files): lesson explanations, example code, exercises, or chapter practices, stored directly in the chapter directory
- `answer`: directory for answers to chapter exercises and practices
- `images`: directory for chapter illustrations
- `src`: directory for source code not suitable to place directly inside Notebooks

## Target Audience

- Beginners looking to systematically learn PyPTO operator development
- Developers who already have basic knowledge of CANN / Ascend and want to deepen their understanding of the PyPTO programming model
- Learners who want to quickly experience the PyPTO development workflow through interactive Notebooks

## Overall Learning Objectives

After completing this tutorial, learners should be able to:

1. Explain the relationships and layered responsibilities among CANN, Ascend chips, and PyPTO
2. Understand the Host / Kernel division of responsibilities, the MPMD programming paradigm, and the computation graph abstraction in PyPTO
3. Run PyPTO Hello World and understand the basic execution workflow
4. Express basic elementwise, matmul, and reduction operators using PyPTO
5. Understand vec / cube tile shapes as well as basic operations such as shape, slice, and transpose
6. Read and understand PyPTO implementations of intermediate and advanced modules such as normalization, FFN, dynamic shapes, and Attention
7. Interpret computation graphs and swimlane diagrams
8. Use an AI Coding Agent (OpenCode) for operator development: structure task definitions, drive the Agent to generate operators and tests, and complete accuracy verification on real Ascend NPUs

## Hardware and Software Requirements

- Hardware: Atlas A2 Training/Inference Series, Atlas A3 Training/Inference Series
- Software: CANN 9.0.0
- Python: 3.11
- Tools: Jupyter Lab / Notebook, OpenCode (used in Chapter 5)

## Online Experience Environment

This tutorial supports an online experience environment (https://gitcode.com/org/cann/cannlab):

| Environment | Image Template / Version | Python Kernel | Description |
| --- | --- | --- | --- |
| CANNLab Cloud Dev Environment | cann_9.0.0_py3.11-A2-arm | Python 3.11 | Refer to the [CANNLab Environment Experience Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create a CANNLab environment and run the notebooks |


> Note:
> This tutorial is organized around interactive PyPTO Notebook learning and is recommended to be run in an environment supporting CANN and
> `torch_npu` / `pypto`. It supports running on CANNLab; before starting, run `pip install pypto` in CANNLab.

## Chapter Outline

### Chapter 1: Introduction to CANN, Chips, and PyPTO

Directory: `01_cann_chip_pypto_intro`

Objectives:

- Build an overall understanding of CANN, Ascend chips, and PyPTO
- Understand the relationships among chip hardware capabilities, the software stack, and the programming framework

Notebook List:

| Notebook | Description |
| --- | --- |
| `01.01_chapter_intro.ipynb` | Chapter introduction and learning objectives |
| `01.02_chip.ipynb` | Ascend chip fundamentals |
| `01.03_CANN.ipynb` | CANN fundamentals |
| `01.04_PyPTO.ipynb` | PyPTO framework overview |
| `01.05_chapter_test.ipynb` | Chapter practice |

### Chapter 2: PyPTO Operator Development Fundamentals

Directory: `02_pypto_operator_development_basics`

Objectives:

- Understand the definition, execution, and verification workflow of a minimal PyPTO operator
- Master the MPMD programming paradigm, Host / Kernel division of responsibilities, and core concepts such as computation graphs and swimlane diagrams

Notebook List:

| Notebook | Description |
| --- | --- |
| `02.01_chapter_intro.ipynb` | Chapter introduction and learning objectives |
| `02.02_run_hello_world.ipynb` | Running PyPTO Hello World |
| `02.03_programming_paradigm_mpmd.ipynb` | Programming paradigm and MPMD |
| `02.04_graph_and_swimlane.ipynb` | Introduction to computation graphs and swimlane diagrams |
| `02.05_chapter_test.ipynb` | Chapter practice |

### Chapter 3: Beginner Operator Practice

Directory: `03_beginner_operator_practice`

Objectives:

- Understand how different operator types are expressed in PyPTO through foundational examples
- Master how common basic operations are organized and verified in Notebook scenarios

Notebook List:

| Notebook | Description |
| --- | --- |
| `03.01_chapter_intro.ipynb` | Chapter introduction and learning objectives |
| `03.02_elementwise_vec_tile.ipynb` | Elementwise operations and vec tiles |
| `03.03_matmul_cube_tile.ipynb` | Matmul and cube tiles |
| `03.04_reduction_ops.ipynb` | Reduction operators |
| `03.05_tiling_shape_slice_transpose.ipynb` | Tiling / shape / slice / transpose |
| `03.06_chapter_practice.ipynb` | Chapter practice |

### Chapter 4: Intermediate and Advanced Operator Practice

Directory: `04_intermediate_advanced_operator_practice`

Objectives:

- Build on beginner operator practice to learn PyPTO implementation patterns closer to real model modules
- Master how to structure custom activation functions, Softmax, normalization, FFN, dynamic shapes, control flow, and Attention

Notebook List:

| Notebook | Description |
| --- | --- |
| `04.01_chapter_intro.ipynb` | Chapter introduction, learning roadmap, and runtime preparation |
| `04.02_operator_composition_and_softmax.ipynb` | Custom activation functions and Softmax |
| `04.03_normalization_and_ffn.ipynb` | LayerNorm, RMSNorm, and FFN |
| `04.04_dynamic_shape_and_controlflow.ipynb` | Dynamic shapes and control flow |
| `04.05_attention_and_transformer.ipynb` | Attention and Transformer composition |
| `04.06_chapter_practice.ipynb` | Chapter practice |

### Chapter 5: AI Coding Agent-Assisted PyPTO Operator Development

Directory: `05_ai_agent_operator_development`

Objectives:

- Structure mathematical definitions, inputs/outputs, supported ranges, and accuracy criteria into tasks executable by an Agent
- Run the PyPTO operator development workflow via OpenCode and identify key artifacts
- Independently re-run generated tests on real Ascend NPUs and verify acceptance based on per-output all-close checks and exit codes
- Distinguish mandatory correctness verification from optional performance optimization after correctness passes

Notebook List:

| Notebook | Description |
| --- | --- |
| `05.01_chapter_intro.ipynb` | Chapter introduction: getting to know the PyPTO operator development Agent |
| `05.02_agent_architecture_and_usage.ipynb` | PyPTO Agent architecture and usage (team architecture, supporting infrastructure, OpenCode operation, and independent verification) |
| `05.03_chapter_practice.ipynb` | Chapter practice: developing a row-wise Softmax operator with OpenCode and verifying on real NPUs |

Prerequisites: Completion of the first four chapters. The course environment must have OpenCode, PyPTO, `torch_npu`, and an
Ascend NPU installed; the PyPTO Agent project (skill library and orchestrator) must be prepared according to the deployment steps in 05.02
(`git clone pypto-gym` followed by `init.sh`), with complete instructions provided in the course materials.


## Feedback and Suggestions

If you encounter any issues while reading or running the tutorial, please submit feedback via repository Issues.
