# CANN Tutorials Hub
This directory aggregates official tutorials across core domains of Ascend CANN (Compute Architecture for Neural Networks), covering LLM inference, operator development, high-performance programming, and other key areas to help developers rapidly master Ascend NPU development.

## Tutorial List
| Tutorial Name | Description | Link | Status |
|---|---|---|---|
| LLM Inference Course Series | Starts from LLM fundamentals, introduces the CANN inference repository, inference optimization, quantization, and profiling, and provides single-card hands-on labs with Qwen3-1.7B and Qwen3-8B | [llm_inference](./llm_inference) | ✅ Published |
| Ascend C Operator Development Tutorial Series | End-to-end tutorial on high-performance operator development for Ascend NPUs, covering template-based tiling programming, operator debugging, performance optimization, and more | [ascendc_operator_development](./ascendc_operator_development) | ✅ Published |
| Ascend C Operator Development Tutorial Series (Direct Kernel Invocation) | Ascend C operator development tutorial for Ascend NPUs, covering operator kernel functions, tiling computation, matrix operators, Cube-Vector (CV) fused operators, debugging, and performance tuning | [ascendc_operator_development_light](./ascendc_operator_development_light) | ✅ Published |
| PyASC Operator Development Tutorial Series | Companion series to Ascend C for developing Ascend operators using native Python syntax, covering PyASC overview, kernel function fundamentals, Vector/Matmul operators, CV fused operators, debugging, and performance tuning | [pyasc_operator_development](./pyasc_operator_development) | ✅ Published |
| PyPTO Operator Development Tutorial Series | Ascend operator development based on the PyPTO Tensor programming paradigm, covering CANN/chip fundamentals, the MPMD programming paradigm, elementwise/matmul/reduction basics, intermediate-to-advanced Attention/Transformer labs, and AI Coding Agent operator development | [pypto_development](./pypto_development) | ✅ Published |
| MC2 Fused Operator Development Tutorial | Detailed tutorial on MC2 (communication-computation fusion) fused operators, covering core concepts, development workflows, and hands-on practice | [MC2_fused_operator_development](./MC2_fused_operator_development) | ✅ Published |
| Conv Operator Development Practical Tutorial | Hands-on tutorial for developing convolution (Conv) operators on Ascend NPUs, covering core concepts and practical implementation | [conv_operator_development](./conv_operator_development) | ✅ Published |
| HIXL Application Development Tutorial Series | Application development tutorial based on the Ascend one-sided communication library, covering core APIs, transfer mode selection, troubleshooting, and performance analysis | [hixl_development](./hixl_development) | ✅ Published |
| HCCL Collective Communication Tutorial Series | HCCL collective communication development tutorial for Ascend NPUs, covering collective communication fundamentals, common communication operators, software architecture and programming model, AICPU/CCU/AIV engine operator development, and functional/performance troubleshooting for large-scale clusters | [hccl_development](./hccl_development) | ✅ Published |
| LLM SFT Training Tutorial Series | Practical training tutorial for Supervised Fine-Tuning (SFT) of LLMs, covering data processing, model training, and the complete SFT training pipeline | [sft_training_pipeline](./sft_training_pipeline) | ✅ Published |
| LLM RL Training Tutorial Series | Practical training tutorial for Reinforcement Learning (RL) of LLMs, covering baseline execution, disaggregated training-inference architecture, Wordle reward scoring, vLLM-Ascend adaptation, and troubleshooting | [rl_training_pipeline](./rl_training_pipeline) | ✅ Published |
| AutoFusion Development Tutorial Series | Tutorial on AutoFusion automatic fusion in CANN graph mode, covering fundamental concepts, fusion principles, and development practices | [autofusion_development](./autofusion_development) | ✅ Published |
| GE Graph Engine Development Tutorial Series | Development tutorial for the GE Graph Engine, covering foundational concepts, graph construction and compilation, model execution and optimization, extension development, and troubleshooting | [ge_development](./ge_development) | ✅ Published |
| TorchAir Development Tutorial Series | TorchAir development tutorial for Ascend NPUs, covering PyTorch model graph conversion, graph mode execution, model adaptation, and performance optimization practices | [TorchAir_development](./TorchAir_development) | ✅ Published |
| CANNBot Course Series | Tutorial on automated operator generation and optimization powered by CANNBot, covering Ascend C, PyPTO, and TileLang-Ascend development paths as well as operator testing | [CANNBot](./CANNBot) | ✅ Published |

## Usage Instructions
1. Published tutorials: Click a link to open the corresponding directory, which contains complete tutorial documentation, sample code, and hands-on steps.
2. In-development tutorials: Additional operator development tutorials will continue to be added.
3. Planned tutorials: Development progress will be updated continuously, with priority given to TileLang and related topics.
4. Environment requirements: Refer to each tutorial's README for its required CANN version (minimum supported version is 8.5.0+). For offline execution, install the matching CANN version yourself.

## Feedback and Suggestions
If you encounter any issues while studying these tutorials, you can provide feedback via:
- Submitting an Issue to this repository;
- Contacting technical support on the Ascend Developer Community.
