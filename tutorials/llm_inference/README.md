# Large Language Model Inference Course Series

This course is designed for university students with foundational programming skills. Starting from the basic operating principles of Large Language Models (LLMs), it progressively introduces deployment, performance profiling, and optimization methods for Ascend CANN LLM inference. The course consists of two tiers of lecture slides—Beginner & Intermediate (5 topic decks) and Advanced (7 topic decks)—along with single-card hands-on labs for Qwen3-1.7B and Qwen3-8B, organizing theoretical concepts and engineering practice in learning order.

## Course Contents

The lecture slides are divided into Beginner & Intermediate and Advanced levels, numbered in learning order.

### Beginner & Intermediate Course

| No. | Topic | Main Contents | Slides |
|---|---|---|---|
| 01 | LLM Fundamentals | Text representation, generation workflow, Transformer, Attention, MLP, MoE, KV Cache, and multimodal extensions | [01_llm_fundamentals.pdf](./slides/intermediate/01_llm_fundamentals.pdf) |
| 02 | CANN Open-Source Inference Repository | Positioning of cann-recipes-infer, directory structure, model coverage, configuration entry points, and community contribution | [02_cann_inference_repository_overview.pdf](./slides/intermediate/02_cann_inference_repository_overview.pdf) |
| 03 | LLM Inference Optimization Fundamentals | Prefill and Decode, inference metrics, Eager mode vs. Graph mode, and common single-card optimization techniques | [03_llm_inference_optimization_fundamentals.pdf](./slides/intermediate/03_llm_inference_optimization_fundamentals.pdf) |
| 04 | LLM Quantization Fundamentals | Core principles of quantization, common precision formats, calibration methods, and accuracy evaluation | [04_llm_quantization_fundamentals.pdf](./slides/intermediate/04_llm_quantization_fundamentals.pdf) |
| 05 | Profiling and Performance Bottleneck Analysis | Baseline establishment, log interpretation, Profiler collection, and analysis of op_statistic, kernel_details, and traces | [05_profiling_and_performance_bottleneck_analysis.pdf](./slides/intermediate/05_profiling_and_performance_bottleneck_analysis.pdf) |

### Advanced Course

| No. | Topic | Slides |
|---|---|---|
| 01 | Fundamentals of LLM Inference Optimization | [01_fundamentals_of_llm_inference_optimization.pptx](./slides/advance/01_fundamentals_of_llm_inference_optimization.pptx) |
| 02 | Parallel Strategy Design | [02_parallel_strategy_design.pptx](./slides/advance/02_parallel_strategy_design.pptx) |
| 03 | Core Inference Optimization: MTP, Multi-Stream, and Prefetch | [03_core_inference_optimization_mtp_multi_stream_prefetch.pptx](./slides/advance/03_core_inference_optimization_mtp_multi_stream_prefetch.pptx) |
| 04 | LLM Quantization Optimization and Practice | [04_llm_quantization_optimization_and_practice.pptx](./slides/advance/04_llm_quantization_optimization_and_practice.pptx) |
| 05 | CANN Optimization for Mainstream Inference Frameworks | [05_cann_optimization_for_mainstream_inference_frameworks.pptx](./slides/advance/05_cann_optimization_for_mainstream_inference_frameworks.pptx) |
| 06 | Multimodal Generation Inference Optimization | [06_multimodal_generation_inference_optimization.pptx](./slides/advance/06_multimodal_generation_inference_optimization.pptx) |
| 07 | Model Agent Fundamentals: From Skills to Inference Optimization | [07_model_agent_fundamentals_from_skills_to_inference_optimization.pptx](./slides/advance/07_model_agent_fundamentals_from_skills_to_inference_optimization.pptx) |

## Qwen3 Hands-On Practice

The accompanying labs use YAML configurations and inference entry points from `cann-recipes-infer` to perform deployment, profiling, and optimization verification.

<table>
<tr><th>No.</th><th>Lab Topic</th><th>Qwen3-1.7B</th><th>Qwen3-8B</th><th>Online Experience</th></tr>
<tr><td>01</td><td>Course and Lab Workflow Introduction</td><td>✅</td><td>✅</td><td rowspan="8">Run in CANNLab (<a href="../../docs/CANNLab_env_experience_guide.md">CANNLab Environment Experience Guide</a>)</td></tr>
<tr><td>02</td><td>Baseline Inference</td><td>✅</td><td>✅</td></tr>
<tr><td>03</td><td>Profiling Analysis</td><td>✅</td><td>✅</td></tr>
<tr><td>04</td><td>Dense RMSNorm NPU Fusion Optimization Verification</td><td>✅</td><td>✅</td></tr>
<tr><td>05</td><td>Qwen3 Quantization</td><td>—</td><td>✅</td></tr>
<tr><td>06</td><td>Custom Quantized MatMul Operator Development and Model Integration</td><td>—</td><td>✅</td></tr>
<tr><td>07</td><td>Graph Mode Optimization: GE Graph vs. NPU Graph EX Comparison</td><td>—</td><td>✅</td></tr>
<tr><td>08</td><td>GE Graph o_proj Weight Prefetch Verification</td><td>—</td><td>✅</td></tr>
</table>

## LongCat-Next Hands-On Practice

[LongCat-Next Single-Card Inference Practice](./longcat_next/README.md) targets single-card deployment of a native multimodal MoE model: using MoE / N-gram weight CPU offload to run the full 151GB weights on a single Atlas A3 (64GB HBM), covering text, image, and speech tasks. Due to the large weight size, this lab is only supported on local NPU environments (not available for online experience); see the [Lab README](./longcat_next/README.md) for environment and weight preparation.

<table>
<tr><th>No.</th><th>Lab Topic</th></tr>
<tr><td>01</td><td>Chapter Introduction: Model Architecture and Single-Card CPU Offload Principles</td></tr>
<tr><td>02</td><td>Baseline Smoke Test (1/3-token)</td></tr>
<tr><td>03</td><td>Text Generation Walkthrough: Request Manifest and Sampling Parameters</td></tr>
<tr><td>04</td><td>Multimodal Tasks: Image Understanding, Speech Transcription, Speech Synthesis, and Image Generation</td></tr>
</table>

## Directory Structure

```text
llm_inference/
├── README.md
├── slides/
│   ├── intermediate/   # Beginner & Intermediate PDF slides (01–05)
│   └── advance/        # Advanced PPTX slides (01–07)
├── qwen3_1.7B/   # Qwen3-1.7B Chapters 01–04 Notebooks, lab code, and run instructions
├── qwen3_8b/     # Qwen3-8B Chapters 01–08 Notebooks, lab code, and run instructions
└── longcat_next/ # LongCat-Next Chapters 01–04 Notebooks, lab code, and run instructions (local execution; clones upstream cann-recipes-infer and applies the single-card patch at runtime—see the directory README)
```

We recommend reading the Beginner & Intermediate slides in numbered order first, studying the Advanced slides as needed, and then choosing the Qwen3-1.7B or Qwen3-8B Notebooks according to your hardware resources. Required CANN versions, Python dependencies, model weights, and hardware specifications are detailed in the respective lab directories.
