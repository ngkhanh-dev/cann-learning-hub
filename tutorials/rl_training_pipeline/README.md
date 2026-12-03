# Qwen3-1.7B Wordle Reinforcement Learning Hands-On Tutorial

This course is designed for Ascend NPU developers to perform multi-turn Reinforcement Learning (RL) training for Wordle using verl + GRPO. Chapters 1–4 start from environment setup and core RL concepts, then implement the Wordle Agent Loop, reward functions, data preparation, training monitoring, and stability analysis. Chapters 5–8 further migrate the Actor and Reference Model training backend to TorchTitan-NPU, covering FSDP2, offloading, TND variable-length attention, and Context Parallelism (CP).

The model uses the SFT-trained `Qwen3-1.7B-Wordle-SFT`, with the standard guess format `<guess>[word]</guess>`. The companion training code is located in `cann-recipes-train/llm_rl/qwen3_wordle/`.

## Hardware and Software Requirements

| Item | Requirement |
| --- | --- |
| Supported Hardware | Atlas A3 training/inference series |
| CANN Version | 9.0.0 and above |
| Python | 3.11 |

## Online Experience Environment

This tutorial supports the following online environment:

| Environment | Image Template / Version | Python Kernel | Notes |
| --- | --- | --- | --- |
| CANNLab Cloud Dev Environment | cann_9.0.0 py3.11-A3-arm | Python 3.11.4 | Refer to the [CANNLab Environment Experience Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create a CANNLab environment and run notebooks; CANN and ATB are pre-installed |

This course enters CANNLab from the `cann-learning-hub` repository; course notebooks are included in the repository so there is no need to clone it again. Upon first entry, open [01.01 Chapter Introduction](01_environment_setup/01.01_chapter_intro.ipynb) and run the repository-fetch cell to clone `cann-recipes-train` into the sibling directory of the course repo. Environment installation, data preparation, and verification are executed via notebook cells, while long-running training jobs are launched in the terminal; TensorBoard logs are generated automatically by the training script and can be copied locally for viewing as described in Section 03.04.

```text
/mnt/workspace/gitCode/cann/
├── cann-learning-hub/                 # CANNLab entry point and default working directory
│   └── tutorials/rl_training_pipeline/ # This course
└── cann-recipes-train/                # Training code repo cloned by the 01.01 cell
    └── llm_rl/qwen3_wordle/           # Companion training code
```

> **Note:** For offline local environments, install the matching CANN software yourself by following the [CANN Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/softwareinst/instg/index.html).\
> Notebooks are intended for reading tutorials and completing chapter exercises. Training jobs must be run independently on servers equipped with Ascend NPUs.

## Course Contents

| No. | Topic | Main Contents | Slides |
|---|---|---|---|
| 01 | Reinforcement Learning (Beginner) | verl/vLLM-Ascend setup, RL & GRPO fundamentals, Wordle AgentLoop, reward design, training metrics, and stability tuning | [01_rl_training_pipeline.pptx](slides/01_rl_training_pipeline.pptx) |
| 02 | Reinforcement Learning (Intermediate) | TorchTitan-NPU backend migration, FSDP2/offload/TND/CP core features, Wordle training practice, and troubleshooting | [02_rl_training_pipeline.pptx](slides/02_rl_training_pipeline.pptx) |


## Tutorial Structure

### Beginner Track (Chapters 1–4)

#### Chapter 1: RL Training Environment Setup

| Notebook | Content | Status |
|---|---|---|
| [01.01 Chapter Introduction](01_environment_setup/01.01_chapter_intro.ipynb) | CANNLab directory layout, learning objectives, differences between SFT and RL | ✅ Published |
| [01.02 Installing verl and vLLM-Ascend](01_environment_setup/01.02_install_verl_and_vllm_ascend.ipynb) | Install dependencies, apply Wordle Agent Loop patch, verify environment | ✅ Published |
| [01.03 verl Framework Overview](01_environment_setup/01.03_verl_framework_overview.ipynb) | Agent Loop, rollout, FSDP, vLLM, and resource switching | ✅ Published |
| [01.04 Chapter Practice](01_environment_setup/01.04_chapter_practice.ipynb) | Multiple-choice and true/false questions | ✅ Published |

#### Chapter 2: Core RL Concepts

| Notebook | Content | Status |
|---|---|---|
| [02.01 Chapter Introduction](02_rl_core_concepts/02.01_chapter_intro.ipynb) | Chapter objectives and content navigation | ✅ Published |
| [02.02 Policy and Reward](02_rl_core_concepts/02.02_policy_and_reward.ipynb) | Policy, Reward, Advantage, and reward shaping | ✅ Published |
| [02.03 PPO and GRPO](02_rl_core_concepts/02.03_ppo_and_grpo.ipynb) | GRPO group sampling, advantage normalization, and policy updates | ✅ Published |
| [02.04 KL and Training Stability](02_rl_core_concepts/02.04_kl_and_stability.ipynb) | KL divergence, Entropy Bonus, and policy collapse | ✅ Published |
| [02.05 Chapter Practice](02_rl_core_concepts/02.05_chapter_practice.ipynb) | Multiple-choice and true/false questions | ✅ Published |

#### Chapter 3: Wordle RL Training

| Notebook | Content | Status |
|---|---|---|
| [03.01 Chapter Introduction](03_wordle_rl_training/03.01_chapter_intro.ipynb) | Wordle task and training objectives | ✅ Published |
| [03.02 Environment and Agent Loop](03_wordle_rl_training/03.02_wordle_env_and_agent_loop.ipynb) | Multi-turn interaction, G/Y/X feedback, and token masks | ✅ Published |
| [03.03 Reward Function and Data](03_wordle_rl_training/03.03_reward_and_data.ipynb) | Four reward components, differences from Prime-RL, and parquet data generation | ✅ Published |
| [03.04 Running Training and Metrics](03_wordle_rl_training/03.04_run_training_and_metrics.ipynb) | Launching training in terminal, log interpretation, and TensorBoard | ✅ Published |
| [03.05 Chapter Practice](03_wordle_rl_training/03.05_chapter_practice.ipynb) | Multiple-choice and true/false questions | ✅ Published |

#### Chapter 4: Tuning and Troubleshooting

| Notebook | Content | Status |
|---|---|---|
| [04.01 Chapter Introduction](04_tuning_and_troubleshooting/04.01_chapter_intro.ipynb) | Tuning objectives and diagnostic methodology | ✅ Published |
| [04.02 Hyperparameter Tuning](04_tuning_and_troubleshooting/04.02_hyperparameter_tuning.ipynb) | Entropy, KL, and learning rate | ✅ Published |
| [04.03 Training Collapse Analysis](04_tuning_and_troubleshooting/04.03_training_collapse_analysis.ipynb) | Anomalous metrics, root-cause localization, and fixes | ✅ Published |
| [04.04 Chapter Practice](04_tuning_and_troubleshooting/04.04_chapter_practice.ipynb) | Multiple-choice and true/false questions | ✅ Published |

### Intermediate Track (Chapters 5–8)

#### Chapter 5: From FSDP to TorchTitan-NPU FSDP2

| Notebook | Content | Status |
|---|---|---|
| [05.01 Chapter Introduction](05_training_backend/05.01_chapter_intro.ipynb) | Learning objectives, prerequisites, and backend migration scope | ✅ Published |
| [05.02 Training Backend Switch Principles](05_training_backend/05.02_backend_switch_principles.ipynb) | Configuration mapping, module call chain, and Actor-to-vLLM weight synchronization | ✅ Published |
| [05.03 Chapter Practice](05_training_backend/05.03_chapter_practice.ipynb) | Exercises on backend responsibilities, call chains, and weight synchronization | ✅ Published |

#### Chapter 6: TorchTitan-NPU Core Features

| Notebook | Content | Status |
|---|---|---|
| [06.01 Chapter Introduction](06_torchtitan_npu_features/06.01_chapter_intro.ipynb) | Positioning of TorchTitan and TorchTitan-NPU | ✅ Published |
| [06.02 FSDP2 and Composable Parallelism](06_torchtitan_npu_features/06.02_fsdp2_and_parallelism.ipynb) | DeviceMesh, 2-card FSDP2, and CP long-sequence scaling | ✅ Published |
| [06.03 TorchTitan-NPU Features Used in Wordle Training](06_torchtitan_npu_features/06.03_features_used_in_wordle.ipynb) | Offloading, TND variable-length attention, NPU converter, and weight synchronization | ✅ Published |
| [06.04 Chapter Practice](06_torchtitan_npu_features/06.04_chapter_practice.ipynb) | Exercises on FSDP2, TND, memory policies, NPU converter, and sequence-length budgets | ✅ Published |

#### Chapter 7: Hands-On Wordle Training Backend Migration

Chapter 7 requires a single node with two Ascend NPUs. The environment setup cell fetches or reuses `cann-recipes-train` in the sibling directory, creates an isolated `.venv` with `uv`, and reuses or prepares the SFT model and Wordle parquet dataset. The three-step training run retains the model, dataset, batch size, sequence length, rollout, AgentLoop, GRPO, and reward function configurations from the beginner track.

| Notebook | Content | Status |
|---|---|---|
| [07.01 Chapter Introduction](07_torchtitan_wordle_training/07.01_chapter_intro.ipynb) | Practice objectives, training resources, and runtime requirements | ✅ Published |
| [07.02 Preparing Runtime Environment and Training Assets](07_torchtitan_wordle_training/07.02_prepare_backend.ipynb) | Install isolated backend environment and prepare SFT model and Wordle parquet | ✅ Published |
| [07.03 Confirming Training Configuration](07_torchtitan_wordle_training/07.03_confirm_configuration.ipynb) | Use `DRY_RUN` to verify TorchTitan, FSDP2, TND, and existing RL configs | ✅ Published |
| [07.04 Running Three Training Steps](07_torchtitan_wordle_training/07.04_run_three_steps.ipynb) | Complete 3 consecutive training steps with FSDP2 + TND | ✅ Published |
| [07.05 Chapter Practice](07_torchtitan_wordle_training/07.05_chapter_practice.ipynb) | Exercises on environment, configuration, and three-step training | ✅ Published |

#### Chapter 8: Training Backend Migration Summary

| Notebook | Content | Status |
|---|---|---|
| [08.01 Chapter Introduction](08_validation_and_troubleshooting/08.01_chapter_intro.ipynb) | Learning objectives and content outline | ✅ Published |
| [08.02 Backend Switch Summary](08_validation_and_troubleshooting/08.02_switch_summary.ipynb) | Migration steps, common issues, and performance metrics | ✅ Published |
| [08.03 Comprehensive Practice](08_validation_and_troubleshooting/08.03_chapter_practice.ipynb) | Comprehensive exercises on configuration, features, and practice | ✅ Published |

## References

- [Prime-RL Wordle Example](https://github.com/PrimeIntellect-ai/prime-rl/tree/main/examples/basic/wordle)
- [Verifiers Wordle Reward Source Code (Course Reference Version)](https://github.com/PrimeIntellect-ai/verifiers/blob/8d4b332477aea4a34bbf9fb821e3e3bc8b0e2e74/environments/wordle/wordle.py)
- [verl](https://github.com/volcengine/verl)
- [TorchTitan](https://github.com/pytorch/torchtitan)
- [TorchTitan-NPU](https://gitcode.com/cann/torchtitan-npu)
- [cann-recipes-train](https://gitcode.com/cann/cann-recipes-train)
