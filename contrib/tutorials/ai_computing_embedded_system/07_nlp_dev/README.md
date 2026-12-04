# Chapter 7. Speech and Language Processing

This chapter introduces speech processing and large language model deployment on Ascend. Use LoRA to fine-tune a model and deploy it at the edge.

## Lectures

| Lecture | Overview | Link |
| --- | --- | --- |
| Lecture 7. Speech and Language Processing | Speech systems, audio acquisition and preprocessing, speech recognition and synthesis, natural language understanding (NLU), LLM deployment on Ascend, speech processing labs, tuning, and configuration. | [Open](./Lecture7/Lecture7_intelligent_speech_nlp.ipynb) |

### Lecture Outline

- 1. Introduction to speech systems
- 2. Audio acquisition and preprocessing
- 3. Speech recognition and synthesis
- 4. Natural language understanding (NLU)
- 5. LLM deployment on Ascend
- 6. Hands-on speech processing on Ascend
- 7. Performance tuning and configuration

## Labs

| Lab | Overview | Environment | Link |
| --- | --- | --- | --- |
| Lab 7.1 Training a Lightweight Embedded LLM | Fine-tune Qwen1.5-0.5B-Chat with low-rank adaptation (LoRA), including dataset preparation, configuration, training, and evaluation. | CANNLab | [Open](./Lab7_1/lab7.1_cann_sandbox_lora_train.ipynb) |
| Lab 7.2 Deploying and Testing a Lightweight Embedded LLM | Deploy and test the LoRA-fine-tuned model from the training lab and verify inference. | CANNLab | [Open](./Lab7_2/lab7.2_cann_sandbox_lora_deploy.ipynb) |
| Lab 7.3 Deploying Qwen1.5-0.5B on Orange Pi | Export Qwen1.5-0.5B-Chat to ONNX, compile it to OM with ATC, and run inference with AscendCL. | Development board | [Open](./Lab7_3/lab7.3_nlp_deploy_orangepi.ipynb) |

## Slides

- [Chapter 7. Speech Systems Development (PDF)](https://www.qmpan.com/f/VwNosG/Chapter7_Intelligent_Speech_System_Development.pdf)
