# AI Application Development

This directory collects hands-on AI application examples built with CANNLab and Ascend NPUs. Each scenario covers data preparation, local model deployment, application integration, and validation. Developers can select and run a complete notebook for each scenario independently.

The current example builds a retrieval-augmented generation (RAG) question-answering system over a knowledge base. It ingests technical documents, builds a vector index with bge-m3 and FAISS, deploys Qwen3-8B on a local NPU, and verifies source citations and refusal behavior. More scenarios will be added to this directory.

## Audience

- Developers with basic Python and Jupyter Notebook experience.
- Developers who want to deploy local models and build applications in CANNLab.
- Application developers who want to use their own documents in a knowledge-base question-answering workflow.

## Examples

<table>
<tr><th align="left">Example</th><th align="left">Topics</th><th align="left">Run online</th><th align="left">Status</th></tr>
<tr><td><a href="./rag_knowledge_base.ipynb">RAG Knowledge-Base Question Answering</a></td><td>Document processing, vector retrieval, local Qwen3-8B serving, citations, and answer validation</td><td>Run in CANNLab (<a href="../../docs/CANNLab_env_experience_guide.md">environment setup guide</a>)</td><td>✅ Validated (A3)</td></tr>
</table>

## Hardware and Software Requirements

This configuration applies to the current RAG question-answering example. For detailed dependency versions, see the verified software baseline in the notebook.

| Item | Requirement |
| --- | --- |
| Validated hardware | CANNLab A3, one Ascend 910C NPU (2 chips, 128 GiB HBM). The example uses logical device `npu:0`. |
| Operating system / architecture | Ubuntu 24.04.3 LTS / aarch64 |
| CANN version | 9.1.0 |
| Python | 3.12.9 |
| PyTorch / torch-npu | 2.10.0+cpu / 2.10.0.post4 |
| Disk space | At least 35 GB available in `/mnt/workspace` |
| Network | Initial setup requires access to GitCode and ModelScope. Installing missing Python dependencies requires access to a package index. |

## Online Environment

| Environment | Image template | Python kernel | Instructions |
| --- | --- | --- | --- |
| CANNLab cloud development environment | `py3.12-A3-arm-vllm-20260928` | Python 3.12.9 with CANN 9.1.0, PyTorch 2.10.0+cpu, and torch-npu 2.10.0.post4 preinstalled | Create and connect to the environment using the [CANNLab environment setup guide](../../docs/CANNLab_env_experience_guide.md). |

The image and versions above describe the environment validated on 2026-09-29. Minimum compatible versions may differ. The `+cpu` suffix identifies the preinstalled PyTorch build. The accompanying `torch-npu` package provides NPU support.

1. Create the A3 environment in CANNLab and open this repository in WebIDE or VS Code.
2. Open [rag_knowledge_base.ipynb](./rag_knowledge_base.ipynb) and select the corresponding Python kernel.
3. Starting with the environment check, run the code cells in order to build the knowledge base, deploy the model, and run and validate questions and answers.
4. To use your own documents, follow the notebook instructions for replacing the sample knowledge documents.
5. When finished, run the stop-service cell at the end of the notebook to free the NPU memory used by the model service.

Model weights, sample documents, indexes, and logs are stored in `/mnt/workspace/rag_knowledge_base`. Data processing and inference run within the current instance without calls to external hosted LLM APIs.

## Directory Structure

```text
ai_application_development/
├── README.md                     # Overview, environment setup, and notebook link
└── rag_knowledge_base.ipynb       # Complete RAG question-answering example
```

## Feedback

If you encounter a problem, open an issue in this repository. Include the example name, runtime environment, failing notebook cell, and error message so the issue can be reproduced.
