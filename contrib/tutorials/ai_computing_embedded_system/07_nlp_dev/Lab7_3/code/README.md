# Lab 7.3 Source Code

This directory contains the Orange Pi deployment examples for Qwen1.5-0.5B. The scripts convert ONNX to OM, run edge inference with ACL, and provide a Gradio chat interface.

## Files

| File | Description |
| --- | --- |
| `convert_atc.sh` | Uses ATC to convert Qwen1.5-0.5B-Chat from ONNX to an offline OM model for Ascend 310B |
| `qwen1.5-0.5b-chat.py` | Loads the OM model through ACL on Ascend 310B, tokenizes with Transformers, generates autoregressively, and serves a Gradio interface |

## Subdirectories

- `onnx_export/` — Qwen ONNX files exported from CANNLab.
- `docx_images/` — Images for the documentation.
