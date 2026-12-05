#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen1.5-0.5B-Chat Inference Script on Ascend 310B (Orange Pi)
==============================================================
Features:
  1. Load the ATC-converted .om model using ACL (Ascend Computing Language)
  2. Encode and decode input text using the Transformers tokenizer
  3. Perform conversational inference via autoregressive generation
  4. Serve an interactive Web chat UI via Gradio (http://127.0.0.1:7860)

Runtime Environment:
  - Hardware: Ascend Orange Pi (Ascend 310B)
  - OS: Ubuntu 22.04
  - Software: CANN 9.0, Python 3.8+, acl, transformers, gradio, numpy

Usage:
  python3 qwen1.5-0.5b-chat.py
  Then open http://127.0.0.1:7860 in your browser
"""

import os
import sys
import time
import numpy as np

import acl

from transformers import AutoTokenizer

import gradio as gr


# ==================== Configuration Parameters ====================

OM_MODEL_PATH = "./om_export/qwen_merged.om"

TOKENIZER_PATH = "./Qwen1.5-0.5B-Chat"

SEQ_LEN = 32

MAX_NEW_TOKENS = 28

DEVICE_ID = 0

PORT = 7860

INPUT_DTYPE = np.int64

OUTPUT_DTYPE = np.float32


# ==================== ACL Model Inference Class ====================

class ACLInference:
    """
    pyACL-based model inference wrapper class.
    Handles ACL environment initialization, model loading, dataset creation,
    inference execution, and resource release.
    """

    def __init__(self, model_path, device_id=0):
        self.device_id = device_id
        self.model_path = model_path
        self.model_id = None
        self.model_desc = None
        self.context = None
        self._init_acl()
        self._load_model()

    def _init_acl(self):
        """Initialize the ACL runtime environment."""
        ret = acl.init()
        if ret != 0:
            raise RuntimeError("acl.init failed, ret={}".format(ret))

        ret = acl.rt.set_device(self.device_id)
        if ret != 0:
            raise RuntimeError("acl.rt.set_device failed, ret={}".format(ret))

        self.context, ret = acl.rt.create_context(self.device_id)
        if ret != 0:
            raise RuntimeError("acl.rt.create_context failed, ret={}".format(ret))

        print("[ACL] Environment initialized successfully, device_id={}".format(self.device_id))

    def _load_model(self):
        """Load the .om offline model and retrieve model description metadata."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError("Model file does not exist: {}".format(self.model_path))

        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        if ret != 0:
            raise RuntimeError("acl.mdl.load_from_file failed, ret={}".format(ret))

        self.model_desc = acl.mdl.create_desc()
        ret = acl.mdl.get_desc(self.model_desc, self.model_id)
        if ret != 0:
            raise RuntimeError("acl.mdl.get_desc failed, ret={}".format(ret))

        self.input_num = acl.mdl.get_num_inputs(self.model_desc)
        self.output_num = acl.mdl.get_num_outputs(self.model_desc)

        self.input_sizes = []
        for i in range(self.input_num):
            size = acl.mdl.get_input_size_by_index(self.model_desc, i)
            self.input_sizes.append(size)

        self.output_sizes = []
        for i in range(self.output_num):
            size = acl.mdl.get_output_size_by_index(self.model_desc, i)
            self.output_sizes.append(size)

        print("[ACL] Model loaded successfully: {}".format(self.model_path))
        print("[ACL] Number of inputs={}, Number of outputs={}".format(self.input_num, self.output_num))
        for i in range(self.input_num):
            print("[ACL]   input[{}] size={} bytes".format(i, self.input_sizes[i]))
        for i in range(self.output_num):
            print("[ACL]   output[{}] size={} bytes".format(i, self.output_sizes[i]))

    def _create_dataset(self, buffers_info):
        """
        Create an ACL dataset.
        buffers_info: [(data_bytes, size), ...] or [(None, size), ...] (allocate only without copying)
        Returns: (dataset, device_ptrs)
        """
        dataset = acl.mdl.create_dataset()
        device_ptrs = []
        for data_bytes, size in buffers_info:
            device_ptr, ret = acl.rt.malloc(size, 0)
            if ret != 0:
                raise RuntimeError("acl.rt.malloc failed, ret={}".format(ret))
            device_ptrs.append(device_ptr)

            if data_bytes is not None:
                host_ptr = acl.util.numpy_to_ptr(data_bytes)
                ret = acl.rt.memcpy(device_ptr, size, host_ptr, size, 1)
                if ret != 0:
                    raise RuntimeError("acl.rt.memcpy H2D failed, ret={}".format(ret))

            data_buf = acl.create_data_buffer(device_ptr, size)
            _, ret = acl.mdl.add_dataset_buffer(dataset, data_buf)
            if ret != 0:
                raise RuntimeError("acl.mdl.add_dataset_buffer failed, ret={}".format(ret))

        return dataset, device_ptrs

    def _destroy_dataset(self, dataset):
        """Destroy the ACL dataset and release device memory."""
        num = acl.mdl.get_dataset_num_buffers(dataset)
        for i in range(num):
            buf = acl.mdl.get_dataset_buffer(dataset, i)
            device_ptr = acl.get_data_buffer_addr(buf)
            if device_ptr:
                acl.rt.free(device_ptr)
            acl.destroy_data_buffer(buf)
        acl.mdl.destroy_dataset(dataset)

    def infer(self, input_arrays):
        """
        Execute model inference.
        input_arrays: [np.ndarray, ...] list of input NumPy arrays
        Returns: [np.ndarray, ...] list of output NumPy arrays (raw bytes)
        """
        acl.rt.set_context(self.context)

        input_info = []
        for arr in input_arrays:
            input_info.append((arr, arr.nbytes))

        input_dataset, _ = self._create_dataset(input_info)

        output_info = [(None, size) for size in self.output_sizes]
        output_dataset, output_ptrs = self._create_dataset(output_info)

        ret = acl.mdl.execute(self.model_id, input_dataset, output_dataset)
        if ret != 0:
            raise RuntimeError("acl.mdl.execute failed, ret={}".format(ret))

        outputs = []
        for i in range(self.output_num):
            buf = acl.mdl.get_dataset_buffer(output_dataset, i)
            data_ptr = acl.get_data_buffer_addr(buf)
            data_size = acl.get_data_buffer_size_v2(buf)

            output_bytes = np.zeros(data_size, dtype=np.uint8)
            host_ptr = acl.util.numpy_to_ptr(output_bytes)
            ret = acl.rt.memcpy(host_ptr, data_size, data_ptr, data_size, 2)
            if ret != 0:
                raise RuntimeError("acl.rt.memcpy D2H failed, ret={}".format(ret))
            outputs.append(output_bytes)

        self._destroy_dataset(input_dataset)
        self._destroy_dataset(output_dataset)

        return outputs

    def get_output_array(self, output_bytes, dtype=np.float32):
        """Convert raw output bytes to a NumPy array."""
        return np.frombuffer(output_bytes.tobytes(), dtype=dtype)

    def __del__(self):
        """Release ACL resources."""
        try:
            if self.model_id is not None:
                acl.mdl.unload(self.model_id)
            if self.model_desc is not None:
                acl.mdl.destroy_desc(self.model_desc)
            if self.context is not None:
                acl.rt.destroy_context(self.context)
            acl.rt.reset_device(self.device_id)
            acl.finalize()
            print("[ACL] Resources released")
        except Exception:
            pass


# ==================== Qwen Chat Generator Class ====================

class QwenGenerator:
    """
    Qwen1.5-0.5B-Chat conversational generator.
    Handles chat prompt construction, tokenization, autoregressive generation, and decoding.
    """

    def __init__(self, model, tokenizer, seq_len, max_new_tokens):
        self.model = model
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.max_new_tokens = max_new_tokens

        self.eos_token_id = tokenizer.eos_token_id
        if self.eos_token_id is None:
            self.eos_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

        self.needs_position_ids = (model.input_num >= 3)

        self.pad_token_id = tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = tokenizer.eos_token_id

        print("[Qwen] eos_token_id={}, pad_token_id={}".format(
            self.eos_token_id, self.pad_token_id))
        print("[Qwen] Model input count={}, requires position_ids={}".format(
            model.input_num, self.needs_position_ids))

    def _build_chat_prompt(self, message, history):
        """
        Build a ChatML-formatted conversation prompt.
        history: [(user_msg, assistant_msg), ...] conversation history
        message: current user input
        """
        messages = []
        for user_msg, assistant_msg in history:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": assistant_msg})
        messages.append({"role": "user", "content": message})

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        return prompt

    def _prepare_inputs(self, token_ids):
        """
        Convert token ID list to model input tensors (left-padded to seq_len).
        Returns: [input_ids, attention_mask] or [input_ids, attention_mask, position_ids]
        """
        tokens = token_ids[-self.seq_len:]
        actual_len = len(tokens)
        pad_len = self.seq_len - actual_len

        padded_ids = np.array(
            [self.pad_token_id] * pad_len + tokens,
            dtype=INPUT_DTYPE
        ).reshape(1, self.seq_len)

        attention_mask = np.array(
            [0] * pad_len + [1] * actual_len,
            dtype=INPUT_DTYPE
        ).reshape(1, self.seq_len)

        inputs = [padded_ids, attention_mask]

        if self.needs_position_ids:
            position_ids = np.array(
                [0] * pad_len + list(range(actual_len)),
                dtype=INPUT_DTYPE
            ).reshape(1, self.seq_len)
            inputs.append(position_ids)

        return inputs

    def generate(self, message, history):
        """
        Autoregressively generate a chat response (generator function for streaming output).
        message: user input text
        history: conversation history list [(user, assistant), ...]
        yield: progressively generated response text
        """
        prompt = self._build_chat_prompt(message, history)
        prompt_ids = self.tokenizer.encode(prompt)

        print("[Qwen] Prompt token count={}, generating up to {} tokens".format(
            len(prompt_ids), self.max_new_tokens))

        all_tokens = list(prompt_ids)
        generated_tokens = []
        response_text = ""

        for step in range(self.max_new_tokens):
            inputs = self._prepare_inputs(all_tokens)

            outputs = self.model.infer(inputs)

            logits = self.model.get_output_array(outputs[0], dtype=OUTPUT_DTYPE)

            output_element_count = logits.size
            vocab_size = output_element_count // self.seq_len
            logits = logits.reshape(self.seq_len, vocab_size)

            next_token = int(np.argmax(logits[-1]))

            if next_token == self.eos_token_id:
                print("[Qwen] Generation finished (EOS), total tokens generated={}".format(len(generated_tokens)))
                break

            generated_tokens.append(next_token)
            all_tokens.append(next_token)

            new_text = self.tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True
            )

            if new_text != response_text:
                response_text = new_text
                yield response_text

        if not response_text:
            response_text = "(The model did not generate a valid response; please try shortening your input or retrying)"
            yield response_text

        print("[Qwen] Final response: {}".format(response_text[:100]))


# ==================== Gradio Web Interface ====================

def create_interface(generator):
    """
    Create the Gradio chat interface.
    Includes: chatbot display, message textbox, Examples, and Submit/Retry/Undo/Clear buttons.
    """
    examples = [
        "Hello, please introduce yourself",
        "What is artificial intelligence?",
        "Please write a short poem about spring",
        "What is 1+1?",
        "Please explain what deep learning is in one sentence",
    ]

    custom_css = """
    .gradio-container {
        max-width: 800px !important;
    }
    #component-0 {
        border-radius: 12px;
    }
    """

    demo = gr.ChatInterface(
        fn=generator.generate,
        title="Qwen1.5-0.5B-Chat Ascend 310B Inference",
        description=(
            "Inference on Ascend Orange Pi (Ascend 310B) Embedded Platform | "
            "Model: Qwen1.5-0.5B-Chat | "
            "Framework: CANN ACL + OM Offline Model"
        ),
        examples=examples,
        theme=gr.themes.Soft(),
        css=custom_css,
        retry_btn="retry",
        undo_btn="undo",
        clear_btn="clear",
        textbox=gr.Textbox(
            placeholder="Type a message...",
            scale=7,
            lines=2,
        ),
        submit_btn="Submit",
    )

    return demo


# ==================== Main Function ====================

def main():
    print("=" * 60)
    print("Qwen1.5-0.5B-Chat Ascend 310B (Orange Pi) Inference Service")
    print("=" * 60)

    print("\n[1/3] Initializing ACL and loading .om model...")
    print("      Model path: {}".format(OM_MODEL_PATH))
    model = ACLInference(OM_MODEL_PATH, device_id=DEVICE_ID)

    print("\n[2/3] Loading Qwen tokenizer...")
    print("      Tokenizer path: {}".format(TOKENIZER_PATH))
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_PATH,
        trust_remote_code=True
    )

    generator = QwenGenerator(
        model=model,
        tokenizer=tokenizer,
        seq_len=SEQ_LEN,
        max_new_tokens=MAX_NEW_TOKENS
    )

    print("\n[3/3] Starting Gradio Web service...")
    demo = create_interface(generator)

    print("\n" + "=" * 60)
    print("Service started!")
    print("Open in your browser: http://127.0.0.1:{}".format(PORT))
    print("Press Ctrl+C to stop the service")
    print("=" * 60 + "\n")

    demo.launch(
        server_name="0.0.0.0",
        server_port=PORT,
        share=False,
        inbrowser=False,
    )


if __name__ == "__main__":
    main()
