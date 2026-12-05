#!/usr/bin/env python3
"""
E2E Correctness Test: NPU-resident Custom RoPE Operator

Loads the Qwen2.5-0.5B model onto NPU, replaces the native implementation with the
custom NPU-resident RoPE, and verifies forward pass correctness (token match).

Mechanism:
  - After model.to("npu"), all weights and activations reside on NPU
  - Monkey-patch apply_rotary_pos_emb → custom NPU-resident op
  - The custom op takes the zero-copy path via AutogradPrivateUse1 dispatch
    (x.data_ptr() passes NPU device pointers directly, without H2D/D2H)

Usage:
  cd ~/Projects/QwenRoPeCustomOpt
  bash scripts/run_test.sh tests/test_npu_e2e.py

Dependencies:
  - CANN 8.5 + torch_npu 2.10 (with working GE initialization)
  - Local model ~/Models/Qwen2.5-0.5B
"""

import os
import sys
from pathlib import Path

# ── Environment ────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _setup_env import auto_setup; auto_setup()

import torch
import torch_npu

from torch_extension import load_torch_ops


def test_e2e(model_path="~/Models/Qwen2.5-0.5B", prompt="The capital of France is"):
    """
    E2E correctness test:
    1. Load model onto NPU
    2. Run native NPU RoPE forward pass and record output token
    3. Monkey-patch with custom NPU-resident RoPE
    4. Load model onto NPU again (fresh instance), run forward pass, and compare tokens

    Returns: (passed: bool, native_token: str, custom_token: str, native_ms: float, custom_ms: float)
    """

    # ── Lazy import to avoid errors when CANN is not yet sourced ──
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers.models.qwen2.modeling_qwen2 as mq

    load_torch_ops()

    # ── Load tokenizer ──
    mp = os.path.expanduser(model_path)
    if not Path(mp).exists():
        raise FileNotFoundError(f"Model not found: {mp}")
    print(f"[Model] {mp}")

    tokenizer = AutoTokenizer.from_pretrained(mp, trust_remote_code=True, local_files_only=True)
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to("npu")
    seq_len = input_ids.shape[1]
    print(f"[Input] seq={seq_len}  prompt='{prompt}'")

    # ── Native NPU RoPE ──
    print("[Native] Loading model onto NPU ...")
    t0 = __import__("time").perf_counter()
    m_native = AutoModelForCausalLM.from_pretrained(
        mp, torch_dtype=torch.float32,
        trust_remote_code=True, local_files_only=True,
    ).eval().to("npu")

    with torch.no_grad():
        logits_native = m_native(input_ids).logits
    torch_npu.npu.synchronize()
    dt_native = (__import__("time").perf_counter() - t0) * 1000

    token_native = tokenizer.decode([torch.argmax(logits_native[0, -1]).item()])
    print(f"  token='{token_native}'  elapsed={dt_native:.0f}ms")
    del m_native

    # ── Custom NPU-resident RoPE ──
    print("[Custom] Registering NPU-resident RoPE operator ...")

    # Get custom operator + warmup (absorbs ~850ms initial dispatcher overhead)
    rope_qk = torch.ops.qwen_rope_custom_opt.rope_qk_compact
    rope_qk(
        torch.randn(56, 64, device="npu"),
        torch.randn( 8, 64, device="npu"),
        torch.randn( 4, 64, device="npu"),
        torch.randn( 4, 64, device="npu"),
        4, 14, 2,
    )

    # Custom RoPE wrapper — adapts to legacy Qwen2Attention API
    #   apply_rotary_pos_emb(q, k, cos, sin, position_ids=None)
    #   q: [batch, num_heads, seq_len, head_dim]
    #   k: [batch, num_kv_heads, seq_len, head_dim]
    def custom_rope(q, k, cos, sin, unsqueeze_dim=1):
        head_dim = cos.shape[-1]
        q_heads = q.shape[1]
        k_heads = k.shape[1]
        seq = q.shape[2]

        # Flatten → [tokens, head_dim]
        cos_f = cos.reshape(-1, head_dim).contiguous()
        sin_f = sin.reshape(-1, head_dim).contiguous()
        q_f = q.reshape(-1, head_dim).contiguous()
        k_f = k.reshape(-1, head_dim).contiguous()

        # Invoke custom NPU-resident fused QK RoPE
        # ★ All tensors reside on NPU → AutogradPrivateUse1 dispatch → zero H2D/D2H
        q_rope, k_rope = rope_qk(q_f, k_f, cos_f, sin_f, seq, q_heads, k_heads)

        return q_rope.view_as(q), k_rope.view_as(k)

    # Monkey-patch global apply_rotary_pos_emb
    mq.apply_rotary_pos_emb = custom_rope

    print("[Custom] Loading model onto NPU ...")
    t0 = __import__("time").perf_counter()
    m_custom = AutoModelForCausalLM.from_pretrained(
        mp, torch_dtype=torch.float32,
        trust_remote_code=True, local_files_only=True,
    ).eval().to("npu")

    with torch.no_grad():
        logits_custom = m_custom(input_ids).logits
    torch_npu.npu.synchronize()
    dt_custom = (__import__("time").perf_counter() - t0) * 1000

    token_custom = tokenizer.decode([torch.argmax(logits_custom[0, -1]).item()])
    print(f"  token='{token_custom}'  elapsed={dt_custom:.0f}ms")
    del m_custom

    # ── Results ──
    passed = token_native == token_custom
    print(f"\n{'─' * 50}")
    print(f"  Native token:   {token_native}")
    print(f"  Custom token:   {token_custom}")
    print(f"  Token match:    {'✅ PASS' if passed else '❌ FAIL'}")
    print(f"{'─' * 50}")

    return passed, token_native, token_custom, dt_native, dt_custom


def main():
    print("=" * 60)
    print("  NPU-Resident RoPE E2E Correctness Test")
    print("=" * 60)

    try:
        passed, _, _, _, _ = test_e2e()
        sys.exit(0 if passed else 1)
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
