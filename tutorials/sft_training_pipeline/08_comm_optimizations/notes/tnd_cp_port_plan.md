# TND + CP Porting Schedule (Internal Engineering Doc, Not Student-Facing)

> ## ⚠️ Correction Log (2026-09-16)
>
> An earlier version of this document was based on an **incorrect proxy assumption**: it assumed that `cp=2` would degenerate the FSDP mesh to size 1 (leaving parameters/gradients/optimizer states unsharded), leading to the conclusion that "CP2 incurs ~17 GiB of extra fixed state → the two capacity walls nearly coincide on 2 cards → capacity experiments require 4 cards." **That conclusion is invalidated.**
>
> Fact: TorchTitan's legacy path **folds `dp_shard` and `cp` into the same FSDP mesh**:
>
> ```python
> # torchtitan/distributed/parallel_dims.py
> fsdp = self.dp_shard * self.cp          # Both pinned 2807d3f and older pin ac13e53 follow this rule
> expected_sizes["fsdp"] = self.dp_shard * self.cp
> ```
>
> Measured (2 cards, current version): for `dp_shard=1, cp=2`, active meshes = `['loss', 'cp', 'fsdp']`, **`fsdp_size = 2`**; for `dp_shard=2, cp=1`, it is also 2. Therefore, parameters, gradients, and optimizer states under CP2 are sharded as usual, with fixed state ≈ `19.0/2 = 9.5 GiB/rank`, identical to no-CP.
>
> Impact: Section 08.02's statement that "both tracks have FSDP degree 2" is correct; the original Section 08.03 claim that "CP2 with `dp_shard=1` takes ~19.0 GiB/rank / adds 9.5 GiB of fixed state" was incorrect and has been corrected in the notebook. **The conclusion from the earlier reference data (CP2 runnable, no-CP OOM) still holds; 4 cards are not required.**

## 1. Current Status and Evidence (2026-09-16, wordle-latest @ `0ea4b8d` + torchtitan `2807d3f`)

| Track | Status | Evidence |
|---|---|---|
| `sft_qwen3_1_7b_wordle_tnd` + `cp=1` | ✅ Working | Completed 10 steps at `S=16,384`; peak active 28.30 GiB / reserved 32.58 GiB (identical across both ranks, with profiler enabled) |
| `sft_qwen3_1_7b_wordle_tnd` + `cp=2` | ❌ Fails at launch | `NotImplementedError: Context Parallel only supports SDPA and FlexAttention. Varlen attention is not supported with CP.` |
| `sft_qwen3_1_7b_wordle` (flex) + `cp=2` | ✅ Working | Upstream K/V all-gather CP, completed 2 steps; flex has very low efficiency on NPU (MFU ≈ 2%), useful only as a capability probe |
| SDPA + Ulysses (repo code) | ⚠️ Unreachable | `get_attention_config` only provides `flex / flex_flash / varlen`; SDPA cannot consume per-document positions |

Two hard gates (in the pinned version):

- `torchtitan/models/qwen3/model.py:91` — in `update_from_config`, `cp>1` with `inner_attention` being `VarlenAttention.Config` raises `NotImplementedError`.
  This runs **before** overrides (`torchtitan/trainer.py:348` calls `update_from_config`, whereas `apply_overrides` runs at `:355`).
- `torchtitan/distributed/context_parallel/api.py:103` — `apply_cp_to_forward` raises `NotImplementedError` for `VarlenAttention`.

## 2. Reference Implementations (Already in Repo, Same Architecture)

| File | Role |
|---|---|
| `torchtitan_npu/override/qwen3_5/varlen_attention.py` (`asc_cp`) | CP-aware TND attention: GQA repeat → `exchange_sequence_heads` → FA v3 (global `actual_seq_qlen`) → `head_to_sequence_shard` |
| `torchtitan_npu/override/qwen3_5/parallelize.py` | `exchange_sequence_heads` / `head_to_sequence_shard` (DTensor `Shard(seq) ↔ Shard(head)` redistribution), `build_sequence_metadata` (rebuilds global `cu_seq` from `CPVarlenMetadata`), `parallelize_qwen3_5_cp` (attaches mesh + metadata pre-hook + AC/compile/FSDP) |
| `torchtitan_npu/patches/torchtitan/distributed/context_parallel.py` + `varlen_cp.py` | Implements the varlen branch of `cp_shard` as `CPVarlenMetadata` (half of upstream PR #3430, consumed by DeepSeek-V3.2/V4) |
| `torchtitan_npu/override/deepseek_v3_2/sparse_attn/ascendc.py` | Alternative approach (Q sharding + K/V all-gather, indexing K via `k_global_gather_indices`) |

**Earlier version (source of 08.03 reference data, no longer in current repo)**: `torchtitan_npu/models/common/npu_varlen_attention.py` (`NPUVarlenAttention`), `torchtitan_npu/distributed/context_parallel/npu_varlen_cp.py` (`NPUVarlenUlyssesCP` + `_varlen_cp_mask_handler`), `torchtitan_npu/models/qwen3/tnd_config.py` (bypassing upstream VarLen+CP validation).

Upstream status: PR #3430 is **still unmerged** as of torchtitan main tip `8f0e856` (no `varlen_cp.py` under `context_parallel/`).

## 3. Change List

### M1: Extract Shared Ulysses Utilities (~0.5 days)

- Move `exchange_sequence_heads` / `head_to_sequence_shard` / `sequence_to_head_shard` / `build_sequence_metadata` from `override/qwen3_5/parallelize.py` to a shared module (suggested: `torchtitan_npu/models/common/ulysses.py`), shared by qwen3_5 and qwen3; retain re-exports in the original location.
- Generalize `build_sequence_metadata`: Qwen3 metadata fields are `cu_seq_q/cu_seq_k`, whereas Qwen3.5 uses `actual_seq_qlen`; unify the return value to `(cu_seqlens, cu_seqlens_cpu, actual_seq)`.

### M2: CP-Aware TND Attention (~0.5 days)

- Add a CP branch inside `torchtitan_npu/override/qwen3/varlen_attention.py` (or add an `asc_cp` override): `context_parallel_mesh` is injected by parallelize, leaving `cp=1` behavior unchanged; forward order = GQA handling → `exchange_sequence_heads` → BSND→TND → FA v3 (global `actual_seq`, `sparse_mode=7`) → `head_to_sequence_shard`.
- Metadata must accept both `VarlenMetadata` (no-CP) and `CPVarlenMetadata`/`QwenCPMetadata` (CP), asserting in debug mode that global `cu_seq` matches across both ranks.
- `n_kv=8, cp=2` divides evenly so no `repeat_interleave` is needed; only required when `cp>8` (following qwen3_5).

### M3: Parallelize Wiring (~0.5 days)

Add a varlen branch to `parallelize_qwen3` in `torchtitan_npu/models/qwen3/parallelize.py` (isomorphic to the existing SDPA branch): (1) inject `context_parallel_mesh`; (2) register metadata pre-hook (reconstructing global `cu_seq`); (3) temporarily stub out `_upstream.apply_cp_to_forward` to avoid the `api.py:103` error; (4) delegate FSDP/TP/AC/compile to upstream (**do not** copy qwen3_5's hand-written FSDP). The FSDP mesh is computed upstream as `dp_shard × cp`, so CP2 shards automatically with no extra handling.

### M4: Bypass Model-Level Gate (~0.2 days)

- A patch is required: this gate executes before overrides, and the attention Config cannot be replaced with a non-`VarlenAttention.Config` subclass (`Decoder.get_attention_masks` relies on that `isinstance` check).
- Implementation: `torchtitan_npu/models/qwen3/cp_support.py` provides `allow_varlen_cp()` (wrapping `update_from_config` to swallow that `NotImplementedError` only when `inner_attention` is `AscVarlenAttention.Config`), explicitly invoked by the CP recipe.

### M5: Recipe and Parameters (~0.2 days)

- Add `sft_qwen3_1_7b_wordle_tnd_cp()`: set `context_parallel_load_balancer = None` (keeping the sequence in original order after Ulysses exchange; only flex's BlockMask uses `ptrr`) + register `parallelize_fn` and the `asc_cp` override.
- Do not change the default behavior of `sft_qwen3_1_7b_wordle_tnd()`.

## 4. Correctness Verification Checklist (Preventing Silent Errors)

| Level | Check | Criterion |
|---|---|---|
| Unit | Same packed input: `cp=1` TND attention vs. `cp=2` exchange+TND | `allclose` after gathering back (within bf16 tolerance) |
| Unit | Global `cu_seq` across both CP ranks | Bitwise identical; segment count matches dataloader replay |
| Training | First-step loss of `cp=2` vs. `cp=1` with same data and seed | Same order of magnitude |
| Training | 10-step loss / grad_norm | Finite, no NaN/Inf |
| Trace | Input Dims of `npu::npu_fusion_attention_v3` | `[B×S, heads/C, D]` (token dim remains global, head dim halved) |
| Trace | Communication | Presence of `c10d::alltoall_base_` or collective corresponding to DTensor redistribution |
| Regression | 08.03 profiling command | Transitions from `NotImplementedError` to entering the training loop cleanly |

## 5. Capacity Comparison (Corrected)

A **valid CP2 equivalent proxy** must simultaneously match CP2's **FSDP degree (`dp_shard × cp`)** and **per-rank token count**. Thus, the proxy for target point `S=32768, LBS=4, GBS=8, cp=2, dp_shard=1` (65,536 tokens/rank, fsdp=2) is `S=32768, LBS=2, GBS=4, dp_shard=2, cp=1` (65,536 tokens/rank, fsdp=2).

Measured data (TND, bf16, profiler off; `memory` is the step-level log reading):

| Configuration | Tokens per Rank | Basis | Result |
|---|---:|---|---|
| `S=16384, LBS=2, dp_shard=2` | 32,768 | 2-step step 1 / 10-step steady state | 25.59 / 33.46 GiB |
| `S=32768, LBS=2, dp_shard=2` | 65,536 | 2-step step 1 | 39.93 GiB |
| `S=20480, LBS=4, dp_shard=2` | 81,920 | 10-step steady state | 53.31 GiB |
| `S=32768, LBS=3, dp_shard=2` | 98,304 | 2 steps | ❌ OOM (active 46.83 GiB when requesting 9.28 GiB) |

(Several **invalid proxy** measurements also exist—single-card unsharded, `dp_replicate=2` (uses HSDP, resident model 8.46 GiB)—which alter the FSDP degree and cannot represent CP2; retained only as discarded records.)

**Conclusion**: Under the valid proxy, at `S=32768, LBS=4`, CP2 (65,536 tokens/rank) ≈ 39.93 + ~7 (steady-state delta, measured +6.9 to +7.9 on the same basis) + 0.3–1.0 (AllToAll buffer) ≈ **47–48 GiB < 61.27 GiB → runnable**; no-CP on the same workload (131,072 tokens/rank, extrapolated ≈ 68.6 GiB) → **OOM**. This agrees with the earlier reference data; **4 cards are not required**.

**TODO**: Once the MVP is complete, re-measure this point with true CP2, replace the 47–48 GiB projection with actual measurements, and record AllToAll event counts and non-overlapped communication.

## 6. Schedule and Risks

| Milestone | Scope | Estimate |
|---|---|---|
| M1 | Extract Ulysses utilities + generalize metadata | 0.5 days |
| M2–M4 | Attention / parallelize / gate | 0.7 days |
| M5 | Recipe and parameters | 0.2 days |
| V1 | Correctness and regression verification (2 cards) | 0.5–1 day |
| V2 | Capture dual-rank peak memory of true CP2 at `S=32768, LBS=4` | 0.3 days |
| D1 | Backfill 08.02/08.03 with real measurements (replacing legacy reference data) | 0.5 days |

Risks and mitigations:

- **AllToAll support for DTensor redistribution on NPU**: Verify `Shard(1) ↔ Shard(2)` first with a small 2-card script; if it fails, fall back to explicit `dist.all_to_all` (as in the legacy `npu_varlen_cp.py`).
- **Silent numerical errors**: Boundary bugs in Ulysses+varlen do not raise exceptions—they merely degrade loss; the unit-level comparison in §4 is mandatory.
- **Conflicts after upstream PR #3430 merges**: This port overlaps with its backport; once merged, remove the backport and re-verify `cp_shard`.
- **Rollback**: All changes are isolated to the `cp>1` branch and a standalone recipe.

## 7. On "Whether Qwen3.5's CP Can Be Reused Directly" (Verified)

**Utility functions can be reused directly; the full 3.5 CP path cannot.**

1. **Directly reusable**: `exchange_sequence_heads` / `head_to_sequence_shard` / `sequence_to_head_shard` / `QwenCPMetadata` / `build_sequence_metadata` are model-agnostic. Verified with 2-process CPU/gloo: `exchange_sequence_heads` transforms `[B, S/C, H, D]` to `[B, S, H/C, D]` bitwise identically to head-sharding the full tensor, and the inverse `head_to_sequence_shard` has zero error.
2. **Not directly usable (gate)**: Adding `asc_cp` to the Qwen3 recipe's `override.imports` fails under both execution orders—the real trainer order (`update_from_config` first) is blocked; running `apply_overrides` first (changing `inner_attention` to `qwen3_5.varlen_attention.Config`) is **still** blocked because it is also a subclass of `VarlenAttention.Config`.
3. **Not directly usable (different metadata contract)**: 3.5's attention reads `attention_masks.actual_seq_qlen`, whereas Qwen3's `VarlenMetadata` has fields `(cu_seq_q, cu_seq_k, max_q, max_k, cu_seq_q_host)` without that field; it must be paired with 3.5's own `build_sequence_metadata` pre-hook.
4. **Not directly usable (parallelize coupled to model structure)**: `parallelize_qwen3_5_cp` directly manipulates `block.attn / block.full_attn` (hybrid linear attention) and `model.vision_encoder`, and hand-writes AC/compile/FSDP; Qwen3 should instead add a varlen branch inside `parallelize_qwen3` + stub out `apply_cp_to_forward`, leaving the rest to upstream.
