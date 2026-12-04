# MuduoXinyu Upstream and Candidate Provenance

## Upstream Repository

- Repository: `https://gitcode.com/fffjjjlll1005/muduoXinyu`
- License: MIT (see `LICENSE-MuduoXinyu` in this directory, Copyright (c) 2025 BNU-SYS)
- Baseline commit (Path A in the course comparison):
  `60c6371cd30894d9896dfa979b86c6f892b6cbda`

## Candidate Provenance

- Candidate archive SHA256:
  `6c33c9a296d6b12ddc041099327fc8c443709c314f02bf7ccedb615c3c477a33`
- SHA256 of `src/backend/npuBackend.cpp` after applying the patch:
  `3dbe660a5933584fc9d434100ea4dc5c1600186a494b46df96da6aea55612126`
- Current SHA256 of `patch/muduoxinyu_flashattention_v1.patch`:
  `ecb725364fb9ecfae8ee1b4530890438af88164c244fd730b778a19773e6223a`
- The patch comes from a candidate worktree verified on hardware. On 2026-08-15, the condensed patch was found to lack
  an earlier staged prerequisite diff and could not apply to its stated baseline. The preserved Git blobs were used
  to reconstruct a self-contained six-file patch from baseline to validated candidate. A fresh baseline worktree was used to run
  `git apply --check`, apply the patch, and verify the `npuBackend.cpp` SHA256 above. This verified patch consistency.
  Device performance requires a separate NPU run.

## Patch Contents (Six Files)

| File | Changes |
|--|--|
| `src/backend/npuBackend.cpp` | Path B preparation and attention calls (`prepareFlashAttention` and `attentionAllHeadsFlashDevice`), persistent FP16 KV cache, four `aclnnCast` calls per layer and step, counters and markers |
| `src/backend/npuBackend.hpp` | Interface declarations and private members |
| `src/infer/infer.cpp` | Path B initialization and argument validation. `--useNpuFlashAttention` requires `--backend npu --enableDeviceOpt`. |
| `src/model/model.cpp` | Defaults `useNpuFlashAttention` to false |
| `src/model/model.hpp` | Adds the `useNpuFlashAttention` member |
| `src/model/modelForwardOpt.cpp` | Selects A or B in forward. Path B skips FP32 KV writes and decomposed attention. |

## Validation Scope

- The course supplies the patch, runner, and log analyzer. Benchmark conclusions require a current hardware run.
- Obtain the model, tokenizer, and any build artifacts separately.
- Use `apply_patch.sh` to verify the patched `npuBackend.cpp` SHA256.
- Before any benchmark, `run_ab_benchmark.sh` reads the baseline commit
  `60c6371cd30894d9896dfa979b86c6f892b6cbda`, patch SHA256, and candidate `npuBackend.cpp`
  SHA256 from `apply_patch.sh`. It verifies HEAD and both file hashes against those values.
  The tracked diff (`git diff --binary
  --no-ext-diff`) must match the patch byte for byte. The required nonempty `--build-log` and binary must
  be at least as recent as the latest affected tracked source. The binary, model, and tokenizer paths,
  sizes, and SHA256 digests are recorded in `run_manifest.json` along with copies of the log and diff. Missing or mismatched
  evidence causes a nonzero exit before the benchmark and prevents a `RUN_AB=PASS` result. These checks bind build provenance.
  Reproducible builds require separate verification.
- The historical performance data correspond to the candidate hash and the Ascend 910B3 / CANN 9.0.0 environment verified on 2026-08-07.
  Re-run benchmarks for other environments.
