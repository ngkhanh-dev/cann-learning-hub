# MuduoXinyu A/B Tools

| File | Purpose |
|---|---|
| `apply_patch.sh` | Apply the FlashAttention patch with validation |
| `run_ab_benchmark.sh` | Run Path A and Path B smoke tests and benchmarks |
| `analyze_results.py` | Verify functionality and compute mean, CV, and the B/A difference |
| `patch/muduoxinyu_flashattention_v1.patch` | Candidate FlashAttention patch |

```bash
npu-smi info
git -C <repo> rev-parse HEAD
bash apply_patch.sh --muduo-root <repo> --check-only
bash apply_patch.sh --muduo-root <repo>
make -C <repo> npu ASCEND_PATH="${ASCEND_HOME:-${ASCEND_HOME_PATH:-${ASCEND_PATH:?Set ASCEND_HOME}}}" 2>&1 | tee "$PWD/build.log"
bash run_ab_benchmark.sh --muduo-root <repo> --model <model> \
  --tokenizer <tokenizer> --output-dir <new-output-dir> --build-log "$PWD/build.log"
```

Use `tee` to capture build stdout and stderr. Pass the required `--build-log <file>` to
`run_ab_benchmark.sh` to tie the executable to the current build log and source evidence.

Use a disposable MuduoXinyu working copy with HEAD at the exact course baseline, a clean worktree before applying the patch, and no stale
`muduoXinyu` executable. The scripts leave reset, clean, and checkout to the operator and reject repeated patch application.

Obtain the model and tokenizer from the same authorized lab assets. Record absolute paths,
sizes, and SHA256 digests before starting and choose a new output directory. The runner executes smoke A→B and performance B→A and saves:

- `run_manifest.json`: commit, baseline commit, tracked diff SHA256 (matching the course patch), patch SHA256, hashes of
  `src/backend/npuBackend.cpp/.hpp`, binary path, size, SHA256 and mtime, model and
  tokenizer paths, sizes and SHA256 digests, CANN path, ATC version, and execution order.
- `commands.log`, `exit_codes.log`, and `device_info.txt`: commands, status codes, and device information.
- `build.log` and `worktree_diff.patch`: copies of the current build log and tracked diff.
- Four raw logs and `result.json`: evidence of functional correctness, statistical validity, and performance benefit.

**Build provenance checks (AB_EVIDENCE_GATE)**. Before running any case, the runner reads from `apply_patch.sh`
the baseline commit, patch SHA256, and expected `npuBackend.cpp` SHA256. It requires HEAD to match the
baseline commit, the hash of `patch/muduoxinyu_flashattention_v1.patch` to match the expected hash, and the hash of
`npuBackend.cpp` to match the validated candidate. The tracked diff (`git diff --binary --no-ext-diff`) must match
the course patch byte for byte. The binary and required `--build-log <file>` must have modification times at least as recent as
the newest tracked source affected by the patch. The build log must be nonempty. The runner copies the log and diff to
the output directory. A failed check causes a nonzero exit before any case runs. It reports `build_evidence.evidence_gate=PASS`
only when all checks pass.
These checks bind the binary to build provenance evidence. Reproducibility requires separate validation.

The comparison evaluates the two implementations as a whole: FP32 multi-operator attention for Path A and FP16 FlashAttentionV4 for Path B.
Operator fusion and precision both change.
