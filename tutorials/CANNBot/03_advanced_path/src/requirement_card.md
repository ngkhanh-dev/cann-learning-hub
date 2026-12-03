# Lab A Requirement Card: gelu_approx (Module 1 · Operator Generation)

> These are the requirements you will hand off to the full CANNBot workflow in this lab. Please read through and understand every item first.

## Operator Definition

- **Formula**: `z = gelu_approx(x) = 0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715x³)))`, elementwise unary operation
- **Precision Red Line**: In a naive implementation, intermediate values of `x + 0.044715x³` for `|x| > 15` lose significant fp32 precision (`x³ > 3375`, `0.044715 · x³ ≈ 150.9`; multiplying by `x` exceeds `2263`, and multiplying by `√(2/π)` exceeds `1806` — while the fp32 upper bound of ~3.4e38 does not itself overflow, precision loss is non-negligible); `tanh` saturates to ±1 for large arguments, so correct behavior in the saturation region (`z → x` or `z → 0`) must be ensured
- **Why This Operator**: GELU is the core activation function in LLM FFN layers. Its 8-step computation chain (`Mul→Mul→Add→Mul→Tanh→Add→Mul→Mul`) is far more complex than the 3-step `xlog1py`, and rounding errors can accumulate at every step

## Precision Requirements (Upfront Specification)

1. **Golden**: Exact GELU in numpy float64: `0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))`, lossless upcast from fp32 input and rounded back to fp32 for comparison
2. **Acceptance Tolerance**: Elementwise `rtol = 1e-5`, `atol = 1e-7`
3. **Special-Value Comparison**: NaN positions must match element-for-element; ±Inf must match in both sign and position; `z` should approach `x` as `x → +∞` and approach `0` as `x → -∞`
4. **Implementation Red Lines**:
   - Intermediate precision loss from naive `x**3` at large `x` is non-negligible; **scaling or piecewise segmentation is mandatory** (for `|x| > threshold`, directly output `z = x` or `z = 0` to avoid polynomial overflow)
   - Vector instruction precision for `tanh` must be verified against reference specs; if necessary, replace with the identity `2·sigmoid(2y) - 1`

## Interface and Constraints

| Item | Specification |
|---|---|
| dtype | float32 only |
| shape / layout | Input `x`, output `z`, arbitrary ND, row-major contiguous |
| Interface | `z = torch.ops.op_gelu_approx.gelu_approx(x)` (namespace `op_gelu_approx`, `PrivateUse1` registration) |
| Target Chip | Ascend 910B3 (`dav-2201`/`arch22`), CANN 9.1.0 |

## Decision Recommendations (Two of the Four Pre-Launch Questionnaire Items Covered by This Card)

| Open Decision | Recommendation and Rationale |
|---|---|
| Implementation Architecture | **SIMD Vector (MemBase)**: Purely elementwise, with the 8-step instruction chain executing entirely on the Vector Engine path; SIMT is unavailable on `dav-2201` |
| Test Scale | **Minimal Set**: Minimal shape + core boundaries (±0 / NaN / ±Inf / tiny \|x\| / large \|x\| (precision-exposure region \|x\| ∈ [10, 20]) / saturation region \|x\| > 20) |

## Deliverables and Performance

- Deliverables: Compilable source code + tests + complete verification evidence under `operators/gelu_approx/`
- Performance: Correctness takes priority in this round; no hard performance threshold
