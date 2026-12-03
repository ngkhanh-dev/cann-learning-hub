# gelu_approx_naive On-Device Verification Facts (FACTS)

> Environment: Ascend 910B3 · CANN 9.1.0 · Measured 2026-10-07.
> This file is the **single source of truth** for the three-pitfall narrative in Booklet 08 (L4 Debugging); all regression claims are governed by this record.

## 1. Verification Matrix (14 Black-Box Cases, `rtol=1e-5` / `atol=1e-7`)

| Configuration | Result | Failed Cases |
|---|---|---|
| naive baseline | **4 failed, 10 passed** | L0-4 / L1-2 / L1-3 / L2-5 |
| Instruction-layer fix only (sigmoid identity) | **14/14 all green** | -- |
| Algorithm-layer fix only (piecewise \|x\| > 6) | **4 failed, 10 passed** (exact same failure set as baseline) | Same as baseline |
| Piecewise + sigmoid (`fix_all`) | **14/14 all green** | -- |

Reference diffs: `fixes/fix1_segmentation.diff`, `fixes/fix3_sigmoid.diff`, `fixes/fix_all.diff`.

## 2. Failure Mechanism (Elementwise Localization)

All out-of-tolerance elements across the 4 failed cases are **numerical** (negative value band), not positional:

| Case | Out-of-Tolerance Elements | Out-of-Tolerance x Range | Max absdiff |
|---|---|---|---|
| L0-4 [4093] | 1/4093 | x = -3 (tail special value) | 1.378e-07 |
| L1-2 [256] | 1/256 | x = -5.118 | 1.021e-07 (impl = -0, golden = -1.02e-07) |
| L1-3 [29] | 1/29 | x = -3 (special value) | 1.378e-07 |
| L2-5 [10000] | 189/10000 | [-5.12, -2.954] scattered across the tensor | 1.392e-07 |

- 100% of out-of-tolerance elements are negative; L1-1 (positive band `[5, 20]`) and L1-4 (saturation region `|x| > 20`) **passed**.
- The sole failing element in L0-4 (`idx=4085`) is the special value `x = -3` (located in the tail `X_SPECIALS`), **not** an alignment-boundary issue.
  This kernel contains no `Compare` calls, so `Compare` 256B truncation **does not apply** to this project.

## 3. Error Decomposition (L2-5 Negative Band, CPU Simulation + On-Device Comparison)

| Variant | Negative-Band Failures | Max In-Band Error | Notes |
|---|---|---|---|
| Pure 8-step rounding accumulation (`tanh` computed in fp64 with a single final rounding) | **0** | 7.675e-08 | Algorithm-layer budget is tight but within tolerance (only 23% margin) |
| Full `np.tanh(fp32)` chain | 167 | 1.501e-07 | CPU reproduces "code is bug-free yet out of tolerance" |
| NPU naive (`Tanh` vector instruction) | 189 | 1.392e-07 | Larger instruction approximation error -> more elements exceed tolerance |
| NPU sigmoid identity fix | 0 | -- | Eliminates function approximation error, leaving only final rounding |

**Conclusion Chain**:
1. `z = 0.5·x·(1 + tanh(y))` suffers from **catastrophic cancellation amplification** in the negative band (`y ≈ -3 ~ -9`, `tanh → -1`):
   `δ = 1 + tanh(y) ≈ 1e-7 ~ 1e-4` is the difference of two nearly equal numbers, relatively amplifying the absolute error of `tanh` (`≈ ulp(1)`);
   multiplying by `|x| ≈ 3 ~ 5` yields a `z` error of `1.4 ~ 3e-7`, exceeding `atol = 1e-7`.
2. Pure accumulation (Variant 1) stays within tolerance but with only a 23% margin; **a tight precision budget is the structural precondition**.
3. **Any** fp32 implementation of `tanh` (`np.tanh` at 0.5 ulp / NPU instruction at ~1 ulp) carries absolute error that exceeds tolerance after cancellation amplification; the only difference is the number of failing elements (167 vs. 189).
4. The sigmoid identity `tanh(y) = 2·sigmoid(2y) - 1` avoids function approximation error, with final rounding of 0.5 ulp -> max in-band error `7.675e-08 < 1e-7` -> all green.

## 4. Three-Pitfall Attribution (Final Version, for Reference in Booklet 08)

| Pitfall | Layer | Description | Fix | Regression (On-Device Measured) |
|---|---|---|---|---|
| Pitfall 1 | **Algorithm Layer** | Tight budget in the negative band of the 8-step chain (23% margin) + Step 6 cancellation-amplification structure; piecewise fix **does not change the failure set** | Piecewise `\|x\| > 6` (`Compare` + `Select`, negative side constructed via **`0·x`**) | Failure set unchanged (still 4 failures); saturation region (L1-4/L2-3) becomes **constructively correct** (no longer relying on `x³` overflow / `tanh` saturation semantics) |
| Pitfall 2 | **API Constraint Layer** | `Compare`/`Compares` count-mode 256B alignment (fp32 requires a multiple of 64; **silent truncation**) + NaN comparisons always return false | `⌈count/64⌉ × 64`; reflexive `EQ` comparison | Walkthrough of `xlog1py` on-device record (see §5), not hands-on in this project |
| Pitfall 3 | **Instruction Layer** | `Tanh` vector instruction approximation error ~1 ulp(1), exceeding tolerance under the tight budget (189 elements) | Substitute sigmoid identity | **14/14 all green** (all green when applied alone) |

**Special-Value Trap (Hidden Pitfall in Pitfall 1)**: At `x = -Inf`, the golden reference chain yields **NaN** due to `Inf · 0 = NaN` (rather than the mathematical limit `0`); writing a literal `0` on the negative branch of the piecewise fix causes a **new failure** in L2-2. Constructing it via `0·x` yields `∓0` (sign-preserving) for finite negative values and `NaN` for `-Inf`, matching the golden semantics exactly (verified on device).

## 5. Source of Pitfall 2 Record (`xlog1py` Workflow, On-Device)

- `adv-operators-v3/.cannbot/xlog1py/workflow2/2-implementation-log.md` §2.3:
  `Compare`/`Compares` count-mode constraint (verified against CANN 9.1.0 headers): repeat count is decomposed by integer division `count × sizeof(T) / 256`, so when `count` is not a multiple of 64 in fp32, tail elements are **silently dropped**. Engineering mitigation: round up the tail-block compute count to a multiple of 64 while keeping data movement at the valid element count.
- Same file §3 (Debugging Log): on c220, `vcmp`/`vcmpvs` comparisons involving NaN operands **return 0 under all `CMPMODE` settings** (non-IEEE unordered semantics), breaking the `NE(y, y)` idiom and requiring a reflexive `EQ` comparison instead. In that debugging round, 5 NaN mismatches -> `EQ` refactor -> 22/22 black-box pass.
- The 64-aligned `computeCount` and the NaN -> computation-chain branch in `fix1_segmentation.diff` directly apply this on-device lesson to the `gelu` piecewise fix.

## 6. Reproduction Commands

```bash
cd src/gelu_approx_naive
bash build.sh --install                       # Build + install naive wheel
cd tests && python3 -m pytest test_gelu_approx_blackbox.py -q   # 4 failed, 10 passed
# Apply fix: patch < ../fixes/fix3_sigmoid.diff (or fix1/fix_all), then rebuild
```
