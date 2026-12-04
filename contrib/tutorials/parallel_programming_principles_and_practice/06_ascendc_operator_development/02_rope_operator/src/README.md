# RoPE Source Code

| File | Purpose |
|---|---|
| `rope_simd_kernel.cpp` | 910B3 SIMD/Vector Core Kernel |
| `rope_simd_rtc.cpp` | RTC compilation, loading, execution, timing, and reference validation |
| `rope_simt_950.asc` | Ascend 950 SIMT template |
| `run_rope_lab.sh` | Builds and runs the SIMD lab directly |

```bash
bash run_rope_lab.sh --warmup 2 --repeat 5
```

The script checks `ASCEND_HOME_PATH`, `ASCEND_TOOLKIT_HOME`, and common CANN installation paths. A successful run reports
`ROPE_RESULT status=PASS ... fallback=0 path=ASCENDC_SIMD_RTC device_id=0`.
Build and run the SIMT template separately on Ascend 950 and validate it against the same reference.
