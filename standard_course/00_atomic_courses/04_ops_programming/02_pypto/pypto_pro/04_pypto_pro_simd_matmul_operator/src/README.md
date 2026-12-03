# Chapter 4 Examples and Review Notes

This chapter connects GEMM progressively from single-tile -> K-tiling -> multi-core/tail-block handling, and additionally provides a transposed-B layout example. The main text presents the complete kernels directly; [gemm_reference.py](./gemm_reference.py) consolidates the same set of implementations along with a standalone Host verification entry point, running independently of other notebooks or PyPTO/gym repository paths.

On an Ascend 950 with the course environment configured, run from the chapter directory:

```bash
python src/gemm_reference.py
```

The device ID is read from `TILE_FWK_DEVICE_ID` (defaulting to 0 if unset); set `TORCH_DEVICE_BACKEND_AUTOLOAD=0` before running. The tests launch with 1/4/8 cores, so the target device must support the corresponding core counts. No CPU emulation path is introduced here.

| Topic | Notebook | Reference Function | On-Device Verification Cases |
| --- | --- | --- | --- |
| Single Tile | 04.02 | `mm_single` | Random values, all-ones (2 cases total) |
| K-Tiling | 04.02 | `mm_k_split` | Random values, 3-block K constants (2 cases total) |
| Transposed B | 04.03 | `mm_transposed_b` | M=64, K=128, N=32 (1 case) |
| Dynamic M/N | 04.04 | `mm_dynamic` | Divisible shapes, M/N tail blocks, idle cores, and 1/4/8 cores (6 cases total) |
| Independent Practice | 04.05 | Student workspace & `check_case` | Shares the same verification logic as the reference implementation |

## 2026-11-02: Chapter 4 Template Revision

Completed instructional enhancements:

- Simplified chapter guide headings and sections, using a two-column navigation table, verifiable learning objectives, and a clear starting entry point.
- Single/double-buffering address budgets, complete kernel and Host invocations, pipeline dependencies, and derivations of common pitfalls.
- NZ/ZN element ordering on a 4×4 matrix with 2×2 illustrative fractals; 48×64 storage budget for a realistic 40×56 valid input; complete transposed-load example.
- Task numbering, per-core intervals, input/output ranges for Task 11, and valid shapes of all 5 Tiles for a 500×300 output.
- Independent workspaces, verifiers, acceptance criteria, and complete reference code for three progressive practice exercises; unanswered states explicitly indicate incomplete status.

Source references (PyPTO commit `eb60d7b58de75f5edcfc1c78e563c210e840656e` at review time; paths below are relative to that repository):

- `docs/zh/guide/programming_guide/pro/development/cube_computation.md`: dataflow, K accumulation, default layouts, transposition, dynamic M/N, and tail blocks.
- `docs/zh/guide/programming_guide/pro/development/tiling/tiling_parameter_definition.md`: constraints on TilingData and TilingKey.
- `docs/zh/api/pro_api/SIMD-API/memory_data_movement/load.md` and `cube_computation/matmul.md`: element offset, order, valid shape, and accumulation semantics.
- `python/pypto_pro/language/_api.py`, `python/pypto_pro/ir/op/block_ops.py`: API parameters, TileType, slot capacity, and alignment rules.
- `python/tests/st/pypto_pro/frontend/matmul/test_matmul_api_basic.py`: single-tile, non-square transpose, K accumulation, and tail-block patterns.
