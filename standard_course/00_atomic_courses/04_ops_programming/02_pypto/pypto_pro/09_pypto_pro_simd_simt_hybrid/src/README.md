# Chapter 9 Examples and Optimization Notes

Added complete UB SIMD/SIMT collaboration, a split-kernel baseline for variable-length filtering and SIMD post-processing, and stable Top8; acceptance tests cover empty/full outputs, unordered source indices, and ties. Explicitly notes that single-kernel GM publish optimization remains a follow-up task.

Source code references (relative to the PyPTO repository, baseline `eb60d7b`):

- `python/pypto_pro/language/_simt_api.py`
- `python/tests/st/pypto_pro/frontend/tile_vector/test_layernorm.py`
- `docs/zh/guide/programming_guide/pro/development/simt_computation.md`
