# Chapter 10 Examples and Optimization Notes

Supplements two-block online state hand calculations, the complete physical budget for 128-sized blocks, and the four-event synchronization loop; provides a complete serial GM-staged SDPA implementation and verification entry point supporting H=64/128, dynamic B/S, causal masking, and tail blocks.

Source references (relative to the PyPTO repository, baseline eb60d7b):

- `python/pypto_pro/language/_api.py`
- `python/pypto_pro/language/parser/_type_resolver.py`
- `python/tests/st/pypto_pro/frontend/tile_vector/test_layernorm.py`
- `python/tests/st/pypto_pro/frontend/fa/test_fa_perf_tkv_preload_dn_vf_tail_tilegroup.py`
- `docs/zh/guide/programming_guide/pro/development/cube_computation.md`

Extended tail blocks are zero-padded on the Host to full 128-element blocks, followed by masking and output cropping according to the original S. This preparation overhead is excluded from the warmed-up kernel closure time and should be recorded separately as end-to-end latency.
