# Comprehensive Programming Practice - Task 1 Reference Solution: KV Cache Size Calculation and Cache Hit Analysis

def calc_kv_cache(num_layers, batch_size, seq_len, num_heads, head_dim, dtype_size=2):
    """Calculate KV Cache size (GB)."""
    bytes_total = num_layers * 2 * batch_size * seq_len * num_heads * head_dim * dtype_size
    return bytes_total / (1024**3)


# ========== Test: KV Cache Size for Different Models ==========
models = [
    ("LLaMA-7B",  32, 32, 4096, 32, 128),
    ("LLaMA-13B", 40, 32, 4096, 40, 128),
    ("LLaMA-65B", 80, 32, 4096, 64, 128),
]

print(f"{'Model':<15} {'KV Cache (FP16)':>16} {'Fits 64GB NPU?':>16}")
print("-" * 52)
for name, layers, batch, seq, heads, dim in models:
    kv_gb = calc_kv_cache(layers, batch, seq, heads, dim)
    fits = "Yes" if kv_gb < 64 else "No"
    print(f"{name:<15} {kv_gb:>13.1f} GB {fits:>16}")


# ========== Multi-Turn Dialogue Cache Hit Analysis ==========
print("\n" + "=" * 52)
print("Multi-Turn Dialogue Cache Hit Analysis")
print("=" * 52)

dialogue = [
    ("Turn 1", "What is Ascend", 5),
    ("Turn 2", "What is Ascend, and how does it compare to NVIDIA", 12),
    ("Turn 3", "What is Ascend, and how does it compare to NVIDIA, and which models are supported", 20),
]

for i in range(len(dialogue)):
    label, prompt, total_tokens = dialogue[i]
    if i == 0:
        hit_tokens = 0
        compute_tokens = total_tokens
    else:
        prev_tokens = dialogue[i - 1][2]
        hit_tokens = prev_tokens
        compute_tokens = total_tokens - hit_tokens

    hit_rate = (hit_tokens / total_tokens * 100) if total_tokens > 0 else 0
    print(f"{label}: total {total_tokens} tokens, hit {hit_tokens}, newly computed {compute_tokens}, hit rate {hit_rate:.0f}%")
