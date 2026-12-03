# Task 3 Reference Answer: Push-Mode KV Cache Transfer Implementation
# Requires Ascend NPU + llm-datadist environment

# ============ push_prefill.py ============
"""
from llm_datadist import (
    LLMDataDist, LLMRole, LLMConfig, CacheDesc,
    Placement, DataType, BlocksCacheKey, RegisterMemStatus,
    LLMStatusCode
)
import torch
import torch_npu
import time

PREFILL_CLUSTER_ID = 0
num_layers = 2
batch_size = 1
num_heads = 8
seq_len = 128
head_dim = 128

# TODO-1: Initialize LLMDataDist (Prefill role)
datadist = LLMDataDist(LLMRole.PROMPT, PREFILL_CLUSTER_ID)
llm_config = LLMConfig()
llm_config.device_id = 0
llm_config.enable_cache_manager = True
options = llm_config.generate_options()
datadist.init(options)
cache_manager = datadist.get_cache_manager()

# TODO-2: Register KV Cache memory
kv_cache = torch.zeros(num_layers, 2, batch_size, num_heads, seq_len, head_dim,
                      dtype=torch.float16, device="npu:0")
cache_key = BlocksCacheKey(0, "push_cache_key")
cache_manager.register_blocks_cache(cache_key, kv_cache.data_ptr(), kv_cache.nbytes)

# TODO-3: Establish a unidirectional link to the Decode node
datadist.link_clusters([1], timeout=5000)

# TODO-4: Execute Push transfer
cache_desc = CacheDesc()
cache_desc.num_tensors = num_layers * 2
cache_desc.shape = [batch_size, num_heads, seq_len, head_dim]
cache_desc.dtype = DataType.DT_FP16
cache_desc.placement = Placement.DEVICE
cache = cache_manager.allocate_cache(cache_desc)

# Wait for the link to become ready before executing Push
time.sleep(2)
cache_manager.push_blocks(cache_key, [1], cache, timeout=10000)
print("Push transfer completed!")

# TODO-5: Release resources
datadist.unlink_clusters([1], timeout=5000, force=True)
cache_manager.unregister_cache(cache_key)
cache_manager.deallocate_cache(cache)
datadist.finalize()
print("Prefill push completed!")
"""

# ============ push_decode.py ============
"""
from llm_datadist import (
    LLMDataDist, LLMRole, LLMConfig, CacheDesc,
    Placement, DataType, BlocksCacheKey, RegisterMemStatus,
    LLMStatusCode
)
import torch
import torch_npu
import time

DECODE_CLUSTER_ID = 1
PREFILL_CLUSTER_ID = 0
num_layers = 2
batch_size = 1
num_heads = 8
seq_len = 128
head_dim = 128

# TODO-1: Initialize LLMDataDist (Decode role)
datadist = LLMDataDist(LLMRole.DECODER, DECODE_CLUSTER_ID)
llm_config = LLMConfig()
llm_config.device_id = 1
llm_config.enable_cache_manager = True
llm_config.transfer_backend = "hixl"
options = llm_config.generate_options()
datadist.init(options)
cache_manager = datadist.get_cache_manager()

# TODO-2: Register KV Cache memory (for receiving Push data)
kv_cache = torch.zeros(num_layers, 2, batch_size, num_heads, seq_len, head_dim,
                      dtype=torch.float16, device="npu:1")
cache_key = BlocksCacheKey(0, "push_cache_key")
cache_manager.register_blocks_cache(cache_key, kv_cache.data_ptr(), kv_cache.nbytes)

# TODO-3: Receive Push data
# In Push mode, the Decode side receives passively; ensure the cache is registered and wait for the transfer to complete
datadist.link_clusters([0], timeout=5000)

cache_desc = CacheDesc()
cache_desc.num_tensors = num_layers * 2
cache_desc.shape = [batch_size, num_heads, seq_len, head_dim]
cache_desc.dtype = DataType.DT_FP16
cache_desc.placement = Placement.DEVICE
cache = cache_manager.allocate_cache(cache_desc)

# Wait for the Prefill side to finish Push
time.sleep(5)
print("Decode received push data!")

# TODO-4: Release resources
datadist.unlink_clusters([0], timeout=5000, force=True)
cache_manager.unregister_cache(cache_key)
cache_manager.deallocate_cache(cache)
datadist.finalize()
print("Decode cleanup completed!")
"""
