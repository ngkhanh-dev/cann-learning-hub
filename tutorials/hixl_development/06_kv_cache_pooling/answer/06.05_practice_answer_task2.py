# Comprehensive Programming Practice - Task 2 Reference Solution: Mooncake Store Batch Read/Write and Partial Failure Handling
# Requires Ascend NPU + Mooncake environment; start mooncake_master first

from mooncake.store import MooncakeDistributedStore
import torch
import torch_npu

torch.npu.set_device(0)  # Logical device ID

# ========== 1. Initialize Store ==========
store = MooncakeDistributedStore()

store.setup(
    local_hostname="127.0.0.1",
    metadata_server="http://127.0.0.1:8080/metadata",
    global_segment_size=1024 * 1024 * 1024,  # 1 GB: kv_2 (1.5 GB) exceeds the quota,
                                             # so the write is guaranteed to fail (returns a negative error code)
    local_buffer_size=0,
    protocol="ascend",
    rdma_devices="",
    master_server_addr="127.0.0.1:50051"
)

# ========== 2. Prepare 3 KV Data Buffers of Different Sizes ==========
buf_0 = torch.ones(512 * 1024, dtype=torch.float16, device="npu")          # 1 MB
buf_1 = torch.ones(2 * 1024 * 1024, dtype=torch.float16, device="npu")     # 4 MB
buf_2 = torch.ones(768 * 1024 * 1024, dtype=torch.float16, device="npu")   # 1.5 GB: exceeds the
                                                                             # global_segment_size (1 GB)
                                                                             # quota, so write is guaranteed to fail

keys = ["batch_kv_0", "batch_kv_1", "batch_kv_2"]
buffers = [buf_0, buf_1, buf_2]

for b in buffers:
    store.register_buffer(b.data_ptr(), b.nbytes)

# ========== 3. Batch Write (D2H) and Check Each Return Value ==========
results = store.batch_put_from(keys, [b.data_ptr() for b in buffers], [b.nbytes for b in buffers])

ok_keys = []
ok_buffers = []
for i, ret in enumerate(results):
    if ret == 0:  # put: 0 indicates a successful write
        ok_keys.append(keys[i])
        ok_buffers.append(buffers[i])
    print(f"  put {keys[i]}: {'OK' if ret == 0 else f'FAIL(code={ret})'}")

print(f"\nSuccessfully wrote {len(ok_keys)}/{len(keys)} keys")

# ========== 4. Read Back Only the Successfully Written Keys (H2D) ==========
dst_buffers = [torch.zeros_like(b) for b in ok_buffers]

for d in dst_buffers:
    store.register_buffer(d.data_ptr(), d.nbytes)

get_results = store.batch_get_into(
    ok_keys,
    [d.data_ptr() for d in dst_buffers],
    [d.nbytes for d in dst_buffers],
)

# ========== 5. Verify Each Entry and Summarize ==========
# get return value semantics: positive = number of bytes read successfully, negative = error code
for i, ret in enumerate(get_results):
    if ret > 0:
        match = torch.equal(ok_buffers[i], dst_buffers[i])
        print(f"  get {ok_keys[i]}: OK ({ret} bytes), match={'PASS' if match else 'FAIL'}")
    else:
        print(f"  get {ok_keys[i]}: FAIL(code={ret})")

store.close()
