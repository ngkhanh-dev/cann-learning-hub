# High-Performance KV Cache Transfer with HIXL FabricMem

## Background

Large language model inference places substantial pressure on memory. For a model in the GPT-4 class with hundreds of billions of parameters, FP16 weights alone require hundreds of gigabytes of device memory. At long context lengths, KV cache can require several times the memory used by the weights. A common storage hierarchy uses device memory, distributed DRAM, and SSD/NVMe as three tiers. Mooncake is one such distributed KV cache system, and HIXL is one of its transport backends. In traditional DRAM-backed pools, RoCE (RDMA over Converged Ethernet) saturates at about 20 GB/s in the setup described here, limiting performance on an Atlas 800T A3 supernode. HIXL FabricMem raises intra-supernode transfer bandwidth to the hundreds of GB/s range.

## Architecture

Within an Atlas 800T A3 supernode, all compute-node DRAM shares a unified address space. NPUs can access remote host memory directly over high-speed HCCS links. FabricMem provides:

- Unified DRAM addressing across nodes to pool memory throughout the supernode.

- High-bandwidth transfers in both directions: device to remote host (D2RH) and remote host to device (RH2D).

- One-sided transfers initiated at the source without CPU participation at the destination.

## Memory Management with VMM

FabricMem relies on the CANN Virtual Memory Manager (VMM) to create a unified address space that processes can access directly:

1. Each process allocates its own device memory and DRAM. Call aclrtMallocPhysical to allocate physical memory, aclrtReserveMemAddress to reserve virtual address space, and aclrtMapMem to map the allocation.

2. Exchange the physical memory handles.

3. Map the shared allocations into the accessing processes' page tables.

4. Issue SDMA operations to read or write device memory and DRAM mapped into the process.

![fabricmem_unified_virtual_addressing](images/fabricmem_unified_virtual_addressing.jpeg)

The diagram shows a direct write from local NPU memory to remote host memory:

![fabricmem_cross_machine_transfer_path](images/fabricmem_cross_machine_transfer_path.png)

HIXL FabricMem integrates with Mooncake Store. Mooncake manages host allocations and balances them across NUMA nodes. The integration uses the following VMM APIs:

| API | Description |
| --- | --- |
| aclrtReserveMemAddress | Reserve virtual address space |
| aclrtMallocPhysical | Allocate physical memory |
| aclrtMapMem | Map a physical allocation into virtual address space |
| aclrtMemExportToShareableHandle | Export a shareable physical memory handle |
| aclrtMemImportFromShareableHandle | Import a shared physical memory handle |
| aclrtMemRetainAllocationHandle | Obtain the handle for a physical allocation |

## Performance

| Direction | Transfer size | FabricMem bandwidth | RoCE bandwidth |
| --- | --- | --- | --- |
| put D2RH (Device to Remote Host) | 1GB | 64 GB/s | 20 GB/s |
| get RH2D (Remote Host to Device) | 1GB | 103 GB/s | 20 GB/s |

FabricMem uses high-speed HCCS links. RoCE uses the parameter-plane network. In vLLM-Ascend prefix-cache measurements, TTFT decreased by more than 40% at a 50% cache hit rate and by 85% at a 100% hit rate.

## Examples

To enable FabricMem for Mooncake, set `export ASCEND_ENABLE_USE_FABRIC_MEM=1` before starting the service.
Mooncake example:
https://gitcode.com/cann/hixl/tree/master/examples/third_parties/mooncake_store/python

Direct HIXL API example:
https://gitcode.com/cann/hixl/blob/master/examples/cpp/fabric_mem_d2d.cpp

## Summary

For KV cache pools built with Mooncake on Ascend supernodes, a configuration change enables HCCS transfers through FabricMem without changing application logic. Planned work includes:

1. Support additional transfer modes within next-generation supernodes.

2. Optimize heterogeneous interconnects for mixed A2/A3 deployments and deployments with general-purpose servers.

3. Continue integration with Mooncake, vLLM, SGLang, and other open-source projects.

Developer contributions are welcome.

## Related Links

HIXL repository:
https://gitcode.com/cann/hixl

Mooncake repository:
https://github.com/kvcache-ai/Mooncake
