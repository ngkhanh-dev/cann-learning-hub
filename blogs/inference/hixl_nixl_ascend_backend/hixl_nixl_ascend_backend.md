# Adapting HIXL to NIXL as an Ascend Backend

## 1. Background

HIXL provides high-performance data transfer on Ascend through APIs for memory registration, connections, synchronous and asynchronous transfers, status queries, and notifications. Frameworks including vLLM and SGLang use these APIs on Ascend.

When migrating a disaggregated LLM deployment to Ascend, KV cache transfer between prefill and decode nodes was the main integration challenge. The original deployment used NIXL for point-to-point communication. Rebuilding the transfer layer directly on Ascend APIs would have been costly. NIXL's plugin architecture and the HIXL interface made it possible to add an Ascend backend and migrate with few application changes.

## 2. Using HIXL

### 2.1 APIs

| API | Function |
| --- | --- |
| Initialize | Initialize HIXL. |
| Finalize | Release HIXL resources. |
| RegisterMem | Register memory for later transfers. |
| DeregisterMem | Deregister memory. |
| Connect | Establish a connection to a remote peer. |
| Disconnect | Disconnect from a remote peer. |
| TransferSync | Transfer data synchronously. |
| TransferAsync | Transfer data asynchronously. |
| GetTransferStatus | Check the state of an asynchronous request. |
| SendNotify | Send a notification. |
| GetNotifies | Retrieve and clear received notifications. |

### 2.2 Remote Point-to-Point Communication

Consider two nodes, A and B. Node A needs to read data from B or send data to it. The diagram shows the HIXL API sequence.

![hixl_point_to_point_communication_flow](images/hixl_point_to_point_communication_flow.jpeg)

Key points:

1. Node A initiates the connection and issues transfer commands. Node B allocates and registers the buffer before the connection is established.

2. For TransferAsync, node A polls GetTransferStatus until the transfer succeeds, then calls SendNotify to inform node B. Each side can release its resources once it knows the transfer has completed.

### 3. Implementing the Ascend NIXL Backend with HIXL

NIXL uses a modular plugin architecture. Its Plugin Manager discovers, loads, unloads, and instantiates registered backends.

![nixl_plugin_architecture](images/nixl_plugin_architecture.jpeg)

A backend implements the NIXL Southbound (SB) API. The API gives callers a common interface across communication libraries and drivers. Each backend declares its supported features through four capability methods. The agent uses them to determine which optional SB APIs are required. For example, this Ascend backend supports remote point-to-point transfers and returns false from supportsLocal() because it does not implement same-node transfers.

#### 3.1 Declaring Backend Capabilities

The Ascend backend supports remote communication and notifications. It does not provide same-node transfers. getSupportedMems() identifies the memory types it can transfer:

| Method | Implementation | Purpose |
| --- | --- | --- |
| supportsLocal() | bool supportsLocal() const override { return false; } | Declare local communication support. This backend handles remote transfers only. |
| supportsRemote() | bool supportsRemote() const override { return true; } | Declare cross-node communication support. |
| supportsNotif() | bool supportsNotif() const override { return true; } | Enable notifications so nodes can coordinate when a transfer finishes. |
| getSupportedMems() | nixl_mem_list_t getSupportedMems() const override { return {VRAM_SEG}; } | Declare VRAM_SEG support for remote device-memory transfers. |

#### 3.2 Implementing the SB API

The SB API has mandatory methods shared by all backends and additional methods selected by the capability declarations.

All backends implement nine base methods. The remote-transfer and notification capabilities require another six methods, for a total of 15 in this backend.

Base SB API

| Method | Purpose |
| --- | --- |
| registerMem() | Register local memory and create backend metadata for future transfers. |
| deregisterMem() | Deregister memory and release the metadata created by registerMem(). |
| connect() | Connect to an agent. Provide this method even if the backend treats it as a no-op. |
| disconnect() | Disconnect from an agent and release connection resources. |
| unloadMD() | Release metadata loaded for a target or remote node. |
| prepXfer() | Prepare a transfer and initialize its backend request handle. |
| postXfer() | Submit the request and start asynchronous transfer. |
| checkXfer() | Check whether a transfer is in progress, complete, or failed. |
| releaseReqH() | Release a request handle and, when necessary, cancel or reclaim unfinished work. |

Capability-dependent SB API

| Capability | Additional method | Purpose |
| --- | --- | --- |
| supportsRemote() | getPublicData() | Export registered-memory metadata for remote access. |
| supportsRemote() | getConnInfo() | Export connection information for the current backend instance. |
| supportsRemote() | loadRemoteConnInfo() | Load a peer's connection information for subsequent communication. |
| supportsRemote() | loadRemoteMD() | Load peer memory metadata and convert it to the local backend representation. |
| supportsNotif() | getNotifs() | Retrieve remote notifications, such as completion or control messages. |
| supportsNotif() | genNotif() | Generate and send a notification to a remote node. |

The next diagram shows the remote transfer from Section 2.2 using the NIXL SB API.

![nixl_sb_api_communication_flow](images/nixl_sb_api_communication_flow.jpeg)

Most SB methods map directly to HIXL calls. The main differences are:

1. NIXL has no separate initialization and finalization methods in the SB API.

Instead, it uses the backend plugin constructor and destructor. Call HIXL Initialize() and Finalize() from those methods, respectively.

2. NIXL requires interfaces for remote connection and memory metadata.

NIXL defines getPublicData(), getConnInfo(), loadRemoteConnInfo(), loadRemoteMD(), and unloadMD(). HIXL identifies peers by an ip:port string and accesses remote buffers using their addresses and sizes, so it does not require equivalent metadata objects.

NIXL needs generic metadata export, exchange, loading, and cleanup because it supports backends with different connection and memory models. The Ascend adapter can implement these methods as follows:

- getConnInfo() and loadRemoteConnInfo(): Exchange and load the node identifier string.

- getPublicData(), loadRemoteMD(), and unloadMD(): No-op implementations.

3. NIXL separates prepXfer() and releaseReqH() from transfer execution.

HIXL transfer calls issue the operation directly. NIXL separates request preparation from execution to accommodate different backends. The Ascend adapter allocates a request record in prepXfer() and frees it in releaseReqH().

The complete mapping is:

| Method | Implementation |
| --- | --- |
| registerMem() | Call HIXL RegisterMem. |
| deregisterMem() | Call HIXL DeregisterMem. |
| connect() | Call HIXL Connect. |
| disconnect() | Call HIXL Disconnect. |
| prepXfer() | Allocate storage for request information. |
| postXfer() | Call HIXL TransferAsync. |
| checkXfer() | Query HIXL GetTransferStatus. |
| releaseReqH() | Free the request information. |
| getPublicData() | No-op. |
| getConnInfo() | Return the local node identifier. |
| loadRemoteConnInfo() | Load the remote node identifier. |
| loadRemoteMD() | No-op. |
| unloadMD() | No-op. |
| getNotifs() | Call HIXL GetNotifies. |
| genNotif() | Call HIXL SendNotify. |

### 4. Summary

HIXL's transfer APIs are used in production workloads and open-source frameworks. The HIXL repository tracks further API and performance improvements.

HIXL: https://gitcode.com/cann/hixl/tree/master
