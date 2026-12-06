# Device-to-Device Prefill–Decode Disaggregation with SGLang, Mooncake, and CANN HIXL


**1. Device-to-Device Transfers for Disaggregated Inference**

Prefill and decode have different compute characteristics. Prefill processes long input sequences and has a concentrated compute demand. Decode generates tokens one at a time and frequently moves data. When both run on the same hardware, they compete for resources and may leave capacity underused. Deploying prefill and decode on separate nodes lets each phase use resources suited to its workload.

Open-source CANN HIXL (Huawei Xfer Library) provides the one-sided communication needed to transfer KV cache efficiently between prefill and decode nodes. In combination with SGLang and Mooncake, it enables device-to-device (D2D) transfers between nodes with matching hardware.

Previously, access to new CANN features depended on commercial releases, typically about three months apart. With open-source components, developers can build and deploy updates directly from their repositories and adapt the source to specific workloads. This shortens integration schedules and gives teams more control over functionality and performance.

**2. How the Components Fit Together**

SGLang separates prefill and decode, Mooncake adapts the transport layer, and HIXL provides efficient communication:

<img src="images/sglang_mooncake_hixl_interfacing.jpeg" alt="sglang_mooncake_hixl_interfacing" width="500">

- **SGLang** schedules prefill and decode nodes independently. Options such as `disaggregation-mode` configure the deployment.

- **Mooncake** provides a transport layer that supports multiple communication backends and connects SGLang to HIXL.

- **CANN HIXL** provides zero-copy, point-to-point transfer through a one-sided communication API. It moves KV cache data between prefill and decode nodes.

**3. HIXL APIs and Transfer Workflow**

**3.1 Core HIXL APIs**

HIXL is available on GitCode. Its one-sided communication APIs support direct device-to-device data transfers:

| **API** | **Purpose** |
| --- | --- |
| Initialize() | Initialize HIXL resources. Call this before any other HIXL operation. |
| Finalize() | Deinitialize HIXL and release its resources. |
| RegisterMem() | Register a buffer for sending or receiving data. |
| DeregisterMem() | Deregister a buffer. |
| Connect() | Connect to a remote HIXL instance. |
| Disconnect() | Disconnect from a remote HIXL instance. |
| TransferSync() | Transfer memory synchronously to or from a remote HIXL instance. |

**3.2 Transfer Data Between Nodes with HIXL**

Consider a client NPU and a server NPU. The client can read data from the server or send data to it. For example, a prefill node can transfer KV cache data to a decode node.

**Client**

1. Initialize: Initialize HIXL on the client.

2. RegisterMem: Register the send or receive buffer.

3. Connect: Establish a one-way connection to the server after the server calls Initialize.

4. TransferSync: Read from or write to the server after the server calls RegisterMem.

5. Disconnect: Close the one-way connection.

6. DeregisterMem: Deregister the send or receive buffer.

7. Finalize: Deinitialize HIXL on the client and release its resources.

**Server**

1. Initialize: Initialize HIXL on the server.

2. RegisterMem: Register the send or receive buffer.

3. DeregisterMem: Deregister the buffer after the client finishes its TransferSync call.

4. Finalize: Deinitialize HIXL on the server and release its resources.

See the [HIXL examples](https://gitcode.com/cann/hixl/tree/master/examples/cpp) for complete implementations.

**4. Summary**

The SGLang, Mooncake, and HIXL integration demonstrates how open-source CANN components can provide direct access to hardware capabilities and shorten the deployment cycle for prefill–decode disaggregation.

As the CANN ecosystem develops, these components can support more AI workloads on Ascend hardware.
