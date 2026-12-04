# AIV-Driven URMA and SHMEM Communication Across PEs on Ascend 950

## Read instructions

This article introduces AIV-driven URMA. Here, SHMEM refers to the distributed communication library that implements OpenSHMEM on Ascend. It retains OpenSHMEM's symmetric memory and processing element (PE) semantics and uses UDMA for device-side remote memory access.

The following basic concepts are required before reading:

- The basic concept for NPU kenel: Host end CPU is responsible for start-up and the device end core (e. g. AI Core) is executed.

- The concept of " communication domain " in the Docca training: a team of working NPUs, each card being a communication endpoint.

## 1. Problems to be solved

In the profile for MoE training or inference missions, it is common to calculate the kenel duration for a shorter period, to have a larger number of communications operations and to have host launch and synchronised waiting between stages. This kind of phased implementation will be reduced. pipeline Continuity, making end-to-end  latency Further optimization is difficult.

This phenomenon is particularly evident in MoE mapatch / combine, KV cache shuffle, tensor parallel alltoall. Their common feature is not that individual communications are large, but rather that they are very small, multi-wheeled and strongly related to data layout conversions on the side of device, re-allocation by target card, reclassification, etc. Continue communication on the Host side scheduling, usually with two limitations:

1. High start-up and sync costs: every round of communications returns to Host from Device, and the next Kernel is initiated by Host.

2. There is insufficient overlap between calculations and communications: the phase is clearly severed and it is difficult to delay the calculation of coverage communications.

The core idea of the AIV direct-to-URMA is to let Device side-crypt the cross-card memory access within the kennel, incorporating communications into the operator logic instead of returning to Host scheduling. Host is responsible only for one-time initialization of communication domain, symmetric memory and queue resources; After entering the kennel, Device organizes its own data according to the target card, submits remote access, waits for or informs you as required.

Core summary:

> AIV direct-drive URLA = symmetric memory on + Device side UDMA+ calculates and communicates with kenel.

## 2. Definition of terms

The following terms will be repeated in the following text, with a view to harmonizing semantics.

| Terminology | Meaning | The role of this paper |
| --- | --- | --- |
| Host | CPU side control program | Responsible for initialization, kernel start-up, resource management |
| Device | Implementation module on the NPU side | Actual implementation of calculations and communications |
| NPU | AI accelerator devices, such as Ascend chips | Carrying hardware resources such as AI Core, GM |
| AI Core | Calculator kernel on NPU with vectors, metrics, matrices, etc. | Execute operator Code |
| AIV | AI Vector, the vector meter in AI Core operator | Execute data layout conversion, re-allocation to PE, element by element, and also initiate UDMA |
| GM | Global Memory | NPU Global device memory, AIV accessible |
| UB | Quick Cache within Unified Buffer, AI Core | From this paper `__ubuf__` Modified pointers point here. |
| PE | Processing Element | Communication end in SHMEM/ RMA view, usually for a card or rank in an communication domain |
| RMA | Remote Memory Access | Unilateral remote memory access, sponsors read and write directly into remote memory without the need to match the end |
| AMO | Atomic Memory Operation | Remote atom operation, often used in code / flag |
| UnifiedBus | A high-speed interconnection base for supernodes | To provide the physical basis for "repository accessible." |
| URMA | Unified Remote Memory Access | The software abstract layer expresses remote reading and writing as standard |
| UDMA | Unified Direct Memory Access | Data transmission engine, which is the bottom back-end engine for the SHMEM RMA/ AMO; This paper focuses on its capacity to submit WQE side by side to Device. |
| jetty | The communication queue of the URLa / connection is abstract and can be compared to RDMA QP | Load WQE transport, target-end association and finish processing |
| EID | Endpoint Identifier, URLa endpoint identification | Mark remote communication end in the URLa layer for location and route |
| WQE | Work Queue Entry | One RMA/ AMO hardware work request |
| SHMEM | Ascend Distributed communications library based on OpenSHMEM | Provides a PE number, symmetric memory, synchronised original; UDMA is its device side RMA backend |

The AIV direct-drive communication path for URMA is shown in diagram 1:

![aiv_direct_urma_communication_path](images/aiv_direct_urma_communication_path.png)

This paper focuses on the communication initiation link shown in figure 1: how AIV constructs WQE on the side of Device and writes data into the symmetrical memory of other PEs through RMA.

## 3. The software store: From UnifiedBus to AIV

![unifiedbus_udma_shmem_software_stack](images/unifiedbus_udma_shmem_software_stack.png)

AIV direct-to-URMA relies on a layered set of software and hardware communication stores from bottom to top with UnifiedBus  UDMA → SHMEM  AIV operator code.

### 3.1 UnifiedBus: Provides a base for "repository accessible"

The aim of UnifiedBus (UB) is to connect to the supernode with a view to enabling multiple PEs to communicate in a way that is closer to memory access. For the upper layer, the key point is not its link details, but it provides an interconnected base that can carry RMA/ AMO. The developers do not deal directly with physical links, but do remote reading and writing by abstract means such as URMA, SHMEM, UDMA, etc.

### 3.2URMA: express remote access as standard

URMA describes "writing a remote memory" as an executable hardware operation. It provides conversion and delivery capability between the SHMEM 's PE synonym and the bottom connected endpoint search. Two key concepts:

- EID is an endpoint idifier for the URMA layer to identify accessible remote communication endpoints. The PE number in SHMEM needs to be mapped from running to the corresponding URLA endpoint.

- Jetty is an URMA 's communication queue or connection in the abstract, which can be compared to the QP in RDMA. Launcher delivers WQE to the target end through jetti, and hardware executes RMA/AMO according to the address, length, type of operation and target information in WQE.

A typical RMA operation requires a description: home address, remote address, data length, target EID/ target PE, delivery jetti, type of operation (put/ get/ operational). This information eventually forms WQE, which is then sent to the hardware queue for execution.

### 3.3 SHMEM: Allow remote addresses to be referred to by the "Same Pointer + PE"

SHMEM uses the PGAS (Partitioned Global Address Space) model. Synchronize all PE calls`aclshmem_malloc(size)` Assign objects of the same size, the returned pointer is the symmetric memory pointer. In the warehouse, the Device code generically names this pointer variable as `gva`（global virtual address）; This paper has been followed by a uniform reference to "symmetrical pointer" or "symmetric memory" to avoid readers using it as a name for a specific object.

Heap layout agreement for symmetrical synonyms from SHMEM (see shmem warehouse) [docs/principles/init_finalize.md](https://gitcode.com/cann/shmem/blob/master/docs/principles/init_finalize.md)）：

- Every rank holds its own `heap_base[i]`，`aclshmem_malloc` From the header.

- When all rank synchronizes the same size, next to the heap in virtual address space:`heap_base[i+1] − heap_base[i] = heap_size`.

- So the address of the same object on PE[i] = `heap_base[i] + offset`, the virtual addresses on different PEs vary, but one fixed step apart from the other (`heap_size`) the whole number.

![symmetric_heap_address_mapping](images/symmetric_heap_address_mapping.png)

`aclshmem_ptr(p, pe)` The logic is this formula:

```
remote_p = heap_base[pe] + (p − heap_base[my_pe])
        = p + (pe − my_pe) × heap_size

```

The caller simply needs to provide "the home symmetry pointer + target" `PE`", UDMA and other RMA interfaces will position the same object on the remote PE at this fixed step, without a business call. `aclshmem_ptr`。`aclshmem_ptr` When a symmetrical pointer on a remote PE is required to be obtained directly in a Device code (e. g. `aclshmem_signal_wait_until` Wait for the remote signal.

### 3.4 UDMA: Submitted by Device side RMA

UDMA (United Direct Memory Access) is the data transfer engine and Device side data surface interface in the SHMEM system. It is designed for cross-PE symmetrical access and submits the put,get, AMO, put-with-signal operations to the bottom transmission path.

There is only one difference between it and the traditional path: the location of the point of submission. In the traditional path, Host calls the API, Device only calculates; UDMA allows AIV to submit RMA/ AMO directly in the kenel, making communication part of the operator data plane.

> The word "direct" here emphasizes AIV initiating remote access requests instead of AIV directly managing physical links, connection creation or communication domain life cycles.

SHMEM Externally `aclshmemx_udma_*` Series Device API (in prefix) `x` ) which are commonly used:

- `aclshmemx_udma_put_nbi(dst, src, buf, elem_size, pe)`: Non-barrel put

- `aclshmemx_udma_get_nbi(dst, src, buf, elem_size, pe)`: Unblocked get

- `aclshmemx_udma_put_signal_nbi(dst, src, elem_size, sig_addr, signal, pe)`:put write remote after completion

- `aclshmemx_udma_quiet(pe)`: submitted UDMA operation completed (with PE parameters, different from generic) waiting for this end to be sent to the PE `aclshmem_quiet()`）

- `aclshmemx_udma_atomic_add(dst, value, pe)`: Remote atom plus

`nbi` means nonblocking immediate. The call returns before remote completion. Use `quiet`, `signal`, or an `AMO counter` to establish completion explicitly. UDMA provides device-side submission and completion handling within the SHMEM programming model, including symmetric memory, teams, and barriers.

## 4. UDMA Foundation

### 4.1 UDMA, DMA, and RDMA

| Mechanisms | Organisation | Scope of access | Typical semantic |
| --- | --- | --- | --- |
| DMA | Device or DMA engine | This device memory or host memory | Local removal, often used to move data within or between the host and the device |
| RDMA | Host Side Repository / NC queue | Remote Node Memory | Host ready QP/ MR/ WR, webcard executes remote reading and writing |
| UDMA | Devece Kernel Internal | Remote PE symmetry | AIV Construct remote access requests in kenel by URMA/ UB |

The key point for UDMA is not the DMA portability per se, but the remote access point to the submission point on the side of Device.

### 4.2 UDMA Resource Model

A UDMA operation normally relies on the following resources:

| Resources | Source | Role |
| --- | --- | --- |
| Symmetric Memory | SHMEM Host Initialisation Phase Allocation | Provide demagogic home / remote address relationships |
| PE / Team Info | SHMEM runtime | Map operational target PE to a communication endpoint |
| EID | URMA | Identify remote endpoint for hardware location |
| jetty | URMA | Load WQE transport and finish processing |
| WQE | AIV / UDMA interface construction | Description of the address, remote address, length, type of operation and target |
| UDMA work buffer | Kernel in or Device side temporary space | Workspace used to construct interfaces in UB/ request submission |

Host completes symmetric memory, communication domain, jetty/ EID mapping, etc., and sends the required state on the side of device to kenel before it starts. After entering the kennel, AIV will no longer reconnect, but will revert to the UDMA operation with these initialized resources.

The initialization of Host can be summarized as four types of work, by reference to the UMDK resource model:

1. Endpoint found: Determines the EID available for this device and establishes a mapping relationship between the SHMEM PE and the URLA endpoint.

2. Queue preparation: Creates the Queue resource that is used to submit and complete the process and links to the remote jetti.

3. Memory register: register this end buffer zone as a memory section that can be accessed remotely, recording virtual addresses, length, access and token attributes.

4. Remote resource exchange: Exchanges endpoint, memory and jetti descriptions through the control channel, allowing the port to construct remote access requests for the specified target PE.

Upon completion of these preparations, the UDMA will no longer need to create a connection or re-register memory in the kennel.

### 4.3 Implementation Path for UDMA put

By `put_nbi` For example, the Debice side execution path can be broken into five steps:

1. AIV, get on the local GM. `src`(Any local pointer is sufficient and no symmetry is required.)

2. AIV Decision `dst`: local symmetrical pointer + target `pe`; RMA Interface Press `heap_base[pe] + offset` Formulas locate the same object on the remote PE, and write to the corresponding position.

3. UDMA interface `dst`、`src`、`buf`、`elem_size`、`pe` is the parameter organiser for WQE.

4. WQE is sent to the URMA/ UB hardware path by corresponding jetti.

5. Hardware completes remote writing; Follow-up adoption `aclshmemx_udma_quiet(pe)`, signal or AMO management completes semantic.

> `put_nbi` The return indicates that the request has been initiated and does not mean that the forward writing has been completed; Whether remote data can be consumed is presented separately by completing semantics.

analogue to the traditional RDMA: Software preparation WQE — notifys hardware that there are new requests → Hardware resolution addresses, length, permissions and target  Implementation of DMA/ Web Send  Completion event after completion. UDMA is similar in abstract, but the sponsor has changed from a Host user-state program to an AIV kernel; The completion of the event may not necessarily be the Host side CQE, but through `quiet(dst_pe)`, signal or AMO code is expressed on the side of the device.

### 4.4 Control side-by-side

UDMA paths can be divided into:

- Control surface (Host): SHMEM initialization, symmetric memory allocation, communication domain creation, jetti/ EID mapping, device state release.

- Data surface (AIV): Local src organization, symmetrical pointer+ `pe` Transfers, WQE submission, per-PE `udma_quiet`, signal / AMO notification, follow-up consumption.

This separation is why UDMA can lower the Host round trip. Host is no longer involved in the submission of communications on each round of Tile or PE for each target, and AIV completes the "calculation, submission of communications, waiting for partial completion, continuation of calculations" in a single kennel.

### 4.5 UDMA suitable access pattern

UDMA is better suited to continuous, aggregate and demagogic access patterns:

- Data can be used to aggregate into continuous segments by target PE, reducing the number of WQEs.

- Remote target addresses can be derived from symmetric objects and fixed deviations.

- Synchronization conditions can be expressed in per-PE quiet, signal or AMO code.

- The number ofshape, tile size, PE is relatively stable, allowing for templates and pipeline.

If the data particles are small, if the remote communication segments are irregular, or if the conditions for completion depend only on global Barrier, the UDMA path will need to be reduced by the AIV data reordering, latout restraint or phase splitting.

## 5. Traditional path vs AIV + UDMA path

![traditional_vs_aiv_udma_path](images/traditional_vs_aiv_udma_path.png)

The main problem with the traditional path is not the absolute time-consumingness of a single launch, but rather the fragmentation of successive operations into multiple Host scheduling phases. Host round trip co-match costs for small tile, multiple PE, multiple rounds of communications are scaled up.

The AIV direct drive to the URMA changed the way communications are organized in three dimensions:

| Traditional issues | Treatment of AIV direct-to-URMA |
| --- | --- |
| Host launch and synchronisation pipeline continuity | Communications are initiated in kennel, Host is responsible only for initialization and start-up. |
| Remote address for Host puzzle | Symmetrically same name for memory objects, local pointer + p |
| Barrier, too thick. | Locally complete with aclshmemx_udma_quiet(pe), signal or AMO code |

The source of the proceeds can be summarized in three points: reduction of the Host round trip, reduction of the remote address symmetric memory by agreeing to save it from the remote address puzzle, and reduction of the synchronised particles from the global barrier to the PE or tile level.

Accordingly, the developers need to manage the local buffer life cycle, PE mapping and semanticity in the kennel -- this is what the following sections are about to unfold.

## 6. Address model: Asymmetric use of local src with symmetric memory

The most prone link to error in the decision-side allgather is address processing. The key truth is:`put_nbi` Two address parameter synonyms --`src` It is a local pointer at this end.`dst` It must be a pointer on symmetrical memory.

The corresponding data flow is shown in figure 5:

![remote_write_and_signal_data_flow](images/remote_write_and_signal_data_flow.png)

### 6.1 Home `src` vs Remote `dst`

| Parameters | Expression | Annotations |
| --- | --- | --- |
| Home src | Any local GM pointer | An AIV organized locally can be a slice of input_gm, or an AIV own turnbuffer. Do not require to fall on symmetric objects - UDMA at this end SGE fills only va/len |
| Remote dst | Local symmetry pointer + p | must be symmetrical. The caller passes the local symmetrical pointer, the RMA interface locates the same object on the pe based on the heap_base[pe] + formula |

In other words:

- This is a direct-AIV, which already has the data tissue somewhere, gives the finger. `put_nbi` All right.

- The far side doesn't need to be deduced -- just... `dst` It's a symmetrical object, and a pointer is enough. There is no need to calculate deviations manually.

If the business does need to press a PE entry within the same symmetry object (e.g., the target PE places "data from each src PE" in a different location), that is the business 's own-defined layout, not the SHMEM. The following is a common writing -- this is where the data to be sent to PE 0. N-1 is set in dst_pe in order `input_gm` Up, every PE's in length. `elem_size`：

```
T *src = input_gm  + dst_pe * elem_size;       // Home: The paragraph "to dst_pe" from local buffer
T *dst = symm_dst  + my_pe  * elem_size;       // Remote: symmetrically pointer + written by engagement (src_pe slice)

aclshmemx_udma_put_nbi(dst, src, work_buf, elem_size, dst_pe);

```

Note:

- The local offset `+ dst_pe * elem_size` is a layout convention for `input_gm`. SHMEM only requires `src` to point to the data for `dst_pe`. Ordering the segments by destination PE simplifies the loop.

- Remote `+ my_pe * elem_size` It's the business's own agreement to receive symmetry objects (to let the target PE know which src from), and neither does the SHMEM.

- The only thing that SHMEM can guarantee is when it comes in "Symmetrically" + `dst_pe`RMA interfaces can `dst_pe` Finds the corresponding position for the same object.

### 6.2 Key Constraints

- `src` It's a local perspective address, AIV can get it any way.

- `dst` A local symmetry pointer + target `pe`; Because all PE heaps are at virtual address space equidistance, RMA interface press `heap_base[pe] + offset` Found the same object at the far end.

- Synchronize all PE calls`aclshmem_malloc(size)` Distribute the same size, otherwise the equidistance length of the next heap is destroyed.`aclshmem_ptr` Formula lapse (see shmem warehouse) [docs/principles/init_finalize.md](https://gitcode.com/cann/shmem/blob/master/docs/principles/init_finalize.md) and [docs/debug/Troubleshooting_FAQs.md](https://gitcode.com/cann/shmem/blob/master/docs/debug/Troubleshooting_FAQs.md)）.

## 7. Programming model: AIV Direct-Direct Communication Division

"AIV direct drive" means that the communication point is called down to the AIV Kernel from the Host side base. Host is responsible only for one-time resource preparation, and AIV initiates RMA/ AMO directly through UDMA while executing the operator logic.

| Phase | Subjects of responsibility | Main work |
| --- | --- | --- |
| Initialization | Host | aclshmemx_init_attr, aclshmem_malloc allocate symmetry objects, create communication domain, prepare jetti/ EID mapping, release device state |
| Data Organization | AIV | Src organized locally for each PE (any local pointer, not required) |
| Communication submission | AIV | Call on the aclshmemx_udma_put_nbi / get_nbi / put_signal_nbi / AMO class interface to submit WQE with local symmetry + p |
| Process completed | AIV | Local completion conditions expressed by aclshmemx_udma_quiet(pe), signal or AMO code |
| Follow-up consumption | AIV / Downstream | Reuse local buffer or consumption data on target symmetry objects after meeting the condition |

## 8. Complete syntax and synchronization models

A.V. is in direct communication.`put_nbi` / `get_nbi` The return does not mean that remote data are already available.`nbi` Only indicates that the operation has been initiated, and that follow-up also requires a clear completion semantic restraint of local buffer reuse, target end consumption and phase switch.

The completion of semantics can be broken into three levels:

| Level | Organisation | Semantic boundary |
| --- | --- | --- |
| Present | Put_nbi / get_nbi returns | WQE initiated, not remote data visible |
| Specify PE Completion | aclshmemx_udma_quiet(pe) | The currently submitted UDMA operation sent by the current PE to the pe is complete |
| Target end consumer | If you want to be a part of the game, you'll have to be a part of it, aclshmem_signal_wait_until + signal, AMO coder or barrier | Target end with clear access conditions to read the corresponding communication segment |

`aclshmemx_udma_quiet(pe)` Fits to limit the life cycle of the resource at this end, e.g. when local buffer can be reused. It's not the team Barrier, nor does it mean that the other PE operations have been completed.

The availability of consumption data at the end of the target should be expressed using an independent completion notification agreement. Common practice:

- Use `aclshmemx_udma_put_signal_nbi(dst, src, elem, sig_addr, signal, pe)` Write remote signal after data writing; Target for `aclshmem_signal_wait_until` Wait.

- Use multiple PE sources when writing to the same object PE `aclshmemx_udma_atomic_add` Expression arrives in count, avoiding common writing conflicts.

> Synchronization principle: use the PE level to complete semantics within the tile; The stage switch is used by team Barrier. The global barrier is used only when all PE data need to be harmonized into the next phase.

## 9. Practice five steps: build-side

Here's the example of allgather (i.e. shmem warehouse) `examples/udma_demo` (a) the form of the realization. MoEdispatch, KV shuffle, TP alltoall in real business are just different players from the same set of UDMA interfaces.

### Step 1: Host Initialisation of SHMEM and symmetric objects

```
aclshmemx_init_attr_t attr;
test_set_attr(my_pe, npes, local_mem_size, ip_port, uid, &attr);

// Cut SHMEM data backends to UDMA
attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr);

// Symmetric Memory: All PE Synchronized Calles, Same size
//  - Carry src paragraphs (my_pe) and dst paragraphs (other PEs) with a symmetric object
auto *gva = static_cast<uint8_t *>(aclshmem_malloc(npes * msg_size));

// Host writes the input of this PE to your own part of the gva
aclrtMemcpy(gva + my_pe * msg_size, msg_size, host_input,
            msg_size, ACL_MEMCPY_HOST_TO_DEVICE);

```

`option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA` It's a key switch to cut the SHMEM data to the UDMA backend, without setting up a meeting with `aclshmemx_udma_*` Interface does not match. Host also needs to complete initialization of communication domain, jetti/ EID, device state (from) `aclshmemx_init_attr` (At the same time.)

> Force: All PE Sync Calles `aclshmem_malloc` and allocate the same size, otherwise the equidistance length of the adjacent header is destroyed and remote writing falls to the wrong address (see shmem warehouse). [docs/debug/Troubleshooting_FAQs.md](https://gitcode.com/cann/shmem/blob/master/docs/debug/Troubleshooting_FAQs.md)）.

### Step 2: Access PE information in Device

```
const int64_t my_pe = aclshmem_my_pe();
const int64_t npes  = aclshmem_n_pes();

```

If you use the SHMEM team, you also need to get the team inside rank before you map to the global PE. There should be no mixing of team internal and global PE numbers.

### Step 3: AIV Prepare UDMA work buffer

```
AscendC::TPipe pipe;
AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
pipe.InitBuffer(buf, UB_ALIGN_SIZE * 2);
AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UB_ALIGN_SIZE * 2, 0);

```

UDMA interface requires a paragraph 64 UB Workspace for B (Reference) `aclshmemx_udma_put_nbi` It's... `buf` (e) Description of parameters). This step does not require the data to be moved locally - the src of allgather already has `gva + my_pe * msg_size` Go on.

### Step 4: AIV Push this PE segment to all other PEs

```
for (int i = 0; i < npes; ++i) {
    if (i == my_pe) {
        continue;                                 // UDMA.
    }
    aclshmemx_udma_put_nbi(
        gva + msg_size * my_pe,                   // dst: The paragraph on my _pe on the remote gva
        gva + msg_size * my_pe,                   // src: The paragraph on my _pe on this gva
        (__ubuf__ uint8_t *)ubLocal.GetPhyAddr(),
        msg_size, i);
    aclshmemx_udma_quiet(i);                      // UDMA limit: avoid simultaneous distribution of PE to the same target
}

```

Key points:

- This end src and remote dst are the same name as the outfset: because allgather is the same place as all PE data.

- Self branch skips - the same object is local on this PE.

- `udma_put_nbi` The UDMA header file clearly states "concurent RMA/AMO to the same PE are not supported", so the reference example corresponds to one after each put `pe` It's... `udma_quiet`.

### Step 5: Phase Barrier

```
aclshmemx_barrier_all_vec();

```

AllgatherallPEparts need to land at the time of completion, so use a collective Barrier. If business only cares about "the corresponding PE section has arrived", it can be replaced with `aclshmemx_udma_put_signal_nbi` + `aclshmem_signal_wait_until` Do it. point-to-point Sync.

The complete path is shown in the diagram 6:

![aiv_urma_complete_data_path](images/aiv_urma_complete_data_path.png)

## 10. Example:

The following reference is made to the shmem warehouse `examples/udma_demo/udma_demo_kernel.cpp` The whole-gather mode.

In code:

- `ACLSHMEM_DEVICE`: the devece function modifies the macro and marks this function running on the side of the NPU.

- `GM_ADDR`:device kennel entry type to NPU global device memory (GM).

- `__ubuf__`: Pointer to AI Core internal cache (UB), the UDMA needs at least 64B 's UB workspace.

### 10.1 device kernel：`udma_put_nbi` Version

Every PE, put "your own part." `gva + msg_len * my_pe` Push to all other PE fields:

```
extern "C"__global__ __aicore__ void udma_all_gather_kernel(
    GM_ADDR gva, GM_ADDR dump, int message_length)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> buf;
    pipe.InitBuffer(buf, UB_ALIGN_SIZE * 2);
    AscendC::LocalTensor<uint8_t> ubLocal = buf.GetWithOffset<uint8_t>(UB_ALIGN_SIZE * 2, 0);

    int64_t my_pe   = aclshmem_my_pe();
    int64_t pe_size = aclshmem_n_pes();

    for (int i = 0; i < pe_size; i++) {
        if (i == my_pe) {
            continue;                       // UDMA.
        }
        aclshmemx_udma_put_nbi(
            gva + message_length * my_pe,    // dst: The remote gva on my_pe
            gva + message_length * my_pe,    // src: The paragraph on my _pe on this gva
            (__ubuf__ uint8_t *)ubLocal.GetPhyAddr(),
            message_length, i);
        aclshmemx_udma_quiet(i);             // Avoiding simultaneous distribution of PE to the same target
    }
    aclshmemx_barrier_all_vec();
}

```

Key points:

- Use the same `gva` for local `src` and remote `dst`. Symmetric allocation maps the corresponding segments on both PEs. The host has already written the data at that address, so no additional local buffer is needed.

- Self branch (`i == my_pe`) Skips the UDMA, because the same object is local data on this PE and there is no need to go RMA.

- Every time put behind one `aclshmemx_udma_quiet(i)`, aligns with the limit in the UDMA header file "concurent RMA/AMO to the same PE are not supported".

### 10.2 with signal:`udma_put_signal_nbi`

If the target is to consume it as soon as the data arrives, take it. `udma_put_nbi` Change it to `udma_put_signal_nbi`And a symmetrical one. `sig_addr`：

```
extern "C"__global__ __aicore__ void udma_put_signal_kernel(
    GM_ADDR gva, GM_ADDR sig_addr, GM_ADDR dump_addr, int message_length, uint64_t signal)
{
    int64_t my_pe   = aclshmem_my_pe();
    int64_t pe_size = aclshmem_n_pes();

    for (int i = 0; i < pe_size; i++) {
        if (i == my_pe) {
            continue;
        }
        // PE for each target uses a different signal slot to avoid overlaying
        auto dst_sig_addr = sig_addr + sizeof(uint64_t) * my_pe;
        aclshmemx_udma_put_signal_nbi(
            gva + message_length * my_pe,
            gva + message_length * my_pe,
            message_length,
            (__gm__ uint64_t *)dst_sig_addr,
            signal, i);
        aclshmemx_udma_quiet(i);
    }
    aclshmemx_barrier_all_vec();
}

```

Target for `aclshmem_signal_wait_until` Waiting for the signal slot to be converted to the PE `signal`, i.e., consumption data.

### 10.3 Host side response

References `examples/udma_demo/main.cpp` _Other Organiser

```
aclInit(nullptr);
aclrtSetDevice(device_id);
aclrtCreateStream(&stream);

aclshmemx_init_attr_t attributes;
test_set_attr(pe_id, n_pes, local_mem_size, ipport, uid, &attributes);
attributes.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);

uint8_t *ptr = static_cast<uint8_t *>(aclshmem_malloc(npes * msg_size));

// Write this PE input to your own section on tr
aclrtMemcpy(ptr + my_pe * msg_size, msg_size, host_input,
            msg_size, ACL_MEMCPY_HOST_TO_DEVICE);

// Start Devise Kernel
launch_udma_all_gather(block_dim, stream, ptr, dump, msg_size);
aclrtSynchronizeStream(stream);

```

Attention. `option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA`- This is the key switch that cuts the back end of the SHMEM to the UDMA. If not set, default to MTE backend, call `aclshmemx_udma_*` Interfaces do not match initialization.

## 11. Summing up

AIV + UDMA does not migrate the Host Communications API machine to Device, but changes the location of the communication layout. Host perform a one-time initialization; After entering the kennel, AIV continues to perform downstream calculations based on the businessshape organization data, launch RMA, process local synchronization.

The path applies to scenarios with the following characteristics:

- Data can be naturally organized as "local sections of PE aggregation" by target PE aggregation, or with AIV low-cost tissue.

- Communications and calculations are closely interlocking, and Host side staged scheduling will bring a clear hole.

- Shape, Tile, PE relationships are more stable and suitable for regular quantization and pipeline conversion.

- The correct agreement can be reached. `aclshmemx_udma_put_signal_nbi` + `aclshmem_signal_wait_until`AMO clearly or stage Barrier.

The typical mode of arrival of the notification is shown in chart 7:

![arrival_notification_flow](images/arrival_notification_flow.png)

> Signal means an agreement. The order, visibility and waiting manner of the data and signal areas should be consistent with the Platform API semantics and should not be replaced by a common memory visibility view.

When the above conditions are established, allgather, alltoall, MoEdispatch/ combine, KV shuffle etc. can avoid being split into "calculated" returns the Host → communication  returns the Host multi-stage process again, but is organized as a continuous execution path within the same AIV kennel: once the local src organization has been completed, the data is entered into the symmetric memory of the target PE. This optimizes the eventual integration of operator features.
