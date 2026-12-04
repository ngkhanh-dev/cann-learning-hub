# Developing HCCL Point-to-Point Communication Operators with AICPU

## 1 Foreword

In high-performance computing and large modeling training scenarios, standard combined communication scripts typically meet most of the needs. However, in certain settings where particular algorithms are organized, irregular communications are topping up, or where fine control of synchronous time series is required, developers need more flexible communication capabilities. This paper will provide a more detailed description of how to develop custom operator using the Hcomm layer communication operator programming interface, using the custom Send/ Recv operator example under the AICPU+TS engine.

## 2point-to-point Communication operator Introduction

point-to-point Communication means the mode of communication between two Ranks in communication domain for the direct transmission of data, one as the sender and one as the receiver. It is often used to receive and distribute data on active values in the pipeline parallel scene. The point-to-point communication consists of two basic operator messages, which need to be paired and dispatched sequentially by the sender and the receiving end.

![p2p_send_recv_operator_introduction](images/p2p_send_recv_operator_introduction.webp)



Send operator: The source process sends the data blocks in the memory to the specified target process.

Recv operator: Target process to receive data from the specified source process and deposit it in the local RAM buffer zone.

## 3 point-to-point Communication operator Rationale

![p2p_operator_principle](images/p2p_operator_principle.png)


**Sendend operator execution:**

**Step 1:** Preparation of data.

Sender executes the local copy task by entering the pending data from the user into the memory copy of the communication (HcclBuffer).

**Step 2: ** Sends a synchronized signal of data readiness to the receiving end.

After the sender copys the data to the communication memory, performs the notifyRecord mission, sends a synchronized signal to the receiving end, telling the receiving end that the data is “ready and accessible”.

**Step 3: ** Performs notifyWait task, is in a state of waiting. Waits for receiving end data to read the completed synchronisation signal.

**Step 4: ** Releases the waiting status after receiving the recipient ' s data to read the synchronised signal.

**Receiver execute Recv operator:**

**Step 1: ** Performs notifyWait task, is in a state of waiting. Waiting for sender to prepare the data.

**Step 2:** indicates that the data is ready when the synchronised signal from the sender is received. Performs remote unilateral reading operations, direct access to the memory address of the sender through physical links, and copys the data into the local memory.

**Step 3: ** Performs notifyRecord message message sender "Data copy completed " for sender end release or reuse memory.

## 4 Customised point-to-point Communication operator Implementation Process

### 4.1 Source

Developers can click on the link below to get a full sample code.

<https://gitcode.com/cann/hccl/tree/master/examples/04_custom_ops_p2p>

Overall process:
![custom_p2p_operator_workflow](images/custom_p2p_operator_workflow.png)




Custom communication operator requires the operator control section and the operator data section to be achieved.

- operator Console: Called through the operator entrance, executed on the Host side, to request communication resources for the operator surface implementation requirements, including communication Channel and communication Thread, to send down the operator data plane Kernel to Device.
- operator Data surface: The current case is executed on AICPU side of Device and is responsible for the operator data surface task and for data movement and synchronisation.

### 4.2 operator Control Implementation

![custom_p2p_operator_control_plane](images/custom_p2p_operator_control_plane.png)



**Step 1: Initialize communication context**

Code location: send.cc/recv.cc

The communications context is the resources required to carry the operator implementation. The core of this phase is **Calls the control interface (blue nodes in the chart)** Creates the context for the operator execution at both sending and receiving ends. Because the resources are Per-Device, both sending and receiving parties need to establish their own communications endpoints.

When HcclSendCustom or HcclRecvCustom is called several times, the existing resource context is restored. When first called, it triggers initialization of the resource:

1. **Background check: ** Check if the AICPU resource context exists for the current communication domain through HcclEngineCtxGet. Purpose: The communication context is the reuse of resources for operator repeat execution to enhance performance.

1. **Resource requests:**

   **Thread: ** Call HcclThreadAcquire to apply for an execution thread on the Device side.

   **Channel:** Call HcclchannelAcquire to create point-to-point physical communication links.

   **Hccl Buffer:** Call HcclGetHcclBuffer to apply for communication memory.

   **Notify: ** Call aclrtCreateNoty to create a synchronized signal resource for Host-Device synchronization.

1. **Resource hard copy: **Host covers the requested resource handle (Thread ID, Channel Handle, Notify ID) in the structure, copying device memory on the side of Device via aclrtMemcpy.

   Purpose: To let AICPU Kernel know which route it should run, to whom, to which signal it will listen.

**Step 2: Downshot Kernel**

Code location: launch_kernel.cc

When the operator execution resource is ready, the host side sends the kennel to the device for execution.

ACL Stream is used to achieve agglomeration control:

1. **Load operator information: ** Call aclBinaryLoadFromFile (enclosed in LoadAICPUKernel method).
1. **Sends synchronous signals: ** Call aclrtRecordNoty (g_noties [0], stream) to send synchronous signals and notifys that Device operator has been sent.
1. **Sending task:** Call acltLaunchKernel, to push the HcclLaunchP2PAicpuKernel function to the task queue and send down operator Kernel.
1. **Block pending completion: ** Call aclrtWaitAndResetNoty (g_notifys [1], ...). Host threads are hung up here (Sleep) until Device returns the Synchronous Signal "end" to ensure that the main function does not destroy resources in advance.

### 4.3 operator Data Field Implementation

![custom_p2p_operator_data_plane](images/custom_p2p_operator_data_plane.png)



**Device Side Execution operator**

Code location: aicpu_kernel.cc & exec_op.cc

This phase will complete Kernel implementation by calling the data face interface (Yellow nodes in the chart)** on the side of Device. AICPU carries out data copies and syncs between receiving and sending to Rank on the OpType basis.

The internal instructions of Device are implemented as follows:

**1.Wait for the order:** After Kernel starts, the execution of HcommAclrtNotifyWaitOnThread will be completed for Host's RecordNoty.

**2.ExecOp: ** Based on opType split logic.

**Sender:**

- **Data copy: **Calls the HcommLocalCopyOnThread interface to copy user data (sendBuf) to HCCL communication to transfer memory (LocalBuffer).
- **NotifyRecord task: ** Call Hcomm ChannelNotyRecordOnThread interface to send ACK signals (notify the recipient that the data are ready on the receiving end).
- **NotifyWait task: ** Call HcommchannelNotifyWaitOnThread interface to wait for SIGNAL signals (waiting for the recipient to inform that this card data has been read out).

**Receiver:**

- **NotifyWait mission: ** Call HcommchannelNotyWaitOnThread to wait for ACK signal (waiting for sender to inform that data is ready).
- **Unilateral reading: ** Calls the HcommReadOnThread interface to get data from the sender's RemoteBuffer pull directly into its recvBuff.
- **NotifyRecord task: ** Calls the HcommchannelNotyRecordOnThread interface to send SIGNAL signals (notify sender that data reading has been completed).

**3.Sending end signal:** After completion of the mission, Device calls the HcommAcltNottiforOnThread interface to send a synchronous signal, telling Host operator is complete and wakes up Host.

## 5 instance execution

### 5.1 Sample Design

This is the case. 8 One for the rank. communication domain . Rank id is an even number of rank as the sender, sending its rank number. Rank id is an odd number of rank as the receiving end, so the odd number of rank in the print results received the previous rank id.

![p2p_sample_communication_design](images/p2p_sample_communication_design.png)


### 5.2 operator call process

![p2p_operator_invocation_workflow](images/p2p_operator_invocation_workflow.png)


**Step 1: Host side readiness data**

Code location: main.cc

This phase requires that the data required for the Hostside Send end be prepared and moved to the Davice side device memory and that, before calling any operator interfaces, it be ensured that the data is already located in the NPU side of the Device device memory. The recv end only needs to be ready to receive memory on the Device side.

Sender:

1. **Application memory: ** Call acltMaloc to apply for hostBuff on the Host side, apply for sendBuff on Device side.
1. **Data initialization: ** Generate test data in Host side memory (e. g. float arrays of 0, 1, 2 ...).
1. **Data copy: ** Call acltMemcpy to write the array generated on the Host side to the endBuf on the Device side. Note: Without this step, the next version of Device will read a random value that is not initialized.
1. **operator call: ** Call HcclSendCustom Custom operator.

Receiver:

1. **Applying for memory:** Call aclt Malloc to request recvBuf on the Device side.
1. **operator call: **CcclRecvCustom custom operator.

**Step 2: Host side-back results**

Code location: main.cc

Host received a synchronized signal from Device, confirming that Device is complete and taking the results back for validation.

1. **Host restoration:** 4.2 Step 2 The AclrtWaitAndResetNotify called in Kernel receives the end signal from Device and the Host thread is back on track.
1. **Stream synchronization:** Call aclrtSynchronizeStream to ensure that all operations are complete.
1. **Resume (Recv end only):** Call acltMemcpy (Device->Host) to move the final result from recvBuf on the Device side back to the Host side memory.
1. **Verify and clean up: **Host print results, verify values correct and eventually destroy Streat, Context and Device resources.

### 5.3 compile and install

The following command is performed under the CANN/hccl code repository directory to compile and install custom operator packages:

```bash
# Sets the CANN package environment variable, for example, by default installation path for root users
source /usr/local/Ascend/cann/set_env.sh

# Execute the build.sh script for compilation and specify custom operator project paths throughcustom_ops_path
bash build.sh --vendor=cust --ops=p2p --custom_ops_path=./examples/04_custom_ops_p2p


# Custom operator install packaged under the code warehouse buld_out directory
./build_out/cann-hccl_custom_p2p_linux-<arch>.run --install
```

Custom operator package installation information as follows:

- Header:{ASCEND_HOME_PATH}/opp/vendors/cust/include/hccl_custom_p2p.h
- Dynamic library:{ASCEND_HOME_PATH}/opp/vendors/cust/lib64/libhccl_custom_p2p.so
- AI CPU operator description file: ${ASCEND_HOME_PATH}/opp/vendors/cust/aicpu/config/libp2p_aicpu_kernel.json
- AI CPU operator package: ${ASCEND_HOME_PATH}/opp/vendors/cust/aicpu/kernel/aicpu_hccl_custom_p2p.tar.gz
- Install scripts:{ASCEND_HOME_PATH}/opp/vendors/cust/scripts/install.sh


### 5.4 executable for testing

**Close AI CPU operator signature function:**

The AI CPU operator package will be loaded to Device at start-up and will drive the default security check to ensure the integrity of the package. The user, however, compiles the AI CPU operator package generated by itself without the signature header, and therefore requires manual closure of the signature-driven mechanism before it can be loaded properly.

The following commands are used to perform on a physical machine using root users, for example, device 0:

```shell
npu-smi set -t custom-op-secverify-enable -i 0 -d 1    # 0 Card enables signature configuration switch
npu-smi set -t custom-op-secverify-mode  -i 0 -d 0     # 0 Cut off the checkout.
```

Two orders need to be executed in tandem, one of which is not necessary:

- Article I `-t custom-op-secverify-enable -d 1` (ii) The setup below for the signature mode will be effective only if the switch is open for the **-permit configuration; It just makes the "checking" thing configurable and does not mean opening the check.
- Article 2 `-t custom-op-secverify-mode -d 0` **Date close signature**: Mode value `0` means "Close authentication, no signature" (the remaining value: 1 is a certificate, 2 client certificate, 3 client certificate, 4 community certificate, 5 client or community certificate, 6 client or community certificate, 7 client or community certificate by default 5).

of which `-i` Specified device ID (by `npu-smi info -l` Query NPU ID,`-d` Specifies the attribute value for the corresponding profile.

The closure of the security-driven signature mechanism has certain security risks and requires users to ensure the safety and reliability of custom communications operator and to prevent malicious attacks.

**Amend the AI CPU White List:**

If the user adds an AI CPU operator package, the AI CPU operator package needs to be configured simultaneously to the AI CPU white list. Edit ascend_package_load.ini files using the root user default installation path as an example:

vim /usr/local/Ascend/cann/conf/ascend_package_load.ini

Append the following to row by row:

```ini
name:aicpu_hccl_custom_p2p.tar.gz
install_path:2
optional:true
package_path:opp/vendors/cust/aicpu/kernel
load_as_per_soc:false
```

The fields mean as follows:

- Name: tar package name.
- Install_path: The install path list value on Device, the AI CPU Kernel file path must be set to 2.
- Option: Default to true, skip loading if the corresponding package does not exist.
- Backage_path: the relative path under the CANN Toolkit bag on the side of Host.
- load_as_per_soc: Whether each chip type is loaded.

**Preparation and execution of test samples:**

- Enter sample code directory

```bash
cd examples/04_custom_ops_p2p/testcase
```

- Compile

```bash
make
```

- Execute Test Example

```bash
make test
```

**The expected results of the experiment in this sample are:**

Rank is responsible for sending data for even-numbered nodes, for their rank number, and for receiving data for odd-numbered nodes, so that the odd rank in the print results receives the number of the previous rank.

```text
Found 8 NPU device(s) available
rankId: 1, output: [ 0 0 0 0 0 0 0 0 ]
rankId: 3, output: [ 2 2 2 2 2 2 2 2 ]
rankId: 5, output: [ 4 4 4 4 4 4 4 4 ]
rankId: 7, output: [ 6 6 6 6 6 6 6 6 ]
```
