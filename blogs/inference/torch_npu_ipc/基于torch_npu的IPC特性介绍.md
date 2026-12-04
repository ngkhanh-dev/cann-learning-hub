## 1. Background: Interprocess Device Memory Sharing with torch_npu

The IPC (Inter-Process Communications, interprocess communication) allows direct access to shared device memory between different processes without the need for a visible memory copy operation, thus significantly increasing the efficiency of communications. Ascend The atomic capability of IPC properties is currently provided on the basis of the Ascend Exchange for PyTorch (a plugin for Ascend NPU matching the PyTorch framework, also known as toch_npu), which allows developers to develop and optimize data communications scenarios that require multiple processes on a large scale, such as distributed training and reinforcement learning, to enhance data transmission performance and save device memory consumption. So far, it's... reinforcement learning Validation in practice that by enabling IPC properties, the training process can be avoided inference The process of copying heavy data, inference Process directly access weight data through shared memory has been significantly reduced inference The process ' s memory consumption. This paper will provide details on the rationale for IPC and how it is used.

## 2 torch_npu's IPC properties resolution

### 2.1 IPC Design in torch_npu

The overall IPC design logic of torch_npu consists mainly of the following two steps:
1.  **Sender Operations**
	
    (b) Covering the memory information of Tensor and Store (Storage) into a Handle and returning it in conjunction with key information such as the storage size (Storage_Size), storage deviations (Storage_Offset), and re-assembly functions for the receiving party;

2.  **Receiver Operations**

  The receiving process uses these parameters and the shared-memory handle to reconstruct the Tensor and Storage objects for cross-process access.

![torch_npu_ipc_communication_flowchart](images/torch_npu_ipc_communication_flowchart.jpeg)


<center>Figure 1. Toch_npu IPC communication flow chart</center>

Take, for example, reduce_tensor, whose process is as follows:

![reduce_tensor_flow_example](images/reduce_tensor_flow_example.png)


<center>Figure 2. Example of reduce_tensor</center>

**Sender process:**

1.  (a) A unified reducement portal: whether it uses multiprocessing or direct calls to reduce operations, the memory will eventually be reduced through the storage.\\share_npu_ interface;

2.  Memory Handle generation: The C++ realization of memory.\share_npu_ will determine whether virtual memory is enabled and call the corresponding acl interface. This process generates a memory handle (Handle) in string form and returns after packing with supporting parameters such as storage_offset;

3.  Parameters are passed to the user layer: When the upper Python acquires the parameters after packing, the complete data is returned in conjunction with the rebuild function for further use by the user and for distribution to the recipient.

**Receiver process:**

1.  Parameters capture and rebuild start: The recipient receives all parameters from the sender and calls the rebuild function to pass the parameters into, triggers the reconstruction of the NPU memory, which is done through the storage.\\new_shared_npu interface.

2.  Build memory resolution: The C++ realization of storeage.\\new_sharad_npu will call the corresponding acl interface depending on the virtual memory configuration. This step will deconstruct the memory of Handle and get the actual memory pointer. Additional mapping operations from physical to virtual memory are also required in scenarios where virtual memory is enabled.

3.  Returns the full store object: inside the interface, the memory pointer and parameters such as storeage_offset are sealed into the full store object and eventually returned to the upper Python level to complete the shared memory transfer process.

### 2.2 torch_npu IPC version constraint

**1.  HDK multi-process support constraints**

Since the multi-process function of HCCP was only realized for the first time in version HDK 25.0.RC1, it must be upgraded to version HDK 25.0.RC1 or higher for use.

**2.  HDK multiple Import support restrictions**

The HDK 25.3.RC1 version fixes problems that cannot be successfully imported when calling the aclrtMemImport FromShareable Handle interface. To match this improvement, the torch_npu 7.2.0 version removes memory map mechanisms that are incompatible with multiple imports. Therefore, if you want to use multiple import functions, you need to use HDK 25.3.RC1 or more.

**3.  CANN White List and P2P Support Limit**

CANN 8.3.0 has started to support the removal of white list restrictions and EnableP2P functionality. This has been matched by the torch_npu 7.2.0, which no longer requires manual control of the white list. Therefore, if you want to use these functions, use the CANN 8.3.RC1 version or more.

**4.  Torch_npu function matching limitations**

Torch_npu has adapted the improvements associated with HDK and CANN. To ensure that the function is running properly, it is suggested to use the torch_npu 7.2.0 or higher version.

**5.  Share limit within node**

Only memory sharing within** the same node is currently supported, while sharing across nodes is not supported.

**6.  Memory Format Limit**

Torch_npu currently only supports memory sharing in ND format. If you share your Storage through the IPC (inter-process communication), you must use ND formatting and do not support sharing in private memory format.

### 2.3 IPC Interface List


![ipc_interface_list](images/ipc_interface_list.png)


### 2.4 Cross-Card Memory Map

In processing reduce_tensor operations, the recipient can share the equipment across the equipment by mapping the received Tensor directly on other NPU devices. For example:

```python
# Receiver takes parameters

func, list_args = list(args)

# Modify target device number (examples map to card 1)

list_args[6] = 1  

# Rebuild tensor to target device

tensor2 = func(*list_args)
```

### 2.5 rebuild_npu_tensor parametric elaboration

The function of rebuild_npu_tensor is to reconfigure a Tensor pointer to shared memory storage devices. This function supports cross-equipment Tensor mapping and recovery, as defined in detail below:

```python
def rebuild_npu_tensor(

    tensor_cls,           # Tensor type (available by type(tensor))

    tensor_size,          # Tensor-sized

    tensor_stride,        # Tensor Step

    tensor_offset,        # Tensor offset

    storage_cls,          # Type of storage (required by type(storage))

    dtype,                # Data type

    storage_device,       # Storage device (change this parameter to achieve cross-card map)

    storage_handle,       # RAM Handle (received pseudo-require)

    storage_size_bytes,   # Byte size

    storage_offset_bytes, # Byte offset for storage

    requires_grad,        # Whether gradients are required

    ref_counter_handle,   # Quote Count Management Handle (No Changes)

    ref_counter_offset,   # Quote Count Offset (Prohibition of Changes)

    event_handle,         # Event Handle (the current version is not supported)

    event_sync_required   # Event Synchronization Mark (False is the current version)

)
```

[Note] Event synchronisation mechanism note: (1) PTA currently does not support Event serialization, creating Event and sequencing will trigger errors. (2) The sender performs a stream sync before creating an IPC shared memory.

### 2.6 Bottom Sharing Interface Description

#### 2.6.1 Core Interface Detailed

```python
# Sender: Create shared memory

storage_handle = tensor.storage()._share_npu_()

# Receiver: Rebuild the storage from handle

storage = torch.UntypedStorage._new_shared_npu(*handle_args)
```

#### 2.6.2_new_sharad_npu Paradigm

```python
def _new_shared_npu(

    storage_device,       # Storage device (change this parameter to achieve cross-card map)

    storage_handle,       # RAM Handle (received pseudo-require)

    storage_size_bytes,   # Byte size

    storage_offset_bytes, # Byte offset for storage

    ref_counter_handle,   # Quote Count Management Handle (No Changes)

    ref_counter_offset,   # Quote Count Offset (Prohibition of Changes)

    event_handle,         # Event Handle (the current version is not supported)

    event_sync_required   # Event Synchronization Mark (False is the current version)

) -> torch.UntypedStorage
```


## 3 Full Example Code

### 3.1 Direct transmission of Tensor between multiple processes

The following example shows how Tensor is transmitted directly through the multi-process:

```python
import torch

import torch_npu

import torch.multiprocessing as mp

from multiprocessing import Queue

def worker(tensor):

    print(f"Receiver received = {tensor}")

if __name__ == '__main__':

    # Must use the spawon method

    mp.set_start_method('spawn')

    tensor = torch.full((5,), float(1.0), device='npu:0')

    print(f"Sender sends tansor= {tensor}")

    # torch.npu.synchronize()

    p = mp.Process(target=worker, args=(tensor,))

    p.start()

    p.join()
```

Results of implementation:

![direct_tensor_transfer_execute_result](images/direct_tensor_transfer_execute_result.png)


### 3.2 Passing Tensor through multi-processing.Queué

The following examples illustrate how the transmission of Tensor is carried out using multi-processing.Queue:

```python
import torch

import torch_npu

import torch.multiprocessing as mp

from multiprocessing import Queue

def worker(tensor_queue):

    tensor = tensor_queue.get()

    print(f"Receiver received = {tensor}")

if __name__ == '__main__':

    # Must use the spawon method

    mp.set_start_method('spawn')

    tensor_queue = Queue()

    p = mp.Process(target=worker, args=(tensor_queue,))

    p.start()

    tensor = torch.full((5,), float(1.0), device='npu:0')

    tensor_queue.put(tensor)

    print(f"Sender sends tansor= {tensor}")

    p.join()
```

Results of implementation:

![queue_tensor_transfer_execute_result](images/queue_tensor_transfer_execute_result.png)


### 3.3 Pass Tensor through reduce_tensor

The receiver can modify the Device information of Tensor to enable cross-mechanical mapping:

```python
import torch

import torch_npu

import torch.multiprocessing as mp

from torch.multiprocessing.reductions import reduce_tensor

from multiprocessing import Queue

def worker(tensor_queue):

    shared_handles = tensor_queue.get()

    func, args = shared_handles

    print(func)

    list_args = list(args)

    # Modify target device to card 1

    list_args[6] = 1

    tensor = func(*list_args)

    print(f"Receiver received {shared_handles}, tensor = {tensor}")

if __name__ == '__main__':

    mp.set_start_method('spawn')

    tensor_queue = Queue()

    p = mp.Process(target=worker, args=(tensor_queue,))

    p.start()

    tensor = torch.full((5, ), float(3.14), device=f"npu:0")

    shared_handle = reduce_tensor(tensor)

    tensor_queue.put(shared_handle)

    print(f"Sender send {shared_handle}, tensor = {tensor}")

    p.join()
```

Results of implementation:

![reduce_tensor_transfer_execute_result](images/reduce_tensor_transfer_execute_result.png)


### 3.4 Pass Tensor via _share_npu_Tensor (collective mode of communication)

This approach is suitable for dealing with cross-process memory sharing in distributed frameworks, for example:

```python
import os

import torch

import torch_npu

import torch.distributed as dist

import torch.multiprocessing as mp

def worker(rank, world_size):

    """Distributed worker process."""

    #  Initialised Distribute Environment

    os.environ['MASTER_ADDR'] = 'localhost'

    os.environ['MASTER_PORT'] = '12355'

    torch.npu.set_device(rank)

    dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)

    pid = os.getpid()

    #  Process 0: Create shared memory

    if rank == 0:

        tensor = torch.full((5,), float(1.0), device='npu:0')

        #  Create shared memory

        local_storage = {"rank": rank, "storage": tensor.storage()._share_npu_()}

        print(f"Sender pid = {pid} sent tensor = {tensor}, handle = {local_storage['storage'][1]}")

    else:

        local_storage = {"rank": rank, "storage": None}

    #  Radio Sharing Handle

    gather_storage_list = [None] * world_size

    dist.all_gather_object(gather_storage_list, local_storage)

    #  Process 1: Receive and Rebuild Tensor

    if rank == 1:

        tensor = torch.zeros((5,), device='npu:0')

        #  Retrieving process 0 sent handle

        send_storage = gather_storage_list[0]['storage']

        #  Rebuild storage objects

        storage = torch.UntypedStorage._new_shared_npu(*send_storage)

        #  Settensor Storage

        tensor.set_(storage)

        print(f"Receiver pid = {pid} received tensor = {tensor}, handle = {send_storage[1]}")

if __name__ == "__main__":

    mp.set_start_method('spawn')

    world_size = 2

    processes = []

    #  Start the work process

    for rank in range(world_size):

        p = mp.Process(target=worker, args=(rank, world_size))

        p.start()

        processes.append(p)

    #  Waiting for all processes to be completed

    for p in processes:

        p.join()
```

Results of implementation:

![share_npu_transfer_execute_result](images/share_npu_transfer_execute_result.png)


## Relevant links

[1] Ascend Extension for PyTorch/PyTorch framework characterization guide/save resources optimization/savement sharing (IPC):<https://www.hiascend.com/document/detail/zh/Pytorch/720/ptmoddevg/Frameworkfeatures/featuresguide_00031.html>

[2] Ascend/pytorch code repository:<https://gitcode.com/ascend/pytorch/tree/master/torch_npu/csrc/ipc>



