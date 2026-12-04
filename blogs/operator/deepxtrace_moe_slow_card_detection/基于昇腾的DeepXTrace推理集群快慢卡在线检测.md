# Detecting Stragglers Online in Ascend MoE Inference Clusters with DeepXTrace

## 1 Background

When the MoE model is deployed in a large-scale distributed environment, with the increase in the number of expert parallelism (EP), communication costs (e.g., Dispatch and Combine operations) may have a significant impact on the inference delay (TTFT & TTPOT). As the causes of slow communications are complex and diverse (e.g., token loads are uneven, communication links are abnormal, process locks or CPU-level problems), the delineation and positioning of communication slow issues becomes difficult. Therefore, the design of a lightweight-level abnormal diagnosis programme for MC2 Dispatch/Combine operator, which allows for the precise positioning of minute-scale problems, has become an urgent requirement for the deployment of a large cluster MOE model.

At present, the Ascend CANN community has supported the fast-track card lightweight positioning programme, DeepXTrace, which links open-source non-balanced communication structures (e.g. MOE). In order to make full use of the diagnostic effects of DeepXTrace on the Ascend NPU cluster, the first eco-playing method, based on open-source rules for the CANN community, based on community SIG organizations in the ops-transformer community, participated in the community SIG regular meeting and discussed and evaluated needs, design programmes, code integration at the SIG regular meeting, which culminated in the first PR merger of the community contribution and Deep-transformer community supported Ascend by DeepXTrace, achieved a win-win between the Ascend CANN open-source community and the Deepxtrace open-source community, expanded the Ascend open-source ecological impact and created multi-community co-wins:

- Addressing user communication slow dilemmas: Lightweight, Efficient, Precision Rank Particle Positioning inference / Training Sites with MMC2 Dispatch/Combine Slow, user-friendly inference / Training Slowing Issues are effectively resolved.
- MOE isomer hardware communications diagnostic harmonization: Dispatch/Combine communication operator slow diagnostic product under the user side isomer hardware, reducing user switching costs.
- Community co-building: community developers contribute new capacities to ops-transformer, while supporting and accessing the DeepXTrace community, developing a diagnostic programme, accelerating the evolution of the programme and long-term community maintenance.

## Introduction by 2 DeepXTrace

DeepXTrace, a lightweight slow-card detection tool for the MOE model scene in industry, has achieved rapid and accurate positioning of slow-cards by expanding and enhancing the DeepEP library. It consists of two modules: the DeepEP indicator detection module and the indicator analysis module, which are linked to the following:

<https://github.com/antgroup/DeepXTrace/pull/2>

The detection scenes supported by DeepXTrace are as follows:

- Sending end anomaly: The slow card was caused by an anomaly in the sender end, e.g. due to an uneven calculation (e.g. Attention/MOE) resulting in a delay in the execution of MOE communications operator
- Receiving end anomaly: The slow card was caused by an anomaly in the receiving end, such as an uneven calculation (e.g. Attention/MOE) that led to early performance of MOE communications operator or the hotspot expert resulting from the receiving end Incast congestion
- Communication path abnormal: The slow card was caused by an anomaly in the communication links of the receiving and sending end

The concrete illustrations are as follows:

![deepeptrace_latency_matrix_construction](images/deepeptrace_latency_matrix_construction.png)

DeepXTrace automatically collects the communication diagnostic indicators of Dispatch/Combine operator in all process groups, while building a delayed matrix M with NxN size on Rank 0 based on the polymeric indicators (where Mij indicates that rank_i awaits the delay of rank_j).

### 2.1 Collecting DeepEP Metrics

The Extended Enhanced Detection Model realization based on the DeepEP open library is performed in two phases: Dispatch and Combine operator, which are timed to add points. The first stage is to send tokens, the buff is typed in a rank-dimensional manner, the high-speed direct link calls a load, the store high-speed memory copy, and the ROCE calls the Shmem interface to run the RDMA operation and sends it with a sync sync to ensure that all data are released. The second stage is to receive tokens, and the buff is typed in a local extert dimension, with the following chart showing the DeepEP 'sdispatch operator flow chart:

![deepep_dispatch_two_stage_workflow](images/deepep_dispatch_two_stage_workflow.png)

The red probe is the time-pointing to achieve the target before and after receiving the data from the Display operator. The process for combine operator is similar. Please refer to the PR link:

<https://github.com/deepseek-ai/DeepEP/pull/311>

## Introduction to 3 MOE operator

Currently, on A2, Moe Distribute Dispatch and Moe DistributeCombine support two non-stratification algorithms, Fullmesh and Hierarchy, corresponding to the Low-Latency and Normal models in DeepEP. Under the non-stratification Fullmesh algorithm, all cards are connected through RDMA; Under the layered Hierarchy algorithm, cross-server cards are connected via RDMA and server through HCCS.

![fullmesh_hierarchy_communication_diagram](images/fullmesh_hierarchy_communication_diagram.png)

*Fulmesh and Hierarchy communication map*

Under the Fullmesh communication algorithm, the data sent totoken will be copied to the selected topk specialist, stored in the buffer zone corresponding to the target rank, and the data will be sent via the RDMA link when all token data are re-allocated.

![fullmesh_token_reordering](images/fullmesh_token_reordering.png)

*Fullmesh Data Reorder Map*

The TOPK experts selected by token would probably have some specialists deployed in the same server and, in order to reduce the volume of RDMA communications data due to the low bandwidth of RDMA, in the hierarchy communication algorithm, only one data would be sent to the server where the ToPK experts are located and RDMA communications would be made between the same cards; The HCCS high bandwidth is re-used and the same card forwards totoken to the expert ' s target card. Multi-nucleic communication pipeline parallels between MDMA and HCCS to further gain performance gains.

![hierarchy_multicore_pipeline](images/hierarchy_multicore_pipeline.png)

*Hierarchy multinuclear pipeline parallel map*

## 4 MOE operator Supports Pointing Programs

### 4.1 Programme Overview

This section describes the location of points in the operator main process, the timing logic, and the interface design. The practical realization code can be found in the following PR:

<https://gitcode.com/cann/ops-transformer/pull/288>

#### 4.1.1 Main flow location

Select the point location where the operator main process, described in section 3 above, awaits the data, depending on the stratification and without layers and operator, the specific pointing function is shown in the table below.

![probe_function_mapping_table](images/probe_function_mapping_table.png)

Details of the location and the options are shown in the next section 4.2-4.5.

#### 4.1.2 Timing logic

We designed the GetCurrentTimestampUs function to capture the current system time. The system calls GetSystemCycle for system cycles, the 50 spin-down microscopic factor, as follows:

```cpp
constexpr uint32_t TIME_CYCLE = 50; // System cycle numbers converted to time base units fixed to 50

__aicore__ inline int64_t GetCurrentTimestampUs()
{
    return AscendC::GetSystemCycle() / TIME_CYCLE;
}
```

The time lag before and after getting a hit position and the time taken to save the matching card according to the processing of the Ranki ID to the corresponding position in LocalTensor, is as follows:

```cpp
__aicore__ inline void RecordRankCommDuration(AscendC::LocalTensor<int32_t> performanceInfoU32Tensor, uint32_t rankId, int64_t startTime)
{
    int64_t endTime = GetCurrentTimestampUs();
    int32_t duration = static_cast<int32_t>(endTime - startTime); // Int32_t can mean 2^31(us), about 35min to meet needs in the actual scenario
    performanceInfoU32Tensor.SetValue(rankId * sizeof(int64_t) / sizeof(int32_t), duration); // The use of int32_t is due to the fact that atomicAdd does not support the type of int64_t, where only low 32 bits are assigned to int64_t.
}
```

#### 4.1.3 Interface Design

The API of operator requires an additional Tensor to record the time of the Rank, thus adding optional parameters to the V3 interface by adding the aclnnMoe Distribute DispatchV4 interface and the aclnnMoe DistributeCombineV4.

![aclnn_dispatch_combine_v4_api](images/aclnn_dispatch_combine_v4_api.png)

### 4.2dispatch non-historical burial site programme

As previously stated in 4.1.1, non-hierarchical burial points are performed in the function WaitDispatch. The core function of the function is to receive the Rank data separately.

#### 4.2.1 Disaggregated Policy to Receive Rank Data

The dispacht_fullmesh sub-nuclear strategy is to distribute as evenly as possible the data from the worldSize_card to the aivNum_ core processing, with a total core number of 48.

The former 16 core handles data corresponding to rankID, for example, using 2 machine 16 card.

![fullmesh_2node_16card_core_assignment](images/fullmesh_2node_16card_core_assignment.png)

By 8 Machine 64 For example, the card, before 16 Core processing 2 Card data, after 32 All nuclear processing. 1 The card data are shown in the figure below.

![fullmesh_8node_64card_core_assignment](images/fullmesh_8node_64card_core_assignment.png)

#### 4.2.2 Data Receiving Logic and Pointing

The non-tiered algorithm is the Fullmesh algorithm, which runs through each card, captures all the Token status sent from the card and records the time-consuming.

![fullmesh_receive_probe_location](images/fullmesh_receive_probe_location.png)

### 4.3dispatch stratification program

Under a layered algorithm, the process is more complex than a non-stratification algorithm for Fullmesh, and the time to be counted includes both inter- and intra-boarding.

#### 4.3.1 Inter-Technology Debugging Policy for Receiving Rank Data

The nucleictic strategy for the trans-air communications of the dispatch layer is that the former serverNum nuclear processing dispatch task, the ersverNum+1 nuclear calculation of the uter table, the rest of the core is used to receive data from the serverNum machine, and multiple kernels are responsible for receiving data from the same server, with a total core of 48.

By 8 Machine 64 For example, core0-- 7 Nuclear processing dispatch task, core8 calculation of the uter table, with the remaining nuclear distribution on average 8 machine, each server is assigned to ( 48 - 8 - 1 )/ 8 = 4 Nucle, so core9-- 12 Process server 0's inter-office data dispatch, core13- 16 Trans-air data distribution for processing server 1 is processed, by analogy, for extra nuclear empties.

![hierarchy_cross_server_send_core_assignment](images/hierarchy_cross_server_send_core_assignment.png)

#### 4.3.2 Trans-air communications data reception logic and location

The logic of receiving communications across aircraft in the dispatch layer is a circular judgement as to whether the reception status corresponding to the server Id is an arrival and the recording of communications takes time.

![hierarchy_cross_server_receive_probe_location](images/hierarchy_cross_server_receive_probe_location.png)

Source card ID calculation: srcRankId=rankId_%SERVER_RANK_SIZE+curServeId*SERVER_RANK_SIZE

Of which, rankID_: Global rankID

SERVER_RANK_SIZE: number of single server cards, usually 8

CurServerId=logicAivId/cracePerServer, logicAivId for Id after deviation from Nuclear Physics (see 4.3.1) and coresPerServer for aiiv for each server

#### 4.3.3 In-board communication coding policy for receiving Rank data

The communications sub-nuclear strategy within the dispatch stratification machine is the synchronization of the former SERVER_RANK_SIZE nuclear units, with the remaining nuclears not involved in processing.

By 8 Machine 64 For example, a single machine. 8 Cut, forward. 8 Each nucleotide. 1 One rank's data received and sent.

![hierarchy_intra_server_core_assignment](images/hierarchy_intra_server_core_assignment.png)

#### 4.3.4 In-board communications data reception logic and location

Data reception for communications within the dispatch layer is done by determining whether the receiving status of the same card data is an arrival and by recording the time before and after arrival, which takes time to communicate.

![hierarchy_intra_server_receive_probe_location](images/hierarchy_intra_server_receive_probe_location.png)

Source card ID calculation: srcRankId=curServeId*SERVER_RANK_SIZE+destRankIdx, of which destRankIdx is the local rankId of the card.

### 4.4 combine non-hidden burial programme

#### 4.4.1 Disaggregated Policy to Receive Rank Data

Combine has the same non-hierarchical nucleic strategy as the dispatch non-hierarchical strategy, and the specific logic can be referred to in chapter 4.2.

#### 4.4.2 Data Receiving Logic and Pointing

The non-stratification logic of combine is to determine whether all the nuclear-responsible rank received the data or, if not, whether the target card data state is arriving and not reaching the next rank, to record the communication time.

![combine_fullmesh_receive_probe_location](images/combine_fullmesh_receive_probe_location.png)

### 4.5 combine stratification program

#### 4.5.1 Inter-Technology Debugging Policy for Receiving Rank Data

The combine stratification trans-air communications strategy is that only the former serverNum nuclears are involved in trans-air communications and that only local cores corresponding to other servers are required to wait (this server core skips).

In the case of machine 8 64 card, only core1-7 is involved in inter-air communications for the server 0, which is not involved because it handles the data for this server, as shown in the figure below.

![combine_hierarchy_cross_server_core_assignment](images/combine_hierarchy_cross_server_core_assignment.png)

#### 4.5.2 Trans-air communications data reception logic and location

Combine trans-air communications data receipt will first determine whether all the processed rank received the data and then determine whether the card status has arrived and, on arrival, will be time-consuming to record communications.

![combine_hierarchy_cross_server_receive_probe_location](images/combine_hierarchy_cross_server_receive_probe_location.png)

#### 4.5.3 In-board communication coding policy for receiving Rank data

The communications nucleicology strategy in the combine stratification machine is the same as in the dispatch stratification machine, and the specific logic can be referred to in chapter 4.3.

#### 4.5.4 In-board communications data reception logic and location

The combine layer is similar to the intra-board communication logic and inter-board communication, which are timed to reach the target status via the while cycle, the difference being that the inter-board communication map was made of the server Num card and the intra-board communication map of the rankSize card.

## 5 MOE operator Access DeepXTrace Program

### 5.1 Ascend adaption

Ascend NPU provides a method to automatically migrate scripts to NPU, simple to operate and with few modifications, just add a few words to the code

```python
from torch_npu.contrib import transfer_to_npu
```

So you can complete the script migration.

In DeepXTrace, the above-mentioned approach is used to complete the adaptation of NPUs, as described in the following table:

<https://github.com/antgroup/DeepXTrace/pull/2>

### 5.2 Algorithm/ Non-Serial Algorithm Compatibility

#### 5.2.1 It's an anomaly.

Under the non-stratification algorithm logic, there is communication between each of the cards of the dispatch and cobine, and each location of Tensor has time-consuming information, which is sufficient to use the basic abnormal detection logic. In contrast to the heeranchy stratification logic, which only exists for intra-board and inter-board communications, inter-board communication is the same card, single machine 8 card mode, and a large number of “0” is present in the matrix of communications.

Deepxtrace detects anomalies when applying the `standardization' threshold by calculating the unicoded values of rows/columns/points and comparing them with the thresholds set by the user. For rows/columns, a large number of 0 values have no effect on the calculation, but for the calculation of the anomaly, a large number of 0 values can reduce the average value of the point and the size of the unicode value, leading to an increase in the number of anomalies above the threshold, which affects the determination of the result.

In response to this, the following section presents an abnormal detection logic that effectively avoids the miscalculation of the speed card resulting from such anomalies.

#### 5.2.2 Anomalous detection logic

The abnormal detection logic is done. 3 Detection of an anomaly, with the following illustrations of logic

![anomaly_detection_logic](images/anomaly_detection_logic.png)

We have designed the environmental variable DEEPEP_DIAGNOSE_EXCLUDG_ZEROS, which does not exclude 0 calculations when the environmental variable = 0 is changed; = Excludes 0 calculations at 1.

Related PR:<https://github.com/antgroup/DeepXTrace/pull/8>

## 6 Online Diagnosis

### 6.1 Install Usage Step

Step 1: Introduction of the From deepxtrace import as ds at the beginning of the script, based on DeepXTrace Readme installation of performance data processing tools.

Step 2: Initializes_diagnose and calls the get_stats_ll_stats_tensor() function to generate 1D,shape=(ep_world_size), datatype=int64 performation_info_dispatch, performance_info_combine.

```python
#  Initialize the diagnostic instance.
def get_diagnose(group: dist.ProcessGroup, enable_async: bool) -> ds.Diagnose:
    global _diagnose
    if _diagnose is None or _diagnose.group != group:
        _diagnose = ds.Diagnose(group = group, enable_async = enable_async)
        #  Start the asynchronous diagnosis thread which will periodically perform diagnosis.
        if enable_async:
            _diagnose.start_async_diagnose()
    return _diagnose
_diagnose = get_diagnose(group = dist.group.WORLD, enable_async = False)
performance_info_dispatch = _diagnose.get_stats_ll_stats_tensor()[0]
performance_info_combine = _diagnose.get_stats_ll_stats_tensor()[1]
#  print: Torch.Tensor[0,0,0,...].device("npu:{rankid}")
#                     p_world_size 0
```

Step 3: Enter the variable into MC2 operator.

```python
output1 = torch_npu.moe_distribute_dispatch_v2(
    ...,
    performance_info = performance_info_dispatch
)
output2 = torch_npu.moe_distribute_combine_v2(
    ...,
    performance_info = performance_info_combine
)
```

Step 4: After operator has been run, use the _diagnose.diagnose_ll_sync() function to get performance data and assemble on 0 card to generate a diagnose_rank0.txt file under the same level directory.

```python
diagnose_res = _diagnose.diagnose_ll_sync(diagnose_step = 10) # Record every 10 step
if rank == 0:
    print(diagnose_res)
```

### 6.2 Results analysis

### Communication path anomaly scenario

We're running. operator At times, communications slow-cards are often detected due to communications chain anomalies at the receiving and sending end, as shown below.

- batch_size=32
- diagnose_step = 58 (operator executable 58 recording a data set)
- Mode=display_hierarchy

![hierarchy_dispatch_anomaly_detection_result](images/hierarchy_dispatch_anomaly_detection_result.png)

Based on the anomaly detection logic, the anomaly threshold is set at 5.0, the normalized value at [9,1] is calculated as 5.52, the threshold is exceeded, and the tool report [9,1] is the anomaly. Similarly, the normalized value at [12,4] also exceeds the threshold 5.0 (the original value is 761) and the tool report [12,4] is an anomaly.

### Send End Anomalous Settings

- batch_size=32
- diagnose_step = 10 (operator executable 10 recording a data set)
- Mode=display_hierarchy

We simulated the double. 8 Karank2 sent slow, each execution operator Hours 2 No. Card's hibernation. 1 sec (time.sleep) 1 ), circular 10 And the next time, the results showed that the rank2 and rank10 senders were going to be increased in time. 10 s (in US in the table).

![slow_sender_rank_detection_result](images/slow_sender_rank_detection_result.png)

## 7 Appendix

PR List:

- <https://gitcode.com/cann/ops-transformer/pull/288>
- <https://github.com/deepseek-ai/DeepEP/pull/311>
- <https://github.com/antgroup/DeepXTrace/pull/2>
- <https://github.com/antgroup/DeepXTrace/pull/8>
- op-plugin master：<https://gitcode.com/Ascend/op-plugin/pull/3538>
- op-plugin 7.3.0：<https://gitcode.com/Ascend/op-plugin/pull/3539>
- torchair master：<https://gitcode.com/Ascend/torchair/pull/2221>
- torchair 7.3.0：<https://gitcode.com/Ascend/torchair/pull/2220>
