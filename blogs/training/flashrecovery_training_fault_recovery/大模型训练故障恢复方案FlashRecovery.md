## FlashRecovery for Large-Model Training Fault Recovery

**1.  Introduction: Reliability challenges for large model training**

Large-model training can take weeks or months on thousands of accelerators. Job failures become more likely as training runs grow longer and clusters become larger. A hardware or software failure on one node can interrupt the entire job and waste compute.

FlashRecovery is designed to return a failed training job to execution quickly and with low recovery overhead.

**2.  Traditional checkpoint recovery mechanism bottlenecks**

A conventional training job alternates between two phases:

1\) Training: Run forward propagation, backpropagation, and optimizer updates to fit the model weights.

2\) checkpoint (save checkpoint): Model parameters, optimizer state and other necessary information are stored regularly (per t-step) to prevent possible malfunctions. Normally, checkpoint is first stored in the host memory (the process in the chart below).$k_{0}$) and then dump it to a permanent storage (the process in the following graph)$k_{1}$).

![conventional_training_checkpointing_process](images/conventional_training_checkpointing_process.png)<html><center>Conventional training alternates between compute and checkpointing.</center></html>

Traditional abnormal recovery methods use cyclicality checkpoint Mechanisms, the system saves model parameters and optimiser status at intervals and rolls back to the previous when a malfunction occurs checkpoint, recalculate all steps from then on:

![traditional_failure_recovery_workflow](images/traditional_failure_recovery_workflow.png)
<html>
<center>The malfunctioning standard recovery process</center>
<br>
</html>
While this recovery process can be successfully restored to training after a failure, there are two key limitations to this approach:


1 Yes. checkpoint The I/O costs incurred during the preservation and loading process are proportional to the size of the model: this is a significant bottleneck as the size of the large model (LLM) expands to hundreds of GB or TB levels.

2 \) Recalculation costs are high: all clusters need to roll back to the last checkpoint after a failure and discard all intermediate calculations since the previous checkpoint. About half of the checkpoint jobs per failure were recalculated with redundancies.

This is a dilemma: the frequency of checkpoint is high, the pressure of I/O is high; The frequency is low and the cost of recalculation in case of failure is too high. Is it possible to achieve a quick, low-cost fault recovery without frequent saving of checkpoint? That's what FlashRecovery wants to solve.

**3.  fault recovery Cost modelling and optimization**

In order to see the direction of excellence more clearly, we are based on tradition. checkpoint It's... fault recovery The process is mathematically modeled to quantify the cost of recovery, i.e., the time spent from failure. The total fault recovery time F(t) may be expressed as a function t:

$F(t)\  = \ m\ *(s_{0}\  + s_{1})\  + \ \frac{d\ }{t}\ *k_{0}\  = m\ *(s_{0} + \frac{t\ }{2})\  + \ \frac{d\ }{t}\ *k_{0}$    & nbsp; & nbsp; & nbsp; & nbsp; & nbsp; & nbsp; (formula 1)

Of which:

• $d$: Fixed training cycle.

• $t$: checkpoint interval,$\frac{d\ }{t}$is the number of checkpoints in the period d.

• $m$: Number of cluster failures within time period d.

• $s_{0}$: fault recovery cost (time-consuming), including failure detection, failure response, container clean-up, node replacement, system restart and training recovery.

• $s_{1}$: recosted as rolling back to checkpoint The resulting training time costs, assuming that the malfunctions occur evenly and randomly, approximates$\frac{t\ }{2}$.

• $k_{0}$: The time taken to transfer the Checkpoint from the AI cluster to the mainframe memory (without overlap with other operations).

• $k_{1}$: the time required to transfer the checkpoint from the mainframe memory to the permanent storage (possibly overlapping with the training process).

In conventional periodic checkpointing, $m$, $s_{0}$, and $k_{0}$ are treated as constants. $k_{1}$ can be omitted because it overlaps training. The adjustable terms are checkpoint interval t and recomputation cost $s_{1} \approx\ \frac{t\ }{2}$. Recovery contributes $m\ *(s_{0} + \frac{t\ }{2})$, and checkpointing contributes $\frac{d\ }{t}$ × $k_{0}$.

Guide formula 1 with lead number 0:

$F(t)' = \ \frac{m\ }{2}\  - \ \frac{d*k_{0}}{t^{2}}\  = \ 0$ & nbsp; & nbsp; & nbsp; & nbsp; & nbsp; & nbsp; (formula 2)

Calculated optimal checkpoint interval to minimize total fault recovery time$t^{*}$：

$t^{*}\  = \ \sqrt{\frac{2d*k_{0}}{m}}$ & nbsp; & nbsp; & nbsp; & nbsp; & nbsp; & nbsp; (formula 3)

Bring in formula 1$t^{*}$Total fault recovery time was minimized:

$F_{\min} = m * {\color{red}{s_0}}   + \sqrt{2d *  {\color{red}{k_0}} * m}$ & nbsp; & nbsp; & nbsp; & nbsp; & nbsp; & nbsp; (formula 4)

The formula leads to the discovery that the optimal checkpoint interval does exist, but even then the system is unable to escape two core costs:$s_{0}$( trouble detection + fault recovery cost) and$k_{0}$(cyclical checkpoint costs). Therefore, there are two clear directions for optimizing recovery costs:

1\) Reduce recovery costs ($s_{0}$Because of the distributional coordination of expenses,$s_{0}$It usually increases with cluster size. Will$s_{0}$decoupling with cluster size, resulting in$s_{0}$It is a possible goal of optimization to become a constant that has nothing to do with cluster size.

2\) Reduce or even eliminate checkpoint saving costs ($k_{0}$), no checkpoint restoration mechanism is achievable$k_{0} = 0$, thereby completely eliminating checkpoint costs.

**4.  FlashRecovery: Quick Low Cost fault recovery Scheme**

Based on the above, FlashRecovery provides a complete fault recovery mechanism. ** It does not rely on high frequency checkpoint saves, but achieves rapid recovery by “active perception of malfunctions, precision re-starting of tasks, recovery with data redundancy”.**

FlashRecovery is a large-scale language model-oriented fault recovery system. Its objective is to achieve "second-scale perception, partial restart, step-by-step regression" in the event of a failure at node, thereby keeping training breaks at the minute level while avoiding frequent retention of I/O pressures from checkpoint.

FlashRecovery consists of three core modules:

\- Active real-time failure detection: detection of malfunctions and positioning of problem nodes within seconds through heartbeat mechanisms and device plugins;

\- Reboot tasks unrelated to size: only malfunction nodes are reopened, normal nodes are kept on standby, and communication links are updated in parallel to avoid global reconstruction;

\-No checkpoint state recovery: using a copy of the model on other nodes in the data parallelism group to directly restore the parameters of the failure node, at most one step back.

Let's see how they work.

**4.1 Active real-time failure detection mechanism, from passive waiting to active detection**

In the absence of additional failure detection modules, traditional training tasks often wait for 30 minutes to detect malfunctions after the communication has exceeded time. FlashRecovery has deployed a monitoring process at each node to send heart beat information to the central controller on a regular basis. In case of a heartbeat abnormality, the control device combines the hardware state reported by the device plugin to determine the failure node within 3-5 seconds and triggers the recovery process.

![proactive_failure_detection_architecture](images/proactive_failure_detection_architecture.png)
<center>Active failure detection system architecture and failure detection workflow</center>
<br>


1 \) controller: global services, status reports for equipment plugins and monitoring processes, decision recovery strategy.

2 \) Monitoring process: As the training process is initiated, a heartbeat signal (** interval sec**) is sent regularly, reporting the necessary information such as the number of the current step, state of health etc.

3 \) Device plugin: To collect node hardware state (e.g. chip information, health condition and network state), to support abnormal warning.

![multi_layer_fault_awareness_reporting](images/multi_layer_fault_awareness_reporting.png)
<center>Integrating multi-layer fault sensors, active failure code after failure.</center>
<br>

**Both the heartbeat mechanism and the equipment plugins provide the ability to detect failures proactively, detect failures in a few seconds and lock down the source**. When a failure occurs and the failure device is confirmed, the controller determines the recovery strategy for each node and re-enters all training processes in scheduling. The active failure detection mechanism significantly reduced monitoring costs compared to the traditional time-based approach.

**4.2 Re-start training tasks unrelated to cluster size only**

The traditional method is... fault recovery There is a need to restart all training processes without discrimination and to reboot time with linear growth in cluster size. This is a major improvement for FlashRecovery:

\- ** Reboot only the process on fault nodes, normal nodes only need to suspend training to stand by**:

In the FlashRecovery system, the controller will send an end signal to each normal node, instructing them to suspend the training process and to be in a state of readiness, waiting for the controller to send another continuing signal to restart their training process, as shown in the figure below. At the same time, the controller executes node re-scheduling and replaces failure nodes with healthy nodes. Start the training process on the new nodes, initialize communications and notify the controller to update the ranking table accordingly. The restart process for the new nodes is carried out in parallel with the suspension of training for normal nodes. By applying different strategies to normal nodes and fault nodes respectively, the number of recreated nodes is limited to the wrong nodes and the unnecessary reboot of containers is reduced, making the reboot process irrelevant to the size of the training cluster and faster.

![faulty_node_replacement_and_restart](images/faulty_node_replacement_and_restart.png)
<center>Replace fault nodes and start the training process on new nodes</center>

\- ** Optimizing the communications reconstruction process through parallel TCP Store initialization**:

The traditional TCP connection setup is usually built in a sequential manner, resulting in a linear relationship between time consumption and cluster size. The FlashRecovery programme significantly reduced the scaling factor and effectively reduced the time complexity from O(n) to O (by paralleling the establishment of the TCP connection setup (red line in the figure below) through training clusters of different sizes.$\frac{n}{p}$(n) The size of the cluster, p.)

![parallel_tcpstore_scaling_optimization](images/parallel_tcpstore_scaling_optimization.png)



<center>Parallel tcp store reduction totoch node perception timebook (sec)</center>
<br>

\- **To maintain the global matrix using shared documents to avoid serial collection and distribution:**

The matrix records resource information for the entire cluster and is used to establish communications between equipment. In the traditional fault recovery scheme, the main node collects information from each node and then generates a global table, which is sent to each node and is produced and distributed in a series of actions, thus rendering the time complex O (n). In contrast, the controller on the FlashRecovery system maintains a global table in the shared file between nodes. Each device can load the latest table directly from the document without the need to collect and distribute the table, thereby reducing the time complexity to O (1).

![rank_table_update_time_comparison](images/rank_table_update_time_comparison.png)
<center>Schedule update schedule (sec)</center>
<br>

The controller uses different recovery strategies for normal nodes and failure nodes, coordinates the function jumps within the normal node process, and the new node quickly starts the training process and “updates” the communication links. ** These optimizations have made the timing of the resumption of the mandate largely irrelevant to the size of the cluster, which has remained stable in dozens of nodes and thousands of nodes.**

![flashrecovery_task_restart_workflow](images/flashrecovery_task_restart_workflow.png)
<center>Restart process for the FlashRecovery task</center>
<br>

**4.3 Based on data parallelism None checkpoint Restore**

In the data parallelism training structure, all processes in the same DP group have a complete copy of the model. During the training, the processes ensure consistency of status through a cyclical gradient. When a process malfunctions, as long as at least one properly functioning process exists within the DP group, the full state of its latest model parameters, optimizer state, etc. can be copied directly to the recovery node, which is quickly restored, while the other normal nodes are only to wait.

**This option does not need to rely on the checkpoint file, using only the redundant properties inherent in data parallelism to ensure continuity of training while keeping progress losses strictly within individual training steps.**

The controller has a global failure information that quickly determines whether a model state of the failure process is present. In fact, if there was at least one training process on the same data parallelism (DP) group at the normal node, the model status of other processes at the failed node could be restored. This way, the training process will be maintained.${\ i}_{th}$or${(i + 1)}_{th}$The model state of the step.

The key is to determine which steps to start recovery. When large models are conducted in parallel at multiple nodes, the speed and inconsistent pace of implementation of the node training, due to the agility of the equipment, does not guarantee that all equipment is in the forward and backward stages or the optimizer step. ** FlashRecovery accurately senses the progress of training at all nodes by adding a synchronous barrier before the optimist step:**

![optimizer_step_barrier_training_process](images/optimizer_step_barrier_training_process.png)
<center>data parallelism and barrier training prior to the optimist step</center>
<br>

\- If a failure occurs at the forward or backward transmission stage, due to the barrier operation, other normal processes must be hung up before optimizing the steps to ensure that all processes are at a forward and backward stage. All normal nodes have not been updated at this time, so training can be done from the current step$i_{th}$(a) Start anew;

\- If a failure occurs during the optimizer update stage, the barrier operation indicates that all processes are in the optimisation stage. In this case, although it is difficult to determine which parameters on the equipment have been updated, it is possible to confirm that the parameters on the normal equipment will be updated. The malfunctioning device is thus able to recover the parameters of the recreated process from those of the normal equipment that have been updated. And then, straight from${(i + 1)}_{th}$Steps to start continuing training.

In this way, at most one step of the training schedule is lost, avoiding the possibility of several hours of training being lost in traditional programmes. The following is a detailed description of the recovery process in which the training process has failed at different stages:

1)  At the beginning of the forward phase, a step=i is set for each training process.

2)  The controller receives step labels from each device through a heartbeat mechanism.

3)  When a failure occurs in the forward and backward processes, the controller receives step =i from all normal equipment other than those on the fault nodes, at which point all normal processes are at a forward or backward stage and can immediately issue “stop”, “clean-up” and “replace” orders without any side effects.

![forward_backward_failure_recovery](images/forward_backward_failure_recovery.png)


<br>

4)  Set step=-1 for each training process at the start of the optimizer step.

5)  Set Step=i+1 when normal training process completes the optimiser step.

6)  When a malfunction occurs during the optimisation process, the controller receives step=i+1 from all normal equipment except the equipment on the fault node, at which point the optimiser step of all processes on the normal node ends, giving "stop " , " clean " and " reset " instructions without any side effects and restoring the model state of the training process on the failure node from the step=i+1 update parameters.

![optimizer_step_failure_recovery](images/optimizer_step_failure_recovery.png)



**5.  Performance assessment: significant efficiency gains from recovery**

This is the first time that the government has been able to control the cost of the FlashRecovery programme.

![flashrecovery_recovery_overhead_analysis](images/flashrecovery_recovery_overhead_analysis.png)





- $s_{0}$Optimization: The passive failure detection system is converted to a active real-time failure detection system, which is designed through a engineering system that introduces heartbeat, multilayer failure response and perception systems to enable 3-5 seconds of failure perception and source locking; Tasks unrelated to size restart only the failure node, while shortening the “chain-building” process to “update the chain” and eventually fault recovery to be independent of cluster size.

- $s_{1}$Optimization (relevant to the size of the LLM parameter, approximately) 30 sec: training DP memory rights with LLM not dependent on Host
  Checkpoint, and restore step by step, reducing the average time for recalculation to 0.5step (i.e. half weight update cycle).

- $\frac{d\ }{t}$∗$k_{0}$Optimization (24 hours 12 times each 3 seconds): Training is restored without reliance on the length of the CheckPoint cycle, which can significantly reduce the frequency of the CheckPoint (ToHostMemory) and reduce resource consumption, including storage/systems.

In summary, the total fault recovery time has been changed to:

$F\  = \ m*(s_{0}' + s_{1}')$& nbsp; & nbsp; & nbsp; & nbsp; & nbsp; & nbsp; (formula 5)

of which$s_{0}'$He said he would not take into account the optimal cost recovery of a cluster for a long time.$s_{1}'$This represents the best calculation of the cost, which is limited to one step.

**6.  The impact of the FlashRecovery programme on Ascend hardware: the recovery time for a commercial scenario model training has been significantly reduced**

In a commercial physical training scene, FlashRecovery was deployed based on the Ascend hardware cluster. The cluster was larger than 1 10,000 AI acceleration cards and trained in hundreds of billions of parameter models. When using the traditional checkpoint scheme, the traditional checkpoint recovery mechanism is based on recovery time at different mission scales (formula in 1)$s_{0}$Details are given in the table below. The default configuration of PyTorch is visible, the system reports malfunctions when communications are hung up for 1,800 seconds, and the time of re-starting the task increases linearly with the scale of the task, as shown in the last column of the table below. The recosting cost was not included because the malfunction occurred randomly between two consecutive checkpoints (formula 1).$s_{1}$from the last checkpoint Work wasted to fail step).

![traditional_recovery_time_comparison](images/traditional_recovery_time_comparison.png)
<center>The traditional scheme (checkpoint+passive fault detection) system at different mission scales takes time (sec)</center>
<br>

In order to assess the effectiveness of FlashRecovery, artificial infusion of malfunctions during standard training and recording the time spent at each stage of the recovery process. As can be seen from column 3 of the table below, after the deployment of FlashRecovery, the FlashRecovery fault recovery system detects malfunctions within 10 seconds. As can be seen from column 4 of the table below, the start-up time in the FlashRecovery fault recovery system has remained almost unchanged and has nothing to do with the size of the training cluster. In addition, in accordance with the$s_{1}$The change in the size of the training cluster has a much smaller impact on the overall recovery time, assuming that the average time of one step is used to estimate the time of re-training, that is, half of the steps of re-engineering (as shown in column 6 of the table below). Although we have increased the number of equipment from 32 to 4800, the total recovery time has remained within 150 seconds, increasing only about 52%, far less than the impact of the increase in equipment. In summary, the results in the table below show that the time required for the fault recovery implementation of the **FlashRecovery fault recovery system was almost unrelated to scalability and significantly increased training efficiency and cluster utilization.**

![flashrecovery_total_recovery_time_comparison](images/flashrecovery_total_recovery_time_comparison.png)


<center>FlashRecovery fault recovery program timed at different mission scales and model sizes (sec)</center>
<br>

**7.  Summing up**

The FlashRecovery programme reduced the fault recovery time charge for a training cluster with thousands of devices to within 150 seconds in a commercial large model training scene. This improvement is not achieved through faster hardware or more resources, but through rethinking fault recovery The essence of the innovation at the system architecture level. Rather than pursuing the theoretical limits of perfection, it struck a balance between the feasibility of the project and the restoration of efficiency, making the long, large-scale training tasks more robust and efficient. This approach, which is being pursued by FlashRecovery, is providing a clear and proven path to meet the fault recovery cost challenge in large model training.

**References:<https://arxiv.org/abs/2509.03047>**
