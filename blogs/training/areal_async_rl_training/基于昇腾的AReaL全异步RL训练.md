# Fully Asynchronous AReaL Training on Ascend

Reinforcement learning uses rewards and iterative policy updates to adapt large models to reasoning tasks without requiring extensive labeled data. AReaL combines a lightweight API with Ascend NPU support for fully asynchronous large-model RL training.

## 1 What's "Areal"?

AReaL is an reinforcement learning framework for algorithm designers with the core objectives:

Evolution of RL frames from full application to high performance, reusable backend dependent

AReal has freed the algorithm developers from complex system engineering through a very simple API+ scalable plugin mechanism, focusing on RL algorithms, Reward designs and Agent behavior modelling, rather than on the bottom details of distribution, communication, tolerance etc.

Project address:  https://github.com/areal-project/AReaL

## 2、AReal Core Strength

AReaL has three core advantages over the traditional RL training system:

- **Full-scale RL training system:** The traditional RL training system will generate (rollout) and training (train) strongly tied, and the distribution of the generation sequence length will significantly affect the utilization rate of compute capacity. AReal uses a step-by-step RL training system to generate and train complete coupons, and even a large compute capacity variation in sequence length can be fully utilized to enhance the efficiency of RL training.

- **Single Controller architecture:** The traditional RL training system uses SPMD (Single Programme, Multiple Data) architecture, with multiple processes running the same code, unable to provide flexible resource controls and rapid recovery of anomalies. AReal uses the Single Controller structure, dividing** scheduling** and** calculations** into two completely separate plane levels, free from interference, allowing for the easy addition of modified RL training resources, and assigning unusual process tasks to other processes, thus significantly increasing system reliability.

- **The decoupling agent RL: **AI is often constructed with a high degree of coupling between RL training and the Agent programming framework, which results in poor code reuse and difficult to update over time. AReal, using a decoupled Agentic RL, designed around the two principles of **Agent ' s full independent operation**and**RL training as an external observer**, achieves a complete separation between Agent logic and RL training and greatly enhances the efficiency of intelligent development and system maintenance.

  In the meantime, Areal is... Ascend The Platform already has a stable, easy-to-box capability by providing a **Docker mirror**,** software version matrix**and**recoverable operating curriculum**and will maintain and optimize the AReal framework on a continuous basis Ascend Experience with the use of the Platform. During the mega-RL training, Areal also completed the validation of a real post-RL training operation on the Ascend platform, the**Bill trillion parameter MoE model** to ensure large-scale deployment requirements for commercial users.

## 3. Adapting AReaL to Ascend

For the sake of success, the AReal framework is in Ascend RUN UP UP, Ascend The team analysed and did a series of tailoring work, including: **vLLM inference Engine support**, ** fit-out during training**, ** weighting of Resharding functional validation**.

### VLLM inference engine support

The inference backend in AReaL uses a service inference engine. AReal only supports SSGlang inference engines before matching. The vLLM inference engine, which is the choice of many users with its stability and extensive ecosystem, needs to be matched to the VLLM inference engine in the AReaL framework as the inference backend. The reinforcement learning training process requires a weight update, and the update_weights interface in SGLang supports this function, while the vLLM is not supported and needs to be matched to the update_weights interface. Therefore, the regional support vLLM inference engine is divided into 2 parts: **Areal adapts vLLM**and**vLLM adds support for the update_weights weights update**.

For AReaL to fit the vLLLM component, an additional class of VLLM is required to inherit the abstract inference engine interface in AreaL to achieve the relevant modules and functions of VLLM.

For the addition of vLLM to support the update_weights weight update function, the addition of the update_weights interface was initially directly modified in vLLM, relying on the vLLM version update and other changes, and the intruding modification of the vLLLM code was not recommended for design. Therefore, new interfaces are provided to VLLM by patch, the code is carried in the Areal warehouse and user convenience has no effect on the VLLM version.

### Fitness at training stage

AReaL uses FSDP2 as a backend for training, which is already supported on torch_npu and requires first upgrade to versions above 2.7.1. Second, light quantization design, which benefited from the FSDP training backend model structure and parallel strategy decoupling, and the AReaL framework was designed with the support of a variety of devices, making parts of the equipment abstractly the Platform class, which is used in abstraction for different types of equipment. Therefore, the training component is suitable for NPUs and only needs to achieve the NPU equivalent Platform class, which initializes the corresponding Platform based on the equipment currently in use prior to the start of training.

Systems during adaptation process device memory Higher occupancy, by collecting short sequence scenes device memory The snapshot data, the analysis. device memory An anomaly. Found it. device memory Peak position in front of logits, code analysis and optimization to reposition all the logits from the logits to the logprobs to achieve the whole device memory De-occupation 50% .

![update_actor_memory_snapshot_optimization](images/update_actor_memory_snapshot_optimization.png)


The figure shows the training component of the update_actor model, with red boxes representing the forward, loss, loss back, the reverse and the second forward of the model.

### Remarking feature support

Restarding is the bridge linking reinforcement learning training to inference generation, which significantly improves RL iterative efficiency by reorganizing the weight format quickly and seamlessly, and by avoiding waiting bottlenecks between training and inference. In AReaL, the weight resharding is divided into disk and xccl. Disk refers to the training end that converts the updated weight to the Huggingface format and saves it offline, and then loads the Huggingface weight on the inference end. The xccl mode means that the training end transmits the updated weight to the inference end by communicating with the device.

If the dissk method is used, there is no difference between the NPU and the GPU, the disadvantage is that small models are friendly, large disk space is occupied for large-volume models, and a large amount of time is spent on reading and writing disks or sharing them, with low training performance. And AReaL will recreate one to train when using the xccl to reset 0 It's a runk0. inference Ka Shun-jian is special for the follow-up rank communication domain Here. communication domain Call hccl for Broadcast. operator, will train 0 Card as a broadcast source with weight parameters from inference Cut. This kind of thing. communication domain The way is less common on NPU. Ascend By supporting the bluecast communication operator, adapts to xccl_update_rights to complete weighting support for the Resharding properties.

## 4、 How to use AReal on Ascend NPU?

### Step 1: Use official NPU Docker mirror


```bash
IMAGE=swr.cn-north-9.myhuaweicloud.com/areal/areal_npu:v0.5.0-a3
docker pull ${IMAGE}
```


The above address is the Atlas A3 series product mirror, and the user of the Atlas A2 series should replace the mirror address with v0. 5.0 -a2.

The mirror already contains:

- Ascend CANN pack and related dependency

- Toch-npu / vLLM-Ascend Fit

- AReal Ascend platform running dependent

### Step 2: Start container (single/ multiple) adjusted to equipment --device configuration

```bash
WORK_DIR=<your_workspace>
CONTAINER_WORK_DIR=<your_container_workspace>
CONTAINER_NAME=areal_npu
docker run -itd --cap-add=SYS_PTRACE --net=host \
--device=/dev/davinci0 \
--device=/dev/davinci1 \
--device=/dev/davinci2 \
--device=/dev/davinci3 \
--device=/dev/davinci4 \
--device=/dev/davinci5 \
--device=/dev/davinci6 \
--device=/dev/davinci7 \
--device=/dev/davinci8 \
--device=/dev/davinci9 \
--device=/dev/davinci10 \
--device=/dev/davinci11 \
--device=/dev/davinci12 \
--device=/dev/davinci13 \
--device=/dev/davinci14 \
--device=/dev/davinci15 \
--device=/dev/davinci_manager \
--device=/dev/devmm_svm \
--device=/dev/hisi_hdc \
--shm-size=1200g \
-v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
-v /usr/local/dcmi:/usr/local/dcmi \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-v /sys/fs/cgroup:/sys/fs/cgroup:ro \
-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
-v /var/log/npu/:/usr/slog \
-v ${WORK_DIR}:${CONTAINER_WORK_DIR} \
--privileged=true \
--name ${CONTAINER_NAME} \
${IMAGE}  \
/bin/bash
```


Multi-node scenes just need to ensure that shared storage is mounted consistently.

### Step 3: Enter the container and take AReal NPU branch installation

```bash
docker exec -it areal_npu /bin/bash
git clone https://github.com/areal-project/AReaL
cd AReaL
git checkout ascend
pip install -e .
```
![areal_source_installation](images/areal_source_installation.png)


### Step 4 (optional): Start Ray Cluster (multipoint)


```bash
# Head
ray start --head
# Worker
ray start --address <head_ip>
```

AReaL automatically senses cluster resources and allocates them to Walker.

### Step 5: Run an example of NPU

Training scripts:

```bash
examples/math/gsm8k_rl.py
```




Profile:

```bash
examples/math/gsm8k_grpo_npu.yaml
```




Modify the configuration file gsm8k_grpo_npu.yaml to configure the model to Qwen3-0.6B model:

![qwen3_0_6b_model_config](images/qwen3_0_6b_model_config.png)


Modifying the allocation of cards and parallel approaches for the configuring file gsm8k_grpo_npu.yaml, defaulting to 4Cards inference+4Cards, using DP parallels, with the following configuration adjustments for single-card inference+ card training:
![single_card_train_infer_config](images/single_card_train_infer_config.png)


Execute the following command without modifying the core algorithm logic to run RL training on NPU:


```bash
python -m areal.launcher.local examples/math/gsm8k_rl.py --config examples/math/gsm8k_grpo_npu.yaml
```



RL training is running when the information loop is shown in the graph:
![rl_training_running_status](images/rl_training_running_status.png)


The completion of the training is shown below:
![rl_training_completion_output](images/rl_training_completion_output.png)


The new model file after training is defaulted on`/tmp/areal/experiments/`Here. Through.`gsm8k_grpo_npu.yaml`Profile`fileroot`Parameter adjustment to file path:
![experiment_fileroot_config](images/experiment_fileroot_config.png)





More detailed methodological references:

Official documents:https://areal-ai.io/AReaL/zh/tutorial/installation_npu.html

## Summary

The AReaL framework provides a new and reliable way for developers who need to do reinforcement learning on the Ascend platform — opening the box with a guaranteed developer's ease of access, and a good structure to support model performance. The AReaL framework will continue to evolve on the Ascend platform, providing a stronger and more accessible reinforcement learning experience for developers, and keeping an eye on AReaL Open Source to keep abreast of the latest technological developments.

AReaL Open Source Project:https://github.com/areal-project/AReaL
