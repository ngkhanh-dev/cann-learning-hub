# Long-Sequence Reinforcement Learning on Ascend with SAM Speculative Decoding


## Summary

The traditional speculative decoding technology relies on supporting models and there is a risk of distribution drift as a result of a policy update, for the time-consuming bottlenecks in large-scale interactive sampling in the large-language model reinforcement learning training (RL-training). This paper proposes to introduce in RL training a modelless (Model-Free) speculative decoding programme based on the **suffle self-motivated (SM)**, which does not require any supporting model, using the structured duplicate properties inherent in RL data (e.g. mathematics inference, code generation) to generate a search of the candidate sequence. This text combines its own adaptation to Batch scheduling With direction quantization Refuse to optimize projects such as sampling, based on Ascend Equipment completed SAM on Qwen3 series model (32B/235B) speculative decoding Trained after RL. end-to-end Authentication. Practice has shown that SAM significantly reduced Rollout delay, especially with accelerated benefits in excess of 35% in the long-end phase, with the relevant code already in the CANN open-source community, without any loss of accuracy.[cann-recipes-train](https://gitcode.com/cann/cann-recipes-train)All open source.

## 1. Background

### 1.1 SAM Rationale

SAM (suffix automaton, suffix self-motivated) is a data structure that can efficiently solve many string problems. Intuitively, the sam of a string can be understood as a compressed form of **all substrings** for a given string. SAM mainly maintains two important gatherings:

1. End position Endpos: Consider any non-empty substring t of string s, and note Endpos(t) as a collection of all end positions of t in string s. For example, for ABCBC we have endpos ={2,4}. In SAM, all matching endpos sets of the same string are placed in the same state, also known as
    **Endpos equivalent**. The classification of endpos equivalents allows SAM to store all substring information in O(n) spatial complexity.
2. . For any non-initial state of u,u in SAM, the maximum child string of u corresponds to the state of the link(u) pointer which is different from its endpos collection in w, i.e. the state of the ** maximum true suffix**which u represents all substrings. The suffix link constitutes the core structure of SAM, known as**suffle tree**, which allows SAM to be constructed within the linear time of O (n), since each time a new character is added only needs to quickly locate and update the relevant state after the suffix link.

The following graph shows SAM constructed on the basis of the string ABCBC:

 ![sam_automaton_next_and_suffix_link](images/sam_automaton_next_and_suffix_link.png)

The left of the figure Next is a status transfer function for SAM, which indicates how different states in SAM are transferred in the order in which they are moved, and is the self-motivated** part of SAM; Link is the suffix link above and is part of the structure** of SAM. SAM uses linear complexity.[**incremental tectonics**](https://oi-wiki.org/string/sam/), the overall construction time is O(n); A single extension of the worst suffixed link retroactive to O (n) and amortized to O (1) (assumption transfer query and update to O (1)).

**SAM Decoding uses SAM for speculative decoding**
 speculative decoding is converted to a suffix matching in a suffix self-motivated, and the process can be achieved efficiently using SAM within the constant time of O (1). SAM is divided into two types: **static SAM(S-SAM)**and**dynamic SAM(D-SAM)**:

- **Static SAM** is a self-motivated build-up of existing language libraries that combines all text into consecutive strings and adds a special symbol (e. g. EOS) at the end of each text segment and then moves totoken through the pre-processed material by adding the next and Link edge extension nodes. For each self-motivated state, we record the first occurrence of all the endpos equivalents corresponding to that state (min_endpos).
- **Dynamic SAM** is a dynamic back-up motive based solely on the current process. This self-motivated dynamically expanded with the generation process, each generating a new
   Token and after being validated by LLM, immediately update D-SAM: if the current token can be moved by the next side of an existing node, directly update the node state; If it is not possible to transfer, create a new node and add the next and link edges to ensure that D-SAM always contains the most recently generated text series. For D-SAM, it is possible to maintain the min_endpos while constructing the self-motivated.

In the practice of this paper, **Dynamic SAM** has been used to achieve zero migration costs and not to introduce additional system maintenance complexity.

**Draft generated from SAM-Decode**
 Starts with the last token of the current sequence, tracks it through the link of SAM until a node can be found that moves to the next token by the next toxt edge. Based on the Min_endpos of the node, the starting position of the matching suffix is located in the current text sequence, with subsequent tokens as the candidate sequence. The complexity of a single query is the worst O (|S) and average O (1). The following is a concrete example.

Also use the string ABCBC (the figure below corresponds to the link status chart above), for the sake of brevity, to indicate this node using the longest substring of each price class. The current last token is C, which tracks the last node of SAM along the link to the node BC.

 ![suffix_link_backtracking_to_bc](images/suffix_link_backtracking_to_bc.png)

This node can find the next edge (blue and false arrows below) and move to the next token, stop going back. The longest of this node's substrings BC is the maximum suffix that needs to be sought (exceeded in the prefix)** and therefore the node's successor BC is the drawt token of this generation.

 ![longest_suffix_draft_token_generation](images/longest_suffix_draft_token_generation.png)

When a draft is generated, a large model is used for token-to-testing. The candidate token is retained if it corresponds to the large model's predictive distribution, which triggers a “denial” – a process that begins with the re-generation of the large model from the rejection position, which is ** the rejection of sampling**. Refusal to sample ensures that the final output is fully consistent with the results produced directly by the large model and that the "non-destructive acceleration" is achieved.

Assuming that there is a function alpha(x)∈[0,1] indicates the probability of acceptance,** the sample is refused** a sample x from q(x) and a random number from U [0,1] ε if ε≤α(x) is accepted, otherwise the sample is refused and re-sampled according to this process.

### 1.2 SAM Acceptance Rate

Ascend-based devices tested the SAM-Decode acceptance rate at Math500 data sets using the Qwen3-8B model, with the following configurations:

- Speculation token count: 3
- Sampling parameters:temperature= 0 ，repetition penalty= 1, do not set top-k and top-p samples
- Parallel settings: tensor parallel = 4
- inference Frame: vLLM-Ascend

Note: The acceptance rate here is meant to include 1 Bonus token. In addition, the SAM here (including in the following text) uses dynamic SAM, not additional language libraries.

![acceptance_length_vs_sequence_length](images/acceptance_length_vs_sequence_length.png)

The figure above shows that the acceptance rate is positively related to the length of the sequence without cold start. Therefore, using SAM-Decode on a long sequence inference scene would have a good performance gain. The default speculator set in the test is 3, because plus 1 is a binus token that is meant to decode. This is just 4 token, and there is no extra padding when using graph mode. In addition, as the acceptance rate increases with the number of speculators, there are border effects, and too much setting may, on the contrary, result in a decline in performance gains.

### 1.3 The meaning of SAM training after RL

In the reinforcement learning post-LLLM training scene, the model requires a large number of interactive sampling to collect or evaluate data. This process usually involves millions of creations and turns into inference The main bottleneck of costs. SAM-Decode provides a light for this critical phase acceleration by virtue of its modelless (Model-Free) and search-based (Retrieval-Based) characteristics quantization A path to practice that is easy to reach.

First, as a non-parametric method of speculative sampling, SAM-Decode does not require additional model parameters, which saves the cost of specialized training, draft model, or auxiliary head, and does not have to worry about the drifting of distributions as a result of the renewal of model weights. And no additional memory management is required during training, which is particularly important for the Colocate framework for the training of the CCS, and for the current system, the acceleration of **---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Second, SAM-Decode is natural affinity to the reinforcement learning dataset. In many RL tasks, generated Context often contains a large number of duplicate or structured elements. For example, on the RLVR scene, models were trained to generate detailed, structured models. inference Process, this. inference (a) The process is expressed in the mathematical problem resolution as a duplicate formula structure and computational step; (b) Syntax models and library calls that are highly repetitive in code generation; This is reflected in the Agent planning task in structured operational instructions or observation reports. The SAM-Decode suffix self-motivated design captures these local duplicates and structural elements efficiently. It quickly retrieves the longest matching suffix from historical creation as a high-quality draft, thus significantly increasing the acceptance rate of drawt token. This capability is critical to generating a large number of structured, long-sequence inference tracks of the RL post-training process, effectively reducing the high sampling costs and accelerating the iterative efficiency of models in the professional fields (e.g. mathematics, programming and autonomous intelligence).

Next, this paper will be based on Ascend Device Qwen3 series model long series RL training practice, detailed roll-out of SAM speculative decoding The accuracy and performance of the training scene after RL validates the conclusions.

## 2. RL Training Precision Validation

While the denial of sampling has theoretically ensured the undiminished nature of SAM speculation, in practice accuracy is also influenced by a variety of other complex factors. In order to ensure the accuracy and accuracy of the SAM scene in the RL, validations, including operator verification, downstream task evaluation and end-to-end training, were conducted.

### 2.1 operator Precision

First of all, operator is validated by the accuracy. Normal decoding and speculative decoding use different operators, using torch_npu._npu_paged_adoption token decoding, using torch_npu._npu_paged_attent_splitfuse to generate speculative decoding logprobs for draft tokens. In order to verify the equivalence of these two operator values, the difference between two operator input values for the logprobs predicted for each token was calculated as follows:

![paged_attention_and_splitfuse_logprobs_difference](images/paged_attention_and_splitfuse_logprobs_difference.png)

The results showed no accuracy difference between normal decoding and operator used in speculative decoding.

### 2.2 downstream evaluation

The Qwen3-32B model provides a purely inference evaluation (pass@1) based on mathematical dataset GSM8k and AIME2024, using a template = 0.6, sample input = 1, not set top-k and top-p. The results were as follows:

| Datasets | **Do not turn on SAM**|**Turn on the sam.** |
| --- | --- | --- |
| GSM8k | 88.9 | 88.7 |
| AIME2024 | 66.5 | 66.8 |

It can be found that opening SAM speculation does not affect the accuracy of these inference missions.

### 2.3 end-to-end post-training

Finally, pass. end-to-end RL training directly tests the accuracy of SAM. Use DAPO algorithms (based on[veRL](https://github.com/volcengine/verl)) Train the Qwen3-32B model on the DAPO-MATH-17k data set to turn on and not turn on the SM average response length curve and reward curves per step, provided that the random seeds of vLLM are fixed, as follows:

![average_response_length_curve](images/average_response_length_curve.png)

![reward_curve_comparison](images/reward_curve_comparison.png)

It can be seen that the training curve that opens SAM is basically consistent with the baseline that does not open SAM, both in numerical and in trend terms, and that the previous operator accuracy and downstream validation of the evaluation show that SAM speculative decoding has no damage to the training scene after RL.

## 3. RL Training Validation

### 3.1 Performance Optimisation

The performance of speculative decoding depends on two factors: first, the acceptance rate and second, the extra time involved in the speculative algorithm itself (drawt token generation and validation, rejection of sampling). In order to be able to maximize the benefits of Sam ' s unscathed speculation in RL training, acceptance rates need to be maximized and extra time time reduced. In practice, the following two optimizations were used -** self-adaptation switches for battling size** and** rejection of sampling acceleration**.

#### 3.1.1 Custom Switches

Vllm_ascend/Worker/model_runner_v1.py is matched by a self-adaptation switch for undefended speculation on batt size, and when the switch is turned on, only when the number of requests currently processed by VLLLM engine is less than the threshold, speculative decoding It will not enter into force. Speculation self-adaptation switches are designed both to reduce extra time and to increase acceptance rates.

First, it should be considered in terms of reducing the additional time-consuming. The currently in use Page Application operator, which validates Drawt token, has a significant deterioration when entering the increase in the share (batch size, division length). Under the input of the large catch series, the extra time involved in the draft token validation will exceed the profit of the speculation itself, so that opening up SAM speculation when small batt size allows for a better balance between accelerated gains and costing.

Secondly, from the perspective of increasing acceptance rates, the acceptance rate is lower because the model currently used is dynamically constructed SAM, which uses the current sequence as a full profile of its own motives, and in the early Rollout tree, which is smaller in size. In Rollout later, owing to the uneven length of Rollout generation under the synchronized RL framework, requests for queues and seizure mechanisms could result in delays in the scheduling phase of long-out requests, leading to a small number of requests leading to the final implementation phase. By using the total number of one-step requests as indicators of the Rollout process, to suggest whether to open up SAM speculation, the training performance of long-tailed requests has been significantly enhanced.

#### 3.1.2 Refuse sampling acceleration

Refusal of sampling is an extra operation introduced by speculative inference. To maximize the benefits of speculative inference, the performance of this module needs to be optimized to the extent possible. Vllm-ascend's original speculative inference achievement was poor, with individual inferencesteps producing extra time of more than 50 ms, completely masking the performance gains of speculative inference. Using purely pytorch-level code optimization, the programme reduced the time taken to refuse sampling to about one tenth of the original level.

This time, three functions in the vllm_ascend/sample/reaction_sampler.py were optimized:

- **Expand_batch_to_tokens**: Expands the sampling parameters (temperature, Top-k, Top-p) from a catch vector of **a value per request **token** a token vector of **drawt token ** to enable subsequent rejection to correctly apply these parameters to totken.
- **Sample_recovered_tokens_pytorch**: Generates a recovered token immediately for each rejected draft position in the rejection sample to ensure that the sequence continues.
- **Reaction_random_sample_pytorch**: By accepting-rejection rule, chooses whether to drop or terminate the draft token, recovered token, and then adds the binus to the whole acceptance, and ends with the output sequence under random sampling mode.

I'm not sure if I'm going to be able to do this.[Original realization](https://github.com/vllm-project/vllm-ascend/blob/v0.11.0rc0/vllm_ascend/sample/rejection_sampler.py#L461). This element-by-element approach does not make use of the parallel computing power of NPU and creates new loads repeatedly within the cycle (e. g. .clone(), torch. full()), resulting in extremely inefficient results.

The central idea for optimising the programme is ** to quantization (Vectation)**: to remove all Python loops and to process all data at one time using the stamping operation of PyTorch. The first is the elimination of duplicate load creations in the loop using a volume operation and the computation of key variables through efficient indexing and broadcasting. Practical realization is a reference[Open source code](https://gitcode.com/cann/cann-recipes-train/blob/master/llm_rl/qwen3/patches/vllm_ascend/0009-vllm_ascend-feature-rewrote-rejection-sampler.patch#L215)And then Triton can be used to further refine this module.

### 3.2 RL Training Actual Gains

Test the accelerated benefits of SAM speculative decoding on the DAPO long sequence RL scene. A dense model of Qwen3-32B and a more representative model of Qwen3-235B-A22B MoE were selected for the model selection. Specific configuration and performance data are described below.

#### 3.2.1 Qwen3-32B

Related configuration:

- Dataset: DAPO-MATH-17k
- Maximum response length (max_response_legth): 34816
- Training catch size (train_batch_size): 32
- Generate catch size (gen_batch_size): 96
- Rollout Maximum Request (max_num_seqs): 128
- Rollout model tensor parallelism (tensor_model_parallel_size): 8
- SAM-related configurations: Adaptive battsize switch threshold of 8 and speculative token to3.
- Run mode:

Performance data are shown in the table below, where "one-wheel average inference time" means the single-wheel (DAPO algorithms that may be generated by the dynamic filtering mechanism) for each DP (Data Parallel) inference average time, and "one-step total inference time" means the single-step total Rollout time:

|  | Single wheel average inference time / s | Total one-step inference time/ s | Total step time / s |
| --- | --- | --- | --- |
| Do not turn on SAM | 3904.22 | 4159.06 | 4730.86 |
| Turn on the sam. | 3548.62 | 3793.29 | 4374.99 |
| Proceeds | 10.02% | 9.64% | 8.13% |

#### 3.2.2 Qwen3-235B-A22B

Related configuration:

- Dataset: DAPO-MATH-17k
- Maximum response length (max_response_legth): 34816
- Training catch size (train_batch_size): 128
- Generate catch size (gen_btach_size): 128
- Rollout Maximum Request (max_num_seqs): 64
- Rollout model tensor parallelism (tensor_model_parallel_size): 4
- SAM-related configurations: Adaptive battsize switch threshold of 8 and speculative token to3.
- Run mode:

Performance data:

|  | Single wheel average inference time / s | Total one-step inference time/ s | Total step time / s |
| --- | --- | --- | --- |
| Do not turn on SAM | 7102.92 | 14287.54 | 15441.45 |
| Turn on the sam. | 6467.52 | 12811.98 | 13960.98 |
| Proceeds | 9.82% | 11.52% | 10.60% |

#### 3.2.3 Rollout Longend Analysis

In addition, special statistics are provided on the performance of SAM speculation at the Rollout long-end stage (the number of requests currently processed is below the speculative threshold) and performance is non-speculation** 1.35X**. This gain would be even more evident if operator were subsequently optimized to support greater speculative thresholds.

![rollout_long_tail_speedup](images/rollout_long_tail_speedup.png)

## 4. Summary

The successful landing of the SAM-Decode platform on the basis of the Ascend platform, with significant performance benefits, provides LLM with an accelerated programme that is plugged in and is easily integrated in a complex RL scenario of long sequence, high-complexity, and co-existing. This is of great practical importance for the RL post-training process, which urgently requires a reduction in the cost of large-scale interactive sampling. Also, Ascend welcomes innovative attempts by developers based on Ascend devices, where difficulties are encountered through positive feedback from the CANN open-source community, which provides strong technological support.

Finally, one could keep an eye on the warehouse, which will continue to be optimized by the SAM-Decode programme, and the typical models, algorithms and algorithms for training on LLM and multi-model models, which provide an optimal model based on the Ascend platform.

**References**

Qwen3 series model RL Training best practice example:[https://gitcode.com/cann/cann-recipes-train/blob/master/llm_rl/qwen3/README.md](https://gitcode.com/cann/cann-recipes-train/blob/master/llm_rl/qwen3/README.md)

CANN-recipes-train warehouse address:[https://gitcode.com/cann/cann-recipes-train](https://gitcode.com/cann/cann-recipes-train)
