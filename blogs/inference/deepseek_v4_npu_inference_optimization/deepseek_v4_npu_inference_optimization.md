# Optimizing DeepSeek V4 Inference on Ascend NPUs

DeepSeek V4 includes Flash and Pro variants. Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA) alternate across layers, using sliding-window KV cache, compression, and sparsity to reduce attention computation and memory traffic. This implementation provided day-zero inference support on `Atlas A3` and `950PR/DT` Ascend devices and supports sequences up to 1M tokens.

The deployment combines fused NPU kernels and multi-stream execution for low latency and high throughput. It supports W8A8C16 (INT8) quantization on `Atlas A3` and native hybrid FP8–MXFP4 and hardware-oriented hybrid MXFP8–MXFP4 on `950PR/DT`. The open-source TileLang and PyPTO implementations show how to build complex fused kernels in a few hundred lines. Operators for DeepSeek V4 include:

- For Windows/Sparse/Compress Attention, which is interwoven by multiple Layer, a standard SparseAttnSharedKV (SAS) interface is provided to support multiple Attention calculations.

- For different Compress Ratio, support Compressor and CompressEpilog integration operator to achieve Cache's efficient compression and updating.

- Strengthens the LightingIndexer(LI) operator function, adding the Compress Ratio feature support.

- For the mHC (Manifold-Constrained Hyper-Connings) architecture, HCPre and HCPost integration operator was provided.

Address of Manifold-Constrained Hyper-Connections:

https://arxiv.org/pdf/2512.24880

The above integration operator The Ascend C implementation is in progress. 0 Day Open Source. In addition, PyPTO and TileLang were provided with a sample to provide direct reference for efficient operator development, which required a few hundred lines of code to complete complex integration of kernel development.

## Highlights

- The overall deployment strategy follows DeepSeek ' s EP parallel programme to design a parallel strategy to achieve NPU affinity in response to the new structural features of the model.`Atlas A3`and`950PR/DT`Multigenerational Ascend chip deployment to provide a high performance inference capability of 1M sequence. The model inference code is already in use in this warehouse, and is also adapted to the mainstream open source inference frameworkvLLMM and SSGLang. Model inference code:
https://gitcode.com/cann/cann-recipes-infer/blob/master/models/deepseek-v4/README.md

- The HC Pre and HC Post integration operator based on the Ascend C open source, high performance calculation of the pre- and post-processing process for mHC. The Ascend C Kernel technical documents and codes are open. Ascend C Kernel technical document:
https://gitcode.com/cann/cann-recipes-infer/blob/master/docs/models/deepseek-v4/deepseek_v4_mHC_guide.md
Code:
https://gitcode.com/cann/cann-recipes-infer/blob/master/ops/ascendc/README.md

- Based on PyPTO ' s release of HC Pre and MLAProlog integration operator to improve programming ease for integration of operator, the operator front end does not need to sense intergenerational differences in chips, and the back end achieves intergenerational compatibility by distinguishing between pass IR and PTO-ISA directives. PyPTO Kernel technical files, PTO-ISA guidelines and codes are open.
PyPTO Kernel technical file:https://gitcode.com/cann/cann-recipes-infer/blob/master/docs/models/deepseek-v4/deepseek_v4_pypto_operator_guide.md
Guide to PTO-ISA use:https://gitcode.com/cann/pto-isa/blob/master/README.md

- The Open Source Community TileLang synchronized all the new operator developments in DeepSeek-V4 and responded to the Telelang-Assend Expert and Developmenter models, respectively, providing the Ascend C Basic Commands and PTO AS interfaces, providing multi-layered open interfaces for various programming front-end languages and compilers, release in the Tile-ai open-source community, and the TileLang Kernel technical files and codes are synchronized.
TileLang kernel guide: <https://gitcode.com/cann/cann-recipes-infer/blob/master/docs/models/deepseek-v4/deepseek_v4_tilelang_operator_guide.md>. Source: <https://gitcode.com/cann/cann-recipes-infer/blob/master/ops/tilelang/README.md>.

- Based on the NpuGraphEx backend, superimposed features such as dynamo compilation cache, static compilation, release Ascend compute capacity and achieve an extreme graph mode acceleration.

- `950PR/DT`Supports the original Hybrid FP8-MXFP4 mixed quantization mode to achieve smooth migration of weight without loss. At the same time, this practice supports the replacement of the original FP8 calculation with MXFP8 to further improve the efficiency of the calculation in the context of the Prefil or Decode high-sprawl scenarios.

- Based on the above optimization points, CANN has 0 Day supported DeepSeek-V4 inference deployments. Decode's reference performance: DeepSeek-V4 Flash`950DT`Chips 16 card 128K sequence scene TPOT less than 10 ms; Yes.`Atlas A3`Chip 64 card 8K sequence scene Decode single-card toss 4388 TPS@30ms.

## Model structure

DeepSeek-V4 each has three modules: mHC, Attention and Mixture of Options (MoE). Compared to DeepSeek-V3. 2, DeepSeek-V4 follows the LI sparse attention mechanism in Part Attention and adds the Windows Attention and KV Cache compression techniques, which have enabled Attention to maintain the overall calculation and memory access at a lower level (comparison with Full Cache), thereby significantly increasing performance under the long series.

The structure of the DeepSeek-V4 model is shown in the figure below:

![deepseek_v4_model_architecture](images/deepseek_v4_model_architecture.png)

> The simplified content presented in the picture reflects some of the structure, subject to space constraints.

#### Attention Fragmentation and Compression

- In the first two layers of the model, Deepseek-V4 Flash uses Windows Attention (SWA), which is used`sliding_window=128`KV Cache of size, which effectively reduces the calculation of Attention and KV Cache ' s memory occupancy; Deepseek-V4 Pro uses 128 times Comress Ratio to compress Full Cache 128 times (HCA) through Compressor;

- In the following layer, Full Cache is compressed through Compressor using the Converted Sparse Attention (CSA) and the Healthed Compressed Attention (HCA) alternately. 4 Double (CSA) or 128 (HCA);

- In the CSA layer, the performance of the long series is further enhanced by adding KV Cache thinner technology to the compressed Cache, selecting Top 512 for KV participation in Attention calculations;

- Attention calculates using MQA (Multi-Query Attention) instead of MLA, and no longer distinguishes between Prefil and Decode ' s computational flow differences.`naive`Or...`absorb`) and also introduce`attention_sink`parameter.

#### MoE Expert

| Model Specifications | Number of routers | Number of shared experts | The parameters are activated by a single Token by an expert |
| --- | --- | --- | --- |
| 285B | 256 | 1 | 6G |
| 1.6T | 384 | 1 | 22.5G |

In the MoE component, the DeepSeek-V4 MoE module parameters are detailed in the table above, with 6 route experts and 1 shared experts activated each time. The 3 level was used before the expert selection`hash routing`, after 40 level use a learning option`soft routing`.

#### mHC (Manifold-Constrained Hyper-Connections)

mHC is an extension of the traditional residual connection that will`hidden_state`From this route to multiple paths, the process of calculating Attention/MoE is maintained until it is calculated by Pre Mapping. For the output of Attention and MoE, multiple circuits are expanded through Post Mapping, while multiple road residues are integrated through Res Mapling, which combines the results with Post Mapping and obtains mHC output.

![mhc_hyperconnection_structure](images/mhc_hyperconnection_structure.png)

> Image from mHC dissertation Manifold-Constrained Hyper-Connections (Xie et al., 2026):

> https://arxiv.org/pdf/2512.24880

#### KV Cache Memory Analysis

- In DeepSeek-V4, multiple algorithms have been effective in reducing the memory occupied by KV Cache. SWA only needs to be kept`sliding_window`KV Cache of size; In the compressed Cache layer, KV stored in KV Cache with a condensed KV memory size:

$$
\mathrm{batch\_size}\times (\mathrm{kv\_length} // \mathrm{compress\_ratio} ) \times \mathrm{head\_dim} \times \mathrm{storage\_bytes} \times \mathrm{num\_compress\_layers}
$$

- Unsatisfactory compression length, not temporarily compressed`kv_state`And the corresponding`score_state`, will be saved in`remainder`Yeah. So, uh...`remainder`The maximum size is:

$$
\mathrm{batch\_size}\times (\mathrm{compress\_ratio - 1}) \times \mathrm{compress\_dim} \times \mathrm{storage\_bytes} \times \mathrm{num\_compress\_layers}
$$

- In compression multiplier 4 and DeepSeek-- 3.2 Similarly, LI needs to retain the corresponding Indexer Cache. 4 times compression was also performed in LI through Compressor module to match KV Cache 's compression, so the Indexer Cache 's stored data volume is also the length of the compression, as is currently the case`kv_length`If the compression length is not satisfied, it will remain.`indexer_kv_state`and`indexer_score_state`Yeah.

In aggregate, the non-maintenance of Full Cache can result in a significant reduction in the overall amount of data stored by KV Cache, such as the 128k series, which requires only 1 k KV after the 128 compression (HCA); After the 4 compression (CSA), 32k KV is retained and the RAM under the long sequence is significantly reduced.

In response to the above differences and model characteristics, the practice has designed a parallel strategy for NPU affinity and has achieved the integration of SAS, Compressor, LI, GatingTopK, mHC, etc., Kernel, for further information.

## Merge Kernel

The use of the blend Kernel can yield optimal benefits such as optimized data flow between operator, parallel pipeline, and reduced operatorscheduling costs. In DeepSeek-V4, this open source integration operator covers modules such as Attention, MoE, mHC.

The integration of the Attention section operator includes Compressor, LI, KvCompressEpilog, IndexerCompressEpilog, SAS, whose overall structure is illustrated in the following graphs:

![attention_fused_operator_architecture](images/attention_fused_operator_architecture.png)

> The LI part Compressor structure is the same as the KV Compressor structure and is simplified in the figure.

- Compressor: Includes the Linear calculation and configuring of KV/Gate`kv_state`/`score_state`Update and select the corresponding data (the CSA scene exists in Overlap) to calculate the compression of KV and output;

- KvCompressEpilog: contains a combination of quantization, quantization and Scale for compressed KV, and refreshing to KV Cache;

- IndexerCompressEpilog: quantization with Indexer Cache, refreshing operations;

- LightingIndexer: contains`score_batchmatmul`、`re_lu`、`reduce_sum`、`topk`Wait for the operation. Long sequence scene.`topk`Operation becomes a bottleneck. Available.`topk`Calculates the time spent pipeline to cover the time spent on other operations, thereby obtaining compute pipeline returns;

- SparseAttentionShared KV: contains calculations of the Space Attention, Commress Attention and Windows Attention;

- MHC module integration operator by`hc_pre`and`hc_post`Composition, of which`hc_pre`The integration operator synchronizes the Ascend C and PyPTO versions of the realization, which are shown in the following graphs:

![mhc_pre_post_fusion_scope](images/mhc_pre_post_fusion_scope.png)

The above-mentioned NPU blends Kernel with open sources, using the integration Kernel Implementation Guide.

Integration Kernel executive guide:

https://gitcode.com/cann/cann-recipes-infer/blob/master/ops/ascendc/README.md

## Parallel Strategy

For the Decode scene, in`950DT`Under the chip, you can deploy 8 or 16 card to a very low single user latency; Yes.`Atlas A3`Chips are used 64 Carta EP deployment, yielding high toll performance benefits. For Prefill scene, yes.`950PR`Under the chip, deployment of 8 or 16 cards is used, with a parallel selection of DP or CP for the length series to upgrade TTFT.

### Prefill parallel strategy

DeepSeek-V4 is mainly oriented towards a long sequence inference scenario, with significant challenges to the RAM and TTFT phases, and therefore optimizing RAM and TTFT is the main purpose of parallel strategy design. If the Attention DP (Data Parallel) policy is used, each Rank needs a inference super-long sequence, with a larger overall calculation, a higher TTFT and a less experienced user. Thus, for long sequence scenarios, the design of the Attention part uses the Fontext Parallel (CP) parallels to enhance overall performance through multiRank share calculations and memory access costs.

Because LI used to`causal_mask`, the bigger the Context Chuck memory access and the larger the calculation volume, the more caps can be used in DeepSeek-3.2 by Recipes when CPs are cut`zig_zag`The split method, which places the first and end sequence blocks on the same Rank, allows for a relative balance of calculations between the post-CP cards.

![context_parallel_zigzag_partition](images/context_parallel_zigzag_partition.png)

In addition, the Windows Attention and KV Cache compressions used in the Attention module need to be taken into account when severing sequences.

- When calculating the SWA layer, each Chunk needs to get the prefix`win_size=128`The length of KV;

- In the HCA layer, you can cut the sequence on the front Rank as 128 Alignment, no extra Token to follow`chunk`Rank, where he is, except for the last.`chunk`The rest.`chunk`There's no need to deal with it.`remainder`;

- In the CSA layer, because Compressor needs to process Token Overlap information, it is necessary to get to the front sequence 4 Token to achieve Overlap compression; Assumption pre-order`chunk`sequence length of the series is 128 Alignment, divided by the last`chunk`There's nothing outside Rank.`remainder`.

Therefore, the maximum token length required for the implementation of the Attention module is 128 (satisfactory with Windows Cache), each of which requires a previous sequence`chunk`Follow-up`chunk`Pass 128 to Token. It's through the world.`all_gather`Communication operator, get all Rank's last 128 Tokens and pass the corresponding`receive_idx`Cut the pieces out.`chunk`Data required. First Sequence Block`chunk_0`No need to get extra Token.

![window_attention_token_exchange](images/window_attention_token_exchange.png)

Therefore, 2-letters will be introduced in the Attention module:

- Start a communication at MQA module. 128 Size`hidden_states`. At this point, the calculation of the MLAProlog will be slightly redundant, but it will be simpler;

- After Compressor calculated that since Query had performed CP fractions, it was necessary to perform the CP domain for Compress Cache`all_gather`, get the full compressed Cache for LI and SAS calculations. Target`zig_zag`Scene, yes.`all_gather`This will require a reordering of Cache. In the case of the CSA, the following figure is achieved:

![csa_compressor_allgather](images/csa_compressor_allgather.png)

As two Compressors have parallel spaces and CSA Compressor only needs 4 of Overseas Token information, it is possible to communicate the data required by Windows Attention and Compressor separately, to achieve a calculated communication mask and to have a smaller amount of redundant data. Compressed Cache is also required after Compressor to do the CP domain.`all_gather`Communications. In the case of the CSA, the following figure is achieved:

![window_attention_compressor_overlap](images/window_attention_compressor_overlap.png)

### Decode parallel strategy

In the Decode phase, parallel strategies refer to DeepSeek-R1 and DeepSeek-3.2 parallel programmes:

- Attention uses Data Parallel (DP) in parallel;

- MoE uses Extrat Parallel (EP) in parallel;

- LM_head uses Tensor Parallel (TP) in parallel;

- Output Project after Attention`o_a_proj`, and memory access takes longer. The TP cut can be used selectively in low latency scenes, allowing multiple Rank to share memory access costs in parallel, and through`all_to_all`and`reduce_scatter`Communication operator achieves the conversion between DP and TP, as shown in the figure below:

![decode_output_projection_parallelism](images/decode_output_projection_parallelism.png)

## MTP

DeepSeek-V4 continues to provide the original Multi-Token Prediction (MTP) mechanism, which allows for one main model inference Multiple Tokens are verified by calculating simultaneously, and fewer can be used before the computational bottlenecks are met latency More, more opportunities to get more output from Token, thereby reducing the single Token inference Time-consuming. The high complexity of the slide/compress/weak Hybrid Attention algorithms involved in DeepSeek-V4 presents new challenges for the adaptation of MTPs.

### Main Model Programme

- Cache Design: This model is for Windows KV and Compressor modules`kv_state`/`score_state`Ring Buffer. We can do it.`block_table`and`slot_mapping`I'm going to get a few pieces of Cache. memory reuse ; The rest of KV Cache ' s memory is requested on a compressed maximum length basis.

A comparison between the two Cache management approaches was achieved, as shown in the figure below:

![normal_vs_ring_buffer_cache_management](images/normal_vs_ring_buffer_cache_management.png)

- MTP scenario fit: If the main model needs additional validation at each StepBatch at the Decode stage`next_n`A Token. operator is normal in every Step inference process`kv_length`The dimension evolves and is compressed if the CSA/HCA compression conditions are met. This scenario requires the use of a gradient mask built into LI and SAS operator to ensure that Token ' s compressed Cache is not involved in the calculation of the main model. If an MTP Token verification is not accepted, the Token will need to be re-proven at the next Step. The reprofiling scene needs to be for Compressor.`kv_state`/`score_state`Extra cache. The left side is as shown in the following graph.`kv_state`/`score_state`Cache range, to the right is Indexer/Attention calculates using a gradient mask.

![mtp_compressed_cache_update](images/mtp_compressed_cache_update.png)

Together with the Ring Buffer design of this model, it is only necessary to apply in advance for a larger Buffer that the extra cache action can naturally be achieved. The Cache size that needs to be cached can be`compress_ratio`One Token is counted for one group, and the formula for the exact group Token is

$$
\mathrm{num\_ratio\_group} = (1 \ \mathrm{if} \ \mathrm{next\_n}\  == 0 \ \mathrm{else}\ 2) + \mathrm{overlap}
$$

of which`overlap`In CSA equals 1 and in HCA equals 0.`num_ratio_group`The remaining number of Token is set aside and the front order of Token, which may need to be recompressed. The number of Cache Blocks per Match is

$$
\mathrm{ceil}(\mathrm{num\_ratio\_group} * \mathrm{ratio} \ / \ \mathrm{block\_size})
$$

### MTP Spec Model Programme

- Model structure: The MTP model only uses Windows Attention (SWA).

- The Cache structure: in the process of being implemented,`next_n`One Draft Token shares an MTP weight and KV Cache.

### Performance analysis

The MTP allows Decode to be in the main model. inference It's a process of speculation on small models.`next_n`A Token batch of Verify, under similar data movement, has the opportunity to obtain more predictions of Token and to improve the calculation of the memory access ratio for the Decode inference phase;

- Section Attention: In the MTP scenario, the CASA ' s FA calculated the amount of KV Cache data that would need to be moved in extreme cases is not a MTP scenario`next_n + 1`Multiplier, to some extent, the cost of separation memory access. However, the Cache handling volume of SWA/HCA/LI is almost identical to the non-MTP scenario and can be naturally upgraded memory access BET.

- The remaining operator, such as Matmul, can be reused weighting under the MTP mechanism to a better calculation of the memory access ratio, so the MTP has a relatively high acceleration ratio.

- (a) The use of multiple Draft Token to easily touch computational bottlenecks in high-sprawl scenarios, which can be accelerated using MTP1; The calculation density is smaller in the low latency scenario and the MTP3 is used to obtain a greater acceleration;

## quantization Policy

### Int8 quantization policy

Based on`Atlas A3`Chip, this practice supports Int8 W8A8quantization. W8A8Xquantization is an effective way to reduce end-to-endlatency compared to BF16 inference and to boost the system to vomit. The quantization policy is as follows:

![int8_quantization_strategy](images/int8_quantization_strategy.png)

- MLAProlog：`q_b_proj`Use W8A8quantization, other Linear not quantization; KV Cache uses C16;

- IndexerProlog：`q_b_proj`We're using W8A8.`indexer_weight`No quantization;`indexer_q`Use A8 quantization; Indexer Cache uses C8quantization;

- LightningIndexer: `batch_matmul`Calculated using Int8;

- Compressor: Linear does not quantization;

- MLAEpilog：`o_a_proj`Oh, no. quantization ，`o_b_proj`Use W8A8quantization;

- MoE: Linear of routers and shared experts uses W8A8quantization;

- LMhead: No quantization.

> Note: W8A8: W8 means the static Per-Channel Int8 quantization weight and A8 means the dynamic Per-Token Int8 quantization for data use; A8C8: A8 indicates that Q in LI uses Dynamic Per-Token-Head Int8 quantization, and Indexer Cache uses Dynamic Per-Token-Head Int8 quantization.

For performance reasons, only some of the Linear modules with larger parameters are performed quantization. So the Linear module is only for MLA.`q_b_proj`, `o_b_proj`And Indexer's.`q_b_proj`Perform quantization, KV Cache temporarily maintains BF16. LI uses A8C8quantization to further reduce the computational latency and synchronizes the optimization of TTFT and TTPOT.

### Hybrid MXFP8-MXFP4 quantization policy

Based on`950PR/DT`Chips, this practice supports the original Hybrid FP8-MXFP4 quantization approach, as well as the replacement of the original FP8-forminary Linear module with MXFP8 and the use of the Prefil and Decode high-smelting scenes to further improve compute capacity utilization and overall performance. Hybrid MXFP8-MXFP4 as a whole quantization policy as follows:

![mxfp8_quantization_strategy](images/mxfp8_quantization_strategy.png)

- MLAProlog：`q_a_proj`, `q_b_proj`, `kv_proj`Use W8A8quantization; KV Cache uses C8 fake quantization;

- IndexerProlog：`q_b_proj`We're using W8A8.`indexer_weight`No quantization;`indexer_q`Use A8 quantization; Indexer Cache uses C8quantization;

- LightningIndexer: `batch_matmul`Calculated using FP8;

- Compressor: Linear does not quantization;

- MLAEpilog：`o_a_proj`and`o_b_proj`Use W8A8quantization;

- MoE: Linear of the travelling expert uses W4A8 quantization and Linear of the sharing expert uses W8A8 quantization;

- LMhead: No quantization.

> Note: W8A8:W8 and A8 means MXFP8 quantization; LI A8C8:A8 indicates that Q in LI uses Dynamic Per-Token-Head FP8 quantization, Scale in FP32, Indexer Cache in Dynamic Per-Token-Head FP8 quantization, and Scale in FP32; KV Cache C8: means KV Cache uses dynamic Per-Group-64 FP8 quantization in Scale format E8M0.

The quantization policy of MLAProlog KV Cache uses dynamic memory 8 to calculate 16. Optimizes 2 times the memory of C8 KV Cache in a very long sequence. LI obtains the calculation benefit through A8C8, reduces the calculation of LI latency and synchronizes the optimization of TTFT and TTPOT.

## Multistream juxtaposition

#### Attention Multistream Parallel

(a) The MLAProlog module before the Attention calculation, where Query ' s calculation stream has the space to calculate in parallel with KV ' s calculation stream; At the CSA, LI and CSA Compressor were not dependent on data and there was also parallel space. Therefore, we can enhance inference performance through the operator controlled nuclear and multi-stream parallel technology provided by the CANN software warehouse to achieve the fine particle size control of the Attention module. In the case of CSA, the following programmes can be achieved:

![attention_multistream_parallelism](images/attention_multistream_parallelism.png)

- From MLAProlog`kv_proj`，`q_b_proj`When Matmul uses the Cube core to calculate,`q_rms_norm`Waiting for Vector to verify. operator, may be parallel;

- `q_b_proj`After`rms_norm`and`rope`It's for L.I.`li_q_b_proj`(a) Parallel calculations;

- The LI and CSA Compressor modules, through CV controls, can ensure that operator is assigned to the appropriate Cube and Vector numbers, reducing the impact on performance of computing resource grabs in multi-stream parallels, thereby completely concealing CSA Compressor;

- The HCA does not have LI and can directly use MLAProlog to compute the portion of Compressor.

> Partial logical simplification; The length of the operator box does not represent the actual implementation time, but is used as a icon.

#### Moe shares a lot of ways in parallel.

In the MoE module, there is also a parallel opportunity for shared experts and routers to calculate, calculate and communicate, and through multistream parallels, the time-consuming calculation of shared experts can be masked while largely affecting routers. This practice achieves a multi-expert parallel with the Int8 and MXFP8 quantization scenes, with significant benefits. The following figures illustrate the achievement:

![moe_expert_multistream_parallelism](images/moe_expert_multistream_parallelism.png)

#### AICPU Scheduler operator Multistream Parallel

operator such as Attention and LI relies on the actual following length for calculation, and in this practice the corresponding AICPU Scheduler operator is provided to calculate the operator implementation strategy, reduce the operator execution burden and enhance performance. Take the example of SparseAttnShuredkv, which provides the following interfaces:

- _sparse_attn_sharadkv_metadata:`cu_seqlens_q`、`seqused_kv`、`cmp_ratio`Waiting for operator entry to get Tiling containing key load balancing messages;

- Npu_sparse_attn_sharadkv: According to`npu_sparse_attn_sharedkv_metadata`Output tiling information to perform Attention calculations;

The AICPU Scheduler operator on which each SAS (SWA, CSA, HCA), LI operator depend in the whole net single wheel inference only needs to be executed once, and Tiling information can be reused between layers of operator. Therefore, Tiling ' s calculations have parallel opportunities with Ebeding and MLAProlog ' s calculations, which can effectively conceal the time-consuming calculations of Tiling through multiple streams. In the case of the SWA, the reference code is as follows:

```
# prepare metadata
metadata_stream = torch.npu.Stream()
event_0, event_1 = torch.npu.Event(), torch.npu.Event()
input_tensor.record_stream(metadata_stream)
event_0.record()
with torch.npu.stream(metadata_stream):
    event_0.wait()
    attn_metadata = torch.ops.custom.npu_sparse_attn_sharedkv_metadata(input_tensor, ..., cmp_ratio=1)
    event_1.record()

# input embedding calculation (skip details)

for layer in model_layers:
    # attention forward
    event_1.wait()
    attn_output = torch.ops.custom.npu_sparse_attn_sharedkv(input_tensor, ..., metadata=attn_metadata)

    # moe forward (skip details)

```

The entire web of single wheels inference requires an 4 AICPU Scheduler operator call. Its multi-stream parallel scheme is shown below.

![aicpu_scheduler_multistream_parallelism](images/aicpu_scheduler_multistream_parallelism.png)

## Benchmark

The following Benchmark data are collected on the basis of Office inference mode and do not include Serving scheduling and frame load balancing effects.

#### 950DT

profile_data：

https://cann-ai.obs.cn-north-4.myhuaweicloud.com/cann-quantization/DeepSeek/profile_data/trace_view_950DT_decode.json

Yes.`950DT`On the chip, this practice deploys the W8A8C8 model using an 16 card, with deployment strategies using Attention Data Parallel (DP) and MoE Supert Parallel (EP) in parallel. DeepSeek-V4 Flash 8K Sequence scene Decode single-card vomiting of 1625 TPS@10ms, the corresponding Profile data has been linked to open source above, and the performance of different Batch Size and sequence length Benchmark tests as follows:

950DT Deepseek-V4 Flash Benchmark

| Global Batch Size | Chips | MTP | DataType | Seq Length | TPOT (ms) | Throughput (Tokens/p/s) |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | 16 | 3 | Hybrid MXFP8-MXFP4 | 8192 | 6.71 | 148.96 |
| 256 | 16 | 3 | Hybrid MXFP8-MXFP4 | 8192 | 9.84 | 1625.31 |
| 1536 | 16 | 1 | Hybrid MXFP8-MXFP4 | 8192 | 20.33 | 4722.22 |
| 16 | 16 | 3 | Hybrid MXFP8-MXFP4 | 131072 | 7.80 | 128.15 |
| 256 | 16 | 3 | Hybrid FP8-MXFP4 | 8192 | 11.06 | 1447.00 |
| 1536 | 16 | 1 | Hybrid FP8-MXFP4 | 8192 | 24.28 | 3953.49 |

DeepSeek-V4 Pro 8K Sequence scene Decode single-card vomiting, with different Batch Size and sequence length performance from Benchmark tested as follows:

950DT Deepseek-V4 Pro Benchmark

| Global Batch Size | Chips | MTP | DataType | Seq Length | TPOT (ms) | Throughput (Tokens/p/s) |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | 16 | 3 | Hybrid MXFP8-MXFP4 | 8192 | 17.64 | 56.7 |
| 64 | 16 | 3 | Hybrid MXFP8-MXFP4 | 8192 | 19.03 | 210.16 |
| 128 | 16 | 3 | Hybrid MXFP8-MXFP4 | 8192 | 20.61 | 388.23 |

> Note: Global Catch Size performance data for 16 and 256 are collected on the basis of MTP3 and mandatory EPLB configurations, with the average number of Accepted Tokens in 3 Draft Token being 1.44. Global Catch Size as 1536 performance data are collected on the basis of MTP1 and mandatory EPLB configurations, average 1 The number of Accepted Tokens in Draft Token is 0.7, the user can convert the benchmark performance according to the actual acceptance rate of the data set.

> Note: Hybrid FP8-MXFP4 refers to Matmul FP8 quantization + MoE module MXFP4 quantization in the converted middle weight; Hybrid MXFP8-MXFP4 refers to Matmul MXFP8 quantization + MoE module MXFP4 quantization for details see the quantization policy.

> quantization policy:https://gitcode.com/cann/cann-recipes-infer/blob/master/docs/models/deepseek-v4/deepseek_v4_inference_guide.md#%E9%87%8F%E5%8C%96%E7%AD%96%E7%95%A5

#### Atlas-A3

profile_data：https://cann-ai.obs.cn-north-4.myhuaweicloud.com/cann-quantization/DeepSeek/profile_data/trace_view_a3_decode.json

Yes.`Atlas A3`On the chip, this practice deploys the W8A8C16 model using an 64 card, with deployment strategies parallel to Attention Data Parallel (DP) and MoE Supert Parallel (EP). DeepSeek-V4 Flash 8K Sequence scene Decode single-card vomiting can reach 4388 TPS@30ms. The corresponding Profile data has opened up links above, and the performance of different scenes is tested as follows:

Atlas A3 Deepseek-V4 Flash Benchmark

| Global Batch Size | Chips | MTP | Seq Length | TPOT (ms) | Throughput (Tokens/p/s) |
| --- | --- | --- | --- | --- | --- |
| 7168 | 64 | 1 | 8192 | 27.82 | 4025 |
| 8192 | 64 | 1 | 8192 | 29.17 | 4388 |

> Note: LI Cache uses Int8 quantization and KV Cache uses BF16. Performance data are collected on the basis of MTP1 and mandatory EPLB configurations, with an average of 1 X-X-X-X-Draft Token as 0.7, and users can convert their own benchmark performance according to the actual acceptance rate of the dataset.

## Future Plan

- Atlas A3 DeepSeek-V4Pro model support: in`Atlas`Platform to support the DeepSeek-V4Pro model;

- quantization: In`950PR/DT`Chips, which will further support the HiFloat8quantization approach to enrich the quantization form;

- SuperKernel: enable Super Kernel to further reduce the gap between operator start-up costs and scheduling and increase the efficiency of the calculation;

- Integration of Kernel performance optimization: optimizes LI/SAS performance in long sequence scenarios through techniques such as Flash Decode.
