# CANN npugraph_ex Graph Mode Optimization

**Introduction**

Low latency and high throughput in LLM serving have driven the adoption of PyTorch graph mode. Introduced in PyTorch 2.0, torch.compile uses just-in-time compilation to capture PyTorch computation as graphs and supports backends such as Inductor. Graph capture and replay reduce host dispatch overhead. CANN provides aclGraph for capture and replay and npugraph_ex as a torch.compile backend that combines aclGraph scheduling with NPU-specific graph optimization.

**HighLights：**

* Ease of adoption: aclGraph reduces operator scheduling delays and is available through PyTorch.
* Performance: npugraph_ex adds NPU-specific FX graph optimizations on top of aclGraph scheduling.
* Integration: The backend can be integrated into inference serving frameworks such as vLLM and SGLang.

### **1. Scheduling Acceleration with aclGraph**

CANN aclGraph reduces submission overhead through graph dispatch. Its C API supports capture and replay, and PyTorch exposes the equivalent through torch.npu.graph. Developers can adapt existing PyTorch graph code by changing the graph API calls.
***Example***

```python
  # capture
  g = torch.npu.NPUGraph()
  with torch.npu.graph(g, stream=s):
      static_output = model(static_input)

  # ...data preparation...

  # replay
  g.replay()
```

***aclGraph API documentation:*** <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850alpha001/appdevg/acldevg/aclcppdevg_000519.html>

aclGraph improves scheduling. For PyTorch large-model training and inference, CANN also provides ***npugraph_ex***, an FX graph optimizer based on its experience optimizing NPU graph mode.

### **2. NPU Graph Optimizations with npugraph_ex**

npugraph_ex applies FX graph optimizations through torch.compile and uses aclGraph for execution. The code is available at <https://gitcode.com/Ascend/torchair> for developers to reuse or reference when building their own optimizers. The figure shows the architecture.
![npugraph_ex_enable_path](images/npugraph_ex_enable_path.png)

The backend uses CANN features to optimize NPU execution while preserving the existing PyTorch workflow.

<img src="images/npugraphex_architecture.png" alt="npugraphex_architecture" width="500">
</br>

Optimizations fall into three groups:

* Common optimizations: Memory reuse, flash-attention parameter updates, and input copy optimization.
* Fusion passes: Graph operator fusion, partially reusing Inductor's base passes.
* Advanced NPU optimizations: Static kernel compilation and multi-stream execution.

The following sections describe these features.

**2.1 Common: Update Host Tiling Parameters**

aclGraph can update kernels before replay. For operators such as FIA, it updates tiling using the actual_seq_len value calculated for the current execution. This makes the operator capturable and avoids scheduling gaps from tiling computation.
The figure shows two stages:

1. Capture: Use the update API to record the operators whose parameters need refreshing, and insert an event wait to order the update.
2. Replay: After calling replay, submit the parameter updates and record an event to ensure the operator executes only after its update.

![aclgraph_optimize](images/aclgraph_optimize.png)


**2.2 Common: Memory Reuse**
npugraph_ex fixes graph-related memory addresses during capture for static device execution. Multiple aclGraph instances can otherwise require independent allocations. Sharing a memory pool reduces duplicate allocations across graphs.
npugraph_ex supports two reuse modes:

* Share a pool across multiple aclGraph captures of the same FX graph. Enabled by default, this typically applies with dynamic=True. A new shape triggers a new capture, and captures of the same FX graph can reuse memory.
* Share a pool across captures from different FX graphs generated for different shapes, typically with dynamic=False. Disabled by default. Enable this only after confirming that the graphs can share storage safely.

**2.3 FX Passes**
Built-in FX passes include pattern replacement, redundant operator removal, reinplacing, and custom passes. These transformations reduce redundant computation and memory use and improve throughput.

* **Pattern replacement:** Register replacement rules with `register_replacement` to replace groups of FX operators with fused equivalents and reduce dispatch overhead. Enabled by default.
* **Redundant operator removal:** Detect and eliminate operations that do not affect results or program semantics. Use `config.experimental_config.remove_noop_ops = True`. Enabled by default.
* **Reinplacing:** Safely replace out-of-place operations followed by copy_ with the original in-place operation. Intermediate nodes use the native FX pass, and in-place mutations of inputs use an implementation based on Inductor.
* **Custom passes:** Use PyTorch FX transformations for operator replacement, subgraph rewriting, and multi-stream execution. Backend APIs let passes express hardware-level concurrency and stream ordering directly in the FX graph, reducing repeated integration work.

**2.4 Advanced: Static Kernel Compilation**
Static compilation reduces device execution time by specializing the kernel to known tensor shapes. It can simplify kernel logic, eliminate runtime checks and redundant calculations, precompute scalar values, improve memory use, and optimize parallel instruction scheduling.

**2.5 Advanced: Multi-Stream Execution**
Independent operators can run on multiple streams to improve hardware utilization and end-to-end inference performance. aclGraph events support capture and execution across these streams.
Recording an event on Stream1 and waiting on it on Stream2 establishes a dependency and brings Stream2 tasks into the same model runtime instance. The captured tasks can then run concurrently where dependencies permit.

![multi_stream_parallelism](images/multi_stream_parallelism.png)


Every participating stream must reconnect to the main stream, directly or indirectly through a recorded event, before capture ends. Otherwise, ending capture can fail.
Events also coordinate multi-stream memory reuse so a buffer is reused only after device computation finishes, avoiding races.

### **3. Integration with Inference Frameworks**

Inference frameworks such as vLLM and SGLang provide default graph backends. npugraph_ex can plug into existing NPU serving workflows. The integration changes have been merged into the respective projects.

* vLLM Ascend integration: <https://github.com/vllm-project/vllm-ascend/pull/4700>
* SGLang integration: <https://github.com/sgl-project/sglang/pull/13410>

### **4. Performance and Adoption**

The following vLLM measurements compare decode execution time for eager mode, fullgraph, and fullgraph with npugraph_ex:

| Model | eager | fullgraph | fullgraph+npugraph_ex(force_eager) |
| ------------ | :------: | :-------: | :--------------------------------: |
| Qwen3-30B    | 150.33ms |  21.9ms   |               20.2ms               |
| DeepSeekV3.1 | 185.6ms  |  45.0ms   |               41.2ms               |

**Measured results**

- For Qwen3-30B, npugraph_ex improved performance by <font color="green"> **7.8%** </font> over fullgraph.
- For DeepSeekV3.1, the improvement reached <font color="green"> **8.5%** </font>.

Developers at several model providers have used npugraph_ex as a reference for their own graph mode implementations, citing its performance, compatibility, and ease of integration.

### **5. Roadmap**

Planned optimizations focus on improving performance while retaining ease of use and integration:

* **Configure AI Core and Vector Core allocations within a graph:** Distribute cores across streams to keep one stream from occupying all cores and limiting operator concurrency.
* **SuperKernel:** Integrate SuperKernel as a plugin to reduce kernel launch overhead and execution latency.
* **Graph automatic fusion:** Integrate graph-autofusion to identify hardware-aware fusion opportunities and improve graph execution.
