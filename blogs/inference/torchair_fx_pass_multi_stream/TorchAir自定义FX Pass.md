
# Custom FX Passes in TorchAir

PyTorch graph mode on Ascend can use multiple streams to improve large-model inference performance. Developers previously had to annotate streams manually in model scripts. As serving frameworks such as vLLM standardize multi-stream patterns, those annotations become repetitive integration work.

This guide shows how to automate multi-stream execution with a custom TorchAir FX pass. In three steps, you can move stream annotations from individual model scripts into a reusable graph transformation.

## **What Is an FX Pass?**

In PyTorch graph compilation, an FX pass traverses, analyzes, or transforms a captured `torch.fx.Graph`. Like compiler optimization passes, it can apply operator fusion or constant folding without editing model source. TorchAir exposes generic FX operations such as operator replacement and subgraph rewriting, along with APIs for hardware-specific operations such as multi-stream execution and synchronization. This enables structured and reusable stream scheduling.

## **Transforming a Graph with a Custom FX Pass**

Implement multi-stream scheduling as a standalone pass. TorchAir runs the pass during compilation and applies it to the graph, keeping stream assignment separate from the model script.

The figure shows the major optimization stages. TorchAir provides built-in FX optimization passes. Register a custom pass with **post_grad_custom_pre_pass** to run before them or **post_grad_custom_post_pass** to run afterward.

![torchair_optimize_stage](images/torchair_optimize_stage.png)


## **Pass Interface**

A custom FX pass receives the AOT-transformed GraphModule `gm` and accesses its FX graph through `gm.graph`. The `example_inputs` argument supplies FakeTensor examples, and `config` provides the compilation options:

```python
def your_pass_name(gm, example_inputs, config: torchair.CompilerConfig) -> None:
# Access gm.graph and transform the graph here.
```

The pass can use FX and TorchAir utilities to:

- **Match a pattern:** Locate target operators or specific subgraphs.

- **Edit the graph:** Insert, delete, or replace nodes and change connections.

- **Control streams:** Place `torch.ops.air.scope_enter.default` and `torch.ops.air.scope_exit.default` around a sequence of operations to run it on a separate stream. Use `torchair.ops.record` and `torchair.ops.wait` to insert record and wait events for dependencies across streams.

- **Apply other optimizations:** Perform rule-based, semantics-preserving graph transformations.

> These conventions let developers package optimizations in reusable, maintainable modules separate from the model code.

## **Integration Steps**

Integrate a custom FX pass in three steps:

**1. Write the pass:** Match target patterns and transform the graph, for example by inserting stream controls or replacing operators.

**2. Register the pass:** Use `torchair.CompilerConfig` to register it in TorchAir's compilation pipeline.

**3. Compile and run:** Compilation applies the registered pass and produces the optimized Ascend IR graph. The model script can be reused as-is.

## **Example: Multi-Stream Execution**

Consider this model:

```python
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        mm = torch.mm(x, x)   # Matrix multiplication
        abs = torch.abs(mm)   # Absolute value
        add = torch.add(abs, 1) # Addition
        sub = torch.sub(x, mm)  # Subtraction
        return add, sub
```

Run mm and abs on a separate stream, stream_1, and enforce the ordering so sub starts only after abs completes.

 **Step 1: Implement the Pass**

Write an FX pass that adds stream and synchronization nodes during compilation.

```python
def _custom_pre_pass(gm, example_inputs, config: torchair.CompilerConfig):
    fx_graph = gm.graph
    for node in fx_graph.nodes:
        # 1. Insert torch.ops.air.scope_enter.default before mm so subsequent operators run on stream_1.
        if node.op == "call_function" and node.target == torch.ops.aten.mm.default:
            with fx_graph.inserting_before(node):
                fx_graph.call_function(torch.ops.air.scope_enter.default,args=(["_user_stream_label"], ["stream_1"]))

        # 2. Record an event with torch.ops.air.record.default after abs, then leave stream_1.
        if node.op == "call_function" and node.target ==torch.ops.aten.abs.default:
            with fx_graph.inserting_after(node):
                record_node = fx_graph.call_function(torch.ops.air.record.default, args=())
            with fx_graph.inserting_after(record_node):
                fx_graph.call_function(torch.ops.air.scope_exit.default,args=())
                
        # 3. Insert torch.ops.air.wait.default before sub to wait for the operations before the record event to finish.
        if node.op == "call_function" and node.target == torch.ops.aten.sub.Tensor:
            with fx_graph.inserting_before(node):
                fx_graph.call_function(torch.ops.air.wait.default, args=([record_node],))
```

The pass wraps the target operators in a stream scope and inserts a record/wait event pair at the synchronization boundary.

**Step 2: Register the Pass and Compile**

Register the custom pass in the compiler configuration, then trigger compilation with torch.compile.

```python
import torch
import torchair

config = torchair.CompilerConfig()
# Configure _custom_pre_pass to run before the built-in TorchAir FX passes.
config.post_grad_custom_pre_pass = _custom_pre_pass
# Get the Ascend backend with the custom pass.
npu_backend = torchair.get_npu_backend(compiler_config=config)
model = Model().npu()# The custom pass takes effect during graph-mode compilation.
opt_model = torch.compile(model, backend=npu_backend)
# Run the model.
x = torch.randn([3, 3]).npu()
opt_model(x)
```

Compilation transforms the graph of Model.forward automatically. The original model source can be reused.

**Step 3: Verify and Debug**

In max-autotune mode, dump the graph and look for control edges. The figure uses dashed lines for the edges that enforce execution order.
![dump_graph](images/dump_graph.png)

A profiler trace should show mm and abs executing on stream_1, and sub starting on the main stream after the event has completed.
![profiling](images/profiling.png)


## **Application to MoE**

Independent expert computations in mixture-of-experts models can run concurrently. A generic FX pass can identify expert subgraphs, assign them separate streams, and insert synchronization where needed, replacing manual annotations for each expert module.

Reuse the pass across models with similar MoE structure to reduce integration work.

## **Summary and Roadmap**

Custom FX passes let developers express multi-stream execution and operator ordering as reusable graph transformations. This improves maintainability and lets model developers focus on algorithms and model structure instead of manually annotating streams.

TorchAir plans to extend graph optimization support and further integrate with AI frameworks for efficient Ascend inference.

[TorchAir repository](https://gitcode.com/Ascend/torchair)

[TorchAir graph mode guide](https://www.hiascend.com/document/detail/zh/Pytorch/720/modthirdparty/torchairuseguide/torchair_00003.html)
