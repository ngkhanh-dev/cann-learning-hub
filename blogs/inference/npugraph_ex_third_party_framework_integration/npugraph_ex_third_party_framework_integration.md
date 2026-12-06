## Related Article: Integrating npugraph_ex into Third-Party Frameworks

[npugraph_ex: Graph Mode with CANN aclGraph](https://mp.weixin.qq.com/s/SZgGlvASIq0T6p_H_yK_xw)

## 1. Background

**npugraph_ex** combines aclGraph scheduling with NPU-specific graph optimizations to reduce operator dispatch latency in large-model inference. Compilation can lengthen cold starts. The compilation cache saves the optimized artifacts to disk so later runs can load them directly. Third-party frameworks can integrate both graph execution and compilation caching to reduce end-to-end latency.



## 2 Introduction to Principles

The mainstream AI framework now supports modeling as the backend of torch.compile graph mode optimization, and when npugraph_ex is used directly as backend, torch.compile is divided into the following three phases:

**1.TorchDynamo**: Also known as the Grapph Capture phase, the Python model code was tracked and converted to FX (PyTorch map storage format).

**2.AOT AutoGrad**: The FX map captured by TorchDynamo generates forward and reverse FX maps.

**3.FX Compile**: Optimize the compilation of FX maps.
![torch_compile_stage](images/torch_compile_stage.jpeg)


This stage is the key to npugraph_ex, and it is divided into four stages of optimization:

**1.FX Pass optimization**: Implementation of specific variation optimization maps on FX maps, for example operator fusion, constant folding, memory optimization, ReInplace optimization, etc.

**2.Tiling Update**: Tiling is dynamically refreshed. Part of operator, such as FlashAttention Tiling, changes in the length of the prompt input, requires dynamically refreshing Tiling information on operator during the implementation phase.

**3.Static Kernel**: Static compiler operator, saves time on operator compilation by pre-empting aclnn kennel compilation cache.

**4.aclgraph capture**： inference The model's task is captured first, then it is released in a uniform fashion. inference Repeatedly executed, saving off the mission. scheduling Time-consuming.

![fx_compile_stage](images/fx_compile_stage.jpeg)

For the third-party framework as a back end, the stage is generally consistent **TorchDynamo**, with the difference being that the process and method of optimizing FX with the FX post-chart framework was obtained, so that the third-party framework integrated npugraph_ex's inference acceleration capability is to optimize the four stages of the ability npugraph_ex FX Compile, subject to input into FX. It's from npugraph_ex.`_NpuCompiler`Classes, the FX map and Tensor are given to optimize the FX Compile phase and provide the creaking function for the various stages of the compile product, accelerating the cold start of the second operation of the program.



## Introduction to the 3 function

### 3.1torch. compile Custom Backend Integration npugram_ex

`torch.compile`Support custom backend, require backend function to have`(gm: torch.fx.GraphModule, example_inputs: List[torch.Tensor]) -> Callable` , return to the user-defined backend using an executable object compiled from the input FX map, and request`(*args: torch.Tensor) -> List[torch.Tensor]`.

Torch Air.`get_compiler`Interface returns`_NpuFxCompiler`Example:

```python
def get_compiler(compiler_config: CompilerConfig = None):
    """
    Retrieves the NPU compiler instance.

    Args:
        compiler_config (CompilerConfig, optional): Compiler configuration. Defaults to None.

    Returns:
        _NpuFxCompiler: NPU compiler instance.
    """
    if compiler_config is None:
        compiler_config = CompilerConfig()
    return _NpuFxCompiler(compiler_config)
```

And...`_NpuFxCompiler`Examples can use backend function input`gm`and`example_inputs`Generate`_CompiledFxGraph`Object, that's...`npugraph_ex`The NPU is an executable object compiled from the FX diagram:

```Python
class _NpuFxCompiler:
    """
    Main compiler class for converting FX graphs to NPU-compatible graphs.
    """

    def __init__(self, compiler_config: CompilerConfig) -> None:
        self.config = compiler_config

    @pretty_error_msg
    def __call__(self, gm: torch.fx.GraphModule, example_inputs: List[torch.Tensor]):
        """
        Compiles the FX graph into an NPU-compatible graph.

        Args:
            gm (torch.fx.GraphModule): The FX graph module to compile.
            example_inputs (List[torch.Tensor]): Example inputs for compilation.

        Returns:
            _CompiledFxGraph: Runner wrapping the compiled graph.
        """

        return self._get_compiled_gm(gm, example_inputs)
     ......
```

`_CompiledFxGraph`The torch.compile backend function meets the requirements to return the object.`(*args: torch.Tensor) -> List[torch.Tensor]`. Therefore, custom backends can be optimized to a new FX map (required to the same FX format as the AotAutoGrad processed) for the TorchDynamo track output, and then pass`get_compiler`Returned`_NpuFxCompiler`Example Generation`_CompiledFxGraph`(a) Executable map realization backend functions; Or you could just...`_NpuFxCompiler`The example is performed as AOTAutoGrad's parameter input to complete the backend function, with the following simple examples of the latter:

```python
import os
import torch
from torch._functorch.aot_autograd import aot_module_simplified
import torch_npu
import torchair
from torchair.configs.compiler_config import CompilerConfig

class MM(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x, y):
        x = x + y
        return x
def custom_backend(gm: torch.fx.GraphModule, example_inputs):
    compiler_config = CompilerConfig()
    compiler_config.mode = "reduce-overhead"
    compiler = torchair.get_compiler(compiler_config)
    return aot_module_simplified(gm, example_inputs, fw_compiler=compiler)
                        
torch.npu.set_device(0)
x = torch.ones([2, 2], dtype=torch.int32).npu()
y = torch.ones([2, 2], dtype=torch.int32).npu()
model = torch.compile(MM().npu(), backend=custom_backend, dynamic=False)
ret = model(x, y)
print(ret)
```

References:

1.`get_compiler`、`_NpuFxCompiler`and`_CompiledFxGraph`Torc Air Open Source:https://gitcode.com/Ascend/torchair/blob/master/python/torchair/npu_fx_compiler.py

2. For custom `torch.compile` backends, see the PyTorch documentation: <https://docs.pytorch.ac.cn/docs/stable/torch.compiler_custom_backends.html>

### 3.2   compilation cache

`_CompiledFxGraph`Provided`dump_artifacts`and`load_artifacts`The method together achieves the cache disk function for the compilation product: used when the model is first compiled`dump_artifacts`The method is to get the compiled products from the memory and write them to the disk path specified. Check if there is a falling disk file for the specified path of the disk when the model is compiled twice, and read into memory`load_artifacts`The method is loaded to directly generate the resulting optimized map.

Examples are as follows, the first implementation of the cache of the translation product to diskette, and the second execution of the direct loading of the disk of the translation product saves time for editing:

```python
import os
import pickle
import torch
import torch_npu
import torchair
from torch._functorch.aot_autograd import aot_module_simplified
from torchair.configs.compiler_config import CompilerConfig

class MM(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x + y
        return x

def custom_compiler(gm: torch.fx.GraphModule, example_inputs):
    cache_file = "./compiled_model.pkl"
    # Try loading from cache
    if os.path.exists(cache_file):
        print("Cache found, loading...")
        with open(cache_file, 'rb') as f:
            artifacts = pickle.load(f)
        # Recreate translation using load_articleacts
        from torchair.npu_fx_compiler import _CompiledFxGraph
        compiled_graph = _CompiledFxGraph.load_artifacts(artifacts)
        print("Loaded successfully from cache")
        return compiled_graph
    
    # Cache missed, compile
    print("Cache miss. Compiling...")
    compiler_config = CompilerConfig()
    compiler_config.mode = "reduce-overhead"  # The mode to support codegen must be set
    compiler = torchair.get_compiler(compiler_config)
    
    # Call compiler for _CompiledFxGraph instance
    compiled_graph = compiler(gm, example_inputs)
    print(type(compiled_graph))
    # Save to Cache
    print("Saving compiled products...")
    artifacts = compiled_graph.dump_artifacts()
    with open(cache_file, 'wb') as f:
        pickle.dump(artifacts, f)
    print(f"The compiler has been saved {cache_file}")
    return compiled_graph

def custom_backend(gm: torch.fx.GraphModule, example_inputs):
    return aot_module_simplified(gm, example_inputs, fw_compiler=custom_compiler)

def main():
    torch.npu.set_device(0)
    # Prepare data
    x = torch.ones([2, 2], dtype=torch.int32).npu()
    y = torch.ones([2, 2], dtype=torch.int32).npu()
    # Compile and implement
    model = torch.compile(MM().npu(), backend=custom_backend, dynamic=False, fullgraph=True)
    ret = model(x, y)
    print(f"Results: {ret}\n")

if __name__ == "__main__":
    main()
```

### 4 Third Party Frame Integration npugraph_ex Example - XPU_GRAPH

#### 4.1 XPU_GRAPH Overview

XPU_GRAPH is a custom drawing compiler that supports a wide range of devices and is based on the PyTorch FX and Aten IR, and is supported through the integration of npugraph_ex Ascend Equipment having the following characteristics:

- **Universal map optimization:** Public sub-expression elimination (CSE), dead code elimination (DCE), operator folding, constant folding and more radical constant transmission.
- **Vendor customised operator conversion**: Converts operator, which is less efficient (which usually triggers a large number of memory access), to customize integration operator.
- **Structured model matching**: XPU_GRAPH makes abstraction of common structural models, supports users in achieving corresponding target structures and converts the specified mode to a user-defined format.
- **Backend compiler integration**: XPU_GRAPH is designed to be compatible with other FX compilers such as Inductor, GE, using the "FX Chart Input - FX Figure Output " design.
- **inference and training scene** are also supported.

#### 4.2PU_GRAPH Integrated npugraph_ex

XPU_GRAPH is on`backends/__init__.py`It's defined.`vendor_compile`This method provides a uniform entry point for custom drawing compilers:

```python
def vendor_compiler(
    gm: torch.fx.GraphModule,
    fake_inputs: list,
    target: Target,
    *,
    is_inference: bool = False,
    is_backward: bool = False,
    **config_dict: Dict[str, Any],
) -> Callable:
    try:
        target_mod = importlib.import_module(f".{target.value}", __package__)
    except Exception:
        logger.warning(f"{target.value}_compiler not found, return gm")
        return gm

    compile_fn = getattr(target_mod, f"{target.value}_compile")
    logger.info(f"{target.value}_compile start...")
    xpu_compiled = compile_fn(gm, fake_inputs, is_inference=is_inference, is_backward=is_backward, **config_dict)
    logger.info(f"{target.value}_compile complete")
    return xpu_compiled
```

`compile_fn`is a different map compiler function, named`***_compile`, return to the optimally compiled image executable, which also facilitates access to the upper level`torch.compile`. Npugraph_ex corresponds to the compiler function`npu_compile`, defined in`backends/npu.py`Medium:

```python
def npu_compile(
    module: torch.nn.Module,
    inputs,
    *,
    is_inference: bool = False,
    is_backward: bool = False,
    **config_dict: Dict,
) -> torch.nn.Module:
    compiler = config_dict.get("compiler", "ge")
    if compiler == "ge":
        assert is_inference, "Currently, we use ge only for inference."
        return ge_compiler(module, inputs, **config_dict)
    elif compiler == "device_graph":
        assert is_inference, "Device graph capture/replay is intended for inference-style execution."
        return device_graph.device_graph_compiler(module, inputs, target="npu", **config_dict)
    else:
        return inductor_compiler(module, inputs, is_inference=is_inference, is_backward=is_backward, **config_dict)
```

Enabling `npugraph_ex` invokes `ge_compiler`, which is also defined in `npu.py`:

```python
def ge_compiler(module: torch.nn.Module, example_inputs, **config_dict: Dict) -> torch.nn.Module:
    import torch.fx as fx
    import torch_npu

    torch.npu.set_compile_mode(jit_compile=False)

    import torchair as tng
    import torchair.ge_concrete_graph.ge_converter.experimental.patch_for_hcom_allreduce
    from torchair.configs.compiler_config import CompilerConfig

    config = CompilerConfig()
    recursive_set_obj(config_dict, config)
    if (
        mode := config_dict.get(
            "mode",
            (
                "max-autotune" if "compiler" in config_dict else "reduce-overhead"
            ),  # NOTE(liuyuan): If user specify the compiler, then we should consider it as GE instead of AclGraph.
        )
    ) == "reduce-overhead":
        config.mode = mode
        from torch import SymInt

        for ele in example_inputs:
            if isinstance(ele, SymInt):
                raise TypeError("ACL Graph does not support dynamic shape!!")

        if mempool := config_dict.get("use_custom_pool", None):
            config.aclgraph_config.use_custom_pool = mempool

    npu_backend = tng.get_compiler(compiler_config=config)

    from torchair._utils import get_npu_default_decompositions

    module = make_fx(
        module,
        decomposition_table=get_npu_default_decompositions(),
        tracing_mode="fake",
        record_module_stack=True,
    )(*example_inputs)

    compiled_module = npu_backend(module, example_inputs)

    if not has_triton_kernel(module):
        compiled_module = NpuSerializableArtifact(compiled_module)

    return compiled_module
```

The code also contains the general.`config.mode`Set As`reduce-overhead`Through Torch Air.`get_compiler`Interface to get a NPU map compiler`npu_backend`, and will model (`torch.nn.Module`) conversion process FX by`npu_backend`Optimize the compilation of npugraph_ex to an executable graphic object`compiled_module`.

When the graph contains no Triton operators, the backend supports artifact caching. It wraps the executable graph in NpuSerializableArtifact, a subclass of SerializableArtifact, the base class for serializing compiler artifacts:

```python

class SerializableArtifact(ABC):
    def __init__(self, artifact):
        if isinstance(artifact, SerializableArtifact):
            return
        super().__init__()
        assert callable(artifact), f"artifact must be callable, but got {type(artifact)}"
        self._artifact = artifact
        if getattr(artifact, "_boxed_call", False):
            self._boxed_call = True

    def __call__(self, *args, **kwargs):
        return self._artifact(*args, **kwargs)

    # NOTE(liuyuan): allow implicit no-conversion between subclasses of Serializable.
    def __new__(cls, artifact):
        if isinstance(artifact, SerializableArtifact):
            return artifact
        else:
            return super().__new__(cls)

    @property
    def artifact(self):
        return self._artifact

    def __reduce__(self):
        return self.rebuild_from_bytes, (self.convert_to_bytes(),)

    @abstractmethod
    def convert_to_bytes(self) -> bytes:
        # TODO(liuyuan): For performance, try to make it as a zero copy byte strings.
        """
        Convert artifact to bytes. The return value should be artifact_bytes,
        which can rebuild the artifact via rebuild_from_bytes.
        """
        ...

    @staticmethod
    @abstractmethod
    def rebuild_from_bytes(byte_s: bytes):
        """
        Rebuild artifact from bytes. The input is the artifact_bytes from convert_to_bytes.
        """
        ...
```

You can see by definition`__call__`Method succession`SerializableArtifact`The example can be directly used as a callable object to execute the resulting optimized map, and is therefore in progress.`ge_compiler`While Triton operator returns different types of objects depending on whether they exist, the function of the call object is consistent and no additional differentiation is required. Subcategory by realization`convert_to_bytes`and`rebuild_from_bytes`Complete the cache and load function of the compiler,`NpuSerializableArtifact`This is achieved as follows:

```python
class NpuSerializableArtifact(SerializableArtifact):
    def __init__(self, artifact):
        assert hasattr(artifact, "dump_artifacts")
        super().__init__(artifact)

    def convert_to_bytes(self):
        # NOTE(liuyuan): Since tng_backend does not save any tenosr, would it be necessary?
        with temp_disable_tracing_envs():
            return pickle.dumps(self._artifact.dump_artifacts())

    @staticmethod
    def rebuild_from_bytes(bytes):
        from torchair.npu_fx_compiler import _CompiledFxGraph

        # NOTE(liuyuan): Since tng_backend does not save any tenosr, would it be necessary?
        with temp_disable_tracing_envs():
            return __class__(_CompiledFxGraph.load_artifacts(pickle.loads(bytes)))
```

** As presented in 3.2**`dump_artifact`and`load_artifacts`The simple way to achieve the abstract method of buffering and loading allows XPU_GRAPH to optimize the compilation of models inference on NPU devices and to accelerate cold start time through the cache function.

**Links to reference:**

XPU_GRAPH warehouse link:https://github.com/XPU-Forces/xpu_graph/

npugraph_ex access to PR links:https://github.com/XPU-Forces/xpu_graph/pull/442

### 5.Summary

The successful integration of XPU_GRAPH is an excellent example of the excellent model inference acceleration, which has been furthered with the help of open sources of torch_npu and TorchAir, and which supports access to third-party ecology. Npugraph_ex also continuously improves functionality, optimizes performance and makes access and access less difficult, and developers can look into the latest technological developments associated with TorchAir ' s open warehouse.

TorchAir:https://gitcode.com/Ascend/torchair
The compilation of inference is optimized and cold start time can also be accelerated by the cache function.


