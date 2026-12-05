# -*- coding: utf-8 -*-
"""Single-file PyTorch DIN Ascend NPU multi-process core-control inference example.

The model architecture, fixed demonstration weights, and input data are all built in;
no checkpoint, model definition, or input files are read externally.
The runtime environment must have CANN, PyTorch, torch_npu, TorchAir, and NumPy pre-installed.

Architecture Overview:
- Multi-process (rather than multi-threaded) parallelism: each worker process owns an independent NPU context and default stream.
- The torchair compiled graph (torch.compile + npu backend) is compiled inside the worker process
  and bound to that process's default stream, avoiding cross-stream execution issues.
- Core control configures the GE compiler `ge.aicoreNum` option (format "AICore|VectorCore") via
  `torchair` `CompilerConfig.ge_config.aicore_num`, which applies to whole-graph compilation.
- Uses the `spawn` start method to ensure child processes do not inherit the parent process's NPU runtime state.
- Supports `autofuse` operator fusion: enables reduce/concat fusion via the `AUTOFUSE_FLAGS` environment variable.
- Supports 1000-request benchmarking: processes a specified number of requests after warmup and collects latency statistics.
"""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    import torch
    import torch_npu
    import torchair
    from torchair.configs.compiler_config import CompilerConfig
except ImportError as exc:
    raise RuntimeError(
        "Please run in an Ascend environment with CANN, PyTorch, torch_npu, and TorchAir installed."
    ) from exc


# -------------------- Tunable Runtime Parameters --------------------
DEVICE_ID = 0
NUM_INSTANCES = 4
BATCH_SIZE = 4
WARMUP_STEPS = 3
# Core-control parameter: GE compiler ge.aicoreNum option, formatted as "AICore|VectorCore".
# Configured via torchair CompilerConfig.ge_config.aicore_num, applying to whole-graph compilation.
AICORE_NUM = "7|14"
# Benchmark request count: total requests processed after warmup (partitioned by batch).
NUM_BENCHMARK_REQUESTS = 1000
# autofuse configuration: enable automatic operator fusion for reduce and concat.
# This environment variable must be set before NPU/torchair initialization so the GE compiler reads it.
AUTOFUSE_FLAGS = "--enable_autofuse=true;--autofuse_enable_pass=reduce,concat"
OUTPUT_DIR = Path("./embedded_pytorch_din_outputs")

# -------------------- Built-in DIN Specification --------------------
DIN_SPEC = {
    "n_users": 8,
    "n_items": 32,
    "n_cates": 12,
    "seq_max_len": 8,
    "embed_dim": 16,
    "attention_dims": [64, 32],
    "prediction_dims": [64, 32],
}

class EmbeddedDIN(torch.nn.Module):
    """Compact DIN inference model with no dependency on torch-rechub."""

    def __init__(self, spec: dict):
        super().__init__()
        dim = int(spec["embed_dim"])
        self.user_embedding = torch.nn.Embedding(int(spec["n_users"]) + 1, dim)
        self.item_embedding = torch.nn.Embedding(
            int(spec["n_items"]) + 1, dim, padding_idx=0
        )
        self.cate_embedding = torch.nn.Embedding(
            int(spec["n_cates"]) + 1, dim, padding_idx=0
        )
        self.attention = self._mlp(dim * 8, spec["attention_dims"], 1)
        self.predictor = self._mlp(dim * 5, spec["prediction_dims"], 1)

    @staticmethod
    def _mlp(input_dim: int, hidden_dims: List[int], output_dim: int):
        layers: List[torch.nn.Module] = []
        current = input_dim
        for width in hidden_dims:
            layers.extend((torch.nn.Linear(current, int(width)), torch.nn.ReLU()))
            current = int(width)
        layers.append(torch.nn.Linear(current, output_dim))
        return torch.nn.Sequential(*layers)

    def forward(self, user_id, target_item, target_cate, history_item, history_cate):
        user = self.user_embedding(user_id)
        target = torch.cat(
            (self.item_embedding(target_item), self.cate_embedding(target_cate)), dim=-1
        )
        history = torch.cat(
            (self.item_embedding(history_item), self.cate_embedding(history_cate)), dim=-1
        )
        query = target.unsqueeze(1).expand_as(history)
        attention_features = torch.cat(
            (query, history, query - history, query * history), dim=-1
        )
        attention_logits = self.attention(attention_features).squeeze(-1)
        mask = history_item.ne(0)
        attention_logits = attention_logits.masked_fill(~mask, -1.0e9)
        attention_scores = torch.softmax(attention_logits, dim=1)
        interest = torch.sum(history * attention_scores.unsqueeze(-1), dim=1)
        prediction_features = torch.cat((user, target, interest), dim=-1)
        return torch.sigmoid(self.predictor(prediction_features)).squeeze(-1)


def install_embedded_demo_weights(model: torch.nn.Module) -> None:
    """Populate demonstration weights using a fixed in-script formula; neither reads checkpoints nor performs training."""
    with torch.no_grad():
        for parameter_index, parameter in enumerate(model.parameters()):
            position = torch.arange(parameter.numel(), dtype=torch.float32)
            values = 0.035 * torch.sin(position * 0.017 + parameter_index * 0.31)
            parameter.copy_(values.reshape(parameter.shape))
        model.item_embedding.weight[0].zero_()
        model.cate_embedding.weight[0].zero_()


@dataclass
class Batch:
    batch_id: int
    valid_size: int
    arrays: Tuple[np.ndarray, ...]


def generate_single_random_batch(
    batch_size: int, spec: dict, seed: int = 42
) -> Batch:
    """Generate a single random input batch for warmup and benchmarking.

    Uses random values (rather than zeros) to avoid compiler/hardware special-case optimizations for all-zero inputs.
    The same batch is used for both warmup and all inference requests to ensure completely consistent
    input data and shapes, eliminating latency variance caused by input changes.

    Args:
        batch_size: Number of samples per batch
        spec: DIN specification (determines ID ranges and sequence length)
        seed: Random seed for reproducibility

    Returns:
        A single Batch containing randomly generated input arrays
    """
    rng = np.random.default_rng(seed)
    n_users = int(spec["n_users"])
    n_items = int(spec["n_items"])
    n_cates = int(spec["n_cates"])
    seq_max_len = int(spec["seq_max_len"])

    # user_id: [1, n_users]
    user_ids = rng.integers(1, n_users + 1, size=batch_size, dtype=np.int64)
    # target_item: [1, n_items]
    target_items = rng.integers(1, n_items + 1, size=batch_size, dtype=np.int64)
    # target_cate: [1, n_cates]
    target_cates = rng.integers(1, n_cates + 1, size=batch_size, dtype=np.int64)
    # history_item/history_cate: [0, n_items]/[0, n_cates], where 0 denotes padding
    history_items = rng.integers(0, n_items + 1, size=(batch_size, seq_max_len), dtype=np.int64)
    history_cates = rng.integers(0, n_cates + 1, size=(batch_size, seq_max_len), dtype=np.int64)
    arrays = (user_ids, target_items, target_cates, history_items, history_cates)
    return Batch(batch_id=0, valid_size=batch_size, arrays=arrays)


def replicate_batch(template: Batch, num_copies: int) -> List[Batch]:
    """Replicate a single batch multiple times for benchmarking.

    All copies share the same input arrays (referencing identical underlying data),
    ensuring warmup and all inference requests use the exact same input.

    Args:
        template: Template batch
        num_copies: Number of copies

    Returns:
        List of batches whose `arrays` all point to the same data
    """
    return [
        Batch(batch_id=i, valid_size=template.valid_size, arrays=template.arrays)
        for i in range(num_copies)
    ]


# -------------------- In-Process Global Cache --------------------
# Each worker process initializes once on its first task and reuses the compiled graph for subsequent tasks.
_WORKER_STATE: Dict[str, object] = {}
# Cross-process compilation lock: serializes TBE operator compilation to avoid concurrent compilation subprocess conflicts.
_COMPILE_LOCK: mp.Lock = None


def _get_worker_graph():
    """Lazily initialize and cache the compiled graph and device configuration for the current process.

    Uses _COMPILE_LOCK to serialize torch.compile calls:
    TBE (Tensor Boost Engine) launches internal subprocesses when compiling operators;
    concurrent compilation across multiple worker processes causes TBE subprocess management conflicts,
    raising "TBE Subprocess[task_distribute] raise error, main process disappeared".
    """
    if "graph" in _WORKER_STATE:
        return _WORKER_STATE["graph"]

    # Set autofuse environment variable: must be configured before NPU context and torchair initialization;
    # the GE compiler reads this variable during first compilation to enable operator fusion passes.
    os.environ["AUTOFUSE_FLAGS"] = AUTOFUSE_FLAGS

    device = f"npu:{DEVICE_ID}"
    torch.npu.set_device(device)
    torch.set_grad_enabled(False)

    compiler_config = CompilerConfig()
    # Graph-level core control: restricts available cores for all operators in the whole graph via GE compiler ge.aicoreNum.
    # Format "AICore|VectorCore"; applies to the torchair compiled graph (whole graph),
    # rather than the single-operator-level torch.npu.set_device_limit API.
    compiler_config.ge_config.aicore_num = AICORE_NUM
    # Do not use "reduce-overhead" (NPU graph capture) mode:
    # that mode enables graph capture/replay, which conflicts with the synchronization semantics of multi-process device sharing.
    # Default mode provides graph optimizations such as operator fusion and constant folding without graph replay.
    backend = torchair.get_npu_backend(compiler_config=compiler_config)

    model = EmbeddedDIN(DIN_SPEC)
    install_embedded_demo_weights(model)
    model.eval().to(device)

    # Serialize compilation: only one worker process executes torch.compile at a time
    # to avoid concurrent conflicts among TBE compilation subprocesses.
    if _COMPILE_LOCK is not None:
        _COMPILE_LOCK.acquire()
    try:
        graph = torch.compile(model, backend=backend, dynamic=False, fullgraph=True)
    finally:
        if _COMPILE_LOCK is not None:
            _COMPILE_LOCK.release()

    _WORKER_STATE["graph"] = graph
    _WORKER_STATE["device"] = device
    return graph


def _worker_init(compile_lock: mp.Lock, warmup_arrays: Tuple[np.ndarray, ...]) -> None:
    """Pool initializer: eagerly trigger NPU context and compiled graph initialization.

    Completes device setup, core-control configuration, and graph compilation at process startup
    so the first task does not incur compilation overhead.
    Also executes one dummy inference to bind the compiled graph to this process's default stream.
    Compilation is serialized via compile_lock to prevent TBE subprocess concurrency conflicts.

    Warmup uses the exact same input data and shapes as formal inference, ensuring the compiled
    artifacts match subsequent inference (torchair compiled graphs are sensitive to input shapes).

    Args:
        compile_lock: Cross-process compilation lock
        warmup_arrays: Input arrays used for warmup (from the first benchmark batch)
    """
    global _COMPILE_LOCK
    _COMPILE_LOCK = compile_lock

    graph = _get_worker_graph()
    device = _WORKER_STATE["device"]
    # Use the same input data as formal inference to trigger compilation and bind the stream,
    # ensuring consistent shapes and avoiding shape mismatches between the compiled graph and subsequent inference.
    warmup_inputs = tuple(torch.from_numpy(arr).to(device) for arr in warmup_arrays)
    with torch.inference_mode():
        graph(*warmup_inputs)
    torch.npu.synchronize()


def _worker_run_batch(payload: Tuple[int, int, Tuple[np.ndarray, ...]]) -> Tuple[int, int, np.ndarray, float]:
    """Execute single-batch inference inside a worker process.

    Uses torch.npu.Event for NPU-side timing; elapsed_time() directly returns milliseconds,
    avoiding perf_counter (second-level) * 1000 conversion and more accurately reflecting device execution time.

    Args:
        payload: (batch_id, valid_size, arrays_tuple)

    Returns:
        (batch_id, valid_size, predictions_array, latency_ms)
    """
    batch_id, valid_size, arrays = payload
    graph = _get_worker_graph()
    device = _WORKER_STATE["device"]

    with torch.inference_mode():
        inputs = tuple(torch.from_numpy(arr).to(device) for arr in arrays)
        # NPU Event timing: elapsed_time() returns milliseconds directly
        start_event = torch.npu.Event(enable_timing=True)
        end_event = torch.npu.Event(enable_timing=True)
        start_event.record()
        prediction = graph(*inputs)
        end_event.record()
        torch.npu.synchronize()
        latency_ms = start_event.elapsed_time(end_event)
        values = prediction.detach().float().cpu().numpy().reshape(-1)
    return batch_id, valid_size, values, latency_ms


def _worker_warmup(warmup_arrays: Tuple[np.ndarray, ...]) -> int:
    """Warmup task: run one warmup batch inside the worker process.

    Uses the same input data as formal inference to ensure input data and shapes
    are completely consistent between warmup and subsequent inference.

    Args:
        warmup_arrays: Input arrays used for warmup (from the first benchmark batch)

    Returns:
        0 (placeholder return value)
    """
    graph = _get_worker_graph()
    device = _WORKER_STATE["device"]
    warmup_inputs = tuple(torch.from_numpy(arr).to(device) for arr in warmup_arrays)
    with torch.inference_mode():
        graph(*warmup_inputs)
        torch.npu.synchronize()
    return 0


def run_multiprocess_inference(
    batches: List[Batch],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run parallel inference across multiple processes using multiprocessing.Pool.

    Each process independently holds its own NPU context, compiled graph, and default stream without interference.
    The compilation phase is serialized via a Lock to prevent TBE subprocess concurrency conflicts.
    Warmup uses the same input data and shapes as formal inference to ensure consistent compiled artifacts.

    Args:
        batches: List of batches to run inference on

    Returns:
        (predictions, latencies_ms, wall_seconds)
        wall_seconds measures formal inference duration, excluding process startup, graph compilation, and warmup time.
    """
    # A spawned child process needs to re-import the main script via __main__.__file__ (or __main__.__spec__.name)
    # to resolve worker callback functions; validate the invocation mode here.
    main_module = sys.modules["__main__"]
    main_has_path = bool(getattr(main_module, "__file__", None))
    main_has_name = (
        getattr(getattr(main_module, "__spec__", None), "name", None) is not None
    )
    if not (main_has_path or main_has_name):
        raise RuntimeError(
            "spawn multiprocessing requires the main module to be a re-importable script file: "
            "run directly with `python NPU_DIN_Inference_MultiInstance_CoreControl.py` "
            "instead of executing via python -c / exec / pipe (python -)."
        )

    # Use the spawn start method: child processes do not inherit the parent's memory state,
    # re-initializing the Python interpreter and NPU runtime to ensure clean process isolation.
    ctx = mp.get_context("spawn")

    payloads = [(b.batch_id, b.valid_size, b.arrays) for b in batches]

    # Warmup data: use the input data from the first benchmark batch
    # to ensure completely consistent input data and shapes between warmup and formal inference.
    warmup_arrays = batches[0].arrays

    # Cross-process compilation lock: serialize torch.compile to prevent TBE compilation subprocess conflicts.
    compile_lock = ctx.Lock()

    pool = ctx.Pool(
        processes=NUM_INSTANCES,
        initializer=_worker_init,
        initargs=(compile_lock, warmup_arrays),
    )
    try:
        # Warmup: each process executes WARMUP_STEPS warmup batch inferences
        # using the same input data as formal inference to ensure consistent shapes and data distribution
        warmup_payloads = [warmup_arrays] * NUM_INSTANCES
        for step in range(WARMUP_STEPS):
            warmup_results = pool.map(_worker_warmup, warmup_payloads)
            print(f"warm-up {step + 1}/{WARMUP_STEPS} complete (procs={len(warmup_results)})")

        # Formal inference timing start: wall_seconds excludes process startup, graph compilation, and warmup time
        started = time.perf_counter()
        # Formal inference: distribute all batches across the process pool
        # chunksize=1 ensures even task distribution, preventing load imbalance on any single process
        results = pool.map(_worker_run_batch, payloads, chunksize=1)
    finally:
        # Explicit cleanup: synchronize all NPU operations before terminating the process pool
        # to avoid TBE subprocesses reporting "main process disappeared" after the parent exits.
        pool.close()
        pool.join()

    wall_seconds = time.perf_counter() - started
    results.sort(key=lambda item: item[0])
    predictions = np.concatenate(
        [values[:valid_size] for _, valid_size, values, _ in results]
    )
    latencies = np.asarray([latency for *_, latency in results], dtype=np.float64)
    return predictions, latencies, wall_seconds


def main() -> None:
    if not hasattr(torchair, "get_npu_backend"):
        raise RuntimeError("Current TorchAir does not provide torchair.get_npu_backend.")
    # Verify CompilerConfig.ge_config.aicore_num core-control parameter availability
    _check_config = CompilerConfig()
    if not hasattr(_check_config.ge_config, "aicore_num"):
        raise RuntimeError("Current TorchAir CompilerConfig.ge_config does not contain the aicore_num core-control parameter.")
    if torch.npu.device_count() <= DEVICE_ID:
        raise RuntimeError(f"NPU {DEVICE_ID} is not available.")

    # The parent process only prepares data and aggregates results without initializing an NPU context (to avoid conflicts with child processes).

    # -------------------- Generate a Single Random Input --------------------
    # First generate one random input batch; both warmup and the subsequent 1000 inference runs use this same input
    # to ensure completely consistent input data and shapes between warmup and formal inference.
    print("=" * 60)
    print(f"Generating single random input batch (batch_size={BATCH_SIZE}, seed=42)")
    print("=" * 60)
    single_batch = generate_single_random_batch(
        batch_size=BATCH_SIZE, spec=DIN_SPEC, seed=42
    )
    print(f"input shapes: user_id={single_batch.arrays[0].shape}, "
          f"history_item={single_batch.arrays[3].shape}")

    # Replicate the single batch NUM_BENCHMARK_REQUESTS times; all copies share the same input data
    benchmark_batches = replicate_batch(single_batch, NUM_BENCHMARK_REQUESTS)

    # -------------------- Warmup + 1000 Inference Runs --------------------
    print()
    print("=" * 60)
    print(f"Warmup + {NUM_BENCHMARK_REQUESTS} inference runs (identical input)")
    print("=" * 60)
    # Total duration (including process startup, graph compilation, and warmup) is recorded separately from wall_seconds
    total_started = time.perf_counter()
    predictions, latencies, wall_seconds = run_multiprocess_inference(
        benchmark_batches
    )
    total_wall_seconds = time.perf_counter() - total_started
    if not np.isfinite(predictions).all():
        raise RuntimeError("Inference output contains non-finite values.")

    num_batches = len(benchmark_batches)
    summary = {
        "framework": "PyTorch",
        "model": "embedded_demo_din",
        "device": f"npu:{DEVICE_ID}",
        "instances": NUM_INSTANCES,
        "parallelism": "multiprocessing",
        "batch_size": BATCH_SIZE,
        "num_benchmark_requests": NUM_BENCHMARK_REQUESTS,
        "num_batches": num_batches,
        "samples": int(len(predictions)),
        "wall_seconds": float(wall_seconds),
        "total_wall_seconds": float(total_wall_seconds),
        "throughput_samples_per_second": float(len(predictions) / wall_seconds),
        "throughput_batches_per_second": float(num_batches / wall_seconds),
        "batch_latency_mean_ms": float(latencies.mean()),
        "batch_latency_p50_ms": float(np.percentile(latencies, 50)),
        "batch_latency_p90_ms": float(np.percentile(latencies, 90)),
        "batch_latency_p95_ms": float(np.percentile(latencies, 95)),
        "batch_latency_p99_ms": float(np.percentile(latencies, 99)),
        "batch_latency_max_ms": float(latencies.max()),
        "batch_latency_min_ms": float(latencies.min()),
        "batch_latency_std_ms": float(latencies.std()),
        "ge_aicore_num": AICORE_NUM,
        "autofuse_flags": AUTOFUSE_FLAGS,
        "input_consistent": True,
        "input_seed": 42,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Save latency distribution
    with (OUTPUT_DIR / "din_benchmark_latencies.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(("batch_id", "latency_ms"))
        for idx, lat in enumerate(latencies):
            writer.writerow((idx, float(lat)))
    with (OUTPUT_DIR / "din_inference_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"first 10 predictions: {predictions[:10]}")
    print(f"latency (ms): mean={latencies.mean():.2f}, p50={np.percentile(latencies, 50):.2f}, "
          f"p95={np.percentile(latencies, 95):.2f}, p99={np.percentile(latencies, 99):.2f}, "
          f"max={latencies.max():.2f}")
    print(f"throughput: {len(predictions) / wall_seconds:.2f} samples/s, "
          f"{num_batches / wall_seconds:.2f} batches/s")
    print(f"output: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
