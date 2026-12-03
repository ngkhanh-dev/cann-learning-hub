# Qwen3-1.7B SFT AutoFuse Quickstart

This example runs short AF OFF/ON training and profiling on two Ascend NPUs on a Linux aarch64 host and generates
`report.md`. The results serve as single-run quick directional evidence and are not equivalent to formal multi-run performance gains.

All commands below should be executed in this directory, and it is recommended to run them sequentially in the same Bash terminal:

```bash
cd autofuse/examples/af_sft_quickstart
```

## Prerequisites

- Linux aarch64.
- Python 3.12.
- Two distinct, idle Ascend NPUs.
- At least 30 GiB of free disk space.
- Full CANN installation, with Toolkit, AutoFuse, Runtime, HCCL, and OPP build dates no earlier than `20260715`.

Drivers, firmware, and CANN are pre-installed by the system administrator. This example only verifies them and does not install or modify system components.

## 1. Check the Environment

Set `CANN_ROOT` to the actual installation path on the target machine:

```bash
export CANN_ROOT=/usr/local/Ascend/ascend-toolkit/latest
bash check_env.sh --cann-root "$CANN_ROOT" --devices 0,1 --python python3.12
```

All items must display `[PASS]`. If `[FAIL]` appears, resolve the issue according to the output `action` and retry; stop if any check fails and do not proceed with installation or training.

## 2. Install Python Dependencies

```bash
python3.12 -m venv third_party/venv
source third_party/venv/bin/activate
source "$CANN_ROOT/set_env.sh"

python -m pip install --upgrade pip setuptools wheel
python -m pip install \
  torch==2.12.0 torch-npu==2.12.0rc1 triton==3.7.0 \
  torchdata==0.11.0 torchao==0.17.0 datasets==5.0.0 \
  pandas==2.2.3 numpy==1.26.4 scipy==1.13.1 \
  tokenizers==0.23.1 safetensors==0.7.0 fsspec==2026.4.0 \
  tyro==1.0.15 tensorboard==2.20.0 wandb==0.28.1 \
  einops==0.8.2 pillow==12.3.0 PyYAML==6.0.3 \
  modelscope==1.38.1 huggingface-hub==1.24.0 pyarrow==21.0.0
python -m pip install \
  decorator==5.1.1 psutil==6.0.0 loguru==0.7.3 matplotlib==3.11.1 \
  msguard==0.0.8 openpyxl==3.1.5 \
  opentelemetry-exporter-otlp-proto-grpc==1.33.1 \
  opentelemetry-exporter-otlp-proto-http==1.33.1 \
  tzdata==2026.3 plotly==6.9.0 argparse==1.4.0 pybind11==3.0.4 \
  attrs==24.2.0
```

There is no need to install `triton-ascend`. Do not run `pip check`, as the CUDA dependency metadata of upstream `torch` does not apply to this Ascend use case.

## 3. Install Source Projects

```bash
mkdir -p third_party/src third_party/wheels

git clone https://gitcode.com/GitHub_Trending/to/torchtitan.git third_party/src/torchtitan
git -C third_party/src/torchtitan checkout --detach ac13e536c84e7f6647b14fa9375c3c8a8a2b8578

git clone https://gitcode.com/cann/torchtitan-npu.git third_party/torchtitan-npu
git -C third_party/torchtitan-npu checkout --detach 5830760386d590722c4acf694383f4e5c4c0ada1

git clone https://gitcode.com/Ascend/torchair.git third_party/src/torchair
git -C third_party/src/torchair checkout --detach 3c9418c2804fbb93c2ca5f0c6b9055cbc873f7d1

python -m pip wheel --no-deps --wheel-dir third_party/wheels third_party/src/torchtitan
python -m pip wheel --no-deps --wheel-dir third_party/wheels third_party/torchtitan-npu
python -m pip wheel --no-deps --wheel-dir third_party/wheels \
  third_party/src/torchair/experimental/_inductor_npu_ext/python

shopt -s nullglob
torchtitan_wheels=(third_party/wheels/torchtitan-*.whl)
torchtitan_npu_wheels=(third_party/wheels/torchtitan_npu-*.whl)
inductor_wheels=(third_party/wheels/inductor_npu_ext-*.whl)
[[ ${#torchtitan_wheels[@]} -eq 1 ]] || { printf 'expected one torchtitan wheel\n' >&2; exit 1; }
[[ ${#torchtitan_npu_wheels[@]} -eq 1 ]] || { printf 'expected one torchtitan-npu wheel\n' >&2; exit 1; }
[[ ${#inductor_wheels[@]} -eq 1 ]] || { printf 'expected one inductor-npu-ext wheel\n' >&2; exit 1; }

python -m pip install --no-deps --force-reinstall \
  "${torchtitan_wheels[0]}" "${torchtitan_npu_wheels[0]}" "${inductor_wheels[0]}"
```

Standard wheel installation is used here rather than `pip install -e`.

## 4. Prepare the Model and Dataset

```bash
mkdir -p assets/hf assets/data/wordle

modelscope download --model Qwen/Qwen3-1.7B \
  --local_dir assets/hf/Qwen3-1.7B

export WORDLE_STAGING="$PWD/assets/.wordle-download"
rm -rf -- "$WORDLE_STAGING"
hf download willcb/V3-wordle data/train-00000-of-00001.parquet --repo-type dataset \
  --local-dir "$WORDLE_STAGING"
install -D -m 0644 \
  "$WORDLE_STAGING/data/train-00000-of-00001.parquet" \
  "$PWD/assets/data/wordle/train-00000-of-00001.parquet"
rm -rf -- "$WORDLE_STAGING"

export WORDLE_PARQUET="$PWD/assets/data/wordle/train-00000-of-00001.parquet"
cp ../af_sft_benchmark/assets.sha256 ./assets.sha256
sha256sum --check assets.sha256
```

All 11 files must display `OK`; otherwise, stop.

## 5. Verify Python and NPU

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
env -u LD_PRELOAD -u PYTHONHOME -u CONDA_PREFIX python - <<'PY'
import torch, torch_npu, torchtitan, torchtitan_npu, triton
import inductor_npu_ext

count = torch.npu.device_count()
print(count)
assert count == 2
PY
```

Expected output: `2`.

## 6. Run the Comparison

```bash
export TORCHTITAN_NPU_DIR="$PWD/third_party/torchtitan-npu"
export NGPU=2

bash run_compare.sh \
  --cann-root "$CANN_ROOT" \
  --model "$PWD/assets/hf/Qwen3-1.7B" \
  --data "$WORDLE_PARQUET" \
  --devices 0,1 \
  --output-dir "$PWD/results"
```

The script sequentially executes four runs: `10 steps` each for AF OFF/ON training, and `12 steps` each for AF OFF/ON profiling. The report uses the mean wall-clock time of training
`steps 6-10`. Training uses seed `42`, profiling uses seed `43`, and all four runs use independent caches.

## 7. View the Report

Each run creates a dedicated directory:

```text
results/<UTC timestamp>-<pid>-<attempt>/
├── af_off.log
├── af_on.log
├── profiling_off.log
├── profiling_on.log
├── profiling_off/
├── profiling_on/
└── report.md
```

Training status:

- `AF_ON_FASTER`: AF ON achieved a lower average elapsed time.
- `NO_GAIN`: AF ON was not faster.
- `RUN_FAILED`: Training failed or steady-state steps were invalid.

Profiling status:

- `COMPARABLE`: Profiling results from both sides are comparable.
- `UNAVAILABLE`: Profiling failed or results are missing.
- `INCOMPARABLE`: Results exist, but do not satisfy paired comparison requirements.

`COMPARABLE` requires both commands to succeed, CSV Steps 5-9 to be complete, `Device_id` to match, and all numeric values to be valid. Phase timings are in `us`:

- `Computing`: Computation time.
- `Communication(Not Overlapped)`: Communication time not overlapped by computation.
- `Overlapped`: Time where computation and communication overlap; cannot be naively summed with other phases.
- `Free`: Idle time.
- `Stage`: Total stage duration.

Training wall-clock time is the primary evidence for performance conclusions (lower is better; a positive gain indicates AF ON is faster). Profiling only explains phase-level changes
and cannot replace the training conclusion.

## Troubleshooting

### Mixed CANN Library Versions

If `torch_npu` reports `undefined symbol`, other CANN versions are usually mixed into `LD_LIBRARY_PATH`. Open a new terminal
without any other CANN loaded, set only the target `CANN_ROOT`, then activate the venv and source the target CANN. Do not source multiple CANN versions sequentially in the same terminal:

```bash
cd autofuse/examples/af_sft_quickstart
export CANN_ROOT=/usr/local/Ascend/ascend-toolkit/latest
source third_party/venv/bin/activate
source "$CANN_ROOT/set_env.sh"
```

### Hugging Face Unreachable

If the official site is unreachable, retry the Wordle dataset download via a mirror:

```bash
HF_ENDPOINT=https://hf-mirror.com hf download \
  willcb/V3-wordle data/train-00000-of-00001.parquet --repo-type dataset \
  --local-dir "$WORDLE_STAGING"
```

You must still run `sha256sum --check assets.sha256` after downloading from a mirror.

### Triton Warning

`torchtitan_npu` may warn that NPU usage requires `triton-ascend`. This Qwen3-1.7B SFT configuration does not use those optional operators; as long as the two-NPU
smoke check and training pass, you do not need to install this package.

### Asset Checksum Failure

A checksum failure indicates that the model or dataset differs from the verified assets. Do not skip verification; delete the failed files, re-download them, and run
`sha256sum --check assets.sha256` again.

## Cleanup and Re-run

Rebuild only the Python and source environment while keeping the model, dataset, and reports:

```bash
deactivate 2>/dev/null || true
rm -rf third_party/venv third_party/src third_party/torchtitan-npu third_party/wheels
```

Clean everything and re-run from scratch:

```bash
deactivate 2>/dev/null || true
rm -rf third_party assets results assets.sha256
```

Do not delete or modify the system CANN installation, drivers, or firmware.
