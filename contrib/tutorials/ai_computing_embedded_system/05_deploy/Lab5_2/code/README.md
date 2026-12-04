# Lab 5.2 Deployment on Orange Pi with Ascend 310B

This directory uses PyTorch and `torch_npu` to verify four vector operator examples on Orange Pi with Ascend 310B. The examples exercise the host-side functional validation workflow for Ascend C operators.

## Dependencies

- Python 3
- PyTorch
- `torch_npu` (Ascend NPU support)
- Ascend Toolkit environment (the script automatically runs `source set_env.sh`)

## Files

### `add_8core_orangepi.py` — Stage 1: Adding Two Vectors on 8 Cores

- Operation: `z = x + y`
- Input shape: `(8, 2048)`, with 16,384 elements
- Fill `x` with 1.2 and `y` with 2.3. Each output value should be 3.5.
- The 8 AI Cores run in parallel, processing 2,048 elements each.
- Run: `python3 add_8core_orangepi.py`

### `add_32core_orangepi.py` — Stage 2: Adding Two Vectors on 32 Cores

- Operation: `z = x + y`
- Input shape: `(32, 2048)`, with 65,536 elements
- Fill `x` with 2.2 and `y` with 2.3. Each output value should be 4.5.
- Compared with Stage 1, the core count increases from 8 to 32 and total elements from 16,384 to 65,536. Work per core stays constant.
- Run: `python3 add_32core_orangepi.py`

### `add3_orangepi.py` — Stage 3: Adding Three Vectors

- Operation: `z = x + y + w`
- Input shape: `(8, 2048)`, with 16,384 elements
- Fill `x` with 1.2, `y` with 2.3, and `w` with 3.4. Each output value should be 6.9.
- This stage adds a third input vector to Stage 1 and uses two Add instructions.
- Run: `python3 add3_orangepi.py`

### `mul_orangepi.py` — Stage 4: Multiplying Two Vectors

- Operation: `z = x * y`
- Input shape: `(8, 2048)`, with 16,384 elements
- Fill `x` with 1.2 and `y` with 2.3. Each output value should be 2.76.
- This stage replaces the Stage 1 Add instruction with Mul.
- Run: `python3 mul_orangepi.py`

### `run_orangepi.sh` — Lab Runner

Select one stage to run or use the default, `all`.

```bash
bash run_orangepi.sh        # Run all stages
bash run_orangepi.sh 1      # Stage 1: add on 8 cores
bash run_orangepi.sh 2      # Stage 2: add on 32 cores
bash run_orangepi.sh 3      # Stage 3: add three vectors
bash run_orangepi.sh 4      # Stage 4: multiply
```

## Workflow for Each Python Script

1. **Set input parameters**: core count, elements per core, and fill values.
2. **Initialize the NPU device** with `torch.device('npu:0')`.
3. **Create inputs on the host** with `torch.full`.
4. **Transfer inputs from host to device** with `.to(device)`.
5. **Execute the operator on the NPU**.
6. **Transfer results from device to host** with `.cpu()`.
7. **Compute the reference and validate correctness** with elementwise comparison using `torch.allclose`.

## Expected Result

When validation passes, each script prints a message with this meaning:

```
[Success] Numerical validation passed!
```
