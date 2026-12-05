"""
Multi-Core CPU Parallel Program
Function: Compare the speedup of serial vs. parallel execution and demonstrate multi-process parallelism with multiprocessing
Target Platform: Orange Pi AIpro (Ascend 310B4)
Usage: python3 code/multiprocessing_demo.py

Includes two examples:
  A. Minimal multi-process example - launch multiple processes to print messages concurrently
  B. Serial vs. parallel comparison - compare execution time and speedup
"""

import multiprocessing
import os
import time

# ===== A. Minimal Multi-Process Example =====
print("=" * 60)
print("A. Minimal Multi-Process Example")
print("=" * 60)

num_cores = os.cpu_count()
print(f"Host CPU cores: {num_cores}")


def hello_worker(worker_id):
    return f"Worker {worker_id}: Hello! (from process)"


num = min(4, num_cores)
print(f"\nLaunching {num} processes:")
with multiprocessing.Pool(num) as pool:
    results = pool.map(hello_worker, range(num))

for r in results:
    print(f"  {r}")
print("All processes completed!")

# ===== B. Serial vs. Parallel Comparison =====
print()
print("=" * 60)
print("B. Serial vs. Parallel Comparison")
print("=" * 60)


def simple_sum(n):
    return sum(range(n))


N = 5_000_000
num = min(4, multiprocessing.cpu_count())

# Serial: 1 core runs num times
start = time.time()
results_serial = [simple_sum(N) for _ in range(num)]
t_serial = time.time() - start

# Parallel: num cores run 1 time each
start = time.time()
with multiprocessing.Pool(num) as pool:
    results_parallel = pool.map(simple_sum, [N] * num)
t_parallel = time.time() - start

print(f"Task: Compute 0+1+2+...+{N-1}, {num} times total")
print(f"Serial (1 core x {num} runs): {t_serial:.3f} s")
print(f"Parallel ({num} cores x 1 run each): {t_parallel:.3f} s")
print(f"Speedup: {t_serial / t_parallel:.1f}x")
print(f"Results match: {results_serial == results_parallel}")
