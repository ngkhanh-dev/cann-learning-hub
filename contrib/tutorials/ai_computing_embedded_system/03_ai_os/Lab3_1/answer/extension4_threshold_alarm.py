# -*- coding: utf-8 -*-
"""
Extension Lab 4: Controlling GPIO Output via Inference Result Thresholding

Reference Implementation: Execute AI inference and control a GPIO output
(alarm indicator LED) by comparing the mean inference output against a threshold,
simulating a typical edge AI deployment scenario where inference results drive peripherals.

Usage: python answer/extension4_threshold_alarm.py
Output File: output/extension4_threshold_alarm_output.txt
"""
import os
import time
import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import Optional

import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ---- Reuse base definitions from the lab ----

class GPIOMode(Enum):
    SIMULATION = "simulation"
    HARDWARE = "hardware"

@dataclass
class GPIOEvent:
    pin: int
    value: int
    timestamp: float
    description: str

class GPIOController:
    def __init__(self, mode=GPIOMode.SIMULATION):
        self.mode = mode
        self._pins = {}
        self._events = []
        for pin in [17, 18, 22, 23, 24, 25]:
            self._pins[pin] = 0
        print("[GPIO] Simulation mode enabled")

    def write(self, pin, value):
        self._pins[pin] = value
        self._events.append(GPIOEvent(pin, value, time.time(), f"Write GPIO{pin}"))
        return True


class CANNRuntime:
    """Simplified CANN Runtime (simulation mode)"""
    def __init__(self):
        self.mode = "simulation"
        self.stats = {'inference_calls': 0, 'total_time': 0}
        print("[CANN] Simulation mode enabled")

    def execute_inference(self, input_data: np.ndarray) -> np.ndarray:
        self.stats['inference_calls'] += 1
        start = time.time()
        # Simulated inference: matrix multiplication + ReLU
        data = input_data.reshape(1, -1) if input_data.ndim == 1 else input_data
        weight = np.random.randn(data.shape[-1], data.shape[-1]) * 0.1
        output = np.maximum(data @ weight, 0)
        time.sleep(0.05)
        elapsed = time.time() - start
        self.stats['total_time'] += elapsed
        return output.astype(np.float32)


# ---- Extension Lab 4 Core Implementation ----

def threshold_alarm_demo(gpio: GPIOController, runtime: CANNRuntime,
                         alarm_pin: int = 23, threshold: float = 0.0,
                         rounds: int = 5):
    """
    Control GPIO output based on inference result thresholding.

    Args:
        gpio: GPIOController instance
        runtime: CANNRuntime instance
        alarm_pin: Alarm indicator LED pin
        threshold: Decision threshold
        rounds: Number of inference rounds
    """
    alarm_count = 0

    for i in range(rounds):
        # 1. Generate input data and run inference
        input_data = np.random.randn(1, 256).astype(np.float32)
        result = runtime.execute_inference(input_data)

        # 2. Compute mean inference output as the decision metric
        mean_value = float(result.mean())

        # 3. Threshold comparison to control GPIO
        if mean_value > threshold:
            gpio.write(alarm_pin, 1)
            alarm_count += 1
            led_status = "ON  [ALARM]"
        else:
            gpio.write(alarm_pin, 0)
            led_status = "OFF [NORMAL]"

        # 4. Print round result
        bar = "█" * int(mean_value * 50 + 10) if mean_value > 0 else "░" * 10
        print(f"  Round {i+1}: mean={mean_value:+.4f} | {bar} | GPIO{alarm_pin} {led_status}")

    return alarm_count


# ---- Tests ----

def main():
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "extension4_threshold_alarm_output.txt")

    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()

    with redirect_stdout(buf):
        print("=" * 60)
        print("Extension Lab 4: Controlling GPIO Output via Inference Result Thresholding")
        print("=" * 60)

        gpio = GPIOController(mode=GPIOMode.SIMULATION)
        runtime = CANNRuntime()

        threshold = 0.0
        alarm_pin = 23
        print(f"\nConfig: Alarm pin=GPIO{alarm_pin}, Threshold={threshold}")
        print(f"Logic: Mean inference output > {threshold} -> Turn on alarm LED")
        print("\nStarting 5 rounds of inference...\n")

        alarm_count = threshold_alarm_demo(
            gpio, runtime, alarm_pin=alarm_pin,
            threshold=threshold, rounds=5
        )

        # Statistics
        print(f"\n[Stats] Total inference calls: {runtime.stats['inference_calls']}")
        print(f"[Stats] Total inference time: {runtime.stats['total_time']:.4f} s")
        print(f"[Stats] Alarm triggers: {alarm_count}/5")
        print(f"[Stats] GPIO operations: {len(gpio._events)}")
        print("=" * 60)
        print("[OK] Threshold alarm demo completed")

    output = buf.getvalue()
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(output)
    try:
        print(output)
    except UnicodeEncodeError:
        print(output.encode("utf-8", errors="replace").decode("utf-8", errors="replace"))
    print(f"\nOutput saved to: {output_file}")


if __name__ == "__main__":
    main()
