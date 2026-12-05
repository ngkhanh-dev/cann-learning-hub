# -*- coding: utf-8 -*-
"""
Extension Lab 1: GPIO Button Debouncing (Software Debouncing)

Reference Implementation: Software-debounced read function based on GPIOController.
On real hardware, pressing or releasing a mechanical button produces contact bounce
(typically 5~20 ms), causing the GPIO logic level to fluctuate rapidly over a short
interval. Software debouncing eliminates bounce by confirming a state transition
only after reading the same logic level consecutively multiple times.

Usage: python answer/extension1_debounce.py
Output File: output/extension1_debounce_output.txt
"""
import os
import sys
import time
import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import Callable, List

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ---- Reuse base GPIOController definitions from the lab ----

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
        self._callbacks = {}
        for pin in [17, 18, 22, 23, 24, 25]:
            self._pins[pin] = 0
        print("[GPIO] Simulation mode enabled")

    def write(self, pin, value):
        self._pins[pin] = value
        self._events.append(GPIOEvent(pin, value, time.time(), f"Write GPIO{pin}"))
        return True

    def read(self, pin):
        return self._pins.get(pin, 0)


# ---- Extension Lab 1 Core Implementation ----

def debounced_read(gpio: GPIOController, pin: int,
                   stable_count: int = 3, interval: float = 0.05) -> int:
    """
    Software-debounced GPIO read function.

    Args:
        gpio: GPIOController instance
        pin: GPIO pin number
        stable_count: Number of consecutive identical reads required to confirm state (default: 3)
        interval: Interval between reads in seconds (default: 0.05 s = 50 ms)

    Returns:
        Stabilized logic level (0 or 1)
    """
    last_value = gpio.read(pin)
    count = 1

    while count < stable_count:
        time.sleep(interval)
        current = gpio.read(pin)
        if current == last_value:
            count += 1
        else:
            last_value = current
            count = 1

    return last_value


# ---- Tests ----

def main():
    # Redirect output to file
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "extension1_debounce_output.txt")

    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()

    with redirect_stdout(buf):
        print("=" * 60)
        print("Extension Lab 1: GPIO Button Debouncing (Software Debouncing)")
        print("=" * 60)

        gpio = GPIOController(mode=GPIOMode.SIMULATION)

        # Test 1: Write high level; debounced read should return 1
        print("\n[Test 1] Debounced read after writing HIGH")
        gpio.write(18, 1)
        value = debounced_read(gpio, 18, stable_count=3, interval=0.01)
        print(f"  Written: 1, Debounced read: {value}, Result: {'PASS' if value == 1 else 'FAIL'}")

        # Test 2: Write low level; debounced read should return 0
        print("\n[Test 2] Debounced read after writing LOW")
        gpio.write(18, 0)
        value = debounced_read(gpio, 18, stable_count=3, interval=0.01)
        print(f"  Written: 0, Debounced read: {value}, Result: {'PASS' if value == 0 else 'FAIL'}")

        # Test 3: Multiple toggles
        print("\n[Test 3] Multiple level toggles")
        results = []
        for v in [1, 0, 1, 1, 0, 1, 0, 0]:
            gpio.write(18, v)
            read_v = debounced_read(gpio, 18, stable_count=2, interval=0.005)
            ok = "OK" if read_v == v else "FAIL"
            results.append((v, read_v, ok))
            print(f"  Write {v} -> Read {read_v} [{ok}]")

        all_pass = all(r[2] == "OK" for r in results)
        print(f"\nSummary: {'All passed' if all_pass else 'Failures detected'}")
        print("=" * 60)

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
