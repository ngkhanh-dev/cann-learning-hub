# -*- coding: utf-8 -*-
"""
Extension Lab 3: Multi-GPIO Pin Batch Operations and Status Display

Reference Implementation: Extend GPIOController to support batch-setting multiple pins,
and render a text-based LED status bar to simulate an 8-LED running-light (marquee) effect.

Usage: python answer/extension3_batch_led.py
Output File: output/extension3_batch_led_output.txt
"""
import os
import time
from enum import Enum
from dataclasses import dataclass
from typing import Dict, List

import sys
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
        for pin in [17, 18, 22, 23, 24, 25, 5, 6]:
            self._pins[pin] = 0
        print("[GPIO] Simulation mode enabled")

    def write(self, pin, value):
        self._pins[pin] = value
        self._events.append(GPIOEvent(pin, value, time.time(), f"Write GPIO{pin}"))
        return True

    def read(self, pin):
        return self._pins.get(pin, 0)


# ---- Extension Lab 3 Core Implementation ----

def batch_write(gpio: GPIOController, pin_values: Dict[int, int]):
    """
    Set the logic levels of multiple GPIO pins in a batch.

    Args:
        gpio: GPIOController instance
        pin_values: Dictionary {pin_number: logic_level}, e.g. {17: 1, 18: 0, 22: 1}
    """
    for pin, value in pin_values.items():
        gpio.write(pin, value)


def led_bar_display(gpio: GPIOController, pins: List[int]):
    """
    Render an LED status bar using text characters.

    Args:
        gpio: GPIOController instance
        pins: List of GPIO pins to display

    Returns:
        Status bar string, e.g. [█ ▄ █ ▄ █ ▄ █ ▄]
    """
    segments = []
    for pin in pins:
        value = gpio.read(pin)
        segments.append("█" if value == 1 else "▄")
    bar = "[" + " ".join(segments) + "]"
    return bar


def running_led_demo(gpio: GPIOController, pins: List[int],
                     rounds: int = 2, step_delay: float = 0.2):
    """
    Running-light (marquee) effect: light each LED sequentially while turning off others.

    Args:
        gpio: GPIOController instance
        pins: List of GPIO pins corresponding to the LEDs
        rounds: Number of loop rounds
        step_delay: Delay between steps in seconds
    """
    num = len(pins)
    for r in range(rounds):
        print(f"\n  === Running Light Round {r + 1} ===")
        for i in range(num):
            # Batch set: current LED ON, others OFF
            pin_values = {p: (1 if j == i else 0) for j, p in enumerate(pins)}
            batch_write(gpio, pin_values)
            bar = led_bar_display(gpio, pins)
            print(f"    Step {i + 1}: {bar}  (GPIO{pins[i]} ON)")
            time.sleep(step_delay)
    # Turn off all LEDs at the end
    batch_write(gpio, {p: 0 for p in pins})


# ---- Tests ----

def main():
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "extension3_batch_led_output.txt")

    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()

    with redirect_stdout(buf):
        print("=" * 60)
        print("Extension Lab 3: Multi-GPIO Pin Batch Operations and Status Display")
        print("=" * 60)

        gpio = GPIOController(mode=GPIOMode.SIMULATION)

        # Pins corresponding to the 8 LEDs
        led_pins = [17, 18, 22, 23, 24, 25, 5, 6]

        print(f"\nLED pin mapping: {led_pins}")
        print(f"LED count: {len(led_pins)}")

        # Test batch write
        print("\n[Test 1] Batch write")
        batch_write(gpio, {17: 1, 18: 1, 22: 0, 23: 1, 24: 0, 25: 0, 5: 1, 6: 0})
        bar = led_bar_display(gpio, led_pins)
        print(f"  Status bar: {bar}")

        # Running light demo
        print("\n[Test 2] 8-LED running-light effect (2 rounds)")
        running_led_demo(gpio, led_pins, rounds=2, step_delay=0.1)

        # Statistics
        print(f"\n[Stats] Total GPIO operations: {len(gpio._events)}")
        print("=" * 60)
        print("[OK] Batch operations and running-light demo completed")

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
