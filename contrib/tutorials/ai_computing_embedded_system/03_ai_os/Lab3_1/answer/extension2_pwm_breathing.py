# -*- coding: utf-8 -*-
"""
Extension Lab 2: Software PWM Simulated Breathing LED

Reference Implementation: Simulate a PWM signal by rapidly toggling GPIO high/low
levels to produce a smooth fade-in/fade-out breathing LED effect.

Usage: python answer/extension2_pwm_breathing.py
Output File: output/extension2_pwm_breathing_output.txt
"""
import os
import time
from enum import Enum
from dataclasses import dataclass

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
        for pin in [17, 18, 22, 23, 24, 25]:
            self._pins[pin] = 0
        print("[GPIO] Simulation mode enabled")

    def write(self, pin, value):
        self._pins[pin] = value
        self._events.append(GPIOEvent(pin, value, time.time(), f"Write GPIO{pin}"))
        return True


# ---- Extension Lab 2 Core Implementation ----

def software_pwm(gpio: GPIOController, pin: int, duty_cycle: float,
                 duration: float, freq: float = 100):
    """
    Software PWM: simulate a PWM signal by rapidly toggling GPIO high/low levels.

    Args:
        gpio: GPIOController instance
        pin: GPIO pin number
        duty_cycle: Duty cycle (0.0 ~ 1.0)
        duration: Duration (seconds)
        freq: PWM frequency (Hz), default 100 Hz
    """
    period = 1.0 / freq
    high_time = period * duty_cycle
    low_time = period - high_time
    cycles = int(duration * freq)

    for _ in range(cycles):
        if high_time > 0:
            gpio.write(pin, 1)
            time.sleep(high_time)
        if low_time > 0:
            gpio.write(pin, 0)
            time.sleep(low_time)


def breathing_led(gpio: GPIOController, pin: int,
                  cycles: int = 3, steps: int = 20):
    """
    Breathing LED effect: duty cycle ramps smoothly from 0 to 1 and back to 0.

    Args:
        gpio: GPIOController instance
        pin: GPIO pin number
        cycles: Number of breathing cycles
        steps: Steps per half-cycle (more steps yield smoother transitions)
    """
    for cycle in range(cycles):
        print(f"\n  [Breathing Cycle {cycle + 1}/{cycles}]")
        # Fade in: duty cycle from 1/steps to 1.0
        for i in range(1, steps + 1):
            duty = i / steps
            software_pwm(gpio, pin, duty, duration=0.05, freq=200)
            bar = "█" * i + "░" * (steps - i)
            print(f"    Fade in  [{bar}] duty={duty:.2f}")

        # Fade out: duty cycle from 1.0 to 1/steps
        for i in range(steps, 0, -1):
            duty = i / steps
            software_pwm(gpio, pin, duty, duration=0.05, freq=200)
            bar = "█" * i + "░" * (steps - i)
            print(f"    Fade out [{bar}] duty={duty:.2f}")


# ---- Tests ----

def main():
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "extension2_pwm_breathing_output.txt")

    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()

    with redirect_stdout(buf):
        print("=" * 60)
        print("Extension Lab 2: Software PWM Simulated Breathing LED")
        print("=" * 60)

        gpio = GPIOController(mode=GPIOMode.SIMULATION)

        print("\n[Demo] Breathing LED effect (3 cycles, 10 steps per cycle)")
        breathing_led(gpio, pin=18, cycles=3, steps=10)

        # Count GPIO operations
        print(f"\n[Stats] Total GPIO operations: {len(gpio._events)}")
        print(f"[Stats] HIGH writes: {sum(1 for e in gpio._events if e.value == 1)}")
        print(f"[Stats] LOW writes: {sum(1 for e in gpio._events if e.value == 0)}")
        print("=" * 60)
        print("[OK] Breathing LED demo completed")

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
