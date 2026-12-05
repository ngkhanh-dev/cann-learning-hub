# -*- coding: utf-8 -*-
"""
Extension Lab 5: GPIO Event Timeline Logging and Visualization

Reference implementation: records timestamps of all GPIO events and renders
a text-based event timeline diagram to illustrate the logic-level transition
history of each pin. This is a commonly used visualization technique in
embedded system debugging.

Usage: python answer/extension5_event_timeline.py
Output file: output/extension5_event_timeline_output.txt
"""
import os
import time
import random
from enum import Enum
from dataclasses import dataclass
from typing import List

import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ---- Reuse basic definitions from the lab ----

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

    def get_events(self) -> List[GPIOEvent]:
        return self._events


# ---- Core implementation of Extension Lab 5 ----

def draw_timeline(events: List[GPIOEvent], width: int = 60):
    """
    Draw a GPIO event timeline using text characters.

    Args:
        events: List of GPIO events.
        width: Timeline width (in characters).

    Returns:
        Timeline string.
    """
    if not events:
        return "(No events)"

    pins = sorted(set(e.pin for e in events))
    t_min = events[0].timestamp
    t_max = events[-1].timestamp
    t_range = t_max - t_min if t_max > t_min else 1.0

    lines = []
    header = "Time:  " + "0".ljust(width // 2) + "|" + "End".rjust(width - width // 2 - 1)
    lines.append(header)
    lines.append("       " + "-" * width)

    for pin in pins:
        pin_events = [e for e in events if e.pin == pin]
        if not pin_events:
            continue

        # Build timeline
        timeline = ["─"] * width
        current_value = 0

        for e in pin_events:
            pos = int((e.timestamp - t_min) / t_range * (width - 1))
            pos = max(0, min(width - 1, pos))
            if e.value == 1:
                timeline[pos] = "┃"
                # Fill with high-level symbol from here until the next transition
                current_value = 1
            else:
                timeline[pos] = "┃"
                current_value = 0
            # Fill sustained logic-level segment
            for k in range(pos + 1, width):
                timeline[k] = "━" if current_value == 1 else "─"

        # Rebuild accurately: fill segment by segment
        timeline = ["─"] * width
        pin_events_sorted = sorted(pin_events, key=lambda x: x.timestamp)
        state = 0
        last_pos = 0
        for e in pin_events_sorted:
            pos = int((e.timestamp - t_min) / t_range * (width - 1))
            pos = max(0, min(width - 1, pos))
            # Fill previous segment
            char = "━" if state == 1 else "─"
            for k in range(last_pos, pos):
                timeline[k] = char
            timeline[pos] = "┃"
            state = e.value
            last_pos = pos + 1
        # Fill final segment
        char = "━" if state == 1 else "─"
        for k in range(last_pos, width):
            timeline[k] = char

        lines.append(f"GPIO{pin:2d} |" + "".join(timeline) + "|")

    lines.append("       " + "-" * width)
    lines.append("Legend: ━ High level held  ─ Low level held  ┃ Level transition")
    return "\n".join(lines)


def event_statistics(events: List[GPIOEvent]):
    """Generate event statistics table."""
    pins = sorted(set(e.pin for e in events))
    lines = []
    lines.append(f"{'Pin':<10} {'Ops':<10} {'High Count':<12} {'Low Count':<12}")
    lines.append("-" * 50)
    for pin in pins:
        pin_events = [e for e in events if e.pin == pin]
        total = len(pin_events)
        high = sum(1 for e in pin_events if e.value == 1)
        low = sum(1 for e in pin_events if e.value == 0)
        lines.append(f"GPIO{pin:<5} {total:<12} {high:<14} {low:<14}")
    return "\n".join(lines)


# ---- Test ----

def main():
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "extension5_event_timeline_output.txt")

    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()

    with redirect_stdout(buf):
        print("=" * 60)
        print("Extension Lab 5: GPIO Event Timeline Logging and Visualization")
        print("=" * 60)

        gpio = GPIOController(mode=GPIOMode.SIMULATION)
        pins = [17, 18, 22, 23]

        # Execute a sequence of operations with random intervals
        print("\n[1] Executing GPIO operation sequence...")
        for _ in range(8):
            pin = random.choice(pins)
            value = random.choice([0, 1])
            gpio.write(pin, value)
            time.sleep(random.uniform(0.01, 0.1))

        # Retrieve all events
        events = gpio.get_events()
        print(f"   Recorded {len(events)} events")

        # Draw timeline
        print("\n[2] GPIO Event Timeline Visualization:")
        print()
        timeline = draw_timeline(events, width=60)
        print(timeline)

        # Statistics table
        print("\n[3] Event Statistics Table:")
        print()
        stats = event_statistics(events)
        print(stats)

        print("\n" + "=" * 60)
        print("[OK] Event timeline visualization complete")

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
