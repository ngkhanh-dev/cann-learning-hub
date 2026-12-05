"""Multitone signal generator -- TXS-10002-2025 Standard §6.2.1.3

Baseband multitone signal: S(t) = sum_{i=1}^{N} A_i * exp(j * (omega_i * t + phi_i))

The standard specifies N = 1, 2, 4, 8 with equal amplitudes, uniform spacing,
and symmetric frequency distribution. Measurement signal 2 (§6.2.4.2) uses
this module to generate multitone waveforms.
"""

from __future__ import annotations

__all__ = [
    "MultitoneConfig",
    "generate_multitone",
    "multitone_peak_to_avg_ratio",
]


from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# 6.2.4.2 Multitone signal parameter tables
# ---------------------------------------------------------------------------

# Initial phase sets (radians), indexed by N and set
# N=2: fixed phi=[0, 0]
# N=4: Set 1 / Set 2
# N=8: Set 1 / Set 2

MULTITONE_PHASE_SETS: dict[int, dict[int, list[float]]] = {
    2: {
        1: [0.0, 0.0],
    },
    4: {
        1: [1.81, 0.0, 0.0, 1.81],
        2: [4.47, 0.0, 0.0, 4.47],
    },
    8: {
        1: [5.40, 3.84, 0.91, 0.0, 0.0, 0.91, 3.84, 5.40],
        2: [0.88, 2.45, 5.37, 0.0, 0.0, 5.37, 2.45, 0.88],
    },
}

# SLE bandwidth (MHz) -> N -> adjacent-tone frequency spacing delta_f (MHz)
DELTA_F_TABLE: dict[int, dict[int, float]] = {
    1: {2: 0.5, 4: 0.25, 8: 0.125},
    2: {2: 1.0, 4: 0.5, 8: 0.25},
    4: {2: 2.0, 4: 1.0, 8: 0.5},
}


@dataclass
class MultitoneConfig:
    """Multitone signal configuration."""
    n_tones: int = 1              # Number of tones (1/2/4/8)
    sle_bandwidth_mhz: int = 1    # SLE bandwidth (1/2/4 MHz)
    phase_set: int = 1            # Phase set (1 or 2, valid when N>=4)
    amplitude: float = 1.0        # Uniform amplitude across tones
    sample_rate_hz: float = 8e6   # Sample rate (Hz)

    @property
    def delta_f_hz(self) -> float:
        """Adjacent-tone frequency spacing (Hz)."""
        if self.n_tones == 1:
            return 0.0
        return DELTA_F_TABLE[self.sle_bandwidth_mhz][self.n_tones] * 1e6

    @property
    def frequencies_hz(self) -> list[float]:
        """Baseband frequency list (Hz) for each tone, symmetrically distributed around DC."""
        if self.n_tones == 1:
            return [0.0]
        df = self.delta_f_hz
        n = self.n_tones
        # Symmetric distribution: -(N/2-0.5)*df, ..., -0.5*df, +0.5*df, ..., +(N/2-0.5)*df
        return [(-n / 2 + i + 0.5) * df for i in range(n)]

    @property
    def phases_rad(self) -> list[float]:
        """Initial phase (rad) for each tone."""
        if self.n_tones == 1:
            return [0.0]
        return MULTITONE_PHASE_SETS[self.n_tones][self.phase_set]


def generate_multitone(
    config: MultitoneConfig,
    duration_s: float,
) -> np.ndarray:
    """Generate a baseband multitone signal (complex samples).

    :param config: Multitone signal configuration.
    :param duration_s: Signal duration (seconds).

    :returns: Complex baseband sample sequence, shape=(num_samples,).
    """
    num_samples = int(config.sample_rate_hz * duration_s)
    t = np.arange(num_samples) / config.sample_rate_hz
    freqs = config.frequencies_hz
    phases = config.phases_rad
    signal = np.zeros(num_samples, dtype=np.complex128)
    for i in range(config.n_tones):
        signal += config.amplitude * np.exp(
            1j * (2 * np.pi * freqs[i] * t + phases[i])
        )
    return signal


def multitone_peak_to_avg_ratio(config: MultitoneConfig) -> float:
    """Compute the Peak-to-Average Power Ratio (PAPR, linear) of a multitone signal.

    For equal-amplitude multitones, the theoretical maximum PAPR = N (when all tones align in phase).
    """
    return float(config.n_tones)
