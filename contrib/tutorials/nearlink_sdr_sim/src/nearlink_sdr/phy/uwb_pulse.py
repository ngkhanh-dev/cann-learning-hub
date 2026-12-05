"""Ultra-wideband (UWB) pulse waveform and modulation (Standard 6.2.1.4).

Implements the Kaiser reference pulse waveform, chip carrier modulation, and normalized cross-correlation validation.
"""

from __future__ import annotations

__all__ = [
    "UWBPulseConfig",
    "chip_modulate",
    "kaiser_pulse",
    "normalized_cross_correlation",
    "validate_pulse",
]


import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def _i0(x: float) -> float:
    """Modified Bessel function of the first kind of order zero."""
    return float(np.i0(x))


@dataclass
class UWBPulseConfig:
    """UWB pulse configuration parameters.

    :ivar tp_ns: Bandwidth parameter Tp (ns)
    :ivar tw_ns: Normalized cross-correlation function parameter Tw (ns)
    :ivar beta: Kaiser waveform shape parameter
    :ivar max_prf_mhz: Maximum pulse repetition frequency (MHz)
    :ivar sample_rate_ghz: Sample rate (GHz)
    """
    tp_ns: float = 2.0
    tw_ns: float = 0.5
    beta: float = 10.0
    max_prf_mhz: float = 499.2
    sample_rate_ghz: float = 4.0

    @classmethod
    def bw_500mhz(cls) -> UWBPulseConfig:
        """Create a configuration with -10 dB bandwidth >= 500 MHz."""
        return cls(tp_ns=2.0, tw_ns=0.5)

    @classmethod
    def bw_1300mhz(cls) -> UWBPulseConfig:
        """Create a configuration with -10 dB bandwidth > 1300 MHz."""
        return cls(tp_ns=0.75, tw_ns=0.2)

    @property
    def pulse_duration_ns(self) -> float:
        """Pulse duration L = 3 * Tp (ns)."""
        return 3.0 * self.tp_ns

    @property
    def chip_duration_ns(self) -> float:
        """Chip duration Tc = 1 / max_prf (ns)."""
        return 1e3 / self.max_prf_mhz

    @property
    def samples_per_chip(self) -> int:
        """Number of samples per chip."""
        return round(self.chip_duration_ns * self.sample_rate_ghz)


def kaiser_pulse(
    cfg: UWBPulseConfig,
    num_samples: int | None = None,
) -> NDArray[np.float64]:
    """Generate Kaiser reference pulse waveform r(t).

    :param cfg: UWB pulse configuration
    :param num_samples: Number of samples; defaults to calculation from pulse duration and sample rate

    :returns: Normalized Kaiser pulse waveform samples
    """
    l_ns = cfg.pulse_duration_ns
    if num_samples is None:
        num_samples = math.ceil(l_ns * cfg.sample_rate_ghz) + 1

    t = np.linspace(-l_ns / 2, l_ns / 2, num_samples)
    i0_beta = _i0(cfg.beta)
    r = np.zeros_like(t)

    mask = np.abs(t) <= l_ns / 2
    arg = cfg.beta * np.sqrt(np.maximum(1.0 - (2.0 * t[mask] / l_ns) ** 2, 0.0))
    r[mask] = np.i0(arg) / (l_ns * i0_beta)

    return r


def chip_modulate(
    chips: NDArray[np.int8],
    cfg: UWBPulseConfig,
    fc_ghz: float,
) -> NDArray[np.float64]:
    """Chip carrier modulation.

    The modulated signal for each chip c(n) ∈ {-1, 0, +1} is:
        c(n) · r(t - n·Tc) · cos[2π·fc·(t - n·Tc)]

    :param chips: Chip sequence with values -1, 0, or +1
    :param cfg: UWB pulse configuration
    :param fc_ghz: Carrier center frequency (GHz)

    :returns: Modulated time-domain signal
    """
    pulse = kaiser_pulse(cfg)
    pulse_len = len(pulse)
    spc = cfg.samples_per_chip
    total_len = spc * len(chips) + pulse_len - 1

    signal = np.zeros(total_len, dtype=np.float64)
    dt_ns = 1.0 / cfg.sample_rate_ghz

    for n, c in enumerate(chips):
        if c == 0:
            continue
        start = n * spc
        t_offset_ns = n * cfg.chip_duration_ns
        t_local = np.arange(pulse_len) * dt_ns
        carrier = np.cos(2.0 * np.pi * fc_ghz * (t_local + start * dt_ns - t_offset_ns))
        signal[start:start + pulse_len] += float(c) * pulse * carrier

    return signal


def normalized_cross_correlation(
    r: NDArray[np.float64],
    p: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute the normalized cross-correlation function |φ(τ)|.

    :param r: Reference pulse waveform
    :param p: Transmitted pulse waveform

    :returns: Magnitude of the normalized cross-correlation function
    """
    e_r = np.sum(r ** 2)
    e_p = np.sum(p ** 2)
    if e_r == 0 or e_p == 0:
        return np.zeros(len(r) + len(p) - 1)

    corr = np.correlate(r, p, mode="full")
    norm = math.sqrt(e_r * e_p)
    return np.abs(corr / norm)


def validate_pulse(
    p: NDArray[np.float64],
    cfg: UWBPulseConfig,
    main_lobe_threshold: float = 0.92,
    side_lobe_threshold: float = 0.1,
) -> tuple[bool, float, float]:
    """Validate whether the transmitted pulse waveform meets standard requirements.

    :param p: Transmitted pulse waveform
    :param cfg: UWB pulse configuration
    :param main_lobe_threshold: Minimum main-lobe intensity threshold (default 0.92)
    :param side_lobe_threshold: Maximum side-lobe intensity threshold (default 0.1)

    :returns: (passed, min_main_lobe_intensity, max_side_lobe_intensity)
    """
    r = kaiser_pulse(cfg, num_samples=len(p))
    phi = normalized_cross_correlation(r, p)

    peak_idx = np.argmax(phi)
    peak_val = phi[peak_idx]

    # Main lobe: region around the peak with duration >= Tw
    tw_samples = math.ceil(cfg.tw_ns * cfg.sample_rate_ghz)
    half_tw = tw_samples // 2
    start = max(0, peak_idx - half_tw)
    end = min(len(phi), peak_idx + half_tw + 1)
    main_lobe_min = float(np.min(phi[start:end]))

    # Side lobes: defined by the standard as critical points (local extrema) where d|φ(τ)|/dτ = 0
    # First find the contiguous main-lobe region (monotonically decreasing from the peak to both sides until the first local minimum)
    left_boundary = peak_idx
    while left_boundary > 0 and phi[left_boundary - 1] <= phi[left_boundary]:
        left_boundary -= 1
    right_boundary = peak_idx
    while right_boundary < len(phi) - 1 and phi[right_boundary + 1] <= phi[right_boundary]:
        right_boundary += 1

    # Search for local maxima outside the main lobe
    side_lobe_max = 0.0
    for region in (phi[:left_boundary], phi[right_boundary + 1:]):
        if len(region) < 3:
            continue
        for i in range(1, len(region) - 1):
            if region[i] >= region[i - 1] and region[i] >= region[i + 1]:
                side_lobe_max = max(side_lobe_max, float(region[i]))
    # Boundary values are also included as candidates
    if left_boundary > 0:
        side_lobe_max = max(side_lobe_max, float(phi[0]))
    if right_boundary < len(phi) - 1:
        side_lobe_max = max(side_lobe_max, float(phi[-1]))

    main_ok = main_lobe_min >= main_lobe_threshold
    side_ok = side_lobe_max <= side_lobe_threshold
    _ = peak_val  # Avoid unused variable warning

    return (main_ok and side_ok, main_lobe_min, side_lobe_max)
