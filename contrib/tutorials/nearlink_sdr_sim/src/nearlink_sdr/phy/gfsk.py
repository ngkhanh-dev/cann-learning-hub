
__all__ = [
    "GFSK_BW_CONFIG",
    "GFSKDemodulator",
    "GFSKModulator",
]


import numpy as np

# TXS-10002-2025 §6.2.1.1 GFSK modulation
# BT = 0.5, modulation index h in [0.45, 0.55]

# Standard mapping between bandwidth and symbol period
GFSK_BW_CONFIG = {
    0.1:  {"symbol_period_us": 10,  "min_freq_dev_khz": 23.125},
    0.125: {"symbol_period_us": 8,  "min_freq_dev_khz": 46.25},
    0.25: {"symbol_period_us": 4,   "min_freq_dev_khz": 92.5},
    0.5:  {"symbol_period_us": 2,   "min_freq_dev_khz": 185},
    1.0:  {"symbol_period_us": 1,   "min_freq_dev_khz": 185},
    2.0:  {"symbol_period_us": 0.5, "min_freq_dev_khz": 370},
    4.0:  {"symbol_period_us": 0.25, "min_freq_dev_khz": 740},
}


def _gaussian_filter(bt: float, span: int, sps: int) -> np.ndarray:
    """Generate the impulse response of a Gaussian filter."""
    t = np.arange(-span * sps / 2, span * sps / 2 + 1) / sps
    alpha = np.sqrt(np.log(2) / 2) / bt
    h = np.sqrt(2 * np.pi) / alpha * np.exp(-2 * (np.pi * t / alpha) ** 2)
    h = h / np.sum(h)
    return h


class GFSKModulator:
    """TXS-10002-2025 §6.2.1.1 GFSK modulator.

    Bit 1 denotes positive frequency deviation; bit 0 denotes negative frequency deviation.
    """

    def __init__(self, sps: int = 8, mod_index: float = 0.5,
                 bt: float = 0.5, gauss_span: int = 3):
        if not 0.45 <= mod_index <= 0.55:
            raise ValueError(
                f"mod_index={mod_index} is outside standard range [0.45, 0.55] (§6.2.1.1)"
            )
        self.sps = sps
        self.mod_index = mod_index
        self.bt = bt
        self.gauss_span = gauss_span
        self._gauss_filter = _gaussian_filter(bt, gauss_span, sps)

    def modulate(self, bits: np.ndarray) -> np.ndarray:
        """GFSK modulation.

        :param bits: Input bit sequence, shape (N,), values 0/1

        :returns: Complex baseband IQ signal, shape (N*sps,)
        """
        # NRZ mapping: 0 -> -1, 1 -> +1
        nrz = 2.0 * bits.astype(float) - 1.0

        # Upsample using rectangular pulses (repeat) rather than impulses
        upsampled = np.repeat(nrz, self.sps)

        # Gaussian filtering to smooth the frequency trajectory
        filtered = np.convolve(upsampled, self._gauss_filter, mode='same')

        # Frequency integration to obtain instantaneous phase
        # Total phase change per symbol should equal h * pi
        freq_deviation = self.mod_index * np.pi / self.sps
        phase = np.cumsum(filtered) * freq_deviation

        # Generate complex baseband signal
        signal = np.exp(1j * phase)
        return signal


class GFSKDemodulator:
    """Non-coherent GFSK demodulator (frequency-discriminator based)."""

    def __init__(self, sps: int = 8):
        self.sps = sps

    def demodulate(self, signal: np.ndarray) -> np.ndarray:
        """GFSK demodulation.

        :param signal: Complex baseband IQ signal

        :returns: Demodulated bit sequence, values 0/1
        """
        # Frequency discrimination: phase difference between adjacent samples
        phase_diff = np.angle(signal[1:] * np.conj(signal[:-1]))

        # Accumulate frequency per symbol (including any trailing partial symbol)
        n_symbols = -(-len(phase_diff) // self.sps)  # ceiling division
        bits = np.zeros(n_symbols, dtype=int)
        for i in range(n_symbols):
            start = i * self.sps
            end = min(start + self.sps, len(phase_diff))
            segment = phase_diff[start:end]
            bits[i] = 1 if np.sum(segment) > 0 else 0

        return bits
