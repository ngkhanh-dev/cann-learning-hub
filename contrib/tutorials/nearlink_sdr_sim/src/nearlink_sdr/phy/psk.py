
__all__ = [
    "BPSK_MAP",
    "BPSK_NOROT_MAP",
    "BPSK_ROTATION",
    "QPSK_MAP",
    "QPSK_ROTATION",
    "SLE_RRC_BETA",
    "PSKDemodulator",
    "PSKModulator",
    "rrc_filter",
]


from functools import lru_cache

import numpy as np

# TXS-10002-2025 6.2.1.2 PSK modulation
# Roll-off factor beta = 0.4

SLE_RRC_BETA = 0.4


@lru_cache(maxsize=8)
def rrc_filter(beta: float, sps: int, span: int = 10) -> np.ndarray:
    """Generate a root-raised-cosine (RRC) pulse-shaping filter.

    :param beta: Roll-off factor
    :param sps: Samples per symbol
    :param span: One-sided symbol span

    :returns: Filter coefficients, normalized so that matched-filtered sample gain is 1
    """
    N = 2 * span * sps + 1
    t = np.arange(-(N - 1) / 2, (N - 1) / 2 + 1) / sps

    h = np.zeros(len(t))
    for i, ti in enumerate(t):
        if abs(ti) < 1e-10:
            h[i] = 1.0 - beta + 4 * beta / np.pi
        elif abs(abs(ti) - 1.0 / (4 * beta)) < 1e-10:
            h[i] = (beta / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) +
                (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta))
            )
        else:
            num = np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))
            den = np.pi * ti * (1 - (4 * beta * ti) ** 2)
            h[i] = num / den

    # Normalization
    h = h / np.sqrt(np.sum(h ** 2))
    return h


# PSK constellation mapping tables in the standard

# BPSK: 0->90°, 1->-90°, even-positioned symbols undergo an extra 90° clockwise rotation
BPSK_MAP = {
    0: np.exp(1j * np.pi / 2),
    1: np.exp(-1j * np.pi / 2),
}
BPSK_ROTATION = np.exp(-1j * np.pi / 2)  # 90° clockwise for even positions

# QPSK: 00->45°, 01->135°, 11->-135°, 10->-45°
QPSK_MAP = {
    0b00: np.exp(1j * np.pi / 4),
    0b01: np.exp(1j * 3 * np.pi / 4),
    0b11: np.exp(-1j * 3 * np.pi / 4),
    0b10: np.exp(-1j * np.pi / 4),
}
QPSK_ROTATION = np.exp(-1j * np.pi / 4)  # 45° clockwise for even positions

# 8PSK: 000->22.5°, 001->67.5°, 011->112.5°, 010->157.5°,
#        110->-157.5°, 111->-112.5°, 101->-67.5°, 100->-22.5°
_8PSK_MAP = {
    0b000: np.exp(1j * np.deg2rad(22.5)),
    0b001: np.exp(1j * np.deg2rad(67.5)),
    0b011: np.exp(1j * np.deg2rad(112.5)),
    0b010: np.exp(1j * np.deg2rad(157.5)),
    0b110: np.exp(-1j * np.deg2rad(157.5)),
    0b111: np.exp(-1j * np.deg2rad(112.5)),
    0b101: np.exp(-1j * np.deg2rad(67.5)),
    0b100: np.exp(-1j * np.deg2rad(22.5)),
}
_8PSK_ROTATION = np.exp(-1j * np.deg2rad(22.5))  # 22.5° clockwise for even positions

# Unrotated BPSK: 0->0°, 1->180°
BPSK_NOROT_MAP = {
    0: np.exp(1j * 0),
    1: np.exp(1j * np.pi),
}


class PSKModulator:
    """TXS-10002-2025 6.2.1.2 PSK modulator.

    Supports BPSK, QPSK, 8PSK, and unrotated BPSK.
    """

    def __init__(self, mod_type: str = "QPSK", sps: int = 4,
                 beta: float = SLE_RRC_BETA, rrc_span: int = 10):
        self.mod_type = mod_type.upper()
        self.sps = sps
        self.beta = beta
        self.rrc_span = rrc_span
        self._rrc = rrc_filter(beta, sps, rrc_span)

        if self.mod_type == "BPSK":
            self._map = BPSK_MAP
            self._bits_per_symbol = 1
            self._rotation = BPSK_ROTATION
        elif self.mod_type == "QPSK":
            self._map = QPSK_MAP
            self._bits_per_symbol = 2
            self._rotation = QPSK_ROTATION
        elif self.mod_type == "8PSK":
            self._map = _8PSK_MAP
            self._bits_per_symbol = 3
            self._rotation = _8PSK_ROTATION
        elif self.mod_type == "BPSK_NOROT":
            self._map = BPSK_NOROT_MAP
            self._bits_per_symbol = 1
            self._rotation = None
        else:
            raise ValueError(f"Unsupported modulation scheme: {mod_type}")

    @property
    def bits_per_symbol(self) -> int:
        return self._bits_per_symbol

    def map_symbols(self, bits: np.ndarray) -> np.ndarray:
        """Map bits to constellation symbols (including phase rotation)."""
        bps = self._bits_per_symbol
        n_pad = (-len(bits)) % bps
        if n_pad:
            bits = np.concatenate([bits, np.zeros(n_pad, dtype=int)])

        n_symbols = len(bits) // bps
        symbols = np.zeros(n_symbols, dtype=complex)

        for i in range(n_symbols):
            idx = 0
            for b in range(bps):
                idx = (idx << 1) | int(bits[i * bps + b])
            symbols[i] = self._map[idx]
            # Extra rotation for even symbol positions (in the standard, the first symbol is odd, so index 0 is odd)
            if self._rotation is not None and (i % 2 == 1):
                symbols[i] *= self._rotation

        return symbols

    def modulate(self, bits: np.ndarray) -> np.ndarray:
        """PSK modulation with RRC pulse shaping.

        :returns: Complex baseband IQ signal
        """
        symbols = self.map_symbols(bits)

        # Upsampling
        upsampled = np.zeros(len(symbols) * self.sps, dtype=complex)
        upsampled[::self.sps] = symbols

        # RRC pulse shaping
        signal = np.convolve(upsampled, self._rrc, mode='same')
        return signal


class PSKDemodulator:
    """PSK demodulator (matched filtering + nearest-neighbor decision)."""

    def __init__(self, mod_type: str = "QPSK", sps: int = 4,
                 beta: float = SLE_RRC_BETA, rrc_span: int = 10):
        self.mod_type = mod_type.upper()
        self.sps = sps
        self._rrc = rrc_filter(beta, sps, rrc_span)

        if self.mod_type == "BPSK":
            self._map = BPSK_MAP
            self._bits_per_symbol = 1
            self._rotation = BPSK_ROTATION
        elif self.mod_type == "QPSK":
            self._map = QPSK_MAP
            self._bits_per_symbol = 2
            self._rotation = QPSK_ROTATION
        elif self.mod_type == "8PSK":
            self._map = _8PSK_MAP
            self._bits_per_symbol = 3
            self._rotation = _8PSK_ROTATION
        elif self.mod_type == "BPSK_NOROT":
            self._map = BPSK_NOROT_MAP
            self._bits_per_symbol = 1
            self._rotation = None
        else:
            raise ValueError(f"Unsupported modulation scheme: {mod_type}")

        # Build constellation reference
        self._constellation_keys = sorted(self._map.keys())
        self._constellation_vals = np.array([self._map[k] for k in self._constellation_keys])

    def demodulate(self, signal: np.ndarray) -> np.ndarray:
        """PSK demodulation.

        :param signal: Complex baseband IQ signal

        :returns: Demodulated bit sequence
        """
        # Matched filtering
        filtered = np.convolve(signal, self._rrc, mode='same')

        # Downsampling (sample at peak points)
        symbols = filtered[::self.sps]

        # Derotation + nearest-neighbor decision
        bps = self._bits_per_symbol
        bits = []
        for i, sym in enumerate(symbols):
            # Reverse phase rotation
            if self._rotation is not None and (i % 2 == 1):
                sym = sym * np.conj(self._rotation)

            # Nearest-neighbor decision
            distances = np.abs(sym - self._constellation_vals)
            idx = self._constellation_keys[np.argmin(distances)]

            # Decode bits
            bits.extend((idx >> b) & 1 for b in range(bps - 1, -1, -1))

        return np.array(bits, dtype=int)
