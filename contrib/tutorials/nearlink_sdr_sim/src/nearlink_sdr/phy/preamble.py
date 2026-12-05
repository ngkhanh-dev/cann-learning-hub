
__all__ = [
    "BW_SYMBOL_RATE",
    "PREAMBLE_CONFIG",
    "generate_preamble",
    "gfsk_preamble_bits",
    "psk_preamble_phases",
    "psk_preamble_symbols",
]


import numpy as np

# TXS-10002-2025 6.2.2 Preamble signal

# Symbol rate corresponding to each bandwidth (MHz)
BW_SYMBOL_RATE = {
    0.1: 0.1,
    0.125: 0.125,
    0.25: 0.25,
    0.5: 0.5,
    1.0: 1.0,
    2.0: 2.0,
    4.0: 4.0,
}


def gfsk_preamble_bits(symbol_rate_mhz: float = 1.0,
                       duration_us: float = 10.0) -> np.ndarray:
    """Generate GFSK preamble bit sequence.

    Frame type 1 uses an alternating [0, 1] sequence, with the first symbol as 0.

    :param symbol_rate_mhz: Symbol rate (MHz)
    :param duration_us: Preamble duration (μs)

    :returns: Preamble bit sequence with values 0/1
    """
    n_symbols = int(symbol_rate_mhz * duration_us)
    bits = np.zeros(n_symbols, dtype=int)
    bits[1::2] = 1  # [0,1,0,1,...]
    return bits


def psk_preamble_phases(symbol_rate_mhz: float = 1.0,
                        duration_us: float = 10.0) -> np.ndarray:
    """Generate PSK preamble phase sequence.

    Frame types 2/3/4 use alternating [π/4, 0] phases.

    :param symbol_rate_mhz: Symbol rate (MHz)
    :param duration_us: Preamble duration (μs); frame type 2=10, frame type 3=12, frame type 4=16

    :returns: Preamble phase sequence (radians)
    """
    n_symbols = int(symbol_rate_mhz * duration_us)
    phases = np.zeros(n_symbols, dtype=float)
    phases[0::2] = np.pi / 4  # [π/4, 0, π/4, 0, ...]
    return phases


def psk_preamble_symbols(symbol_rate_mhz: float = 1.0,
                         duration_us: float = 10.0) -> np.ndarray:
    """Generate PSK preamble complex symbol sequence.

    :param symbol_rate_mhz: Symbol rate (MHz)
    :param duration_us: Preamble duration (μs)

    :returns: Preamble complex symbols, shape (N,)
    """
    phases = psk_preamble_phases(symbol_rate_mhz, duration_us)
    return np.exp(1j * phases)


# Preamble configuration: {frame_type: (modulation_scheme, duration_us)}
PREAMBLE_CONFIG = {
    1: ("GFSK", 10.0),
    2: ("PSK", 10.0),
    3: ("PSK", 12.0),
    4: ("PSK", 16.0),
}


def generate_preamble(frame_type: int,
                      symbol_rate_mhz: float = 1.0):
    """Generate the preamble for the specified frame type.

    :param frame_type: Frame type 1-4
    :param symbol_rate_mhz: Symbol rate (MHz)

    :returns: Frame type 1: bit array (int ndarray)
        Frame types 2/3/4: complex symbol array (complex ndarray)
    """
    mod_type, duration = PREAMBLE_CONFIG[frame_type]
    if mod_type == "GFSK":
        return gfsk_preamble_bits(symbol_rate_mhz, duration)
    else:
        return psk_preamble_symbols(symbol_rate_mhz, duration)
