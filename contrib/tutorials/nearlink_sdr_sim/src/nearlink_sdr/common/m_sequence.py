
__all__ = [
    "M31_CONFIGS",
    "M63_CONFIGS",
    "generate_m_sequence",
    "m31_sequence",
    "m63_sequence",
]


import numpy as np

try:
    from nearlink_sdr_accel import rust_generate_m_sequence as _rust_m_seq
    _HAS_RUST_MSEQ = True
except ImportError:
    _HAS_RUST_MSEQ = False

# TXS-10002-2025 6.10.2 m-sequence
# Feedback tap coefficients and shift register initial value definitions

# Length-31 m-sequence (order-5 LFSR)
M31_CONFIGS = {
    0: {"taps": 0b100101, "init": 0b00001},
    1: {"taps": 0b101001, "init": 0b00001},
    2: {"taps": 0b110111, "init": 0b00001},
    3: {"taps": 0b111011, "init": 0b00001},
    4: {"taps": 0b111101, "init": 0b00001},
    5: {"taps": 0b101111, "init": 0b00001},
}

# Length-63 m-sequence (order-6 LFSR)
M63_CONFIGS = {
    0: {"taps": 0b1000011, "init": 0b000001},
    1: {"taps": 0b1100001, "init": 0b000001},
    2: {"taps": 0b1100111, "init": 0b000001},
    3: {"taps": 0b1110011, "init": 0b000001},
    4: {"taps": 0b1101101, "init": 0b000001},
    5: {"taps": 0b1011011, "init": 0b000001},
}


def generate_m_sequence(order: int, taps: int, init_val: int,
                        length: int | None = None) -> np.ndarray:
    """Generate an m-sequence produced by a Linear Feedback Shift Register (LFSR).

    :param order: LFSR order (number of shift register stages)
    :param taps: Feedback tap coefficients (binary representation, including MSB)
    :param init_val: Shift register initial value
    :param length: Output sequence length; defaults to 2^order - 1 (full m-sequence period)

    :returns: m-sequence bit array, shape (length,), values 0/1
    """
    if length is None:
        length = (1 << order) - 1

    if _HAS_RUST_MSEQ:
        return np.asarray(_rust_m_seq(order, taps, init_val, length))

    reg = init_val
    mask = (1 << order) - 1
    seq = np.zeros(length, dtype=int)

    for i in range(length):
        # Output LSB
        seq[i] = reg & 1

        # Compute feedback: AND reg with taps (excluding MSB), then XOR all bits
        feedback_bits = reg & (taps & mask)
        feedback = 0
        for _ in range(order):
            feedback ^= feedback_bits & 1
            feedback_bits >>= 1

        # Shift
        reg = ((reg >> 1) | (feedback << (order - 1))) & mask

    return seq


def m31_sequence(index: int, length: int = 31) -> np.ndarray:
    """Generate a length-31 m-sequence defined in the standard.

    :param index: Sequence index 0..5
    :param length: Output length, default 31
    """
    cfg = M31_CONFIGS[index]
    return generate_m_sequence(5, cfg["taps"], cfg["init"], length)


def m63_sequence(index: int, length: int = 63) -> np.ndarray:
    """Generate a length-63 m-sequence defined in the standard.

    :param index: Sequence index 0..5
    :param length: Output length, default 63
    """
    cfg = M63_CONFIGS[index]
    return generate_m_sequence(6, cfg["taps"], cfg["init"], length)
