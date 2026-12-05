"""Position measurement signals -- TXS-10002-2025 Standard §6.2.4

Implements signal generation required for SLE position measurement:
- Narrowband waveform measurement signal 1 (§6.2.4.1)
- Narrowband waveform measurement signal 2 (§6.2.4.2)
- Multi-antenna measurement signal antenna-pair ordering (§6.2.4.3)
"""

from __future__ import annotations

__all__ = [
    "SecurityType",
    "antenna_pair_order_random",
    "antenna_pair_order_sequential",
    "measurement_signal_1",
    "measurement_signal_2",
]


from enum import IntEnum

import numpy as np

from nearlink_sdr.phy.sync_sequence import _secure_random_sequence

# ---------------------------------------------------------------------------
# 6.2.4.1 Narrowband waveform measurement signal 1
# ---------------------------------------------------------------------------

# Valid measurement sequence lengths
_VALID_N_MEASUR = {16, 32, 64, 128, 256, 512, 1024, 2048}


class SecurityType(IntEnum):
    """Security type configuration for measurement signal 1."""

    TYPE_1 = 1
    TYPE_2 = 2
    TYPE_3 = 3
    TYPE_4 = 4


def _extract_security_subseq(
    security_seq: np.ndarray,
    is_tx: bool,
) -> np.ndarray:
    """Extract a 128-bit subsequence from the 256-bit security sequence.

    First-transmitting node: even-indexed bits (128-bit)
    Second-transmitting node: odd-indexed bits (128-bit)
    """
    if is_tx:
        return security_seq[0::2].copy()
    return security_seq[1::2].copy()


def _gen_signal1_type1(
    sub_seq: np.ndarray,
    n_measur: int,
    n_disturb_max: int,
) -> np.ndarray:
    """Security Type 1: invert disturbed symbols."""
    a = int(sub_seq[0])

    # N_disturb: 4 bits at indices 1..4 converted to decimal // n_disturb_max % n_disturb_max
    if n_disturb_max == 0:
        n_disturb = 0
    else:
        val_4bit = int(
            sub_seq[1] * 8 + sub_seq[2] * 4 + sub_seq[3] * 2 + sub_seq[4]
        )
        n_disturb = (val_4bit // n_disturb_max) % n_disturb_max

    # Compute disturbed symbol index set
    disturb_indices: set[int] = set()
    for n in range(n_disturb):
        start = n * 11 + 5
        end = start + 11
        bits_11 = sub_seq[start:end]
        val_11 = 0
        for b in bits_11:
            val_11 = (val_11 << 1) | int(b)
        idx = (val_11 // n_measur) % n_measur
        disturb_indices.add(idx)

    # Generate bit sequence
    result = np.full(n_measur, a, dtype=int)
    for idx in disturb_indices:
        result[idx] = 1 - a
    return result


def _gen_signal1_type2(
    sub_seq: np.ndarray,
    n_measur: int,
    n_disturb_max: int,
) -> np.ndarray:
    """Security Type 2: set disturbed symbols to 1 and all others to 0."""
    if n_disturb_max == 0:
        n_disturb = 0
    else:
        val_4bit = int(
            sub_seq[1] * 8 + sub_seq[2] * 4 + sub_seq[3] * 2 + sub_seq[4]
        )
        n_disturb = (val_4bit // n_disturb_max) % n_disturb_max

    disturb_indices: set[int] = set()
    for n in range(n_disturb):
        start = n * 11 + 5
        end = start + 11
        bits_11 = sub_seq[start:end]
        val_11 = 0
        for b in bits_11:
            val_11 = (val_11 << 1) | int(b)
        idx = (val_11 // n_measur) % n_measur
        disturb_indices.add(idx)

    result = np.zeros(n_measur, dtype=int)
    for idx in disturb_indices:
        result[idx] = 1
    return result


def measurement_signal_1(
    n_measur: int,
    security_type: SecurityType,
    seed: bytes = b"\x00" * 16,
    slot_number: int = 0,
    is_tx: bool = True,
    n_disturb_max: int = 11,
    kdf_type: int = 0,
) -> np.ndarray:
    """Generate the bit sequence for measurement signal 1 (§6.2.4.1).

    BPSK modulation without phase rotation; returns the bit sequence.

    :param n_measur: Measurement sequence length [16, 32, 64, 128, 256, 512, 1024, 2048]
    :param security_type: Security type (1..4)
    :param seed: Security random seed (16 bytes)
    :param slot_number: Starting scheduling slot number
    :param is_tx: True=first-transmitting node, False=second-transmitting node
    :param n_disturb_max: Maximum disturbed symbols configuration [0-11]
    :param kdf_type: 0=AES-CMAC, 1=HMAC-SM3

    :returns: np.ndarray, dtype=int, length n_measur
    """
    if n_measur not in _VALID_N_MEASUR:
        raise ValueError(
            f"n_measur must be one of {sorted(_VALID_N_MEASUR)}, got {n_measur}"
        )

    st = SecurityType(security_type)

    if st == SecurityType.TYPE_4:
        return np.zeros(n_measur, dtype=int)

    # Security types 1/2/3 all require the security sequence
    time_param = slot_number * 2 + 1
    security_seq = _secure_random_sequence(seed, time_param, kdf_type)
    sub_seq = _extract_security_subseq(security_seq, is_tx)

    if st == SecurityType.TYPE_3:
        # First-transmitting node: all bits = security seq index 0; second-transmitting node: all bits = index 1
        bit_val = int(sub_seq[0]) if is_tx else int(sub_seq[1])
        return np.full(n_measur, bit_val, dtype=int)

    if st == SecurityType.TYPE_1:
        return _gen_signal1_type1(sub_seq, n_measur, n_disturb_max)

    # SecurityType.TYPE_2
    return _gen_signal1_type2(sub_seq, n_measur, n_disturb_max)


# ---------------------------------------------------------------------------
# 6.2.4.2 Narrowband waveform measurement signal 2 (multitone signal)
# ---------------------------------------------------------------------------

# Multitone phase table (radians)
MULTITONE_PHASES: dict[int, dict[int, list[float]]] = {
    2: {1: [0.0, 0.0]},
    4: {
        1: [1.81, 0.0, 0.0, 1.81],
        2: [4.47, 0.0, 0.0, 4.47],
    },
    8: {
        1: [5.40, 3.84, 0.91, 0.0, 0.0, 0.91, 3.84, 5.40],
        2: [0.88, 2.45, 5.37, 0.0, 0.0, 5.37, 2.45, 0.88],
    },
}


def measurement_signal_2(
    n_tones: int,
    bandwidth_mhz: int,
    duration_us: float,
    sample_rate: float,
    phase_set: int = 1,
) -> np.ndarray:
    """Generate the complex baseband waveform for measurement signal 2 (§6.2.4.2).

    Multitone signal with symmetrically distributed frequencies.

    :param n_tones: Number of tones [1, 2, 4, 8]
    :param bandwidth_mhz: SLE bandwidth [1, 2, 4] MHz
    :param duration_us: Signal duration (microseconds)
    :param sample_rate: Sample rate (Hz)
    :param phase_set: Phase set [1, 2], valid when N>=4

    :returns: np.ndarray, dtype=complex128, complex baseband waveform
    """
    if n_tones not in {1, 2, 4, 8}:
        raise ValueError(f"n_tones must be 1/2/4/8, got {n_tones}")
    if bandwidth_mhz not in {1, 2, 4}:
        raise ValueError(
            f"bandwidth_mhz must be 1/2/4, got {bandwidth_mhz}"
        )

    bw = bandwidth_mhz * 1e6  # convert to Hz
    n_samples = int(duration_us * 1e-6 * sample_rate)
    t = np.arange(n_samples) / sample_rate

    if n_tones == 1:
        # Single tone, frequency 0 Hz, phase 0
        return np.ones(n_samples, dtype=complex)

    # Frequency spacing
    delta_f = bw / n_tones

    # Get phase list
    if n_tones == 2:
        phases = MULTITONE_PHASES[2][1]
    else:
        if phase_set not in MULTITONE_PHASES[n_tones]:
            raise ValueError(
                f"N={n_tones} does not support phase_set={phase_set}"
            )
        phases = MULTITONE_PHASES[n_tones][phase_set]

    # Frequency distribution: f_i = -(N-1)/2 * Δf + i * Δf
    freqs = [-(n_tones - 1) / 2 * delta_f + i * delta_f
             for i in range(n_tones)]

    # Multitone synthesis: x(t) = Σ exp(j*(2πf_i*t + φ_i))
    signal = np.zeros(n_samples, dtype=complex)
    for i in range(n_tones):
        signal += np.exp(1j * (2 * np.pi * freqs[i] * t + phases[i]))

    return signal


# ---------------------------------------------------------------------------
# 6.2.4.3 Multi-antenna measurement signal antenna-pair ordering
# ---------------------------------------------------------------------------


def antenna_pair_order_sequential(
    m: int,
    n: int,
) -> list[tuple[int, int]]:
    """Sequential antenna-pair set: second-transmitting node antenna cycles fastest (§6.2.4.3).

    :param m: Number of transmit antennas
    :param n: Number of receive antennas

    :returns: List of antenna pairs [(tx_ant, rx_ant), ...]

    Example:
        m=3, n=2: [(0,0), (0,1), (1,0), (1,1), (2,0), (2,1)]
    """
    return [(tx, rx) for tx in range(m) for rx in range(n)]


def antenna_pair_order_random(
    m: int,
    n: int,
    seed: bytes,
    slot_number: int,
    k: int,
    kdf_type: int = 0,
) -> list[tuple[int, int]]:
    """Random antenna-pair set (permuted using the third security sequence) (§6.2.4.3).

    :param m: Number of transmit antennas
    :param n: Number of receive antennas
    :param seed: Security random seed (16 bytes)
    :param slot_number: Starting scheduling slot number
    :param k: Random number bit width
    :param kdf_type: 0=AES-CMAC, 1=HMAC-SM3

    :returns: Randomly ordered list of antenna pairs [(tx_ant, rx_ant), ...]
    """
    # Generate sequential antenna-pair set as candidates
    candidates = antenna_pair_order_sequential(m, n)
    l0 = len(candidates)
    if l0 <= 1:
        return candidates

    # Third security sequence: time_param = slot_number * 2 + 2
    time_param = slot_number * 2 + 2
    security_seq = _secure_random_sequence(seed, time_param, kdf_type)

    result: list[tuple[int, int]] = []
    for l_idx in range(l0):
        # Extract k bits
        start = l_idx * k
        end = start + k
        bits_k = security_seq[start:end]
        val = 0
        for b in bits_k:
            val = (val << 1) | int(b)

        remaining = l0 - l_idx
        first_index = val % remaining
        result.append(candidates[first_index])
        candidates.pop(first_index)

    return result
