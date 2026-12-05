
__all__ = [
    "SYNC1_BROADCAST",
    "SYNC2_BROADCAST",
    "sync_signal_1",
    "sync_signal_1_validate",
    "sync_signal_2",
    "sync_signal_3",
    "sync_signal_4",
    "sync_signal_5",
    "sync_signal_6",
]


import numpy as np

from nearlink_sdr.common.bch import bch_31_26_encode, bch_63_24_encode
from nearlink_sdr.common.m_sequence import generate_m_sequence, m31_sequence, m63_sequence

# TXS-10002-2025 6.2.3 Sync sequence / sync signal

# ---- Fixed sync sequences for broadcast frames ----

# Sync signal 1: 0x5A2BDA62, LSB first
SYNC1_BROADCAST = np.array(
    [
        0,
        1,
        0,
        0,
        0,
        1,
        1,
        0,  # 0x62
        0,
        1,
        0,
        1,
        1,
        0,
        1,
        1,  # 0xDA
        1,
        1,
        0,
        1,
        0,
        1,
        0,
        0,  # 0x2B
        0,
        1,
        0,
        1,
        1,
        0,
        1,
        0,  # 0x5A
    ],
    dtype=int,
)

# Sync signal 2: 0x7DE7585C6D226540, LSB first
SYNC2_BROADCAST = np.array(
    [
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        0,  # 0x40
        1,
        0,
        1,
        0,
        0,
        1,
        1,
        0,  # 0x65
        0,
        1,
        0,
        0,
        0,
        1,
        0,
        0,  # 0x22
        1,
        0,
        1,
        1,
        0,
        1,
        1,
        0,  # 0x6D
        0,
        0,
        1,
        1,
        1,
        0,
        1,
        0,  # 0x5C
        0,
        0,
        0,
        1,
        1,
        0,
        1,
        0,  # 0x58
        1,
        1,
        1,
        0,
        0,
        1,
        1,
        1,  # 0xE7
        1,
        0,
        1,
        1,
        1,
        1,
        1,
        0,  # 0x7D
    ],
    dtype=int,
)

# Sync signal 1 m-sequence parameters: 5th-order LFSR, all-1 initial state
# Feedback polynomial x^5 + x^3 + 1 (M31 index 1, see Standard Figure 5)
_SYNC1_M_TAPS = 0b101001
_SYNC1_M_INIT = 0b11111

# Sync signal 2 m-sequence parameters: 6th-order LFSR, all-1 initial state
# Feedback polynomial x^6 + x^5 + 1 (Standard Figure 5, M63 index 1)
_SYNC2_M_TAPS = 0b1100001
_SYNC2_M_INIT = 0b111111


def _hex_to_bits_lsb(hex_val: int, n_bits: int) -> np.ndarray:
    """Convert an integer to an LSB-first bit array."""
    bits = np.zeros(n_bits, dtype=int)
    for i in range(n_bits):
        bits[i] = (hex_val >> i) & 1
    return bits


def sync_signal_1(link_id_24: int | None = None) -> np.ndarray:
    """Generate the 32-bit sequence for sync signal 1.

    Standard 6.2.3.1:
    - Broadcast frame: fixed sequence 0x5A2BDA62
    - Other frames: 24-bit logical link ID → prepend "10" → BCH(31,26) → XOR with m31 → append "0"

    :param link_id_24: 24-bit logical link ID; None indicates a broadcast frame

    :returns: 32-bit sync sequence
    """
    if link_id_24 is None:
        return SYNC1_BROADCAST.copy()

    # 24-bit logical link ID → LSB-first bit array
    a = _hex_to_bits_lsb(link_id_24, 24)

    # Step 1: Prepend "10" → Ã(d) = 1 + d^2*A(d)
    a_tilde = np.zeros(26, dtype=int)
    a_tilde[0] = 1  # Constant term 1
    a_tilde[1] = 0  # d^1 term is 0
    a_tilde[2:26] = a  # d^2*A(d)

    # Step 2: BCH(31,26) encoding
    codeword_31 = bch_31_26_encode(a_tilde)

    # Step 3: XOR with 31-bit m-sequence
    m_seq = generate_m_sequence(5, _SYNC1_M_TAPS, _SYNC1_M_INIT, 31)
    scrambled = codeword_31 ^ m_seq

    # Step 4: Append "0" at the end
    sync_32 = np.zeros(32, dtype=int)
    sync_32[:31] = scrambled
    sync_32[31] = 0

    return sync_32


def sync_signal_2(link_id_24: int | None = None) -> np.ndarray:
    """Generate the 64-bit sequence for sync signal 2.

    Standard 6.2.3.2:
    - Broadcast frame: fixed sequence 0x7DE7585C6D226540
    - Other frames: 24-bit logical link ID → BCH(63,24) → XOR with m63 → append "0"

    :param link_id_24: 24-bit logical link ID; None indicates a broadcast frame

    :returns: 64-bit sync sequence
    """
    if link_id_24 is None:
        return SYNC2_BROADCAST.copy()

    # 24-bit logical link ID → LSB-first bit array
    a = _hex_to_bits_lsb(link_id_24, 24)

    # Step 1: BCH(63,24) encoding
    codeword_63 = bch_63_24_encode(a)

    # Step 2: XOR with 63-bit m-sequence
    m_seq = generate_m_sequence(6, _SYNC2_M_TAPS, _SYNC2_M_INIT, 63)
    scrambled = codeword_63 ^ m_seq

    # Step 3: Append "0" at the end
    sync_64 = np.zeros(64, dtype=int)
    sync_64[:63] = scrambled
    sync_64[63] = 0

    return sync_64


def sync_signal_3(m_seq_index: int = 0) -> np.ndarray:
    """Generate the 62-bit sequence for sync signal 3.

    Standard 6.2.3.3: Concatenation of two identical length-31 m-sequences.
    Produces 62 symbols after BPSK modulation.

    :param m_seq_index: m31 sequence index 0-5; 0 for basic broadcast channel

    :returns: 62-bit sequence
    """
    m31 = m31_sequence(m_seq_index, 31)
    return np.concatenate([m31, m31])


def sync_signal_4(m_seq_index: int = 0) -> np.ndarray:
    """Generate the 126-bit sequence for sync signal 4.

    Standard 6.2.3.4: Concatenation of two identical length-63 m-sequences.
    Produces 126 symbols after BPSK modulation.

    :param m_seq_index: m63 sequence index 0-5; 0 for basic broadcast channel

    :returns: 126-bit sequence
    """
    m63 = m63_sequence(m_seq_index, 63)
    return np.concatenate([m63, m63])


def sync_signal_1_validate(sync_32: np.ndarray) -> bool:
    """Validate whether a 32-bit sync sequence satisfies standard constraints.

    Standard 6.2.3.1 requirements:
    1. Must not contain 7 or more consecutive 0s or 1s
    2. Must not contain 26 or more 0/1 transitions
    3. Must not be identical to the broadcast frame sync sequence
    """
    # Condition 1: consecutive 0/1 check
    max_run = 1
    current_run = 1
    for i in range(1, len(sync_32)):
        if sync_32[i] == sync_32[i - 1]:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1
    if max_run >= 7:
        return False

    # Condition 2: transition count check
    transitions = np.sum(np.abs(np.diff(sync_32)))
    if transitions >= 26:
        return False

    # Condition 3: must differ from broadcast frame
    return not np.array_equal(sync_32, SYNC1_BROADCAST)


# ---------------------------------------------------------------------------
# 6.10.7 Secure random function
# ---------------------------------------------------------------------------


def _secure_random_sequence(
    seed: bytes,
    time_param: int,
    kdf_type: int = 0,
) -> np.ndarray:
    """Secure random function (6.10.7), generating a 256-bit security sequence.

    :param seed: 128-bit secure random seed (16 bytes)
    :param time_param: 32-bit time parameter (e.g., scheduling slot number × 2)
    :param kdf_type: 0=AES-CMAC, 1=HMAC-SM3

    :returns: 256-bit array
    """
    from nearlink_sdr.mac.crypto import KdfType, secure_random_256

    full = secure_random_256(seed, time_param, KdfType(kdf_type))

    bits = np.zeros(256, dtype=int)
    for i in range(256):
        byte_idx = i // 8
        bit_idx = i % 8
        bits[i] = (full[byte_idx] >> (7 - bit_idx)) & 1
    return bits


def _extract_sync_from_security_seq(
    security_seq: np.ndarray,
    n_sync: int,
    is_tx: bool = True,
) -> np.ndarray:
    """Extract random sync sequence from the security sequence.

    First-transmitting node: first n_sync bits at even indices
    Second-transmitting node: first n_sync bits at odd indices

    :param security_seq: 256-bit security sequence
    :param n_sync: Sync sequence length (32, 64, 128)
    :param is_tx: True=first-transmitting node, False=second-transmitting node
    """
    if is_tx:
        return security_seq[0::2][:n_sync].copy()
    return security_seq[1::2][:n_sync].copy()


# ---------------------------------------------------------------------------
# 6.2.3.5 Sync signal 5
# ---------------------------------------------------------------------------


def sync_signal_5(
    seed: bytes,
    slot_number: int,
    n_sync: int = 32,
    is_tx: bool = True,
    kdf_type: int = 0,
) -> np.ndarray:
    """Generate the random sync sequence for sync signal 5 (GFSK modulation).

    Standard 6.2.3.5: Uses the secure random function to generate a 256-bit security sequence;
    first/second-transmitting nodes take even/odd-indexed bits respectively.

    :param seed: Secure random seed (16 bytes)
    :param slot_number: Starting scheduling slot number
    :param n_sync: Sync sequence length [32, 64, 128]
    :param is_tx: True=first-transmitting node, False=second-transmitting node
    :param kdf_type: 0=AES-CMAC, 1=HMAC-SM3
    """
    time_param = slot_number * 2
    security_seq = _secure_random_sequence(seed, time_param, kdf_type)
    return _extract_sync_from_security_seq(security_seq, n_sync, is_tx)


# ---------------------------------------------------------------------------
# 6.2.3.6 Sync signal 6
# ---------------------------------------------------------------------------


def sync_signal_6(
    seed: bytes,
    slot_number: int,
    n_sync: int = 32,
    is_tx: bool = True,
    kdf_type: int = 0,
) -> np.ndarray:
    """Generate the random sync sequence for sync signal 6 (unrotated BPSK modulation).

    Standard 6.2.3.6: Generated identically to sync signal 5,
    differing only in modulation scheme (BPSK vs GFSK).

    :param seed: Secure random seed (16 bytes)
    :param slot_number: Starting scheduling slot number
    :param n_sync: Sync sequence length [32, 64, 128]
    :param is_tx: True=first-transmitting node, False=second-transmitting node
    :param kdf_type: 0=AES-CMAC, 1=HMAC-SM3
    """
    time_param = slot_number * 2
    security_seq = _secure_random_sequence(seed, time_param, kdf_type)
    return _extract_sync_from_security_seq(security_seq, n_sync, is_tx)
