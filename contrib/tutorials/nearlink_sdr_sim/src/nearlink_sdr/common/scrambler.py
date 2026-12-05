"""Channel bit scrambling -- TXS-10002-2025 Standard 6.10.4

Uses a 7-bit left-shifting Galois LFSR with generator polynomial x^7 + x^4 + 1.
Performs XOR scrambling on coded bit sequences for data whitening.
"""

from __future__ import annotations

__all__ = [
    "broadcast_seed",
    "data_link_seed",
    "descramble",
    "scramble",
    "scramble_sequence",
]


import numpy as np
from numpy.typing import NDArray

# Galois LFSR feedback mask: x^4 + x^0 → bits 4 and 0
_GALOIS_MASK = 0x11


def _lfsr_step(state: int) -> tuple[int, int]:
    """Single Galois LFSR step: outputs 1 bit, returns (output_bit, new_state).

    Left-shifting Galois LFSR, polynomial x^7 + x^4 + 1.
    Output bit: register 6 (MSB).
    Feedback: output bit XORed into register bits 0 and 4.
    """
    output = (state >> 6) & 1
    state = ((state << 1) & 0x7F) ^ (output * _GALOIS_MASK)
    return output, state


_PERIOD = 127  # 7-bit primitive polynomial period

# Precompute complete 127-step output sequences for all 128 seeds
_SEED_CACHE: dict[int, NDArray[np.uint8]] = {}


def _precompute_period(seed: int) -> NDArray[np.uint8]:
    """Compute the full LFSR period output for a given seed."""
    if seed in _SEED_CACHE:
        return _SEED_CACHE[seed]
    period = _PERIOD if seed != 0 else 1
    out = np.empty(period, dtype=np.uint8)
    state = seed
    for i in range(period):
        out[i] = (state >> 6) & 1
        output = out[i]
        state = ((state << 1) & 0x7F) ^ (output * _GALOIS_MASK)
    _SEED_CACHE[seed] = out
    return out


def scramble_sequence(length: int, seed: int) -> NDArray[np.uint8]:
    """Generate a scrambling sequence of the specified length.

    :param length: Number of scrambling bits required.
    :type length: int
    :param seed: 7-bit initial seed (0 ~ 127).
    :type seed: int
    :returns: Scrambling sequence with elements 0 or 1.
    :rtype: NDArray[np.uint8]
    """
    if not 0 <= seed <= 127:
        raise ValueError(f"seed must be in range 0..127, got {seed}")
    if length == 0:
        return np.empty(0, dtype=np.uint8)
    period_seq = _precompute_period(seed)
    period = len(period_seq)
    if length <= period:
        return period_seq[:length].copy()
    # Repeat and concatenate
    repeats = length // period + 1
    return np.tile(period_seq, repeats)[:length].copy()


def scramble(bits: NDArray[np.uint8], seed: int) -> NDArray[np.uint8]:
    """Scramble a bit sequence (XOR).

    :param bits: Input bits to scramble, with elements 0 or 1.
    :type bits: NDArray[np.uint8]
    :param seed: 7-bit initial seed.
    :type seed: int
    :returns: Scrambled bit sequence.
    :rtype: NDArray[np.uint8]
    """
    seq = scramble_sequence(len(bits), seed)
    return (bits ^ seq).astype(np.uint8)


def descramble(bits: NDArray[np.uint8], seed: int) -> NDArray[np.uint8]:
    """Descramble. Scrambling and descrambling are identical operations (self-inverse)."""
    return scramble(bits, seed)


def broadcast_seed(physical_channel: int) -> int:
    """Scrambling seed for broadcast frames: physical channel number.

    :param physical_channel: Physical channel number (0..397). Takes the lower 7 bits.
    :type physical_channel: int
    :returns: 7-bit seed.
    :rtype: int
    """
    return physical_channel & 0x7F


def data_link_seed(slot_number: int) -> int:
    """Scrambling seed for data links.

    Sets register bits 0..5 to the lower 6 bits of the scheduled slot index at event start,
    and sets register bit 6 to 1.

    :param slot_number: Scheduled slot number.
    :type slot_number: int
    :returns: 7-bit seed.
    :rtype: int
    """
    return (1 << 6) | (slot_number & 0x3F)
