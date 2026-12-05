"""Pseudo-Random Binary Sequence (PRBS) generator -- TXS-10002-2025 Standard 8.3.5 / 14.1

PRBS11: x^11 + x^2 + 1, period 2047, used for testing wanted signal data.
PRBS17: x^17 + x^3 + 1, period 131071, used for testing interfering signal data.
"""

from __future__ import annotations

__all__ = [
    "prbs11",
    "prbs17",
]


import numpy as np
from numpy.typing import NDArray


def _lfsr_generate(state: list[int], tap_a: int, tap_b: int,
                   length: int) -> NDArray[np.uint8]:
    """Generic LFSR sequence generation.

    Structure: left-shifting LFSR, output at MSB stage, feedback: stage[tap_a] XOR stage[tap_b] → stage[0].

    :param state: Initial state, where state[0] is the input stage and state[-1] is the output stage.
    :type state: list[int]
    :param tap_a: Feedback tap position (stage index).
    :type tap_a: int
    :param tap_b: Feedback tap position (stage index).
    :type tap_b: int
    :param length: Length of generated sequence.
    :type length: int
    :returns: Output bit sequence.
    :rtype: NDArray[np.uint8]
    """
    n = len(state)
    out = np.empty(length, dtype=np.uint8)
    s = list(state)
    for i in range(length):
        out[i] = s[n - 1]
        feedback = s[tap_a] ^ s[tap_b]
        for j in range(n - 1, 0, -1):
            s[j] = s[j - 1]
        s[0] = feedback
    return out


def prbs11(length: int, seed: int = 0x7FF) -> NDArray[np.uint8]:
    """PRBS11 sequence generation.

    Polynomial x^11 + x^2 + 1. Output stage 10, feedback stage[10] XOR stage[1] → stage[0].

    :param length: Number of output bits.
    :type length: int
    :param seed: 11-bit initial seed (default all 1s).
    :type seed: int
    :returns: PRBS11 sequence.
    :rtype: NDArray[np.uint8]
    """
    state = [(seed >> i) & 1 for i in range(11)]
    return _lfsr_generate(state, 10, 1, length)


def prbs17(length: int, seed: int = 0x1FFFF) -> NDArray[np.uint8]:
    """PRBS17 sequence generation.

    Polynomial x^17 + x^3 + 1. Output stage 16, feedback stage[16] XOR stage[2] → stage[0].

    :param length: Number of output bits.
    :type length: int
    :param seed: 17-bit initial seed (default all 1s).
    :type seed: int
    :returns: PRBS17 sequence.
    :rtype: NDArray[np.uint8]
    """
    state = [(seed >> i) & 1 for i in range(17)]
    return _lfsr_generate(state, 16, 2, length)
