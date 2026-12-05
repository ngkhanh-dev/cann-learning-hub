"""Modulation and Coding Scheme (MCS) Tables and Rate Adaptation -- TXS-10002-2025 6.10.5 / 6.10.6

Defines the mapping from MCS index to modulation scheme and code rate, as well as
the number of information bits Kcb for different code lengths at each code rate.
"""

from __future__ import annotations

__all__ = [
    "CODE_LENGTHS",
    "MCSEntry",
    "Modulation",
    "RateConfig",
    "get_kcb",
    "get_mcs",
]


from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction
from typing import NamedTuple


class Modulation(IntEnum):
    """Modulation scheme."""
    BPSK = 1
    QPSK = 2
    PSK8 = 3


class MCSEntry(NamedTuple):
    """MCS table entry."""
    index: int
    modulation: Modulation
    code_rate: Fraction
    spectral_efficiency: float
    bits_per_symbol: int  # Number of bits carried per modulation symbol


# Standard Table 22: Modulation and coding table
MCS_TABLE: tuple[MCSEntry, ...] = (
    MCSEntry(0,  Modulation.BPSK, Fraction(1, 4), 0.250, 1),
    MCSEntry(1,  Modulation.BPSK, Fraction(3, 8), 0.375, 1),
    MCSEntry(2,  Modulation.QPSK, Fraction(1, 4), 0.500, 2),
    MCSEntry(3,  Modulation.QPSK, Fraction(3, 8), 0.750, 2),
    MCSEntry(4,  Modulation.QPSK, Fraction(1, 2), 1.000, 2),
    MCSEntry(5,  Modulation.QPSK, Fraction(5, 8), 1.250, 2),
    MCSEntry(6,  Modulation.QPSK, Fraction(3, 4), 1.500, 2),
    MCSEntry(7,  Modulation.QPSK, Fraction(7, 8), 1.750, 2),
    MCSEntry(8,  Modulation.QPSK, Fraction(1, 1), 2.000, 2),
    MCSEntry(9,  Modulation.PSK8, Fraction(5, 8), 1.875, 3),
    MCSEntry(10, Modulation.PSK8, Fraction(3, 4), 2.250, 3),
    MCSEntry(11, Modulation.PSK8, Fraction(7, 8), 2.625, 3),
    MCSEntry(12, Modulation.PSK8, Fraction(1, 1), 3.000, 3),
)

# Fast lookup map: MCS index -> MCSEntry
_MCS_MAP: dict[int, MCSEntry] = {e.index: e for e in MCS_TABLE}


def get_mcs(index: int) -> MCSEntry:
    """Get MCS entry by index."""
    if index not in _MCS_MAP:
        raise ValueError(f"Invalid MCS index {index}, valid range 0..12")
    return _MCS_MAP[index]


# ---------- Rate-Adaptation Information Bit Tables (6.10.6) ----------

# Code length list (descending)
CODE_LENGTHS = (1024, 512, 256, 128, 64)

# Standard Table 23: First Kcb table
# key = code rate (Fraction), value = {code_length: Kcb}
RATE_ADAPT_TABLE_1: dict[Fraction, dict[int, int]] = {
    Fraction(1, 4): {1024: 256, 512: 96,  256: 48,  128: 24,  64: 12},
    Fraction(3, 8): {1024: 384, 512: 160, 256: 80,  128: 40,  64: 20},
    Fraction(1, 2): {1024: 512, 512: 224, 256: 112, 128: 56,  64: 28},
    Fraction(5, 8): {1024: 640, 512: 288, 256: 144, 128: 72,  64: 36},
    Fraction(3, 4): {1024: 768, 512: 352, 256: 176, 128: 88,  64: 44},
    Fraction(7, 8): {1024: 896, 512: 416, 256: 208, 128: 104, 64: 52},
}

# Standard Table 24: Second Kcb table (applicable only to 5/8, 3/4, 7/8)
RATE_ADAPT_TABLE_2: dict[Fraction, dict[int, int]] = {
    Fraction(5, 8): {1024: 640, 512: 316, 256: 156, 128: 74,  64: 36},
    Fraction(3, 4): {1024: 768, 512: 382, 256: 189, 128: 90,  64: 45},
    Fraction(7, 8): {1024: 896, 512: 446, 256: 221, 128: 106, 64: 53},
}


def get_kcb(code_rate: Fraction, code_length: int, *, table: int = 1) -> int:
    """Look up the rate-adaptation information bit count Kcb.

    :param code_rate: Code rate, e.g., Fraction(1, 4).
    :type code_rate: Fraction
    :param code_length: Code length; must be one of 64, 128, 256, 512, 1024.
    :type code_length: int
    :param table: 1 = first table (Table 23), 2 = second table (Table 24).
    :type table: int
    :returns: Number of information bits Kcb.
    :rtype: int
    """
    if code_length not in CODE_LENGTHS:
        raise ValueError(f"Code length must be one of {CODE_LENGTHS}, got {code_length}")

    tbl = RATE_ADAPT_TABLE_1 if table == 1 else RATE_ADAPT_TABLE_2
    if code_rate not in tbl:
        raise ValueError(f"Code rate {code_rate} does not exist in Table {table}")
    return tbl[code_rate][code_length]


@dataclass
class RateConfig:
    """Rate configuration: derives complete coding and modulation parameters from an MCS index."""
    mcs_index: int
    modulation: Modulation
    code_rate: Fraction
    bits_per_symbol: int
    spectral_efficiency: float

    @classmethod
    def from_mcs(cls, index: int) -> RateConfig:
        entry = get_mcs(index)
        return cls(
            mcs_index=entry.index,
            modulation=entry.modulation,
            code_rate=entry.code_rate,
            bits_per_symbol=entry.bits_per_symbol,
            spectral_efficiency=entry.spectral_efficiency,
        )

    def kcb(self, code_length: int, *, table: int = 1) -> int:
        """Query the information bit count for the given code length at the current code rate."""
        return get_kcb(self.code_rate, code_length, table=table)
