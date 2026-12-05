"""Measurement frame structure assembly -- TXS-10002-2025 Standard §6.3.6-6.3.11.

Includes structure assembly for semi-reliable multicast feedback, measurement
frame types 1-4, and Ultra-Wideband (UWB) impulse measurement frames.
"""

from __future__ import annotations

__all__ = [
    "MeasFrameConfig",
    "RadioFrameType",
    "UWBPulseConfig",
    "build_measurement_frame_1",
    "build_measurement_frame_2",
    "build_measurement_frame_3",
    "build_measurement_frame_4",
    "build_nack_feedback",
    "build_uwb_measurement_field",
    "build_uwb_pulse_measurement_frame",
    "build_uwb_sync_field",
    "equalization_guard",
]


from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from nearlink_sdr.common.m_sequence import m31_sequence, m63_sequence
from nearlink_sdr.phy.preamble import generate_preamble


class RadioFrameType(IntEnum):
    """Radio frame type, used to determine the m-sequence length for semi-reliable multicast feedback."""
    FT1 = 1
    FT2 = 2
    FT3 = 3
    FT4 = 4


# ── 6.3.6 Semi-reliable multicast feedback ──


def _nack_m_sequence(radio_ft: int, m_index: int, cyclic_shift: int) -> np.ndarray:
    """Generate the NACK feedback m-sequence for the specified radio frame type.

    :param radio_ft: Radio frame type (1-4).
    :param m_index: m-sequence index.
    :param cyclic_shift: Cyclic shift amount.

    :returns: NACK feedback sequence bit array.
    """
    if radio_ft == 1:
        seq = m31_sequence(m_index, 31)
    elif radio_ft in (2, 3):
        half = m31_sequence(m_index, 31)
        seq = np.concatenate([half, half])
    elif radio_ft == 4:
        half = m63_sequence(m_index, 63)
        seq = np.concatenate([half, half])
    else:
        raise ValueError(f"radio_ft must be 1-4, got {radio_ft}")

    if cyclic_shift:
        seq = np.roll(seq, cyclic_shift)
    return seq


def build_nack_feedback(
    radio_ft: int,
    m_index: int,
    cyclic_shift: int = 0,
    symbol_rate_mhz: float = 1.0,
) -> np.ndarray:
    """Build a semi-reliable multicast NACK feedback frame (Standard §6.3.6).

    Frame structure: Preamble | Sync Signal | NACK Feedback Sequence

    :param radio_ft: Radio frame type (1-4), determining the m-sequence length.
    :param m_index: m-sequence index, configured by upper-layer signaling.
    :param cyclic_shift: m-sequence cyclic shift amount, configured by upper-layer signaling.
    :param symbol_rate_mhz: Symbol rate, used for preamble generation.

    :returns: NACK feedback sequence bit array (excluding preamble and sync, to be prepended by the caller).
    """
    return _nack_m_sequence(radio_ft, m_index, cyclic_shift)


# ── Equalization guard ──


def equalization_guard(sync_last_bit: int) -> np.ndarray:
    """Generate an equalization guard sequence (Standard §6.3.7).

    When the last bit of the sync signal is 1: 0101 (MSB first)
    When the last bit of the sync signal is 0: 1010 (MSB first)

    :param sync_last_bit: Last bit value of the sync signal (0 or 1).

    :returns: 4-bit equalization guard sequence.
    """
    if sync_last_bit:
        return np.array([0, 1, 0, 1], dtype=np.int8)
    return np.array([1, 0, 1, 0], dtype=np.int8)


# ── Measurement frame configuration ──


@dataclass
class MeasFrameConfig:
    """Measurement frame configuration parameters."""
    sync_signal: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int8))
    measurement_signal: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int8))
    switch_interval_samples: int = 0
    symbol_rate_mhz: float = 1.0
    radio_frame_type: int = 2
    is_first_sender: bool = True


# ── 6.3.7 Measurement Frame Type 1 ──


def build_measurement_frame_1(config: MeasFrameConfig) -> np.ndarray:
    """Assemble Measurement Frame Type 1 (Standard §6.3.7).

    First sender:  Preamble | Sync Signal | Equalization Guard | Switch Interval | Measurement Signal
    Second sender: Measurement Signal | Switch Interval | Preamble | Sync Signal | Equalization Guard

    :param config: Measurement frame configuration.

    :returns: Assembled frame bit/symbol sequence.
    """
    preamble = generate_preamble(config.radio_frame_type, config.symbol_rate_mhz)
    sync = config.sync_signal
    guard = equalization_guard(int(sync[-1]) if len(sync) > 0 else 0)
    switch = np.zeros(config.switch_interval_samples, dtype=np.int8)
    meas = config.measurement_signal

    if config.is_first_sender:
        return np.concatenate([preamble, sync, guard, switch, meas])
    return np.concatenate([meas, switch, preamble, sync, guard])


# ── 6.3.8 Measurement Frame Type 2 ──


def build_measurement_frame_2(config: MeasFrameConfig) -> np.ndarray:
    """Assemble Measurement Frame Type 2 (Standard §6.3.8).

    Contains only the measurement signal.

    :param config: Measurement frame configuration.

    :returns: Measurement signal sequence.
    """
    return config.measurement_signal.copy()


# ── 6.3.9 Measurement Frame Type 3 ──


def build_measurement_frame_3(config: MeasFrameConfig) -> np.ndarray:
    """Assemble Measurement Frame Type 3 (Standard §6.3.9).

    First sender:  Preamble | Sync Signal | Equalization Guard
    Second sender: Preamble | Sync Signal | Equalization Guard | Switch Interval | Measurement Signal

    Used in the initialization phase of a position measurement event group.

    :param config: Measurement frame configuration.

    :returns: Assembled frame bit/symbol sequence.
    """
    preamble = generate_preamble(config.radio_frame_type, config.symbol_rate_mhz)
    sync = config.sync_signal
    guard = equalization_guard(int(sync[-1]) if len(sync) > 0 else 0)

    if config.is_first_sender:
        return np.concatenate([preamble, sync, guard])

    switch = np.zeros(config.switch_interval_samples, dtype=np.int8)
    meas = config.measurement_signal
    return np.concatenate([preamble, sync, guard, switch, meas])


# ── 6.3.10 Measurement Frame Type 4 ──


def build_measurement_frame_4(config: MeasFrameConfig) -> np.ndarray:
    """Assemble Measurement Frame Type 4 (Standard §6.3.10).

    Identical structure for first and second senders:
    Preamble | Sync Signal | Equalization Guard | Switch Interval | Measurement Signal

    Used for initialization synchronization in UWB impulse measurement; the
    measurement signal shall be narrowband waveform measurement signal 1 or
    N=1 narrowband waveform measurement signal 2.

    :param config: Measurement frame configuration.

    :returns: Assembled frame bit/symbol sequence.
    """
    preamble = generate_preamble(config.radio_frame_type, config.symbol_rate_mhz)
    sync = config.sync_signal
    guard = equalization_guard(int(sync[-1]) if len(sync) > 0 else 0)
    switch = np.zeros(config.switch_interval_samples, dtype=np.int8)
    meas = config.measurement_signal
    return np.concatenate([preamble, sync, guard, switch, meas])


# ── 6.3.11 UWB impulse measurement frame ──


@dataclass
class UWBPulseConfig:
    """UWB impulse measurement frame configuration.

    :ivar K: Codeword length.
    :ivar L: Duty cycle factor.
    :ivar Tc: Chip duration (seconds).
    :ivar N_sync: Number of symbols in sync field; 0 omits the sync field.
    :ivar symbol_seq: Sync symbol sequence (+1/-1), length K.
    :ivar M_seg: Number of measurement sub-segments.
    :ivar N_seg: Number of CTS symbols per measurement sub-segment.
    :ivar N_gap: Number of gap symbols between measurement sub-segments.
    :ivar scramble: Scrambling SC sequence (+1/-1), length N_seg * M_seg.
        All 1s in normal mode; determined by security algorithm in secure mode.
    :ivar L_cp: Cyclic prefix chip count (secure mode).
    :ivar L_zero: Zero-padded suffix chip count (secure mode).
    :ivar N_offset: Offset chip count in secure mode; default 0 (normal mode).
    """
    K: int = 31
    L: int = 4
    Tc: float = 1e-9
    N_sync: int = 8
    symbol_seq: np.ndarray = field(default_factory=lambda: np.ones(31, dtype=np.float64))
    M_seg: int = 1
    N_seg: int = 1
    N_gap: int = 4
    scramble: np.ndarray | None = None
    L_cp: int = 0
    L_zero: int = 0
    N_offset: int = 0


def _apply_duty_cycle(symbol: np.ndarray, L: int) -> np.ndarray:
    """Zero-insert time-domain spreading of a codeword sequence with duty cycle 1/L."""
    expanded = np.zeros(len(symbol) * L, dtype=symbol.dtype)
    expanded[::L] = symbol
    return expanded


def build_uwb_sync_field(config: UWBPulseConfig) -> np.ndarray:
    """Build the UWB impulse measurement frame sync field (Standard §6.3.11.1).

    The sync field consists of N_sync repetitions of the same symbol, each
    zero-inserted for time-domain spreading.
    Total length: N_sync * K * L chips.

    :param config: UWB impulse configuration.

    :returns: Sync field chip sequence.
    """
    if config.N_sync == 0:
        return np.array([], dtype=np.float64)

    one_symbol = _apply_duty_cycle(config.symbol_seq[:config.K], config.L)
    return np.tile(one_symbol, config.N_sync)


def _build_cts_symbol(
    symbol: np.ndarray,
    L: int,
    scramble_val: float,
    L_cp: int = 0,
    L_zero: int = 0,
) -> np.ndarray:
    """Build a single CTS measurement symbol.

    Normal mode: direct zero-insertion spreading.
    Secure mode (L_cp>0 or L_zero>0): multiply by scrambling after spreading,
    then prepend cyclic prefix and append zero-padded suffix.
    """
    base = _apply_duty_cycle(symbol, L) * scramble_val

    if L_cp == 0 and L_zero == 0:
        return base

    cp = base[-L_cp:] if L_cp > 0 else np.array([], dtype=base.dtype)
    suffix = np.zeros(L_zero, dtype=base.dtype)
    return np.concatenate([cp, base, suffix])


def build_uwb_measurement_field(
    config: UWBPulseConfig,
    cts_symbol_seq: np.ndarray | None = None,
) -> np.ndarray:
    """Build the UWB impulse measurement frame measurement field (Standard §6.3.11.2).

    The measurement field consists of M_seg measurement sub-segments, each
    containing N_seg CTS symbols, separated by time gaps between adjacent
    sub-segments.

    :param config: UWB impulse configuration.
    :param cts_symbol_seq: CTS measurement symbol sequence; defaults to config.symbol_seq.

    :returns: Measurement field chip sequence.
    """
    N_cts = config.N_seg * config.M_seg
    if N_cts == 0:
        return np.array([], dtype=np.float64)

    sym = cts_symbol_seq if cts_symbol_seq is not None else config.symbol_seq[:config.K]
    scramble = config.scramble
    if scramble is None:
        scramble = np.ones(N_cts, dtype=np.float64)

    # Symbol interval (in chips)
    T_bsym = config.K * config.L
    gap_chips = config.N_gap * T_bsym - config.N_offset

    segments: list[np.ndarray] = []
    cts_idx = 0
    for seg_i in range(config.M_seg):
        if seg_i > 0 and gap_chips > 0:
            segments.append(np.zeros(gap_chips, dtype=np.float64))
        for _ in range(config.N_seg):
            cts = _build_cts_symbol(
                sym, config.L, float(scramble[cts_idx]),
                config.L_cp, config.L_zero,
            )
            segments.append(cts)
            cts_idx += 1

    return np.concatenate(segments)


def build_uwb_pulse_measurement_frame(
    config: UWBPulseConfig,
    cts_symbol_seq: np.ndarray | None = None,
) -> np.ndarray:
    """Build a complete UWB impulse measurement frame (Standard §6.3.11).

    Frame structure: Sync Field | Measurement Field

    :param config: UWB impulse configuration.
    :param cts_symbol_seq: CTS measurement symbol sequence; defaults to the sync symbol sequence.

    :returns: Complete frame chip sequence.
    """
    sync = build_uwb_sync_field(config)
    meas = build_uwb_measurement_field(config, cts_symbol_seq)
    return np.concatenate([sync, meas])
