"""Measurement link transmission and observable computation -- TXS-10002-2025 Standard §6.7/§6.8.

Implements parameter configuration, time resource scheduling, and observable
computation for narrowband frequency-hopping and UWB impulse measurement links:
  - §6.7.2/6.7.3: Measurement/sensing link parameter models
  - §6.7.4: Time resource configuration (event group scheduling)
  - §6.7.5/6.8.5: Measurement observables (ToF / angle / CIR / Range-Doppler)
"""

from __future__ import annotations

__all__ = [
    "UWB_CONFIG_TIME_GRANULARITY_TC",
    "AntennaOrderType",
    "CIRConfig",
    "CSIFeedback",
    "ChannelSpliceMode",
    "EventFrameType",
    "HoppingOrder",
    "MeasBandwidth",
    "MeasDirection",
    "MeasLinkParams",
    "NodeMeasConfig",
    "SecurityType",
    "TimeRefType",
    "UWBMeasLinkParams",
    "UWBMeasMode",
    "angle_estimate",
    "compute_csi_feedback",
    "csi_to_rx_power",
    "ds_twr_2msg",
    "ds_twr_3msg",
    "event_schedule",
    "event_start_times",
    "extract_cir",
    "range_doppler",
    "uwb_event_count_per_mode",
    "uwb_event_sender",
]


import cmath
import math
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Enumeration definitions
# ---------------------------------------------------------------------------


class MeasDirection(IntEnum):
    """Measurement direction."""
    UNIDIRECTIONAL = 0    # Unidirectional measurement
    BIDIRECTIONAL = 1     # Bidirectional measurement


class HoppingOrder(IntEnum):
    """Frequency hopping order (§6.7.2)."""
    LOW_TO_HIGH = 0       # Channel number ascending
    HIGH_TO_LOW = 1       # Channel number descending
    ALGORITHMIC = 2       # Algorithmic hopping


class MeasBandwidth(IntEnum):
    """Measurement signal bandwidth (§6.7.2)."""
    BW_1MHZ = 0
    BW_2MHZ = 1
    BW_4MHZ = 2


class SecurityType(IntEnum):
    """Security type."""
    NONE = 0
    SECURE = 1


class TimeRefType(IntEnum):
    """Initial time reference type (§6.8.5.4)."""
    FIRST_PATH = 0        # First path arrival time
    STRONGEST_PATH = 1    # Strongest path arrival time
    TX_TIME = 2           # Signal transmission time


class AntennaOrderType(IntEnum):
    """Antenna-pair ordering type (§6.7.2)."""
    SEQUENTIAL = 0
    RANDOM = 1


class EventFrameType(IntEnum):
    """Frame type transmitted within an event."""
    INIT = 0              # Initialization phase event
    TYPE_1 = 1            # Measurement frame type 1
    TYPE_2 = 2            # Measurement frame type 2


# ---------------------------------------------------------------------------
# 6.7.2/6.7.3 Measurement/sensing link parameters
# ---------------------------------------------------------------------------


@dataclass
class NodeMeasConfig:
    """Measurement parameters for a single node."""
    sync_signal_type: int = 0       # Sync signal type
    sync_signal_length: int = 64    # Sync signal length
    meas_signal_length: int = 128   # Measurement sequence length
    switch_interval_us: float = 0   # Sync-to-measurement switching interval (us)
    ft1_duration_us: float = 200    # Measurement frame type 1 TX duration (us)
    ft2_duration_us: float = 100    # Measurement frame type 2 TX duration (us)
    security_type: SecurityType = SecurityType.NONE
    antenna_count: int = 1


@dataclass
class MeasLinkParams:
    """Measurement/sensing link parameters (§6.7.2/§6.7.3)."""
    # Event group timing parameters
    event_group_start_us: float = 0       # Event group start time (us)
    event_group_period_us: float = 10000  # Event group period (us)
    ft1_inter_event_us: float = 500       # Inter-event interval for type 1 (us)
    ft2_inter_event_us: float = 300       # Inter-event interval for type 2 (us)
    init_inter_event_us: float = 400      # Inter-event interval in init phase (us)
    intra_event_us: float = 100           # Intra-event interval (us)
    inter_event_us: float = 200           # Inter-event interval (us)
    inter_group_us: float = 1000          # Inter-group interval (us)
    event_count: int = 4                  # Total events per event group
    ft1_period: int = 2                   # Period of type 1 events
    has_init_phase: bool = False          # Whether an initialization phase exists

    # Direction and frequency hopping
    direction: MeasDirection = MeasDirection.UNIDIRECTIONAL
    first_sender: int = 0                 # First-sender indicator (0 = configurator transmits first)
    hopping_order: HoppingOrder = HoppingOrder.LOW_TO_HIGH
    bandwidth: MeasBandwidth = MeasBandwidth.BW_1MHZ
    init_channel: int = 0                 # Initialization channel number

    # First-sender / second-sender node configuration
    first_node: NodeMeasConfig = field(default_factory=NodeMeasConfig)
    second_node: NodeMeasConfig = field(default_factory=NodeMeasConfig)

    # Multi-antenna parameters
    antenna_switch_interval_us: float = 10  # Antenna switching interval (us)
    first_sub_signal_length: int = 0        # First sub-measurement signal length
    antenna_order_type: AntennaOrderType = AntennaOrderType.SEQUENTIAL
    antenna_random_k: int = 0               # Antenna random number bit width

    # Security
    security_random_seed: int = 0

    @property
    def has_multi_antenna(self) -> bool:
        return (self.first_node.antenna_count > 1
                or self.second_node.antenna_count > 1)


# ---------------------------------------------------------------------------
# 6.7.4 Time resource configuration
# ---------------------------------------------------------------------------


def event_schedule(params: MeasLinkParams) -> list[tuple[int, EventFrameType]]:
    """Generate the event schedule sequence within an event group.

    :param params: Measurement link parameters.

    :returns: List of (event_index, frame_type) tuples.
    """
    schedule: list[tuple[int, EventFrameType]] = []

    for idx in range(params.event_count):
        if params.has_init_phase and idx == 0:
            schedule.append((idx, EventFrameType.INIT))
            continue

        effective_idx = idx

        if params.ft1_period == 0:
            # All events are Type 2
            schedule.append((idx, EventFrameType.TYPE_2))
        elif params.ft1_period == 1:
            schedule.append((idx, EventFrameType.TYPE_1))
        else:
            # Index 0 is reserved for INIT; remaining events follow ft1_period
            if params.has_init_phase:
                # Index 0 is already INIT; check if effective_idx is a multiple of ft1_period
                if effective_idx % params.ft1_period == 0:
                    schedule.append((idx, EventFrameType.TYPE_1))
                else:
                    schedule.append((idx, EventFrameType.TYPE_2))
            else:
                if effective_idx % params.ft1_period == 0:
                    schedule.append((idx, EventFrameType.TYPE_1))
                else:
                    schedule.append((idx, EventFrameType.TYPE_2))

    return schedule


def event_start_times(
    params: MeasLinkParams,
    group_index: int = 0,
) -> list[float]:
    """Compute the start times (us) of each event within an event group.

    :param params: Measurement link parameters.
    :param group_index: Event group index.

    :returns: List of event start times (us).
    """
    schedule = event_schedule(params)
    group_offset = (params.event_group_start_us
                    + group_index * params.event_group_period_us)

    times: list[float] = []
    current = group_offset

    for i, (_, ft) in enumerate(schedule):
        times.append(current)
        if i < len(schedule) - 1:
            if ft == EventFrameType.INIT:
                gap = params.init_inter_event_us
            elif ft == EventFrameType.TYPE_1:
                gap = params.ft1_inter_event_us
            else:
                gap = params.ft2_inter_event_us
            current += gap

    return times


# ---------------------------------------------------------------------------
# 6.8.5.1 Double-sided two-message observable (DS-TWR 2-message)
# ---------------------------------------------------------------------------


def ds_twr_2msg(ra: float, db: float) -> float:
    """Double-sided two-message time-of-flight estimation (§6.8.5.1).

    :param ra: Round-trip time difference measured by the first sender, Ra = Ra2 - Ra1.
    :param db: Processing time difference measured by the second sender, Db = Db2 - Db1.

    :returns: One-way time-of-flight estimate T_prop (same time unit as ra/db).
    """
    return 0.5 * (ra - db)


# ---------------------------------------------------------------------------
# 6.8.5.2 Double-sided three-message observable (DS-TWR 3-message)
# ---------------------------------------------------------------------------


def ds_twr_3msg(ra: float, rb: float, da: float, db: float) -> float:
    """Double-sided three-message time-of-flight estimation (§6.8.5.2).

    :param ra: First sender Ra = Ra2 - Ra1.
    :param rb: Second sender Rb = Rb2 - Rb1.
    :param da: First sender Da = Da2 - Da1.
    :param db: Second sender Db = Db2 - Db1.

    :returns: One-way time-of-flight estimate T_prop.
    """
    numerator = ra * rb - da * db
    denominator = ra + rb + da + db
    if denominator == 0:
        return 0.0
    return numerator / denominator


# ---------------------------------------------------------------------------
# 6.8.5.3 Angle observable (AoA/AoD)
# ---------------------------------------------------------------------------


def angle_estimate(
    delta_phi: float,
    wavelength: float,
    antenna_spacing: float,
) -> float:
    """Estimate Angle of Arrival / Angle of Departure from phase difference (§6.8.5.3).

    :param delta_phi: Carrier phase difference between two receive/transmit antennas (rad).
    :param wavelength: Signal wavelength (m).
    :param antenna_spacing: Antenna spacing (m).

    :returns: Estimated angle (rad), in [0, pi].
    """
    cos_val = (delta_phi * wavelength) / (2.0 * math.pi * antenna_spacing)
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.acos(cos_val)


# ---------------------------------------------------------------------------
# 6.8.5.4 Channel Impulse Response observable (CIR)
# ---------------------------------------------------------------------------


@dataclass
class CIRConfig:
    """Channel impulse response measurement configuration."""
    time_ref: TimeRefType = TimeRefType.FIRST_PATH
    delay_offset_ns: float = 0.0      # Multipath delay offset (ns)
    delay_length_ns: float = 100.0    # Multipath delay indication length (ns)
    sample_rate_hz: float = 499.2e6   # Time-domain sampling frequency


def extract_cir(
    rx_signal: NDArray[np.complex128],
    config: CIRConfig,
    ref_sample: int = 0,
) -> NDArray[np.complex128]:
    """Extract the Channel Impulse Response (CIR) observable from a received signal (§6.8.5.4).

    :param rx_signal: Received time-domain IQ signal.
    :param config: CIR measurement configuration.
    :param ref_sample: Sample index corresponding to the reference time point.

    :returns: Extracted CIR (I+jQ complex array).
    """
    samples_per_ns = config.sample_rate_hz / 1e9
    offset_samples = int(config.delay_offset_ns * samples_per_ns)
    length_samples = max(1, int(config.delay_length_ns * samples_per_ns))

    start = ref_sample + offset_samples
    start = max(0, start)
    end = min(len(rx_signal), start + length_samples)

    return rx_signal[start:end].copy()


# ---------------------------------------------------------------------------
# 6.8.5.5 Range-Doppler observable
# ---------------------------------------------------------------------------


def range_doppler(
    cir_frames: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    """Compute the Range-Doppler observable (§6.8.5.5).

    Performs an FFT across the slow-time dimension over multi-frame CIR data to
    obtain the Range-Doppler map.

    :param cir_frames: Multi-frame CIR data of shape (n_frames, n_delay_bins).

    :returns: Range-Doppler matrix of shape (n_frames, n_delay_bins).
    """
    if cir_frames.ndim == 1:
        return np.fft.fft(cir_frames)
    # Perform FFT along the frame dimension (slow time, axis=0)
    return np.fft.fft(cir_frames, axis=0)


# ---------------------------------------------------------------------------
# CSI feedback quantization (6.7.5)
# ---------------------------------------------------------------------------


@dataclass
class CSIFeedback:
    """Channel State Information (CSI) feedback (§6.7.5).

    Rx signal power (dBm) = 20*lg(abs(relative_iq / 1024)) + ref_power_dbm
    """
    ref_power_dbm: float         # Reference received power (dBm)
    relative_iq: complex         # Relative IQ value (linear complex)


def compute_csi_feedback(
    rx_power_dbm: float,
    channel_iq: complex,
) -> CSIFeedback:
    """Generate CSI feedback from received power and estimated channel IQ.

    :param rx_power_dbm: Received signal power (dBm).
    :param channel_iq: Complex IQ value from channel estimation.

    :returns: CSIFeedback instance.
    """
    iq_mag = abs(channel_iq)
    if iq_mag < 1e-30:
        return CSIFeedback(ref_power_dbm=rx_power_dbm, relative_iq=0j)

    # Choose ref_power to maximize relative_iq quantization precision
    # Standard: rx_power = 20*lg(|rel_iq|/1024) + ref_power
    # Set ref_power = rx_power so |rel_iq| = 1024
    # Preserve phase: rel_iq = 1024 * exp(j*angle)
    phase = cmath.phase(channel_iq)
    relative_iq = 1024.0 * cmath.exp(1j * phase)

    return CSIFeedback(
        ref_power_dbm=rx_power_dbm,
        relative_iq=relative_iq,
    )


def csi_to_rx_power(feedback: CSIFeedback) -> float:
    """Recover received signal power from CSI feedback.

    :param feedback: CSI feedback data.

    :returns: Received signal power (dBm).
    """
    iq_mag = abs(feedback.relative_iq)
    if iq_mag < 1e-30:
        return feedback.ref_power_dbm - 200.0
    return 20.0 * math.log10(iq_mag / 1024.0) + feedback.ref_power_dbm


# ---------------------------------------------------------------------------
# 6.8.3/6.8.4 UWB impulse measurement link parameters and configuration
# ---------------------------------------------------------------------------


class UWBMeasMode(IntEnum):
    """UWB impulse measurement mode (§6.8.1)."""
    ONE_WAY = 0           # One-way
    DS_TWR_2MSG = 1       # Double-sided two-message
    DS_TWR_3MSG = 2       # Double-sided three-message


class ChannelSpliceMode(IntEnum):
    """Channel splicing mode (§6.8.3)."""
    NONE = 0              # No splicing
    OVERLAP = 1           # Overlapping
    CONTINUOUS = 2        # Continuous
    NON_CONTINUOUS = 3    # Non-continuous


UWB_CONFIG_TIME_GRANULARITY_TC = 256  # UWB impulse configuration time granularity = 256*Tc


@dataclass
class UWBMeasLinkParams:
    """UWB impulse measurement link parameters (§6.8.3/§6.8.4)."""
    mode: UWBMeasMode = UWBMeasMode.DS_TWR_2MSG
    event_group_period_us: float = 10000
    event_count: int = 4
    intra_event_us: float = 100         # Intra-event interval
    inter_event_us: float = 500         # Inter-event interval
    inter_group_us: float = 2000        # Inter-group interval
    first_sender: int = 0               # 0 = configurator transmits first
    alternate_sender: bool = False      # Alternating first-sender flag

    # Channels
    channels: list[int] = field(default_factory=lambda: [0])
    splice_mode: ChannelSpliceMode = ChannelSpliceMode.NONE

    # Symbols
    code_length: int = 31              # Codeword length
    cyclic_shift: int = 0              # Codeword cyclic shift

    # Multi-antenna
    tx_antenna_count: int = 1
    rx_antenna_count: int = 1
    antenna_switch_start_seg: int = 0  # Starting measurement sub-segment for antenna switching
    sub_segment_gap_us: float = 5.0    # Gap between measurement sub-segments

    # Security
    secure_mode: bool = False

    # Aggregated reporting
    aggregate_events: int = 1          # Number of events aggregated before reporting

    @property
    def total_antenna_pairs(self) -> int:
        return self.tx_antenna_count * self.rx_antenna_count


def uwb_event_sender(
    params: UWBMeasLinkParams,
    event_index: int,
) -> int:
    """Determine which node transmits first in the specified event.

    :param params: UWB measurement parameters.
    :param event_index: Event index.

    :returns: 0 = configurator transmits first, 1 = peer transmits first.
    """
    if not params.alternate_sender:
        return params.first_sender
    return (params.first_sender + event_index) % 2


def uwb_event_count_per_mode(mode: UWBMeasMode) -> int:
    """Number of UWB frames contained in each measurement event."""
    if mode == UWBMeasMode.ONE_WAY:
        return 1
    if mode == UWBMeasMode.DS_TWR_2MSG:
        return 2
    return 3  # DS_TWR_3MSG
