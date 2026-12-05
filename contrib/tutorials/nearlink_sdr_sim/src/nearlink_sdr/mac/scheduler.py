"""Timing Scheduler -- TXS-10002-2025 Standard 6.3/6.6/7.2.

Manages SLE system base time slots, scheduling time slots, superframe structure,
and event group scheduling:

- System base time slot (Tsys = 125 μs, 30-bit counter)
- System scheduling time slot (Tschedule = k × 25 μs, k ∈ {1,2,3,4,5})
- Superframe: time resources between two adjacent SMFs
- Event group: container of multiple events, repeating at the event group period
- Time slice: scheduled time block within a superframe (offset + duration + period + repeat count)
"""

from __future__ import annotations

__all__ = [
    "EventGroupScheduler",
    "EventTimingParams",
    "LinkScheduleEntry",
    "MultiLevelInterval",
    "ScheduleManager",
    "ScheduleSlotType",
    "SleepClockAccuracy",
    "SlotCounter",
    "SmfScheduleConfig",
    "Superframe",
    "TimeSlice",
    "TxRxIntervalType",
    "schedule_slot_us",
    "tx_rx_interval_us",
]


import logging
from dataclasses import dataclass, field
from enum import IntEnum

log = logging.getLogger(__name__)

# ── Time Constants ──

TSYS_US: int = 125
"""Fixed duration of the system base time slot (μs)."""

SLOT_COUNTER_BITS: int = 30
"""Bit width of the slot counter."""

SLOT_COUNTER_MAX: int = (1 << SLOT_COUNTER_BITS) - 1
"""Maximum value of the slot counter (30 bits)."""


class ScheduleSlotType(IntEnum):
    """System scheduling time slot type enumeration (3 bits, Standard 6.3.1)."""
    T_25US = 0    # 25 μs
    T_50US = 1    # 50 μs
    T_75US = 2    # 75 μs
    T_100US = 3   # 100 μs
    T_125US = 4   # 125 μs (default)


# Scheduling slot type -> actual value in microseconds
_SCHEDULE_SLOT_US: dict[int, int] = {
    ScheduleSlotType.T_25US: 25,
    ScheduleSlotType.T_50US: 50,
    ScheduleSlotType.T_75US: 75,
    ScheduleSlotType.T_100US: 100,
    ScheduleSlotType.T_125US: 125,
}


def schedule_slot_us(slot_type: int) -> int:
    """Convert scheduling slot type enum to microseconds."""
    return _SCHEDULE_SLOT_US.get(slot_type, 125)


class SleepClockAccuracy(IntEnum):
    """Sleep clock accuracy enumeration (3 bits)."""
    PPM_251_500 = 0
    PPM_151_250 = 1
    PPM_101_150 = 2
    PPM_76_100 = 3
    PPM_51_75 = 4
    PPM_31_50 = 5
    PPM_21_30 = 6
    PPM_0_20 = 7


# ── Slot Counter ──


@dataclass
class SlotCounter:
    """30-bit system slot counter.

    With Tsys = 125 μs as the minimum increment unit, 30 bits span ~37.3 hours.

    :ivar value: Current counter value (0 to 2^30 - 1).
    """
    value: int = 0

    def advance(self, slots: int = 1) -> int:
        """Advance by the specified number of slots with automatic wrap-around."""
        self.value = (self.value + slots) & SLOT_COUNTER_MAX
        return self.value

    def time_us(self) -> int:
        """Absolute time corresponding to the current counter value (μs)."""
        return self.value * TSYS_US

    def set_from_us(self, us: int) -> None:
        """Set counter from microseconds (floored to slot boundary)."""
        self.value = (us // TSYS_US) & SLOT_COUNTER_MAX

    def distance_to(self, target: int) -> int:
        """Compute distance to the target slot (accounting for wrap-around)."""
        return (target - self.value) & SLOT_COUNTER_MAX

    def __int__(self) -> int:
        return self.value


# ── Event Timing Parameters ──


@dataclass
class EventTimingParams:
    """Event group timing parameters (Standard 7.1.4.3, Tables 29/30).

    All periods are in scheduling slots; intervals are in μs.
    """
    event_group_period: int = 0      # Event group period (16 bits, scheduling slots)
    event_period: int = 0            # Event period (16 bits, scheduling slots; 0=determined by interval)
    intra_event_interval: int = 0    # Intra-event interval (16 bits, μs)
    inter_event_interval: int = 0    # Inter-event / inter-event-group interval (16 bits, μs)
    event_count: int = 0             # Total number of events (8 bits, 0=dynamic)
    schedule_slot_type: int = ScheduleSlotType.T_125US  # Scheduling slot type (3 bits)
    first_tx: bool = True            # First-TX indication (True=first TX, False=second TX)
    tx_max_offset: int = 0           # Max time offset for first-TX link (9 bits, base slots)
    rx_max_offset: int = 0           # Max time offset for second-TX link (9 bits, base slots)
    tx_max_pdu: int = 251            # Max PDU size for first-TX link (11 bits, bytes)
    rx_max_pdu: int = 251            # Max PDU size for second-TX link (11 bits, bytes)
    delay_period: int = 0            # Delay period (16 bits, event group periods)
    supervision_timeout: int = 100   # Supervision timeout (16 bits, 10 ms units)

    @property
    def schedule_slot_us(self) -> int:
        """Current scheduling slot duration in microseconds."""
        return schedule_slot_us(self.schedule_slot_type)

    @property
    def event_group_period_us(self) -> int:
        """Event group period (μs)."""
        return self.event_group_period * self.schedule_slot_us

    @property
    def event_period_us(self) -> int:
        """Event period (μs); when 0, determined by inter-event interval."""
        return self.event_period * self.schedule_slot_us

    @property
    def supervision_timeout_us(self) -> int:
        """Supervision timeout (μs)."""
        return self.supervision_timeout * 10_000

    @property
    def max_event_duration_us(self) -> int:
        """Maximum duration of a single event (μs)."""
        return (self.tx_max_offset + self.rx_max_offset + 1) * TSYS_US


# ── Time Slice ──


@dataclass
class TimeSlice:
    """Time slice configuration within a superframe (Standard 6.6.2.2).

    Describes the time resource allocation of a link within a superframe.

    :ivar offset: Offset relative to the SMF start point (scheduling slots).
    :ivar duration: Time slice duration (scheduling slots).
    :ivar period: Time slice repetition period (scheduling slots).
    :ivar repeat_count: Time slice repetition count.
    """
    offset: int = 0
    duration: int = 0
    period: int = 0
    repeat_count: int = 1

    def absolute_intervals(
        self, slot_us: int
    ) -> list[tuple[int, int]]:
        """Compute all expanded absolute time intervals for this time slice.

        :param slot_us: Scheduling slot duration in microseconds.

        :returns: List of time intervals [(start_us, end_us), ...].
        """
        intervals: list[tuple[int, int]] = []
        for i in range(self.repeat_count):
            start = (self.offset + i * self.period) * slot_us
            end = start + self.duration * slot_us
            intervals.append((start, end))
        return intervals


# ── SMF Schedule Signaling ──


@dataclass
class SmfScheduleConfig:
    """SMF schedule signaling parameters (Standard 6.6.2.1).

    :ivar effective_slot: Signaling effective slot (32 bits, base slots).
    :ivar smf_interval: Interval between two SMFs (16 bits, base slots).
    :ivar frame_type: Radio frame type indication (4 bits).
    :ivar bandwidth: Bandwidth indication (2 bits, 0=1M/1=2M/2=4M).
    :ivar pilot_density: Pilot density indication (2 bits).
    :ivar channel_count: Number of available channels (8 bits).
    :ivar channel_table: Frequency channel table.
    """
    effective_slot: int = 0
    smf_interval: int = 800          # 800 × 125 μs = 100 ms
    frame_type: int = 2              # FT2
    bandwidth: int = 0               # 1 MHz
    pilot_density: int = 0           # 4:1
    channel_count: int = 0
    channel_table: bytes = b""

    @property
    def smf_interval_us(self) -> int:
        """SMF interval (μs)."""
        return self.smf_interval * TSYS_US


# ── Link Schedule Entry ──


@dataclass
class LinkScheduleEntry:
    """Link signaling: time resource configuration of a link within a superframe (Standard 6.6.2.2).

    :ivar link_id: Logical link identifier (24 bits).
    :ivar effective_slot: Signaling effective slot (32 bits, base slots).
    :ivar period_factor: Link period factor (8 bits).
    :ivar schedule_slot_type: Scheduling slot length (3 bits).
    :ivar time_slices: List of time slice configurations.
    """
    link_id: int = 0
    effective_slot: int = 0
    period_factor: int = 1
    schedule_slot_type: int = ScheduleSlotType.T_125US
    time_slices: list[TimeSlice] = field(default_factory=list)


# ── Superframe Management ──


@dataclass
class Superframe:
    """Superframe: time resources between two adjacent SMFs.

    Manages link scheduling, active region, and low-power region partitioning
    within an SMF period.

    :ivar smf_config: SMF scheduling parameters.
    :ivar link_entries: Registered link schedule entries.
    """
    smf_config: SmfScheduleConfig = field(default_factory=SmfScheduleConfig)
    link_entries: list[LinkScheduleEntry] = field(default_factory=list)

    @property
    def duration_us(self) -> int:
        """Superframe duration (μs)."""
        return self.smf_config.smf_interval_us

    @property
    def duration_slots(self) -> int:
        """Superframe duration (number of base slots)."""
        return self.smf_config.smf_interval

    def add_link(self, entry: LinkScheduleEntry) -> None:
        """Register time resource configuration for a link."""
        # Remove existing entry with the same link_id
        self.link_entries = [
            e for e in self.link_entries if e.link_id != entry.link_id
        ]
        self.link_entries.append(entry)
        log.debug(
            "Link 0x%06X registered with %d time slice(s)",
            entry.link_id, len(entry.time_slices),
        )

    def remove_link(self, link_id: int) -> bool:
        """Remove scheduling configuration for a link."""
        before = len(self.link_entries)
        self.link_entries = [
            e for e in self.link_entries if e.link_id != link_id
        ]
        return len(self.link_entries) < before

    def get_link(self, link_id: int) -> LinkScheduleEntry | None:
        """Look up a schedule entry by link identifier."""
        for entry in self.link_entries:
            if entry.link_id == link_id:
                return entry
        return None

    def active_region_us(self) -> tuple[int, int]:
        """Compute active region (from SMF start to the end of the last time slice).

        :returns: (start_us, end_us) active region. start_us is always 0 (SMF start).
        """
        if not self.link_entries:
            return (0, 0)
        max_end = 0
        for entry in self.link_entries:
            slot_us = schedule_slot_us(entry.schedule_slot_type)
            for ts in entry.time_slices:
                for _start, end in ts.absolute_intervals(slot_us):
                    max_end = max(max_end, end)
        return (0, max_end)

    def check_conflicts(self) -> list[tuple[int, int, int, int]]:
        """Detect time slice conflicts.

        :returns: List of conflicts [(link_id_a, link_id_b, overlap_start, overlap_end), ...].
        """
        # Expand all time slices
        all_intervals: list[tuple[int, int, int]] = []  # (start, end, link_id)
        for entry in self.link_entries:
            slot_us = schedule_slot_us(entry.schedule_slot_type)
            for ts in entry.time_slices:
                for start, end in ts.absolute_intervals(slot_us):
                    all_intervals.append((start, end, entry.link_id))

        all_intervals.sort()
        conflicts: list[tuple[int, int, int, int]] = []
        for i in range(len(all_intervals)):
            for j in range(i + 1, len(all_intervals)):
                s_a, e_a, lid_a = all_intervals[i]
                s_b, e_b, lid_b = all_intervals[j]
                if s_b >= e_a:
                    break  # Subsequent intervals cannot overlap
                # s_b < e_a, overlap exists
                overlap_start = max(s_a, s_b)
                overlap_end = min(e_a, e_b)
                conflicts.append((lid_a, lid_b, overlap_start, overlap_end))
        return conflicts


# ── Event Group Scheduler ──


@dataclass
class EventGroupScheduler:
    """Event group scheduler.

    Manages timing calculations for event groups on a link and generates
    event schedules from event group parameters.

    :ivar timing: Event timing parameters.
    :ivar anchor_slot: Anchor slot (base slot sequence number).
    :ivar anchor_offset_us: Event group start offset (μs).
    """
    timing: EventTimingParams = field(default_factory=EventTimingParams)
    anchor_slot: int = 0
    anchor_offset_us: int = 0

    def anchor_time_us(self) -> int:
        """Absolute anchor time (μs)."""
        return self.anchor_slot * TSYS_US + self.anchor_offset_us

    def event_start_times(
        self, group_index: int = 0
    ) -> list[int]:
        """Compute the start time of each event within the specified event group.

        :param group_index: Index of the event group (0-based).

        :returns: List of event start times (μs, absolute time).
        """
        t = self.timing
        slot_us = t.schedule_slot_us
        group_start = (
            self.anchor_time_us()
            + group_index * t.event_group_period * slot_us
        )

        count = t.event_count if t.event_count > 0 else 1
        times: list[int] = []
        for i in range(count):
            if t.event_period > 0:
                event_offset = i * t.event_period * slot_us
            else:
                event_offset = i * t.inter_event_interval
            times.append(group_start + event_offset)
        return times

    def tx_window(
        self, event_start_us: int
    ) -> tuple[int, int]:
        """Compute the first-TX window interval within an event.

        :param event_start_us: Event start time (μs).

        :returns: (start_us, end_us) first-TX window interval.
        """
        t = self.timing
        tx_dur = (t.tx_max_offset + 1) * TSYS_US
        return (event_start_us, event_start_us + tx_dur)

    def rx_window(
        self, event_start_us: int
    ) -> tuple[int, int]:
        """Compute the second-TX (RX) window interval within an event.

        :param event_start_us: Event start time (μs).

        :returns: (start_us, end_us) second-TX (RX) window interval.
        """
        t = self.timing
        tx_dur = (t.tx_max_offset + 1) * TSYS_US
        rx_start = event_start_us + tx_dur + t.intra_event_interval
        rx_dur = (t.rx_max_offset + 1) * TSYS_US
        return (rx_start, rx_start + rx_dur)

    def event_schedule(
        self, group_index: int = 0
    ) -> list[dict[str, int | tuple[int, int]]]:
        """Generate the complete event schedule.

        Returns the start time, TX window, and RX window for each event.

        :param group_index: Event group index.

        :returns: [{"event_start": int, "tx_window": (s, e), "rx_window": (s, e)}, ...]
        """
        return [
            {
                "event_start": start,
                "tx_window": self.tx_window(start),
                "rx_window": self.rx_window(start),
            }
            for start in self.event_start_times(group_index)
        ]

    def next_event_group_start(
        self, current_us: int
    ) -> int:
        """Compute the start time of the next event group.

        :param current_us: Current time (μs).

        :returns: Next event group start time (μs).
        """
        anchor = self.anchor_time_us()
        period = self.timing.event_group_period_us
        if period <= 0:
            return anchor

        if current_us <= anchor:
            return anchor

        elapsed = current_us - anchor
        groups_passed = elapsed // period
        next_start = anchor + (groups_passed + 1) * period
        return next_start


# ── TX/RX Interval Management ──


class TxRxIntervalType(IntEnum):
    """TX/RX interval type enumeration (4 bits, Standard 7.2.1)."""
    INTERVAL_125US = 0x0
    INTERVAL_100US = 0x1
    INTERVAL_75US = 0x2
    INTERVAL_50US = 0x3
    INTERVAL_25US = 0x4


_TX_RX_INTERVAL_US: dict[int, int] = {
    TxRxIntervalType.INTERVAL_125US: 125,
    TxRxIntervalType.INTERVAL_100US: 100,
    TxRxIntervalType.INTERVAL_75US: 75,
    TxRxIntervalType.INTERVAL_50US: 50,
    TxRxIntervalType.INTERVAL_25US: 25,
}


def tx_rx_interval_us(interval_type: int) -> int:
    """Convert TX/RX interval type to microseconds."""
    return _TX_RX_INTERVAL_US.get(interval_type, 125)


@dataclass
class MultiLevelInterval:
    """31-level multi-level TX/RX interval (Standard 7.2.2).

    Polar code segments [00001]~[11111] each correspond to an 8-bit interval value (μs).

    :ivar levels: 31 interval values (μs); indices 0-30 correspond to levels 1-31.
    """
    levels: list[int] = field(default_factory=lambda: [125] * 31)

    def get(self, level: int) -> int:
        """Get interval for the specified level (μs). level is 1-based."""
        if 1 <= level <= 31:
            return self.levels[level - 1]
        return 125

    def set(self, level: int, value_us: int) -> None:
        """Set interval for the specified level."""
        if 1 <= level <= 31:
            self.levels[level - 1] = value_us & 0xFF

    def pack(self) -> bytes:
        """Serialize into 31 bytes."""
        return bytes(v & 0xFF for v in self.levels)

    @classmethod
    def unpack(cls, data: bytes) -> MultiLevelInterval:
        """Deserialize from 31 bytes."""
        if len(data) < 31:
            raise ValueError("Insufficient data: expected 31 bytes")
        return cls(levels=list(data[:31]))


# ── Unified Schedule Manager ──


@dataclass
class ScheduleManager:
    """Unified schedule manager.

    Integrates superframe management, event group scheduling, and TX/RX
    interval control to provide a unified interface for link time resources.

    :ivar superframe: Superframe structure.
    :ivar event_schedulers: Event group schedulers indexed by link_id.
    :ivar slot_counter: Global slot counter.
    :ivar tx_rx_interval: Current TX/RX interval type.
    :ivar multi_interval: Multi-level TX/RX interval configuration.
    """
    superframe: Superframe = field(default_factory=Superframe)
    event_schedulers: dict[int, EventGroupScheduler] = field(
        default_factory=dict
    )
    slot_counter: SlotCounter = field(default_factory=SlotCounter)
    tx_rx_interval: int = TxRxIntervalType.INTERVAL_125US
    multi_interval: MultiLevelInterval = field(
        default_factory=MultiLevelInterval
    )

    def configure_smf(self, config: SmfScheduleConfig) -> None:
        """Configure SMF scheduling parameters."""
        self.superframe.smf_config = config
        log.info(
            "SMF configured: interval=%d slots (%d μs), frame_type=%d",
            config.smf_interval, config.smf_interval_us, config.frame_type,
        )

    def register_link(
        self,
        link_id: int,
        timing: EventTimingParams,
        time_slices: list[TimeSlice] | None = None,
        anchor_slot: int = 0,
        anchor_offset_us: int = 0,
    ) -> None:
        """Register a link and configure event group scheduling.

        :param link_id: Logical link identifier.
        :param timing: Event timing parameters.
        :param time_slices: List of time slices within the superframe (optional).
        :param anchor_slot: Event group anchor slot.
        :param anchor_offset_us: Event group start offset (μs).
        """
        # Create event group scheduler
        self.event_schedulers[link_id] = EventGroupScheduler(
            timing=timing,
            anchor_slot=anchor_slot,
            anchor_offset_us=anchor_offset_us,
        )

        # Register superframe time slices
        if time_slices:
            entry = LinkScheduleEntry(
                link_id=link_id,
                effective_slot=self.slot_counter.value,
                schedule_slot_type=timing.schedule_slot_type,
                time_slices=time_slices,
            )
            self.superframe.add_link(entry)

    def unregister_link(self, link_id: int) -> None:
        """Unregister link schedule."""
        self.event_schedulers.pop(link_id, None)
        self.superframe.remove_link(link_id)

    def get_event_schedule(
        self, link_id: int, group_index: int = 0
    ) -> list[dict[str, int | tuple[int, int]]] | None:
        """Get the event schedule for the specified link."""
        sched = self.event_schedulers.get(link_id)
        if sched is None:
            return None
        return sched.event_schedule(group_index)

    def next_smf_slot(self) -> int:
        """Compute the next SMF slot number."""
        interval = self.superframe.smf_config.smf_interval
        if interval <= 0:
            return self.slot_counter.value
        current = self.slot_counter.value
        effective = self.superframe.smf_config.effective_slot
        if current <= effective:
            return effective
        elapsed = current - effective
        periods = elapsed // interval
        return (effective + (periods + 1) * interval) & SLOT_COUNTER_MAX

    def advance_time(self, slots: int) -> int:
        """Advance the global clock."""
        return self.slot_counter.advance(slots)

    def update_tx_rx_interval(self, interval_type: int) -> int:
        """Update TX/RX interval type.

        :returns: Updated interval duration (μs).
        """
        self.tx_rx_interval = interval_type
        return tx_rx_interval_us(interval_type)

    def check_supervision_timeout(self, link_id: int) -> bool:
        """Check whether the link has timed out.

        Determines whether the current time exceeds anchor + supervision timeout
        based on the event group scheduler's timeout parameter.

        :returns: True if timed out.
        """
        sched = self.event_schedulers.get(link_id)
        if sched is None:
            return False
        timeout_us = sched.timing.supervision_timeout_us
        anchor_us = sched.anchor_time_us()
        current_us = self.slot_counter.time_us()
        return (current_us - anchor_us) > timeout_us
