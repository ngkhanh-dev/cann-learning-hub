"""System Management Frame (SMF) Transmission Scheduling — TXS-10002-2025 Standard 6.6.3.

Implements SMF self-scheduling logic:
  - 6.6.3.1.1  Start scheduling via access: extract SMF configuration parameters from basic access info
  - 6.6.3.1.2  Start scheduling via broadcast: extract SMF configuration parameters from extended broadcast frames
  - Periodic SMF transmission schedule
  - SMF frame construction (including schedule signaling + link signaling + offset signaling)
"""

from __future__ import annotations

__all__ = [
    "SMFActivationSource",
    "SMFScheduleParams",
    "SMFTransmission",
    "SMFTransmitScheduler",
    "smf_params_from_access",
    "smf_params_from_broadcast",
]


import logging
from dataclasses import dataclass, field
from enum import IntEnum

from nearlink_sdr.mac.smf import (
    LinkSignaling,
    OffsetSignaling,
    OffsetUnit,
    ScheduleSignaling,
    SegmentIndication,
    SMFHeader,
    SystemManagementFrame,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SMF Scheduling Activation Source
# ---------------------------------------------------------------------------
class SMFActivationSource(IntEnum):
    """SMF scheduling activation source (6.6.3.1)."""
    ACCESS = 0        # Activated via access (6.6.3.1.1)
    BROADCAST = 1     # Activated via broadcast (6.6.3.1.2)


# ---------------------------------------------------------------------------
# SMF Scheduling Configuration
# ---------------------------------------------------------------------------
@dataclass
class SMFScheduleParams:
    """Full SMF scheduling parameters extracted from access or broadcast procedures.

    When activated via access, these parameters come from basic access info in
    access request/response frames; when activated via broadcast, they come from
    the SMF activation info in extended broadcast frames (7.1.4.7).
    """
    source: SMFActivationSource = SMFActivationSource.ACCESS
    baseline_slot: int = 0       # SMF baseline slot / start slot
    offset_us: int = 0           # Time offset to start SMF (us)
    interval: int = 800          # SMF interval (base slot units)
    llid: int = 0x000001         # SMF logical link identifier
    access_addr: int = 0         # Access address (broadcast mode only)
    frame_type: int = 0          # Radio frame type (4 bits)
    bandwidth: int = 0           # Bandwidth indication (0=1M, 1=2M, 2=4M)
    pilot_density: int = 0       # Pilot density (0=4:1, 1=8:1, 2=16:1, 3=none)
    channel_count: int = 3       # Number of available channels
    channel_table: bytes = b"\x00\x01\x02"  # Frequency-hopping channel table


def smf_params_from_access(
    smf_baseline_slot: int,
    smf_offset: int,
    smf_link_id: int,
    smf_period: int,
    smf_frame_type: int,
    smf_bandwidth: int,
    smf_pilot_density: int,
    smf_channel_count: int,
    smf_channel_table: bytes,
) -> SMFScheduleParams:
    """Extract SMF scheduling parameters from basic access info (6.6.3.1.1)."""
    return SMFScheduleParams(
        source=SMFActivationSource.ACCESS,
        baseline_slot=smf_baseline_slot,
        offset_us=smf_offset,
        interval=smf_period,
        llid=smf_link_id,
        frame_type=smf_frame_type,
        bandwidth=smf_bandwidth,
        pilot_density=smf_pilot_density,
        channel_count=smf_channel_count,
        channel_table=smf_channel_table,
    )


def smf_params_from_broadcast(
    baseline_slot: int,
    offset: int,
    access_addr: int,
    period: int,
    frame_type: int,
    bandwidth: int,
    pilot_density: int,
    channel_count: int,
    channel_table: bytes,
) -> SMFScheduleParams:
    """Extract SMF scheduling parameters from SMF info in an extended broadcast frame (6.6.3.1.2)."""
    return SMFScheduleParams(
        source=SMFActivationSource.BROADCAST,
        baseline_slot=baseline_slot,
        offset_us=offset,
        access_addr=access_addr,
        interval=period,
        frame_type=frame_type,
        bandwidth=bandwidth,
        pilot_density=pilot_density,
        channel_count=channel_count,
        channel_table=channel_table,
    )


# ---------------------------------------------------------------------------
# SMF Transmission Plan
# ---------------------------------------------------------------------------
@dataclass
class SMFTransmission:
    """A single SMF transmission instance."""
    slot: int                   # Absolute slot number
    channel_index: int          # Channel index (position in channel_table)
    frame: SystemManagementFrame | None = None


@dataclass
class SMFTransmitScheduler:
    """SMF transmit scheduler.

    Manages the periodic SMF transmission plan:
    1. Computes the transmit slot for each SMF from parameters
    2. Rotates channels according to the hopping table
    3. Builds SMF frames containing schedule, link, and offset signaling
    """
    params: SMFScheduleParams = field(default_factory=SMFScheduleParams)
    _next_seq: int = 0     # Signaling sequence number counter
    _hop_index: int = 0    # Channel rotation index

    # Registered link signaling entries (link_id -> LinkSignaling)
    _links: dict[int, LinkSignaling] = field(default_factory=dict)
    # Registered offset signaling entries (link_id -> OffsetSignaling)
    _offsets: dict[int, OffsetSignaling] = field(default_factory=dict)
    # Last transmit slot
    _last_tx_slot: int = -1
    # Schedule signaling dirty flag
    _schedule_dirty: bool = True

    def configure(self, params: SMFScheduleParams) -> None:
        """Configure SMF parameters."""
        self.params = params
        self._schedule_dirty = True
        self._hop_index = 0
        self._next_seq = 0
        self._last_tx_slot = -1
        log.info(
            "SMF schedule configured: source=%s, baseline=%d, interval=%d, "
            "frame_type=%d, bw=%d, channels=%d",
            params.source.name, params.baseline_slot,
            params.interval, params.frame_type,
            params.bandwidth, params.channel_count,
        )

    def register_link(self, sig: LinkSignaling) -> None:
        """Register link signaling to be carried in the next SMF frame."""
        self._links[sig.llid] = sig
        self._schedule_dirty = True

    def unregister_link(self, llid: int) -> None:
        """Remove link signaling."""
        self._links.pop(llid, None)
        self._offsets.pop(llid, None)
        self._schedule_dirty = True

    def register_offset(self, sig: OffsetSignaling) -> None:
        """Register offset signaling."""
        self._offsets[sig.llid] = sig
        self._schedule_dirty = True

    def next_smf_slot(self, current_slot: int) -> int:
        """Compute the next SMF transmit slot starting from current_slot."""
        interval = self.params.interval
        if interval <= 0:
            return current_slot
        base = self.params.baseline_slot
        if current_slot < base:
            return base
        elapsed = current_slot - base
        periods = elapsed // interval
        candidate = base + (periods + 1) * interval
        return candidate

    def smf_slot_sequence(
        self, start_slot: int, count: int,
    ) -> list[int]:
        """Generate count consecutive SMF transmit slots."""
        slots: list[int] = []
        current = start_slot
        for _ in range(count):
            s = self.next_smf_slot(current)
            slots.append(s)
            current = s + 1
        return slots

    def _next_channel(self) -> int:
        """Get next channel index via round-robin rotation."""
        if self.params.channel_count <= 0:
            return 0
        idx = self._hop_index % self.params.channel_count
        self._hop_index += 1
        return idx

    def _alloc_seq(self) -> int:
        """Allocate signaling sequence number (wraps modulo 64)."""
        seq = self._next_seq % 64
        self._next_seq += 1
        return seq

    def build_smf_frame(
        self,
        include_schedule: bool = True,
    ) -> SystemManagementFrame:
        """Build an SMF frame.

        :param include_schedule: Whether to include schedule signaling (typically on the first frame or when parameters change).

        :returns: SystemManagementFrame containing all currently registered signaling entries.
        """
        frame = SystemManagementFrame(
            header=SMFHeader(
                segment_indication=SegmentIndication.COMPLETE,
                signaling_number=self._alloc_seq(),
            ),
        )

        if include_schedule or self._schedule_dirty:
            sched = ScheduleSignaling(
                effective_slot=self.params.baseline_slot,
                interval=self.params.interval,
                frame_type=self.params.frame_type,
                bandwidth=self.params.bandwidth,
                pilot_density=self.params.pilot_density,
                channel_count=self.params.channel_count,
                channel_table=self.params.channel_table,
            )
            frame.add_schedule(sched)
            self._schedule_dirty = False

        for sig in self._links.values():
            frame.add_link(sig)

        for sig in self._offsets.values():
            frame.add_offset(sig)

        return frame

    def schedule_transmission(
        self, current_slot: int,
    ) -> SMFTransmission:
        """Schedule the next SMF transmission.

        Returns a transmission instance containing the target slot, channel index, and frame content.
        """
        slot = self.next_smf_slot(current_slot)
        ch = self._next_channel()
        include_sched = (
            self._schedule_dirty
            or self._last_tx_slot < 0
        )
        frame = self.build_smf_frame(include_schedule=include_sched)
        self._last_tx_slot = slot
        return SMFTransmission(
            slot=slot,
            channel_index=ch,
            frame=frame,
        )

    def update_schedule(
        self,
        new_interval: int | None = None,
        new_frame_type: int | None = None,
        new_bandwidth: int | None = None,
        new_pilot_density: int | None = None,
        new_channel_table: bytes | None = None,
        effective_slot: int | None = None,
    ) -> ScheduleSignaling:
        """Update SMF scheduling parameters and return the new schedule signaling.

        Parameter changes take effect at the slot specified by effective_slot.
        """
        if new_interval is not None:
            self.params.interval = new_interval
        if new_frame_type is not None:
            self.params.frame_type = new_frame_type
        if new_bandwidth is not None:
            self.params.bandwidth = new_bandwidth
        if new_pilot_density is not None:
            self.params.pilot_density = new_pilot_density
        if new_channel_table is not None:
            self.params.channel_table = new_channel_table
            self.params.channel_count = len(new_channel_table)
        if effective_slot is not None:
            self.params.baseline_slot = effective_slot

        self._schedule_dirty = True

        return ScheduleSignaling(
            effective_slot=self.params.baseline_slot,
            interval=self.params.interval,
            frame_type=self.params.frame_type,
            bandwidth=self.params.bandwidth,
            pilot_density=self.params.pilot_density,
            channel_count=self.params.channel_count,
            channel_table=self.params.channel_table,
        )

    def compute_offset_us(
        self,
        smf_start_slot: int,
        link_first_slot: int,
        base_slot_us: int = 125,
        unit: int = OffsetUnit.US_25,
    ) -> OffsetSignaling:
        """Compute the offset from the SMF start point to the link start point (6.6.2.3).

        :param smf_start_slot: SMF start slot.
        :param link_first_slot: First start slot of the link.
        :param base_slot_us: Base slot duration (us).
        :param unit: Offset unit.

        :returns: OffsetSignaling instance.
        """
        delta_us = (link_first_slot - smf_start_slot) * base_slot_us
        unit_us = 25 if unit == OffsetUnit.US_25 else 300
        offset_val = delta_us // unit_us
        if offset_val < 0:
            offset_val = 0
        if offset_val > 0x7FFF:
            offset_val = 0x7FFF
        return OffsetSignaling(
            llid=0,
            offset=offset_val,
            offset_unit=unit,
        )
