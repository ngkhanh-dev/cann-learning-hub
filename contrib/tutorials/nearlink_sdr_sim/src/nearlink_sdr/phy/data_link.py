"""Asynchronous/synchronous data link transmission procedures (Standard §6.5.1 ~ §6.5.3).

Implements data link parameter management, flow-control decisions,
synchronous data discard mechanisms, event group set scheduling, and
segmentation/reassembly for synchronous service adaptation (periodic/aperiodic).
"""

from __future__ import annotations

__all__ = [
    "AdaptMode",
    "AperiodicFragment",
    "AperiodicServiceAdaptor",
    "AsyncDataLinkParams",
    "AsyncFlowControl",
    "EventGroupSet",
    "PeriodicServiceAdaptor",
    "SyncDataDiscard",
    "SyncDataLinkParams",
    "SyncFlowControl",
    "TransmissionMode",
]


import math
from dataclasses import dataclass
from enum import IntEnum

# ---------------------------------------------------------------------------
# 6.5 Transmission type enumerations
# ---------------------------------------------------------------------------


class TransmissionMode(IntEnum):
    """Transmission modes (§6.5.1.4 ~ §6.5.1.7, §6.5.2.6 ~ §6.5.2.10)."""
    UNICAST = 0
    MULTICAST = 1
    BIDIRECTIONAL_MULTICAST = 2
    FEEDBACK_MULTICAST = 3
    BROADCAST_ASYNC = 4
    BROADCAST_SYNC = 5


class AdaptMode(IntEnum):
    """Synchronous service adaptation mode (§6.5.3.1)."""
    PERIODIC = 0
    APERIODIC = 1


# ---------------------------------------------------------------------------
# 6.5.1.2 Asynchronous data link parameters
# ---------------------------------------------------------------------------


@dataclass
class AsyncDataLinkParams:
    """Asynchronous data link parameters (§6.5.1.2)."""
    event_group_start_us: int = 0
    event_group_period_us: int = 0
    event_period_us: int = 0
    intra_event_interval_us: int = 0
    inter_event_interval_us: int = 0
    event_group_interval_us: int = 0
    first_tx: bool = True
    tx_pdu_max: int = 251
    rx_pdu_max: int = 251
    tx_max_time_us: int = 0
    rx_max_time_us: int = 0
    tx_time_offset: int = 0
    rx_time_offset: int = 0
    tx_max_time_offset: int = 0
    rx_max_time_offset: int = 0
    tx_sdu_max: int = 0
    rx_sdu_max: int = 0
    mode: TransmissionMode = TransmissionMode.UNICAST

    @property
    def max_event_length(self) -> int:
        """Maximum event length = first-sender max offset + second-sender max offset."""
        return self.tx_max_time_offset + self.rx_max_time_offset


# ---------------------------------------------------------------------------
# 6.5.1.3 Asynchronous data link flow control
# ---------------------------------------------------------------------------


class AsyncFlowControl:
    """Asynchronous data link flow-control decisions (§6.5.1.3).

    Determines whether the first-transmitting node should stop transmitting in
    subsequent events of the current event group according to the standard rules.
    """

    def should_stop_unicast_tx(
        self,
        tx_flow_ctrl: int,
        rx_flow_ctrl: int | None,
        rx_ack: bool | None,
        rx_data_len: int | None,
    ) -> bool:
        """Unicast first-sender stop condition (§6.5.1.3).

        Condition 1: First sender sends flow_ctrl=0 and receives second sender's
        flow_ctrl=0, ACK, and data_len=0.
        Condition 2: First sender transmitted a message but received no response
        from the second sender (rx parameters are None).
        """
        if rx_flow_ctrl is None or rx_ack is None or rx_data_len is None:
            return True
        return tx_flow_ctrl == 0 and rx_flow_ctrl == 0 and rx_ack and rx_data_len == 0

    def should_stop_multicast_semi_reliable(
        self, tx_flow_ctrl: int, any_nack: bool,
    ) -> bool:
        """Semi-reliable multicast leader stop condition.

        Leader transmits flow=0 and receives no NACK.
        """
        return tx_flow_ctrl == 0 and not any_nack

    def should_stop_multicast_full(
        self,
        tx_flow_ctrl: int,
        member_feedbacks: list[tuple[int, bool, int]],
    ) -> bool:
        """Reliable / bidirectional multicast leader stop condition.

        Leader transmits flow=0 and receives flow=0, ACK, and data_len=0 from
        all multicast members.
        """
        if tx_flow_ctrl != 0:
            return False
        for flow, ack, data_len in member_feedbacks:
            if flow != 0 or not ack or data_len != 0:
                return False
        return True

    def should_stop_feedback_multicast_leader(
        self,
        tx_flow_ctrl: int,
        member_feedbacks: list[tuple[int, bool, int]],
    ) -> bool:
        """Feedback multicast leader stop condition; same as should_stop_multicast_full."""
        return self.should_stop_multicast_full(tx_flow_ctrl, member_feedbacks)

    def should_stop_feedback_multicast_member(
        self, prev_flow_ctrl: int, leader_ack: bool,
    ) -> bool:
        """Feedback multicast member stop condition.

        Member sent flow=0 in the previous event and receives leader ACK=success
        in the current event.
        """
        return prev_flow_ctrl == 0 and leader_ack


# ---------------------------------------------------------------------------
# 6.5.2.2 Synchronous data link parameters
# ---------------------------------------------------------------------------


@dataclass
class SyncDataLinkParams:
    """Synchronous data link parameters (§6.5.2.2)."""
    event_group_start_us: int = 0
    event_group_period_us: int = 0
    event_period_us: int = 0
    intra_event_interval_us: int = 0
    inter_event_interval_us: int = 0
    event_group_interval_us: int = 0
    event_count: int = 1
    first_tx: bool = True
    tx_pdu_max: int = 251
    rx_pdu_max: int = 251
    tx_max_time_us: int = 0
    rx_max_time_us: int = 0
    tx_time_offset: int = 0
    rx_time_offset: int = 0
    tx_max_time_offset: int = 0
    rx_max_time_offset: int = 0
    tx_sdu_max: int = 0
    rx_sdu_max: int = 0
    new_pkt_count: int = 1
    discard_period: int = 3
    adapt_mode: AdaptMode = AdaptMode.PERIODIC
    sync_anchor_delay_us: int = 0
    sync_ref_delay_us: int = 0
    mode: TransmissionMode = TransmissionMode.UNICAST

    @property
    def max_event_length(self) -> int:
        return self.tx_max_time_offset + self.rx_max_time_offset


# ---------------------------------------------------------------------------
# 6.5.2.4 Synchronous data link discard mechanism
# ---------------------------------------------------------------------------


@dataclass
class SyncDataDiscard:
    """Synchronous data discard mechanism (§6.5.2.4).

    Tracks transmission sequence numbers, local baseline values, and payload
    counts to support active and passive discard decisions.
    """
    new_pkt_count: int = 2
    discard_period: int = 3
    tx_sn: int = 0
    event_group_index: int = 0
    payload_count: int = 0
    _last_ack: bool | None = None

    @property
    def local_baseline(self) -> int:
        """Local baseline value (§6.5.2.4)."""
        if self.event_group_index < self.discard_period:
            return 0
        return self.new_pkt_count * (
            self.event_group_index - self.discard_period + 1
        )

    def on_ack(self) -> None:
        """Increment transmission sequence number upon receiving ACK."""
        self._last_ack = True
        self.tx_sn += 1
        self.payload_count += 1

    def on_nack_or_timeout(self) -> None:
        """Keep sequence number unchanged upon NACK or missing feedback."""
        self._last_ack = False

    def on_event_group_boundary(self) -> None:
        """Update sequence number and event group index across event group boundaries."""
        self.tx_sn = max(0, self.tx_sn - self.new_pkt_count)
        self.event_group_index += 1

    def is_discarded(self, payload_id: int) -> bool:
        """Determine whether payload_id has been passively discarded."""
        return payload_id < self.local_baseline

    def should_active_discard(self, max_retransmit: int) -> bool:
        """Active discard decision: for FT3/FT4, the transmitter decides autonomously."""
        return self._last_ack is False and max_retransmit > 0

    def active_discard(self) -> None:
        """Perform active discard, advance sequence number, and send next packet."""
        self.tx_sn += 1
        self.payload_count += 1


# ---------------------------------------------------------------------------
# 6.5.2.3 Synchronous data link flow control
# ---------------------------------------------------------------------------


class SyncFlowControl:
    """Synchronous data link flow control (§6.5.2.3).

    Follows largely the same logic as asynchronous flow control, except that in
    a synchronous link the first-transmitting node stops immediately once stop
    conditions are met, while the second-transmitting node is bounded by the
    total event count within the event group.
    """

    def should_stop_unicast_tx(
        self,
        tx_flow_ctrl: int,
        rx_flow_ctrl: int | None,
        rx_ack: bool | None,
        rx_data_len: int | None,
    ) -> bool:
        """Unicast first-sender stop condition (§6.5.2.3)."""
        if rx_flow_ctrl is None or rx_ack is None or rx_data_len is None:
            return False
        return (
            tx_flow_ctrl == 0
            and rx_flow_ctrl == 0
            and rx_ack
            and rx_data_len == 0
        )

    def should_stop_multicast_semi_reliable(
        self, tx_flow_ctrl: int, any_nack: bool,
    ) -> bool:
        return tx_flow_ctrl == 0 and not any_nack

    def should_stop_multicast_full(
        self,
        tx_flow_ctrl: int,
        member_feedbacks: list[tuple[int, bool, int]],
    ) -> bool:
        if tx_flow_ctrl != 0:
            return False
        for flow, ack, data_len in member_feedbacks:
            if flow != 0 or not ack or data_len != 0:
                return False
        return True

    def should_stop_feedback_leader(
        self,
        tx_flow_ctrl: int,
        member_feedbacks: list[tuple[int, bool, int]],
    ) -> bool:
        return self.should_stop_multicast_full(tx_flow_ctrl, member_feedbacks)

    def should_stop_feedback_member(
        self, prev_flow_ctrl: int, leader_ack: bool,
    ) -> bool:
        return prev_flow_ctrl == 0 and leader_ack


# ---------------------------------------------------------------------------
# 6.5.2.5 Event group set
# ---------------------------------------------------------------------------


@dataclass
class EventGroupSet:
    """Event group set (§6.5.2.5).

    Multiple event groups sharing the same event group period can be combined
    into an event group set.
    """
    event_group_count: int = 1
    event_group_spacing_slots: int = 0
    event_group_period_us: int = 0
    schedule_slot_us: int = 125

    def event_group_offsets(self) -> list[int]:
        """Return offsets (μs) of each event group relative to the start of the set."""
        return [
            i * self.event_group_spacing_slots * self.schedule_slot_us
            for i in range(self.event_group_count)
        ]

    def set_duration_us(self) -> int:
        """Total duration of the set (μs): start of last event group + event group period."""
        offsets = self.event_group_offsets()
        if not offsets:
            return 0
        return offsets[-1] + self.event_group_period_us

    def validate(self) -> bool:
        """Validate that time resources of event groups in the set do not overlap."""
        offsets = self.event_group_offsets()
        for i in range(len(offsets) - 1):
            if offsets[i] + self.event_group_period_us > offsets[i + 1]:
                return False
        return True


# ---------------------------------------------------------------------------
# 6.5.3.2 Periodic adaptation method
# ---------------------------------------------------------------------------


@dataclass
class PeriodicServiceAdaptor:
    """Synchronous data link periodic adaptation (§6.5.3.2).

    Segments upper-layer SDUs into PDUs and synchronizes timing to the event
    group period.
    """
    sdu_max: int = 256
    pdu_max: int = 251
    event_group_period_us: int = 0
    sdu_period_us: int = 0
    sync_ref_delay_us: int = 0
    sync_anchor_delay_us: int = 0
    discard_period: int = 3

    @property
    def segments_per_sdu(self) -> int:
        """Number of PDU segments required per SDU."""
        if self.pdu_max <= 0:
            return 1
        return math.ceil(self.sdu_max / self.pdu_max)

    @property
    def sdus_per_event_group(self) -> int:
        """Number of SDUs transmitted per event group period."""
        if self.sdu_period_us <= 0:
            return 1
        return self.event_group_period_us // self.sdu_period_us

    @property
    def frames_per_event_group(self) -> int:
        """Number of radio frames transmitted per event group period."""
        return self.segments_per_sdu * self.sdus_per_event_group

    def segment_sdu(self, sdu: bytes) -> list[bytes]:
        """Segment an SDU into a list of PDUs."""
        if not sdu:
            return [b""]
        segments: list[bytes] = [
            sdu[offset: offset + self.pdu_max]
            for offset in range(0, len(sdu), self.pdu_max)
        ]
        expected = self.segments_per_sdu
        while len(segments) < expected:
            segments.append(b"")
        return segments

    def reassemble_sdu(self, pdus: list[bytes]) -> bytes:
        """Reassemble a list of PDUs into an SDU."""
        return b"".join(pdus)

    def tx_accept_time(
        self, event_group_start_us: int,
    ) -> int:
        """Transmitter t0: timestamp when SDU reception begins."""
        sdus_n = self.sdus_per_event_group
        t1 = event_group_start_us
        return t1 - (sdus_n - 1) * self.sdu_period_us - self.sync_ref_delay_us

    def rx_deliver_time(
        self, event_group_start_us: int,
    ) -> int:
        """Receiver r1: timestamp when the first SDU is delivered to upper layers."""
        return (
            event_group_start_us
            + self.sync_anchor_delay_us
            + (self.discard_period - 1) * self.event_group_period_us
        )


# ---------------------------------------------------------------------------
# 6.5.3.3 Aperiodic adaptation method
# ---------------------------------------------------------------------------


@dataclass
class AperiodicFragment:
    """Aperiodic adaptation fragment (§6.5.3.3)."""
    is_first: bool = False
    is_last: bool = False
    time_offset_us: int = 0
    data: bytes = b""


class AperiodicServiceAdaptor:
    """Synchronous data link aperiodic adaptation (§6.5.3.3).

    Fragments SDUs such that each fragment containing the first segment carries
    a time offset.
    """

    def __init__(self, pdu_max: int = 251, header_size: int = 4) -> None:
        self.pdu_max = pdu_max
        self.header_size = header_size

    def fragment_sdu(
        self, sdu: bytes, time_offset_us: int = 0,
    ) -> list[AperiodicFragment]:
        """Fragment an SDU."""
        payload_cap = self.pdu_max - self.header_size
        if payload_cap <= 0:
            return [AperiodicFragment(
                is_first=True, is_last=True,
                time_offset_us=time_offset_us, data=sdu,
            )]
        fragments: list[AperiodicFragment] = []
        offset = 0
        while offset < len(sdu):
            chunk = sdu[offset: offset + payload_cap]
            frag = AperiodicFragment(
                is_first=(offset == 0),
                is_last=(offset + payload_cap >= len(sdu)),
                time_offset_us=time_offset_us if offset == 0 else 0,
                data=chunk,
            )
            fragments.append(frag)
            offset += payload_cap
        if not fragments:
            fragments.append(AperiodicFragment(
                is_first=True, is_last=True,
                time_offset_us=time_offset_us, data=b"",
            ))
        return fragments

    def reassemble_sdu(
        self, fragments: list[AperiodicFragment],
    ) -> tuple[bytes, int]:
        """Reassemble an SDU from fragments and return (sdu, time_offset_us)."""
        time_offset = 0
        data_parts: list[bytes] = []
        for frag in fragments:
            if frag.is_first:
                time_offset = frag.time_offset_us
            data_parts.append(frag.data)
        return b"".join(data_parts), time_offset

    def rx_deliver_time(
        self,
        event_group_start_us: int,
        sync_anchor_delay_us: int,
        discard_period: int,
        event_group_period_us: int,
        sdu_period_us: int,
        sdu_time_offset_us: int,
    ) -> int:
        """Receiver r1 (§6.5.3.3.2)."""
        return (
            event_group_start_us
            + sync_anchor_delay_us
            + discard_period * event_group_period_us
            + sdu_period_us
            - sdu_time_offset_us
        )
