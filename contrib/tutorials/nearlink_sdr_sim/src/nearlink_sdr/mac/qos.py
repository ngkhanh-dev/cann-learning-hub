"""MAC Layer Quality of Service (QoS) Management -- TXS-10002-2025 Standard 6.5/7.2

Implements data transmission quality control for asynchronous and synchronous data links:
- ARQ (Automatic Repeat Request): sequence number management, ACK/NACK feedback, retransmission decisions (6.5.1)
- HARQ (Hybrid ARQ): TB-based and CBG-based feedback modes (6.5.1.1)
- Flow control: TX buffer management and flow control signaling (control info flow_ctrl field)
- Link quality tracking: MCS feedback, FER estimation, AMC recommendations (control info LQI field)
- Transmit queue: priority-based scheduling and PDU management
"""

from __future__ import annotations

__all__ = [
    "MAX_CBG",
    "MAX_SN_FT1",
    "MAX_SN_FT2",
    "MAX_SN_FT34",
    "ArqState",
    "FeedbackMode",
    "FlowController",
    "HarqController",
    "LinkQualityTracker",
    "LinkType",
    "Priority",
    "QosManager",
    "TxDecision",
    "TxQueue",
    "TxQueueItem",
]


from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum, auto

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_SN_FT1 = 2        # FT1: 1-bit SN, values 0/1
MAX_SN_FT2 = 2        # FT2 asynchronous mode A2: 1-bit SN
MAX_SN_FT34 = 32      # FT3/FT4 asynchronous mode A3: 5-bit SN
MAX_CBG = 8            # Maximum number of code block groups (CBGs)


class FeedbackMode(IntEnum):
    """HARQ feedback mode."""
    TB = 0   # Transport block (TB) level
    CBG = 1  # Code block group (CBG) level


class LinkType(IntEnum):
    """Data link type."""
    ASYNC = 0   # Asynchronous data link (reliable transmission)
    SYNC = 1    # Synchronous data link (unreliable transmission)


class TxDecision(IntEnum):
    """Transmission decision."""
    NEW_DATA = auto()       # Transmit new data
    RETRANSMIT = auto()     # Retransmit previous data
    RETRANSMIT_CBG = auto() # Partial CBG retransmission (MCS=15)
    EMPTY = auto()          # Transmit empty packet


class Priority(IntEnum):
    """Data transmission priority (lower value indicates higher priority)."""
    CONTROL = 0    # Control-plane signaling
    REALTIME = 1   # Real-time data (synchronous isochronous)
    HIGH = 2       # High-priority data
    NORMAL = 3     # Normal data
    LOW = 4        # Low-priority / background data


# ---------------------------------------------------------------------------
# 6.5.1 ARQ Controller
# ---------------------------------------------------------------------------


@dataclass
class ArqState:
    """ARQ sequence number and retransmission state.

    Asynchronous data link transmission procedure per Standard 6.5.1.1:
    - tx_sn: current transmit sequence number
    - expected_rx_sn: expected peer sequence number
    - pending_ack: whether current data awaiting ACK is unacknowledged
    - retransmit_count: retransmission count for the current packet
    - max_retransmit: maximum retransmissions (0 = unlimited, default for async links)
    """
    frame_type: int = 2
    link_type: LinkType = LinkType.ASYNC
    tx_sn: int = 0
    expected_rx_sn: int = 0
    pending_ack: bool = False
    retransmit_count: int = 0
    max_retransmit: int = 0
    _last_tx_data: bytes = b""

    @property
    def sn_modulus(self) -> int:
        if self.frame_type == 1:
            return MAX_SN_FT1
        if self.frame_type == 2:
            return MAX_SN_FT2
        return MAX_SN_FT34

    def on_tx_new(self, data: bytes) -> int:
        """Transmit a new data packet and return the SN used."""
        self._last_tx_data = data
        self.pending_ack = True
        self.retransmit_count = 0
        return self.tx_sn

    def on_ack_received(self) -> None:
        """ACK received: toggle/advance SN and clear retransmission state."""
        self.pending_ack = False
        self.retransmit_count = 0
        self.tx_sn = (self.tx_sn + 1) % self.sn_modulus

    def on_nack_received(self) -> TxDecision:
        """NACK received: decide whether to retransmit.

        Async link: retransmit continuously until ACK is received.
        Sync link: discard after exceeding max_retransmit.
        """
        if (
            self.link_type == LinkType.SYNC
            and self.max_retransmit > 0
            and self.retransmit_count >= self.max_retransmit
        ):
            self._discard_pending()
            return TxDecision.NEW_DATA
        self.retransmit_count += 1
        return TxDecision.RETRANSMIT

    def on_no_feedback(self) -> TxDecision:
        """No feedback received: handled identically to NACK."""
        return self.on_nack_received()

    def on_rx_packet(self, rx_sn: int) -> bool:
        """Receive a packet and return whether it is new data.

        If rx_sn == expected_rx_sn: new data, send ACK.
        Otherwise: duplicate packet, still send ACK.
        """
        if rx_sn == self.expected_rx_sn:
            self.expected_rx_sn = (self.expected_rx_sn + 1) % self.sn_modulus
            return True
        return False

    def _discard_pending(self) -> None:
        """Discard currently pending unacknowledged data (sync link timeout)."""
        self.pending_ack = False
        self.retransmit_count = 0
        self._last_tx_data = b""
        self.tx_sn = (self.tx_sn + 1) % self.sn_modulus


# ---------------------------------------------------------------------------
# 6.5.1.1 HARQ Controller
# ---------------------------------------------------------------------------


@dataclass
class HarqController:
    """Hybrid Automatic Repeat Request (HARQ) controller.

    Manages the HARQ feedback field (8 bits) and CBG-level partial retransmission logic.

    TB mode: harq_feedback indicates the packet SN expected from the peer.
    CBG mode: each bit of harq_feedback corresponds to the ACK/NACK of one CBG.
    """
    feedback_mode: FeedbackMode = FeedbackMode.TB
    n_cbg: int = 1
    _cbg_status: list[bool] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self._cbg_status:
            self._cbg_status = [False] * min(self.n_cbg, MAX_CBG)

    def encode_harq_feedback(self, ack: bool, peer_sn: int = 0) -> int:
        """Encode HARQ feedback field (8 bits).

        TB mode: returns the SN expected from the peer.
        CBG mode: returns the CBG ACK/NACK bitmap.
        """
        if self.feedback_mode == FeedbackMode.TB:
            return peer_sn & 0xFF
        # CBG mode: one bit per CBG
        bitmap = 0
        for i, ok in enumerate(self._cbg_status):
            if ok:
                bitmap |= (1 << i)
        return bitmap & 0xFF

    def decode_harq_feedback(self, harq_field: int) -> list[bool]:
        """Decode HARQ feedback field.

        TB mode: returns [all ACK] or [all NACK].
        CBG mode: returns ACK status for each CBG.
        """
        if self.feedback_mode == FeedbackMode.TB:
            return [True] * self.n_cbg
        return [(harq_field >> i) & 1 == 1 for i in range(self.n_cbg)]

    def update_cbg_status(self, cbg_ack: list[bool]) -> None:
        """Update CBG reception status."""
        for i in range(min(len(cbg_ack), len(self._cbg_status))):
            if cbg_ack[i]:
                self._cbg_status[i] = True

    def needs_cbg_retransmit(self) -> bool:
        """Check whether CBG-level partial retransmission is needed."""
        if self.feedback_mode != FeedbackMode.CBG:
            return False
        return any(self._cbg_status) and not all(self._cbg_status)

    def get_retransmit_cbg_mask(self) -> int:
        """Get the bitmask of CBGs needing retransmission (for B1 control info data_length field).

        Standard 6.5.1.1: when MCS=15, the lower M bits of data_length indicate the CBGs to transmit.
        """
        mask = 0
        for i, ok in enumerate(self._cbg_status):
            if not ok:
                mask |= (1 << i)
        return mask

    def decide_tx(self, ack_received: bool, arq: ArqState) -> TxDecision:
        """Determine transmission action based on HARQ feedback."""
        if ack_received:
            arq.on_ack_received()
            self.reset_cbg()
            return TxDecision.NEW_DATA

        if self.needs_cbg_retransmit():
            arq.retransmit_count += 1
            return TxDecision.RETRANSMIT_CBG

        return arq.on_nack_received()

    def reset_cbg(self) -> None:
        """Reset CBG status (before transmitting new data)."""
        self._cbg_status = [False] * len(self._cbg_status)

    @property
    def all_cbg_acked(self) -> bool:
        return all(self._cbg_status)


# ---------------------------------------------------------------------------
# Flow Control Management
# ---------------------------------------------------------------------------


@dataclass
class FlowController:
    """Transmit flow controller.

    Generates the flow_ctrl indication field based on TX buffer status:
    - 0: no subsequent data pending
    - 1: subsequent data pending transmission

    Also implements a simple backpressure mechanism.
    """
    buffer_high_watermark: int = 16
    buffer_low_watermark: int = 4
    _buffer_count: int = 0
    _paused: bool = False

    def enqueue(self, count: int = 1) -> None:
        """Enqueue data."""
        self._buffer_count += count
        if self._buffer_count >= self.buffer_high_watermark:
            self._paused = True

    def dequeue(self, count: int = 1) -> None:
        """Dequeue data."""
        self._buffer_count = max(0, self._buffer_count - count)
        if self._buffer_count <= self.buffer_low_watermark:
            self._paused = False

    @property
    def flow_ctrl_bit(self) -> int:
        """Value of the control info flow_ctrl field."""
        return 1 if self._buffer_count > 0 else 0

    @property
    def is_paused(self) -> bool:
        """Whether currently paused due to backpressure."""
        return self._paused

    @property
    def buffer_count(self) -> int:
        return self._buffer_count


# ---------------------------------------------------------------------------
# Link Quality Tracking
# ---------------------------------------------------------------------------


@dataclass
class LinkQualityTracker:
    """Link quality tracking and AMC recommendation.

    Tracks the CRC pass rate over the most recent N frames, computes
    instantaneous FER, and recommends MCS adjustment directions based on FER
    thresholds.

    Standard: control info LQI field (upper 4 bits carry MCS indication).
    """
    window_size: int = 32
    fer_target_low: float = 0.01
    fer_target_high: float = 0.10
    _history: deque[bool] = field(default_factory=deque)
    _current_mcs: int = 7

    @property
    def current_mcs(self) -> int:
        return self._current_mcs

    @current_mcs.setter
    def current_mcs(self, value: int) -> None:
        self._current_mcs = max(0, min(12, value))

    def record(self, crc_ok: bool) -> None:
        """Record the reception result of one frame."""
        self._history.append(crc_ok)
        if len(self._history) > self.window_size:
            self._history.popleft()

    @property
    def fer(self) -> float:
        """Current window FER."""
        if not self._history:
            return 0.0
        n_fail = sum(1 for ok in self._history if not ok)
        return n_fail / len(self._history)

    @property
    def success_rate(self) -> float:
        """Current window success rate."""
        return 1.0 - self.fer

    def suggest_mcs_adjustment(self) -> int:
        """Suggest MCS adjustment direction.

        :returns: +1: suggest increasing MCS (good link quality)
            -1: suggest decreasing MCS (poor link quality)
             0: keep current MCS
        """
        if len(self._history) < self.window_size // 2:
            return 0
        if self.fer < self.fer_target_low and self._current_mcs < 12:
            return 1
        if self.fer > self.fer_target_high and self._current_mcs > 0:
            return -1
        return 0

    def apply_suggestion(self) -> int:
        """Apply the MCS adjustment recommendation and return the new MCS."""
        adj = self.suggest_mcs_adjustment()
        self.current_mcs = self._current_mcs + adj
        return self._current_mcs

    def encode_lqi(self) -> int:
        """Encode LQI field (8 bits): upper 4 bits MCS, lower 4 bits reserved."""
        return (self._current_mcs & 0x0F) << 4

    @staticmethod
    def decode_lqi(lqi: int) -> int:
        """Decode LQI field and extract MCS indication."""
        return (lqi >> 4) & 0x0F


# ---------------------------------------------------------------------------
# Transmit Queue
# ---------------------------------------------------------------------------


@dataclass
class TxQueueItem:
    """Transmit queue item."""
    priority: Priority
    data: bytes
    segment_type: int = 0
    retransmit: bool = False
    attempt: int = 0


class TxQueue:
    """Priority transmit queue.

    Higher-priority data is dequeued first; FIFO order within the same priority;
    retransmission items take precedence over new data of the same priority.
    """

    def __init__(self, max_size: int = 64) -> None:
        self._queues: dict[Priority, deque[TxQueueItem]] = {
            p: deque() for p in Priority
        }
        self._max_size = max_size
        self._total = 0

    def push(self, item: TxQueueItem) -> bool:
        """Enqueue an item; returns False if the queue is full."""
        if self._total >= self._max_size:
            return False
        q = self._queues[item.priority]
        if item.retransmit:
            q.appendleft(item)
        else:
            q.append(item)
        self._total += 1
        return True

    def pop(self) -> TxQueueItem | None:
        """Dequeue the highest-priority item."""
        for p in Priority:
            q = self._queues[p]
            if q:
                self._total -= 1
                return q.popleft()
        return None

    def peek(self) -> TxQueueItem | None:
        """Inspect without removing the highest-priority item."""
        for p in Priority:
            q = self._queues[p]
            if q:
                return q[0]
        return None

    @property
    def size(self) -> int:
        return self._total

    @property
    def is_empty(self) -> bool:
        return self._total == 0

    @property
    def is_full(self) -> bool:
        return self._total >= self._max_size

    def count_by_priority(self, priority: Priority) -> int:
        """Number of queued items for the specified priority."""
        return len(self._queues[priority])

    def clear(self) -> None:
        """Clear all queues."""
        for q in self._queues.values():
            q.clear()
        self._total = 0


# ---------------------------------------------------------------------------
# QoS Manager (Integrated)
# ---------------------------------------------------------------------------


@dataclass
class QosManager:
    """Quality of Service (QoS) manager.

    Integrates ARQ, HARQ, flow control, link quality tracking, and transmit
    queueing to provide unified data transmission quality management for the
    MAC-PHY interface.
    """
    arq: ArqState = field(default_factory=ArqState)
    harq: HarqController = field(default_factory=HarqController)
    flow: FlowController = field(default_factory=FlowController)
    quality: LinkQualityTracker = field(default_factory=LinkQualityTracker)
    tx_queue: TxQueue = field(default_factory=TxQueue)

    def prepare_tx(self) -> tuple[TxDecision, TxQueueItem | None]:
        """Prepare the next frame for transmission.

        :returns: (transmission decision, queue item or None)
        """
        if self.arq.pending_ack:
            return TxDecision.RETRANSMIT, None

        item = self.tx_queue.pop()
        if item is None:
            return TxDecision.EMPTY, None

        self.arq.on_tx_new(item.data)
        self.flow.dequeue()
        return TxDecision.NEW_DATA, item

    def on_tx_feedback(self, crc_ok: bool) -> TxDecision:
        """Process ACK/NACK feedback from the peer."""
        self.quality.record(crc_ok)
        if crc_ok:
            return self.harq.decide_tx(True, self.arq)
        return self.harq.decide_tx(False, self.arq)

    def submit_data(
        self,
        data: bytes,
        priority: Priority = Priority.NORMAL,
    ) -> bool:
        """Submit data to the transmit queue."""
        item = TxQueueItem(priority=priority, data=data)
        ok = self.tx_queue.push(item)
        if ok:
            self.flow.enqueue()
        return ok

    def get_ctrl_fields(self) -> dict[str, int]:
        """Get current control information field values."""
        return {
            "tx_sn": self.arq.tx_sn,
            "rx_sn": self.arq.expected_rx_sn,
            "flow_ctrl": self.flow.flow_ctrl_bit,
            "empty_packet": 1 if self.tx_queue.is_empty and not self.arq.pending_ack else 0,
            "harq_feedback": self.harq.encode_harq_feedback(
                not self.arq.pending_ack, self.arq.tx_sn,
            ),
        }
