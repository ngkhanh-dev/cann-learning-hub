"""Link Management State Machine -- TXS-10002-2025 Standard 7.1 / 7.2.

Implements SparkLink SLE link lifecycle management, including broadcasting,
discovery, access, connected-state control-plane procedures, and link disconnection.
"""

from __future__ import annotations

__all__ = [
    "DisconnectReason",
    "Event",
    "EventType",
    "InvalidState",
    "InvalidTransition",
    "LinkManager",
    "LinkManagerCallback",
    "LinkParams",
    "LinkState",
    "Role",
]


import logging
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from nearlink_sdr.mac.broadcast import BroadcastFrame
from nearlink_sdr.mac.frame import ControlFrame
from nearlink_sdr.mac.signaling import decode_signaling, encode_signaling

log = logging.getLogger(__name__)


# -----------------------------------------------------------------------
# Role and State Enumerations
# -----------------------------------------------------------------------

class Role(Enum):
    """G/T node role (Standard 7.1.3 / 7.1.7.1)."""
    NONE = auto()
    G_NODE = auto()
    T_NODE = auto()


class LinkState(Enum):
    """Link states.

    IDLE         -- Initial standby state
    BROADCASTING -- Broadcasting state, periodically transmitting basic/extended broadcast frames (7.1.1)
    SCANNING     -- Discovery (scanning) state, receiving broadcast frames (7.1.2)
    ACCESSING    -- Accessing state, sending access request / awaiting response (7.1.3)
    CONNECTED    -- Connected state, asynchronous data link established
    PAIRING      -- Pairing state, executing security procedures (9.2)
    DORMANT      -- Dormant state, maintaining link while halting data transmission (7.2.14)
    DISCONNECTED -- Link disconnected
    """
    IDLE = auto()
    BROADCASTING = auto()
    SCANNING = auto()
    ACCESSING = auto()
    CONNECTED = auto()
    PAIRING = auto()
    DORMANT = auto()
    DISCONNECTED = auto()


class DisconnectReason(Enum):
    """Disconnection reason."""
    LOCAL_REQUEST = 0
    REMOTE_REQUEST = 1
    TIMEOUT = 2
    ACCESS_REJECTED = 3


# -----------------------------------------------------------------------
# Link Parameters
# -----------------------------------------------------------------------

@dataclass
class LinkParams:
    """Collection of link operational parameters."""
    # TX/RX interval (7.2.1)
    tx_rx_interval: int = 20  # unit: ms
    # Data length (7.2.6)
    tx_max_octets: int = 27
    rx_max_octets: int = 27
    # Frequency-hopping channel table
    channel_table: bytes = b""
    # Frame type
    frame_type: int = 2
    # Bandwidth
    bandwidth: int = 0
    # CRC type
    crc_type: int = 0
    # Supervision timeout (unit: ms)
    supervision_timeout: int = 5000


# -----------------------------------------------------------------------
# Events
# -----------------------------------------------------------------------

class EventType(Enum):
    """State machine input event types."""
    # Broadcast / discovery / access
    START_BROADCAST = auto()
    STOP_BROADCAST = auto()
    START_SCAN = auto()
    STOP_SCAN = auto()
    BROADCAST_RECEIVED = auto()
    SEND_ACCESS_REQUEST = auto()
    ACCESS_RESPONSE_RECEIVED = auto()
    ACCESS_REQUEST_RECEIVED = auto()
    # Connected-state control plane (7.2)
    SIGNALING_RECEIVED = auto()
    SIGNALING_SEND = auto()
    # Pairing (9.2)
    START_PAIRING = auto()
    PAIRING_COMPLETE = auto()
    PAIRING_FAILED = auto()
    # Disconnection
    DISCONNECT_REQUEST = auto()
    DISCONNECT_RECEIVED = auto()
    SUPERVISION_TIMEOUT = auto()
    # Sleep / wake (7.2.14)
    SLEEP_REQUEST = auto()
    WAKE_REQUEST = auto()
    WAKE_RECEIVED = auto()


@dataclass
class Event:
    """State machine event."""
    type: EventType
    data: Any = None


# -----------------------------------------------------------------------
# Callback Protocol
# -----------------------------------------------------------------------

class LinkManagerCallback:
    """Link management callback interface. Subclasses may override needed methods."""

    def on_state_changed(self, old: LinkState, new: LinkState) -> None:
        """State transition notification."""

    def on_broadcast_frame(self, frame: BroadcastFrame) -> None:
        """Broadcast frame received."""

    def on_access_accepted(self, role: Role) -> None:
        """Access succeeded and role determined."""

    def on_access_rejected(self) -> None:
        """Access rejected."""

    def on_signaling(self, msg: Any) -> None:
        """Control-plane signaling received."""

    def on_disconnected(self, reason: DisconnectReason) -> None:
        """Link disconnected."""

    def on_dormant(self) -> None:
        """Entered dormant state (7.2.14)."""

    def on_wakeup(self) -> None:
        """Woken up from dormant state (7.2.14)."""


# -----------------------------------------------------------------------
# Link Manager
# -----------------------------------------------------------------------

_VALID_TRANSITIONS: dict[LinkState, set[LinkState]] = {
    LinkState.IDLE: {
        LinkState.BROADCASTING,
        LinkState.SCANNING,
    },
    LinkState.BROADCASTING: {
        LinkState.IDLE,
        LinkState.CONNECTED,
    },
    LinkState.SCANNING: {
        LinkState.IDLE,
        LinkState.ACCESSING,
    },
    LinkState.ACCESSING: {
        LinkState.CONNECTED,
        LinkState.SCANNING,
        LinkState.DISCONNECTED,
    },
    LinkState.CONNECTED: {
        LinkState.PAIRING,
        LinkState.DORMANT,
        LinkState.DISCONNECTED,
    },
    LinkState.PAIRING: {
        LinkState.CONNECTED,
        LinkState.DISCONNECTED,
    },
    LinkState.DORMANT: {
        LinkState.CONNECTED,
        LinkState.DISCONNECTED,
    },
    LinkState.DISCONNECTED: {
        LinkState.IDLE,
    },
}


@dataclass
class LinkManager:
    """SparkLink SLE link management state machine.

    Manages the link lifecycle in an event-driven manner:
    IDLE -> BROADCASTING / SCANNING -> ACCESSING -> CONNECTED -> DISCONNECTED.
    """
    state: LinkState = LinkState.IDLE
    role: Role = Role.NONE
    params: LinkParams = field(default_factory=LinkParams)
    callback: LinkManagerCallback = field(default_factory=LinkManagerCallback)
    peer_address: bytes = b""
    local_address: bytes = b""
    # Internal counters
    _slot_counter: int = 0
    _last_rx_time: float = 0.0
    _event_log: list[tuple[float, EventType, LinkState, LinkState]] = field(
        default_factory=list
    )

    # ---------------------------------------------------------------
    # Public Interface
    # ---------------------------------------------------------------

    def process_event(self, event: Event) -> None:
        """Process one event and drive state transitions."""
        handler = _HANDLERS.get((self.state, event.type))
        if handler is None:
            log.warning(
                "Ignoring event %s (current state %s)", event.type.name, self.state.name
            )
            return
        handler(self, event)

    def reset(self) -> None:
        """Reset to IDLE state."""
        self._transition(LinkState.IDLE)
        self.role = Role.NONE
        self.peer_address = b""

    @property
    def is_connected(self) -> bool:
        return self.state == LinkState.CONNECTED

    @property
    def is_dormant(self) -> bool:
        return self.state == LinkState.DORMANT

    @property
    def event_log(self) -> list[tuple[float, EventType, LinkState, LinkState]]:
        return list(self._event_log)

    # ---------------------------------------------------------------
    # State Transitions
    # ---------------------------------------------------------------

    def _transition(self, new_state: LinkState) -> None:
        old = self.state
        if new_state not in _VALID_TRANSITIONS.get(old, set()):
            if old == new_state:
                return
            raise InvalidTransition(
                f"Invalid transition: {old.name} -> {new_state.name}"
            )
        self.state = new_state
        ts = time.monotonic()
        self._event_log.append((ts, EventType.START_BROADCAST, old, new_state))
        log.info("State transition %s -> %s", old.name, new_state.name)
        self.callback.on_state_changed(old, new_state)

    # ---------------------------------------------------------------
    # Event Handlers
    # ---------------------------------------------------------------

    def _handle_start_broadcast(self, event: Event) -> None:
        self._transition(LinkState.BROADCASTING)

    def _handle_stop_broadcast(self, event: Event) -> None:
        self._transition(LinkState.IDLE)

    def _handle_start_scan(self, event: Event) -> None:
        self._transition(LinkState.SCANNING)

    def _handle_stop_scan(self, event: Event) -> None:
        self._transition(LinkState.IDLE)

    def _handle_broadcast_received(self, event: Event) -> None:
        """Broadcast frame received in scanning state (7.1.2)."""
        if isinstance(event.data, BroadcastFrame):
            self.callback.on_broadcast_frame(event.data)

    def _handle_send_access_request(self, event: Event) -> None:
        """Initiate access request in scanning state (7.1.3)."""
        self._transition(LinkState.ACCESSING)
        if isinstance(event.data, dict):
            self.peer_address = event.data.get("peer_address", b"")
            requested_role = event.data.get("role", Role.T_NODE)
            self.role = requested_role

    def _handle_access_response_received(self, event: Event) -> None:
        """Access response received in accessing state (7.1.3d)."""
        if isinstance(event.data, dict) and event.data.get("accepted", False):
            role = event.data.get("role")
            if isinstance(role, Role):
                self.role = role
            self._transition(LinkState.CONNECTED)
            self._last_rx_time = time.monotonic()
            self.callback.on_access_accepted(self.role)
        else:
            self._transition(LinkState.SCANNING)
            self.callback.on_access_rejected()

    def _handle_access_request_received(self, event: Event) -> None:
        """Access request received in broadcasting state (7.1.3c), broadcaster side."""
        if isinstance(event.data, dict) and event.data.get("accepted", False):
            role = event.data.get("role", Role.G_NODE)
            if isinstance(role, Role):
                self.role = role
            self._transition(LinkState.CONNECTED)
            self._last_rx_time = time.monotonic()
            self.callback.on_access_accepted(self.role)

    def _handle_signaling_received(self, event: Event) -> None:
        """Control-plane signaling received in connected state (7.2)."""
        self._last_rx_time = time.monotonic()
        if isinstance(event.data, ControlFrame):
            msg = decode_signaling(event.data)
            self.callback.on_signaling(msg)
        else:
            self.callback.on_signaling(event.data)

    def _handle_signaling_send(self, event: Event) -> None:
        """Send control-plane signaling in connected state.

        Actual transmission is handled by upper layers; this only encodes and returns ControlFrame.
        """
        if event.data is not None:
            frame = encode_signaling(event.data)
            return frame
        return None

    def _handle_disconnect_request(self, event: Event) -> None:
        """Local disconnection request (7.2.17)."""
        self._transition(LinkState.DISCONNECTED)
        self.callback.on_disconnected(DisconnectReason.LOCAL_REQUEST)

    def _handle_disconnect_received(self, event: Event) -> None:
        """Peer disconnection indication received (7.2.17)."""
        self._transition(LinkState.DISCONNECTED)
        self.callback.on_disconnected(DisconnectReason.REMOTE_REQUEST)

    def _handle_supervision_timeout(self, event: Event) -> None:
        """Supervision timeout (connected state)."""
        self._transition(LinkState.DISCONNECTED)
        self.callback.on_disconnected(DisconnectReason.TIMEOUT)

    def _handle_start_pairing(self, event: Event) -> None:
        """Initiate pairing procedure in connected state (9.2)."""
        self._transition(LinkState.PAIRING)

    def _handle_pairing_complete(self, event: Event) -> None:
        """Pairing completed; return to connected state (encrypted)."""
        self._transition(LinkState.CONNECTED)

    def _handle_pairing_failed(self, event: Event) -> None:
        """Pairing failed; disconnect link."""
        self._transition(LinkState.DISCONNECTED)
        self.callback.on_disconnected(DisconnectReason.LOCAL_REQUEST)

    def _handle_sleep_request(self, event: Event) -> None:
        """Initiate sleep in connected state (7.2.14)."""
        self._transition(LinkState.DORMANT)
        self.callback.on_dormant()

    def _handle_wake_request(self, event: Event) -> None:
        """Local wake request (7.2.14)."""
        self._transition(LinkState.CONNECTED)
        self._last_rx_time = time.monotonic()
        self.callback.on_wakeup()

    def _handle_wake_received(self, event: Event) -> None:
        """Peer wake indication received (7.2.14)."""
        self._transition(LinkState.CONNECTED)
        self._last_rx_time = time.monotonic()
        self.callback.on_wakeup()

    def _handle_dormant_disconnect(self, event: Event) -> None:
        """Disconnect link from dormant state."""
        self._transition(LinkState.DISCONNECTED)
        self.callback.on_disconnected(DisconnectReason.LOCAL_REQUEST)

    # ---------------------------------------------------------------
    # Connected-State Convenience Methods (7.2.x)
    # ---------------------------------------------------------------

    def send_signaling(self, msg: Any) -> ControlFrame | None:
        """Send a control-plane signaling message in connected state and return the encoded ControlFrame."""
        if self.state != LinkState.CONNECTED:
            raise InvalidState(
                f"Signaling can only be sent in CONNECTED state (current: {self.state.name})"
            )
        return encode_signaling(msg)

    def update_params(self, **kwargs: Any) -> None:
        """Update link parameters."""
        for k, v in kwargs.items():
            if hasattr(self.params, k):
                setattr(self.params, k, v)

    def switch_role(self) -> None:
        """Role switch (7.2.15): swap local role indicator only."""
        if self.state != LinkState.CONNECTED:
            raise InvalidState("Role switch is only available in CONNECTED state")
        if self.role == Role.G_NODE:
            self.role = Role.T_NODE
        elif self.role == Role.T_NODE:
            self.role = Role.G_NODE

    def check_supervision_timeout(self) -> bool:
        """Check whether the supervision timer has expired. Returns True if timed out and disconnect was triggered."""
        if self.state != LinkState.CONNECTED:
            return False
        if self._last_rx_time == 0:
            return False
        elapsed_ms = (time.monotonic() - self._last_rx_time) * 1000
        if elapsed_ms > self.params.supervision_timeout:
            self.process_event(Event(EventType.SUPERVISION_TIMEOUT))
            return True
        return False

    # ---------------------------------------------------------------
    # 7.2.4 - 7.2.12 Control-Plane Procedure Convenience Methods
    # ---------------------------------------------------------------

    def request_feature_exchange(self, feature_set: int) -> ControlFrame | None:
        """Initiate feature exchange (7.2.4)

        :param feature_set: Locally supported feature set (80-bit bitmap)
        """
        from nearlink_sdr.mac.link_control import FeatureExchangeRequest
        msg = FeatureExchangeRequest(feature_set=feature_set)
        return self.send_signaling(msg)

    def respond_feature_exchange(self, feature_set: int) -> ControlFrame | None:
        """Respond to feature exchange (7.2.4)"""
        from nearlink_sdr.mac.link_control import FeatureExchangeResponse
        msg = FeatureExchangeResponse(feature_set=feature_set)
        return self.send_signaling(msg)

    def request_version_exchange(
        self, spec_version: int = 0, company_id: int = 0, sub_version: int = 0,
    ) -> ControlFrame | None:
        """Initiate version exchange (7.2.5)"""
        from nearlink_sdr.mac.link_control import VersionExchange
        msg = VersionExchange(
            spec_version=spec_version,
            company_id=company_id,
            sub_version=sub_version,
        )
        return self.send_signaling(msg)

    def request_data_length_update(
        self, max_rx_bytes: int = 251, max_rx_time: int = 2120,
        max_tx_bytes: int = 251, max_tx_time: int = 2120,
    ) -> ControlFrame | None:
        """Initiate data length update (7.2.6)"""
        from nearlink_sdr.mac.link_control import DataLengthRequest
        msg = DataLengthRequest(
            max_rx_bytes=max_rx_bytes, max_rx_time=max_rx_time,
            max_tx_bytes=max_tx_bytes, max_tx_time=max_tx_time,
        )
        return self.send_signaling(msg)

    def respond_data_length_update(
        self, max_rx_bytes: int = 251, max_rx_time: int = 2120,
        max_tx_bytes: int = 251, max_tx_time: int = 2120,
    ) -> ControlFrame | None:
        """Respond to data length update (7.2.6)"""
        from nearlink_sdr.mac.link_control import DataLengthResponse
        msg = DataLengthResponse(
            max_rx_bytes=max_rx_bytes, max_rx_time=max_rx_time,
            max_tx_bytes=max_tx_bytes, max_tx_time=max_tx_time,
        )
        return self.send_signaling(msg)

    def configure_channel_report(
        self, enable: int = 1, min_interval: int = 5, max_delay: int = 5,
    ) -> ControlFrame | None:
        """Configure channel quality reporting (7.2.7), sent by G-node"""
        from nearlink_sdr.mac.link_control import ChannelReportConfig
        msg = ChannelReportConfig(
            enable=enable, min_interval=min_interval, max_delay=max_delay,
        )
        return self.send_signaling(msg)

    def update_hop_table(
        self, effective_slot: int = 0,
        channel_count: int = 0, channel_table: bytes = b"",
    ) -> ControlFrame | None:
        """Update frequency-hopping channel table (7.2.8), sent by G-node"""
        from nearlink_sdr.mac.link_control import HopTableUpdate
        msg = HopTableUpdate(
            effective_slot=effective_slot,
            channel_count=channel_count,
            channel_table=channel_table,
        )
        return self.send_signaling(msg)

    def update_hop_map(
        self, effective_slot: int = 0, hop_map: bytes = b"",
    ) -> ControlFrame | None:
        """Update frequency-hopping map (7.2.9), sent by G-node"""
        from nearlink_sdr.mac.link_control import HopMapUpdate
        msg = HopMapUpdate(
            effective_slot=effective_slot,
            hop_map=hop_map,
        )
        return self.send_signaling(msg)

    def request_min_channels(
        self, frame_type: int = 0, bandwidth: int = 0,
        pilot_density: int = 0, min_channels: int = 2,
    ) -> ControlFrame | None:
        """Request minimum available channels (7.2.10), sent by T-node"""
        from nearlink_sdr.mac.link_control import MinAvailableChannels
        msg = MinAvailableChannels(
            frame_type=frame_type,
            bandwidth=bandwidth,
            pilot_density=pilot_density,
            min_channels=min_channels,
        )
        return self.send_signaling(msg)

    def request_crc_switch(
        self, link_id: int = 0, tx_crc_type: int = 0, rx_crc_type: int = 0,
        tx_crc_init: int = 0, rx_crc_init: int = 0,
    ) -> ControlFrame | None:
        """Request CRC switch (7.2.11)"""
        from nearlink_sdr.mac.link_control import CrcSwitchRequest
        msg = CrcSwitchRequest(
            link_id=link_id,
            tx_crc_type=tx_crc_type,
            rx_crc_type=rx_crc_type,
            tx_crc_init=tx_crc_init,
            rx_crc_init=rx_crc_init,
        )
        return self.send_signaling(msg)

    def indicate_crc_switch(
        self, link_id: int = 0, tx_crc_type: int = 0, rx_crc_type: int = 0,
        tx_crc_init: int = 0, rx_crc_init: int = 0, effective_slot: int = 0,
    ) -> ControlFrame | None:
        """Indicate CRC switch (7.2.11), switched directly by G-node"""
        from nearlink_sdr.mac.link_control import CrcSwitchIndication
        msg = CrcSwitchIndication(
            link_id=link_id,
            tx_crc_type=tx_crc_type,
            rx_crc_type=rx_crc_type,
            tx_crc_init=tx_crc_init,
            rx_crc_init=rx_crc_init,
            effective_slot=effective_slot,
        )
        return self.send_signaling(msg)

    def request_phy_update(
        self, tx_frame_type: int = 0, rx_frame_type: int = 0,
        tx_bandwidth: int = 0, rx_bandwidth: int = 0,
        tx_pilot_density: int = 0, rx_pilot_density: int = 0,
        tx_feedback_type: int = 0, rx_feedback_type: int = 0,
    ) -> ControlFrame | None:
        """Request PHY type update (7.2.12)"""
        from nearlink_sdr.mac.link_control import PhyUpdateRequest
        msg = PhyUpdateRequest(
            tx_frame_type=tx_frame_type, rx_frame_type=rx_frame_type,
            tx_bandwidth=tx_bandwidth, rx_bandwidth=rx_bandwidth,
            tx_pilot_density=tx_pilot_density, rx_pilot_density=rx_pilot_density,
            tx_feedback_type=tx_feedback_type, rx_feedback_type=rx_feedback_type,
        )
        return self.send_signaling(msg)

    def indicate_phy_update(
        self, tx_frame_type: int = 0, rx_frame_type: int = 0,
        tx_bandwidth: int = 0, rx_bandwidth: int = 0,
        tx_pilot_density: int = 0, rx_pilot_density: int = 0,
        tx_feedback_type: int = 0, rx_feedback_type: int = 0,
        effective_slot: int = 0,
    ) -> ControlFrame | None:
        """Indicate PHY type update (7.2.12), updated directly by G-node"""
        from nearlink_sdr.mac.link_control import PhyUpdateIndication
        msg = PhyUpdateIndication(
            tx_frame_type=tx_frame_type, rx_frame_type=rx_frame_type,
            tx_bandwidth=tx_bandwidth, rx_bandwidth=rx_bandwidth,
            tx_pilot_density=tx_pilot_density, rx_pilot_density=rx_pilot_density,
            tx_feedback_type=tx_feedback_type, rx_feedback_type=rx_feedback_type,
            effective_slot=effective_slot,
        )
        return self.send_signaling(msg)

    # ---------------------------------------------------------------
    # 7.2.15 Role Switch (with signaling)
    # ---------------------------------------------------------------

    def request_role_switch(
        self, effective_slot: int = 0,
    ) -> ControlFrame | None:
        """Initiate role switch request (7.2.15), sending RoleSwitchRequest signaling"""
        from nearlink_sdr.mac.link_control import RoleSwitchRequest
        msg = RoleSwitchRequest(effective_slot=effective_slot)
        return self.send_signaling(msg)

    def execute_role_switch(self, effective_slot: int = 0) -> ControlFrame | None:
        """Execute role switch: send signaling and swap local role indicator"""
        frame = self.request_role_switch(effective_slot)
        self.switch_role()
        return frame

    # ---------------------------------------------------------------
    # 7.2.16 PING Procedure
    # ---------------------------------------------------------------

    def send_ping(self) -> ControlFrame | None:
        """Initiate PING request (7.2.16)"""
        from nearlink_sdr.mac.link_control import PingRequest
        return self.send_signaling(PingRequest())

    def respond_ping(self) -> ControlFrame | None:
        """Reply with PING response (7.2.16)"""
        from nearlink_sdr.mac.link_control import PingResponse
        return self.send_signaling(PingResponse())

    # ---------------------------------------------------------------
    # 7.2.17 Link Disconnection (signaling notification)
    # ---------------------------------------------------------------

    def request_disconnect(self) -> None:
        """Initiate link disconnection (7.2.17)

        Drives the state machine into the DISCONNECTED state.
        """
        self.process_event(Event(EventType.DISCONNECT_REQUEST))

    # ---------------------------------------------------------------
    # 7.2.18 Connected-State Asynchronous Link Parameter Update
    # ---------------------------------------------------------------

    def request_async_param_update(
        self,
        event_group_period_min: int = 0,
        event_group_period_max: int = 0,
        delay_period: int = 0,
        timeout: int = 0,
        expected_period_unit: int = 0,
        effective_ref_slot: int = 0,
        offsets: tuple[int, ...] = (),
        time_slot_length: int = 0,
        time_slot_count: int = 0,
    ) -> ControlFrame | None:
        """Initiate asynchronous link parameter update request (7.2.18)"""
        from nearlink_sdr.mac.link_control import AsyncLinkParamRequest
        msg = AsyncLinkParamRequest(
            event_group_period_min=event_group_period_min,
            event_group_period_max=event_group_period_max,
            delay_period=delay_period,
            timeout=timeout,
            expected_period_unit=expected_period_unit,
            effective_ref_slot=effective_ref_slot,
            offsets=offsets,
            time_slot_length=time_slot_length,
            time_slot_count=time_slot_count,
        )
        return self.send_signaling(msg)

    def respond_async_param_update(
        self,
        event_group_period_min: int = 0,
        event_group_period_max: int = 0,
        delay_period: int = 0,
        timeout: int = 0,
        expected_period_unit: int = 0,
        effective_ref_slot: int = 0,
        offsets: tuple[int, ...] = (),
        time_slot_length: int = 0,
        time_slot_count: int = 0,
    ) -> ControlFrame | None:
        """Respond to asynchronous link parameter update (7.2.18)"""
        from nearlink_sdr.mac.link_control import AsyncLinkParamResponse
        msg = AsyncLinkParamResponse(
            event_group_period_min=event_group_period_min,
            event_group_period_max=event_group_period_max,
            delay_period=delay_period,
            timeout=timeout,
            expected_period_unit=expected_period_unit,
            effective_ref_slot=effective_ref_slot,
            offsets=offsets,
            time_slot_length=time_slot_length,
            time_slot_count=time_slot_count,
        )
        return self.send_signaling(msg)

    # ---------------------------------------------------------------
    # 7.2.19 Synchronous Isochronous Link Management
    # ---------------------------------------------------------------

    def request_isochronous_link_setup(
        self,
        event_group_set_id: int = 0,
        event_group_id: int = 0,
        effective_slot: int = 0,
        event_group_period: int = 0,
        event_period: int = 0,
        intra_event_interval: int = 0,
        inter_event_interval: int = 0,
        event_count: int = 1,
        sync_anchor_delay: int = 0,
        sync_ref_delay: int = 0,
        scheduling_slot: int = 0,
        tx_rx_indication: int = 0,
        tx_adapt_mode: int = 0,
        rx_adapt_mode: int = 0,
        tx_link_id: int = 0,
        rx_link_id: int = 0,
        tx_frame_type: int = 0,
        rx_frame_type: int = 0,
        tx_bandwidth: int = 0,
        rx_bandwidth: int = 0,
        tx_pilot_density: int = 0,
        rx_pilot_density: int = 0,
        tx_sdu_max: int = 0,
        rx_sdu_max: int = 0,
        tx_sdu_period: int = 0,
        rx_sdu_period: int = 0,
        tx_pdu_max: int = 0,
        rx_pdu_max: int = 0,
        tx_max_time_offset: int = 0,
        rx_max_time_offset: int = 0,
        tx_new_pkt_count: int = 1,
        rx_new_pkt_count: int = 1,
        tx_crc_init: int = 0,
        rx_crc_init: int = 0,
        tx_discard_period: int = 3,
        rx_discard_period: int = 3,
        tx_crc_type: int = 0,
        rx_crc_type: int = 0,
        tx_feedback_type: int = 0,
        rx_feedback_type: int = 0,
    ) -> ControlFrame | None:
        """Initiate synchronous isochronous link setup (7.2.19.1)"""
        from nearlink_sdr.mac.link_control import IsochronousLinkSetup
        msg = IsochronousLinkSetup(
            event_group_set_id=event_group_set_id,
            event_group_id=event_group_id,
            effective_slot=effective_slot,
            event_group_period=event_group_period,
            event_period=event_period,
            intra_event_interval=intra_event_interval,
            inter_event_interval=inter_event_interval,
            event_count=event_count,
            sync_anchor_delay=sync_anchor_delay,
            sync_ref_delay=sync_ref_delay,
            scheduling_slot=scheduling_slot,
            tx_rx_indication=tx_rx_indication,
            tx_adapt_mode=tx_adapt_mode,
            rx_adapt_mode=rx_adapt_mode,
            tx_link_id=tx_link_id,
            rx_link_id=rx_link_id,
            tx_frame_type=tx_frame_type,
            rx_frame_type=rx_frame_type,
            tx_bandwidth=tx_bandwidth,
            rx_bandwidth=rx_bandwidth,
            tx_pilot_density=tx_pilot_density,
            rx_pilot_density=rx_pilot_density,
            tx_sdu_max=tx_sdu_max,
            rx_sdu_max=rx_sdu_max,
            tx_sdu_period=tx_sdu_period,
            rx_sdu_period=rx_sdu_period,
            tx_pdu_max=tx_pdu_max,
            rx_pdu_max=rx_pdu_max,
            tx_max_time_offset=tx_max_time_offset,
            rx_max_time_offset=rx_max_time_offset,
            tx_new_pkt_count=tx_new_pkt_count,
            rx_new_pkt_count=rx_new_pkt_count,
            tx_crc_init=tx_crc_init,
            rx_crc_init=rx_crc_init,
            tx_discard_period=tx_discard_period,
            rx_discard_period=rx_discard_period,
            tx_crc_type=tx_crc_type,
            rx_crc_type=rx_crc_type,
            tx_feedback_type=tx_feedback_type,
            rx_feedback_type=rx_feedback_type,
        )
        return self.send_signaling(msg)

    def request_isochronous_param_exchange(
        self,
        event_group_set_id: int = 0,
        event_group_id: int = 0,
        event_group_period: int = 0,
        event_period: int = 0,
        intra_event_interval: int = 0,
        inter_event_interval: int = 0,
        event_count: int = 1,
        sync_anchor_delay: int = 0,
        sync_ref_delay: int = 0,
        param_tag_id: int = 0,
        tx_rx_indication: int = 0,
        tx_adapt_mode: int = 0,
        rx_adapt_mode: int = 0,
        tx_link_id: int = 0,
        rx_link_id: int = 0,
        tx_frame_type: int = 0,
        rx_frame_type: int = 0,
        tx_bandwidth: int = 0,
        rx_bandwidth: int = 0,
        tx_pilot_density: int = 0,
        rx_pilot_density: int = 0,
        tx_sdu_max: int = 0,
        rx_sdu_max: int = 0,
        tx_sdu_period: int = 0,
        rx_sdu_period: int = 0,
        tx_pdu_max: int = 0,
        rx_pdu_max: int = 0,
        tx_max_time_offset: int = 0,
        rx_max_time_offset: int = 0,
        tx_new_pkt_count: int = 1,
        rx_new_pkt_count: int = 1,
        tx_crc_init: int = 0,
        rx_crc_init: int = 0,
        tx_discard_period: int = 3,
        rx_discard_period: int = 3,
        tx_crc_type: int = 0,
        rx_crc_type: int = 0,
        tx_feedback_type: int = 0,
        rx_feedback_type: int = 0,
    ) -> ControlFrame | None:
        """Initiate synchronous isochronous parameter exchange request (7.2.19.2)"""
        from nearlink_sdr.mac.link_control import IsochronousParamExchangeRequest
        msg = IsochronousParamExchangeRequest(
            event_group_set_id=event_group_set_id,
            event_group_id=event_group_id,
            event_group_period=event_group_period,
            event_period=event_period,
            intra_event_interval=intra_event_interval,
            inter_event_interval=inter_event_interval,
            event_count=event_count,
            sync_anchor_delay=sync_anchor_delay,
            sync_ref_delay=sync_ref_delay,
            param_tag_id=param_tag_id,
            tx_rx_indication=tx_rx_indication,
            tx_adapt_mode=tx_adapt_mode,
            rx_adapt_mode=rx_adapt_mode,
            tx_link_id=tx_link_id,
            rx_link_id=rx_link_id,
            tx_frame_type=tx_frame_type,
            rx_frame_type=rx_frame_type,
            tx_bandwidth=tx_bandwidth,
            rx_bandwidth=rx_bandwidth,
            tx_pilot_density=tx_pilot_density,
            rx_pilot_density=rx_pilot_density,
            tx_sdu_max=tx_sdu_max,
            rx_sdu_max=rx_sdu_max,
            tx_sdu_period=tx_sdu_period,
            rx_sdu_period=rx_sdu_period,
            tx_pdu_max=tx_pdu_max,
            rx_pdu_max=rx_pdu_max,
            tx_max_time_offset=tx_max_time_offset,
            rx_max_time_offset=rx_max_time_offset,
            tx_new_pkt_count=tx_new_pkt_count,
            rx_new_pkt_count=rx_new_pkt_count,
            tx_crc_init=tx_crc_init,
            rx_crc_init=rx_crc_init,
            tx_discard_period=tx_discard_period,
            rx_discard_period=rx_discard_period,
            tx_crc_type=tx_crc_type,
            rx_crc_type=rx_crc_type,
            tx_feedback_type=tx_feedback_type,
            rx_feedback_type=rx_feedback_type,
        )
        return self.send_signaling(msg)

    def respond_isochronous_param_exchange(
        self, **kwargs: int,
    ) -> ControlFrame | None:
        """Respond to synchronous isochronous parameter exchange (7.2.19.2)"""
        from nearlink_sdr.mac.link_control import IsochronousParamExchangeResponse
        defaults = {
            "event_group_set_id": 0, "event_group_id": 0,
            "event_group_period": 0, "event_period": 0,
            "intra_event_interval": 0, "inter_event_interval": 0,
            "event_count": 1, "sync_anchor_delay": 0, "sync_ref_delay": 0,
            "param_tag_id": 0, "tx_rx_indication": 0,
            "tx_adapt_mode": 0, "rx_adapt_mode": 0,
            "tx_link_id": 0, "rx_link_id": 0,
            "tx_frame_type": 0, "rx_frame_type": 0,
            "tx_bandwidth": 0, "rx_bandwidth": 0,
            "tx_pilot_density": 0, "rx_pilot_density": 0,
            "tx_sdu_max": 0, "rx_sdu_max": 0,
            "tx_sdu_period": 0, "rx_sdu_period": 0,
            "tx_pdu_max": 0, "rx_pdu_max": 0,
            "tx_max_time_offset": 0, "rx_max_time_offset": 0,
            "tx_new_pkt_count": 1, "rx_new_pkt_count": 1,
            "tx_crc_init": 0, "rx_crc_init": 0,
            "tx_discard_period": 3, "rx_discard_period": 3,
            "tx_crc_type": 0, "rx_crc_type": 0,
            "tx_feedback_type": 0, "rx_feedback_type": 0,
        }
        defaults.update(kwargs)
        msg = IsochronousParamExchangeResponse(**defaults)
        return self.send_signaling(msg)

    def request_isochronous_param_update(
        self,
        param_tag_id: int = 0,
        event_group_set_id: int = 0,
        event_group_id: int = 0,
    ) -> ControlFrame | None:
        """Initiate synchronous isochronous parameter update request (7.2.19.3)"""
        from nearlink_sdr.mac.link_control import IsochronousParamUpdateRequest
        msg = IsochronousParamUpdateRequest(
            param_tag_id=param_tag_id,
            event_group_set_id=event_group_set_id,
            event_group_id=event_group_id,
        )
        return self.send_signaling(msg)

    def indicate_isochronous_param_update(
        self,
        param_tag_id: int = 0,
        event_group_set_id: int = 0,
        event_group_id: int = 0,
        effective_ref_slot: int = 0,
        event_group_offset: int = 0,
    ) -> ControlFrame | None:
        """Send synchronous isochronous parameter update indication (7.2.19.3)"""
        from nearlink_sdr.mac.link_control import IsochronousParamUpdateIndication
        msg = IsochronousParamUpdateIndication(
            param_tag_id=param_tag_id,
            event_group_set_id=event_group_set_id,
            event_group_id=event_group_id,
            effective_ref_slot=effective_ref_slot,
            event_group_offset=event_group_offset,
        )
        return self.send_signaling(msg)

    # -------------------------------------------------------------------
    # 7.2.20  Broadcast Link Management
    # -------------------------------------------------------------------

    def indicate_broadcast_link_setup(self, **kwargs) -> ControlFrame | None:
        """Send connected-state broadcast link setup indication (7.2.20)"""
        from nearlink_sdr.mac.link_control import BroadcastLinkSetup
        defaults: dict = {
            "transmission_type": 0, "adapt_mode": 0,
            "event_group_set_id": 0, "event_group_count": 1,
            "event_group_id": 0, "effective_slot": 0,
            "event_group_interval": 1, "event_group_period": 100,
            "event_period": 10, "event_count": 1,
            "base_link_id": 0, "frame_type": 0, "bandwidth": 0,
            "pilot_density": 0, "sdu_max": 251, "sdu_period": 0,
            "pdu_max": 251, "new_pkt_count": 1, "crc_type": 0,
            "crc_base_init": 0, "hop_map": b"\xff" * 10,
            "sync_anchor_delay": 0, "sync_ref_delay": 0,
        }
        defaults.update(kwargs)
        return self.send_signaling(BroadcastLinkSetup(**defaults))

    def indicate_broadcast_link_param_update(
        self, **kwargs,
    ) -> ControlFrame | None:
        """Send broadcast link parameter update indication (7.2.20)"""
        from nearlink_sdr.mac.link_control import BroadcastLinkParamUpdate
        defaults: dict = {
            "event_group_set_id": 0, "event_group_count": 1,
            "event_group_id": 0, "event_group_period": 100,
            "event_period": 10, "event_count": 1,
            "frame_type": 0, "bandwidth": 0, "pilot_density": 0,
            "sdu_max": 251, "new_pkt_count": 1, "adapt_mode": 0,
            "sdu_period": 0, "pdu_max": 251, "crc_type": 0,
            "crc_base_init": 0, "sync_anchor_delay": 0,
            "sync_ref_delay": 0, "effective_ref_slot": 0,
            "event_group_offset": 0,
        }
        defaults.update(kwargs)
        return self.send_signaling(BroadcastLinkParamUpdate(**defaults))

    def update_broadcast_hop_map(
        self,
        hop_map: bytes = b"\xff" * 10,
        effective_slot: int = 0,
    ) -> ControlFrame | None:
        """Send broadcast link hop-map update indication (7.2.20)"""
        from nearlink_sdr.mac.link_control import BroadcastHopMapUpdate
        return self.send_signaling(
            BroadcastHopMapUpdate(hop_map=hop_map,
                                  effective_slot=effective_slot))

    def indicate_broadcast_link_disconnect(
        self,
        link_id: int = 0,
        error_reason: int = 0,
    ) -> ControlFrame | None:
        """Send broadcast link disconnection indication (7.2.20)"""
        from nearlink_sdr.mac.link_control import BroadcastLinkDisconnect
        return self.send_signaling(
            BroadcastLinkDisconnect(link_id=link_id,
                                    error_reason=error_reason))

    # -------------------------------------------------------------------
    # 7.2.21  System Management Frame (SMF) Link Management
    # -------------------------------------------------------------------

    def request_smf_param_update(
        self,
        smf_period: int = 100,
        smf_start_offset: int = 0,
        link_id: int = 0,
        frame_type: int = 0,
        bandwidth: int = 0,
        pilot_density: int = 0,
        crc_type: int = 0,
    ) -> ControlFrame | None:
        """Send SMF parameter update request (7.2.21)"""
        from nearlink_sdr.mac.link_control import SMFParamUpdateRequest
        return self.send_signaling(SMFParamUpdateRequest(
            smf_period=smf_period, smf_start_offset=smf_start_offset,
            link_id=link_id, frame_type=frame_type, bandwidth=bandwidth,
            pilot_density=pilot_density, crc_type=crc_type))

    def indicate_smf_param_update(
        self,
        smf_period: int = 100,
        smf_start_offset: int = 0,
        link_id: int = 0,
        frame_type: int = 0,
        bandwidth: int = 0,
        pilot_density: int = 0,
        crc_type: int = 0,
        crc_init: int = 0,
    ) -> ControlFrame | None:
        """Send SMF parameter update indication (7.2.21)"""
        from nearlink_sdr.mac.link_control import SMFParamUpdateIndication
        return self.send_signaling(SMFParamUpdateIndication(
            smf_period=smf_period, smf_start_offset=smf_start_offset,
            link_id=link_id, frame_type=frame_type, bandwidth=bandwidth,
            pilot_density=pilot_density, crc_type=crc_type,
            crc_init=crc_init))

    def request_smf_timeslot_update(
        self,
        link_id: int = 0,
        current_offset: int = 0,
        offsets: tuple[int, ...] = (0, 0, 0, 0),
    ) -> ControlFrame | None:
        """Send SMF time-slice update request (7.2.21)"""
        from nearlink_sdr.mac.link_control import SMFTimeSlotUpdateRequest
        return self.send_signaling(SMFTimeSlotUpdateRequest(
            link_id=link_id, current_offset=current_offset,
            offsets=offsets))

    def respond_smf_timeslot_update(
        self,
        link_id: int = 0,
        offset: int = 0,
        effective_slot: int = 0,
    ) -> ControlFrame | None:
        """Send SMF time-slice update response (7.2.21)"""
        from nearlink_sdr.mac.link_control import SMFTimeSlotUpdateResponse
        return self.send_signaling(SMFTimeSlotUpdateResponse(
            link_id=link_id, offset=offset,
            effective_slot=effective_slot))

    def terminate_smf_signaling(
        self,
        terminate_type: int = 0,
    ) -> ControlFrame | None:
        """Send SMF signaling transmission termination (7.2.21)"""
        from nearlink_sdr.mac.link_control import SMFSignalingTerminate
        return self.send_signaling(
            SMFSignalingTerminate(terminate_type=terminate_type))

    # -------------------------------------------------------------------
    # 7.2.22  Asynchronous Multicast Link Management
    # -------------------------------------------------------------------

    def indicate_async_multicast_link_setup(
        self, **kwargs,
    ) -> ControlFrame | None:
        """Send asynchronous multicast link setup indication (7.2.22)"""
        from nearlink_sdr.mac.link_control import AsyncMulticastLinkSetup
        defaults: dict = {
            "event_group_set_id": 0, "event_group_id": 0,
            "effective_slot": 0, "event_group_period": 100,
            "event_period": 10, "intra_event_interval": 0,
            "inter_event_interval": 0, "scheduling_slot": 0,
            "tx_rx_indication": 0, "tx_link_id": 0, "rx_link_id": 0,
            "tx_frame_type": 0, "rx_frame_type": 0,
            "tx_bandwidth": 0, "rx_bandwidth": 0,
            "tx_pilot_density": 0, "rx_pilot_density": 0,
            "tx_sdu_max": 251, "rx_sdu_max": 251,
            "tx_sdu_period": 0, "rx_sdu_period": 0,
            "tx_pdu_max": 251, "rx_pdu_max": 251,
            "tx_max_time_offset": 0, "rx_max_time_offset": 0,
            "tx_crc_init": 0, "rx_crc_init": 0,
            "tx_crc_type": 0, "rx_crc_type": 0,
            "tx_feedback_type": 0, "rx_feedback_type": 0,
        }
        defaults.update(kwargs)
        return self.send_signaling(AsyncMulticastLinkSetup(**defaults))

    def request_async_multicast_param_exchange(
        self,
        payload: bytes = b"\x00" * 41,
    ) -> ControlFrame | None:
        """Send asynchronous multicast link parameter exchange request (7.2.22)"""
        from nearlink_sdr.mac.link_control import (
            AsyncMulticastParamExchangeRequest,
        )
        return self.send_signaling(
            AsyncMulticastParamExchangeRequest(payload=payload))

    def respond_async_multicast_param_exchange(
        self,
        payload: bytes = b"\x00" * 41,
    ) -> ControlFrame | None:
        """Send asynchronous multicast link parameter exchange response (7.2.22)"""
        from nearlink_sdr.mac.link_control import (
            AsyncMulticastParamExchangeResponse,
        )
        return self.send_signaling(
            AsyncMulticastParamExchangeResponse(payload=payload))

    def request_async_multicast_param_update(
        self,
        param_tag_id: int = 0,
        event_group_set_id: int = 0,
        event_group_id: int = 0,
    ) -> ControlFrame | None:
        """Send asynchronous multicast link parameter update request (7.2.22)"""
        from nearlink_sdr.mac.link_control import (
            AsyncMulticastParamUpdateRequest,
        )
        return self.send_signaling(AsyncMulticastParamUpdateRequest(
            param_tag_id=param_tag_id,
            event_group_set_id=event_group_set_id,
            event_group_id=event_group_id))

    def indicate_async_multicast_param_update(
        self,
        param_tag_id: int = 0,
        event_group_set_id: int = 0,
        event_group_id: int = 0,
        effective_ref_slot: int = 0,
        event_group_offset: int = 0,
    ) -> ControlFrame | None:
        """Send asynchronous multicast link parameter update indication (7.2.22)"""
        from nearlink_sdr.mac.link_control import (
            AsyncMulticastParamUpdateIndication,
        )
        return self.send_signaling(AsyncMulticastParamUpdateIndication(
            param_tag_id=param_tag_id,
            event_group_set_id=event_group_set_id,
            event_group_id=event_group_id,
            effective_ref_slot=effective_ref_slot,
            event_group_offset=event_group_offset))

    def indicate_async_multicast_reconfig(
        self, **kwargs,
    ) -> ControlFrame | None:
        """Send asynchronous multicast link parameter reconfiguration indication (7.2.22)"""
        from nearlink_sdr.mac.link_control import AsyncMulticastReconfig
        defaults: dict = {
            "effective_ref_slot": 0, "event_group_offset": 0,
            "event_group_period": 100, "event_period": 10,
            "delay_period": 0, "timeout": 300,
            "intra_event_interval": 0, "inter_event_interval": 0,
            "event_count": 1, "payload_count": 0,
            "scheduling_slot": 0, "tx_rx_indication": 0,
            "tx_max_pdu": 251, "rx_max_pdu": 251,
            "tx_max_time_offset": 0, "rx_max_time_offset": 0,
        }
        defaults.update(kwargs)
        return self.send_signaling(AsyncMulticastReconfig(**defaults))

    def disconnect_multicast(
        self,
        link_id: int = 0,
    ) -> ControlFrame | None:
        """Send multicast link disconnection indication (7.2.22)"""
        from nearlink_sdr.mac.link_control import MulticastDisconnect
        return self.send_signaling(
            MulticastDisconnect(link_id=link_id))

    # -------------------------------------------------------------------
    # 7.2.23  Narrowband Frequency-Hopping Measurement
    # -------------------------------------------------------------------

    def request_narrowband_meas_cap(self) -> ControlFrame | None:
        """Send narrowband frequency-hopping measurement capability request (7.2.23)"""
        from nearlink_sdr.mac.link_control import NarrowbandMeasCapRequest
        return self.send_signaling(NarrowbandMeasCapRequest())

    def respond_narrowband_meas_cap(
        self,
        payload: bytes = b"\x00" * 32,
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping measurement capability response (7.2.23)"""
        from nearlink_sdr.mac.link_control import NarrowbandMeasCapResponse
        return self.send_signaling(
            NarrowbandMeasCapResponse(payload=payload))

    def config_narrowband_meas(
        self,
        payload: bytes = b"",
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping measurement signal configuration (7.2.23)"""
        from nearlink_sdr.mac.link_control import NarrowbandMeasConfig
        return self.send_signaling(
            NarrowbandMeasConfig(payload=payload))

    def report_narrowband_meas(
        self,
        payload: bytes = b"",
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping measurement report (7.2.23)"""
        from nearlink_sdr.mac.link_control import NarrowbandMeasReport
        return self.send_signaling(
            NarrowbandMeasReport(payload=payload))

    def action_narrowband_meas(
        self,
        config_index: int = 0,
        start_slot: int = 0,
        action_config: int = 0,
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping measurement action indication (7.2.23)"""
        from nearlink_sdr.mac.link_control import NarrowbandMeasAction
        return self.send_signaling(NarrowbandMeasAction(
            config_index=config_index, start_slot=start_slot,
            action_config=action_config))

    def request_coordinate(self) -> ControlFrame | None:
        """Send coordinate information request (7.2.23)"""
        from nearlink_sdr.mac.link_control import CoordinateRequest
        return self.send_signaling(CoordinateRequest())

    def report_coordinate(
        self,
        rel_x: int = 0, rel_y: int = 0, rel_z: int = 0,
        abs_lon: int = 0, abs_lat: int = 0, abs_alt: int = 0,
    ) -> ControlFrame | None:
        """Send coordinate information report (7.2.23)"""
        from nearlink_sdr.mac.link_control import CoordinateReport
        return self.send_signaling(CoordinateReport(
            rel_x=rel_x, rel_y=rel_y, rel_z=rel_z,
            abs_lon=abs_lon, abs_lat=abs_lat, abs_alt=abs_alt))

    def config_coordinate(
        self,
        rel_x: int = 0, rel_y: int = 0, rel_z: int = 0,
        abs_lon: int = 0, abs_lat: int = 0, abs_alt: int = 0,
    ) -> ControlFrame | None:
        """Send coordinate information configuration (7.2.23)"""
        from nearlink_sdr.mac.link_control import CoordinateConfig
        return self.send_signaling(CoordinateConfig(
            rel_x=rel_x, rel_y=rel_y, rel_z=rel_z,
            abs_lon=abs_lon, abs_lat=abs_lat, abs_alt=abs_alt))

    def request_narrowband_delay(self) -> ControlFrame | None:
        """Send narrowband frequency-hopping measurement delay request (7.2.23)"""
        from nearlink_sdr.mac.link_control import NarrowbandDelayRequest
        return self.send_signaling(NarrowbandDelayRequest())

    def respond_narrowband_delay(
        self,
        payload: bytes = b"",
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping measurement delay response (7.2.23)"""
        from nearlink_sdr.mac.link_control import NarrowbandDelayResponse
        return self.send_signaling(
            NarrowbandDelayResponse(payload=payload))

    # -------------------------------------------------------------------
    # 7.2.24  UWB Pulse Measurement and Sensing
    # -------------------------------------------------------------------

    def request_uwb_meas_cap(self) -> ControlFrame | None:
        """Send UWB pulse measurement capability request (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBMeasCapRequest
        return self.send_signaling(UWBMeasCapRequest())

    def respond_uwb_meas_cap(
        self,
        payload: bytes = b"\x00" * 50,
    ) -> ControlFrame | None:
        """Send UWB pulse measurement capability response (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBMeasCapResponse
        return self.send_signaling(
            UWBMeasCapResponse(payload=payload))

    def config_uwb_meas(
        self,
        payload: bytes = b"",
    ) -> ControlFrame | None:
        """Send UWB pulse measurement configuration (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBMeasConfig
        return self.send_signaling(UWBMeasConfig(payload=payload))

    def feedback_uwb_meas_config(
        self,
        config_index: int = 0,
        status: int = 0,
    ) -> ControlFrame | None:
        """Send UWB pulse measurement configuration feedback (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBMeasConfigFeedback
        return self.send_signaling(UWBMeasConfigFeedback(
            config_index=config_index, status=status))

    def report_uwb_meas(
        self,
        payload: bytes = b"",
    ) -> ControlFrame | None:
        """Send UWB pulse measurement report (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBMeasReport
        return self.send_signaling(UWBMeasReport(payload=payload))

    def action_uwb_meas(
        self,
        config_index: int = 0,
        start_slot: int = 0,
        action_config: int = 0,
    ) -> ControlFrame | None:
        """Send UWB pulse measurement action indication (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBMeasAction
        return self.send_signaling(UWBMeasAction(
            config_index=config_index, start_slot=start_slot,
            action_config=action_config))

    def request_uwb_sensing_cap(self) -> ControlFrame | None:
        """Send UWB pulse sensing capability request (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBSensingCapRequest
        return self.send_signaling(UWBSensingCapRequest())

    def respond_uwb_sensing_cap(
        self,
        payload: bytes = b"\x00" * 51,
    ) -> ControlFrame | None:
        """Send UWB pulse sensing capability response (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBSensingCapResponse
        return self.send_signaling(
            UWBSensingCapResponse(payload=payload))

    def config_uwb_sensing(
        self,
        payload: bytes = b"",
    ) -> ControlFrame | None:
        """Send UWB pulse sensing configuration (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBSensingConfig
        return self.send_signaling(
            UWBSensingConfig(payload=payload))

    def feedback_uwb_sensing_config(
        self,
        config_index: int = 0,
        status: int = 0,
    ) -> ControlFrame | None:
        """Send UWB pulse sensing configuration feedback (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBSensingConfigFeedback
        return self.send_signaling(UWBSensingConfigFeedback(
            config_index=config_index, status=status))

    def report_uwb_sensing(
        self,
        payload: bytes = b"",
    ) -> ControlFrame | None:
        """Send UWB pulse sensing report (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBSensingReport
        return self.send_signaling(
            UWBSensingReport(payload=payload))

    def action_uwb_sensing(
        self,
        config_index: int = 0,
        start_slot: int = 0,
        action_config: int = 0,
    ) -> ControlFrame | None:
        """Send UWB pulse sensing action indication (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBSensingAction
        return self.send_signaling(UWBSensingAction(
            config_index=config_index, start_slot=start_slot,
            action_config=action_config))

    def request_uwb_sensing_process(
        self,
        payload: bytes = b"\x00" * 16,
    ) -> ControlFrame | None:
        """Send UWB pulse sensing process request (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBSensingProcessRequest
        return self.send_signaling(
            UWBSensingProcessRequest(payload=payload))

    def feedback_uwb_sensing_process(
        self,
        process_index: int = 0,
        status: int = 0,
    ) -> ControlFrame | None:
        """Send UWB pulse sensing process feedback (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBSensingProcessFeedback
        return self.send_signaling(UWBSensingProcessFeedback(
            process_index=process_index, status=status))

    def request_uwb_proxy_sensing(
        self,
        proxy_index: int = 0,
        sensing_index: int = 0,
        meas_quantity: int = 0,
        report_period: int = 0,
        bandwidth: int = 0,
    ) -> ControlFrame | None:
        """Send UWB pulse proxy sensing request (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBProxySensingRequest
        return self.send_signaling(UWBProxySensingRequest(
            proxy_index=proxy_index, sensing_index=sensing_index,
            meas_quantity=meas_quantity, report_period=report_period,
            bandwidth=bandwidth))

    def feedback_uwb_proxy_sensing(
        self,
        proxy_index: int = 0,
        sensing_index: int = 0,
        status: int = 0,
        meas_quantity1: int = 0,
        meas_quantity2: int = 0,
        bandwidth1: int = 0,
        bandwidth2: int = 0,
    ) -> ControlFrame | None:
        """Send UWB pulse proxy sensing feedback (7.2.24)"""
        from nearlink_sdr.mac.link_control import UWBProxySensingFeedback
        return self.send_signaling(UWBProxySensingFeedback(
            proxy_index=proxy_index, sensing_index=sensing_index,
            status=status, meas_quantity1=meas_quantity1,
            meas_quantity2=meas_quantity2, bandwidth1=bandwidth1,
            bandwidth2=bandwidth2))

    # -------------------------------------------------------------------
    # 7.2.25  Narrowband Frequency-Hopping Sensing
    # -------------------------------------------------------------------

    def request_narrowband_sensing(
        self,
        payload: bytes = b"\x00" * 16,
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping sensing process request (7.2.25)"""
        from nearlink_sdr.mac.link_control import NarrowbandSensingRequest
        return self.send_signaling(
            NarrowbandSensingRequest(payload=payload))

    def feedback_narrowband_sensing(
        self,
        process_index: int = 0,
        status: int = 0,
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping sensing process feedback (7.2.25)"""
        from nearlink_sdr.mac.link_control import NarrowbandSensingFeedback
        return self.send_signaling(NarrowbandSensingFeedback(
            process_index=process_index, status=status))

    def request_narrowband_sensing_cap(self) -> ControlFrame | None:
        """Send narrowband frequency-hopping sensing capability request (7.2.25)"""
        from nearlink_sdr.mac.link_control import (
            NarrowbandSensingCapRequest,
        )
        return self.send_signaling(NarrowbandSensingCapRequest())

    def respond_narrowband_sensing_cap(
        self,
        payload: bytes = b"\x00" * 50,
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping sensing capability response (7.2.25)"""
        from nearlink_sdr.mac.link_control import (
            NarrowbandSensingCapResponse,
        )
        return self.send_signaling(
            NarrowbandSensingCapResponse(payload=payload))

    def config_narrowband_sensing(
        self,
        payload: bytes = b"",
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping sensing configuration (7.2.25)"""
        from nearlink_sdr.mac.link_control import NarrowbandSensingConfig
        return self.send_signaling(
            NarrowbandSensingConfig(payload=payload))

    def feedback_narrowband_sensing_config(
        self,
        config_index: int = 0,
        status: int = 0,
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping sensing configuration feedback (7.2.25)"""
        from nearlink_sdr.mac.link_control import (
            NarrowbandSensingConfigFeedback,
        )
        return self.send_signaling(NarrowbandSensingConfigFeedback(
            config_index=config_index, status=status))

    def report_narrowband_sensing(
        self,
        payload: bytes = b"",
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping sensing report (7.2.25)"""
        from nearlink_sdr.mac.link_control import NarrowbandSensingReport
        return self.send_signaling(
            NarrowbandSensingReport(payload=payload))

    def action_narrowband_sensing(
        self,
        config_index: int = 0,
        start_slot: int = 0,
        action_config: int = 0,
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping sensing action indication (7.2.25)"""
        from nearlink_sdr.mac.link_control import NarrowbandSensingAction
        return self.send_signaling(NarrowbandSensingAction(
            config_index=config_index, start_slot=start_slot,
            action_config=action_config))

    def request_narrowband_proxy_sensing(
        self,
        proxy_index: int = 0,
        sensing_index: int = 0,
        meas_quantity: int = 0,
        report_period: int = 0,
        bandwidth: int = 0,
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping proxy sensing request (7.2.25)"""
        from nearlink_sdr.mac.link_control import (
            NarrowbandProxySensingRequest,
        )
        return self.send_signaling(NarrowbandProxySensingRequest(
            proxy_index=proxy_index, sensing_index=sensing_index,
            meas_quantity=meas_quantity, report_period=report_period,
            bandwidth=bandwidth))

    def feedback_narrowband_proxy_sensing(
        self,
        proxy_index: int = 0,
        sensing_index: int = 0,
        status: int = 0,
        meas_quantity1: int = 0,
        meas_quantity2: int = 0,
        bandwidth1: int = 0,
        bandwidth2: int = 0,
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping proxy sensing feedback (7.2.25)"""
        from nearlink_sdr.mac.link_control import (
            NarrowbandProxySensingFeedback,
        )
        return self.send_signaling(NarrowbandProxySensingFeedback(
            proxy_index=proxy_index, sensing_index=sensing_index,
            status=status, meas_quantity1=meas_quantity1,
            meas_quantity2=meas_quantity2, bandwidth1=bandwidth1,
            bandwidth2=bandwidth2))

    def request_narrowband_meas_config_update(
        self,
        payload: bytes = b"\x00" * 32,
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping measurement signal config update request (7.2.25)"""
        from nearlink_sdr.mac.link_control import (
            NarrowbandMeasConfigUpdateRequest,
        )
        return self.send_signaling(
            NarrowbandMeasConfigUpdateRequest(payload=payload))

    def indicate_narrowband_meas_config_update(
        self,
        payload: bytes = b"\x00" * 32,
    ) -> ControlFrame | None:
        """Send narrowband frequency-hopping measurement signal config update indication (7.2.25)"""
        from nearlink_sdr.mac.link_control import (
            NarrowbandMeasConfigUpdateIndication,
        )
        return self.send_signaling(
            NarrowbandMeasConfigUpdateIndication(payload=payload))

    # -------------------------------------------------------------------
    # Resource Reservation
    # -------------------------------------------------------------------

    def reserve_resource(
        self,
        config_index: int = 0,
        effective_slot: int = 0,
        event_group_period: int = 100,
        event_period: int = 10,
        event_length: int = 1,
        event_count: int = 1,
        scheduling_slot: int = 0,
    ) -> ControlFrame | None:
        """Send resource reservation indication (7.3.2.91)"""
        from nearlink_sdr.mac.link_control import ResourceReservation
        return self.send_signaling(ResourceReservation(
            config_index=config_index, effective_slot=effective_slot,
            event_group_period=event_group_period,
            event_period=event_period, event_length=event_length,
            event_count=event_count, scheduling_slot=scheduling_slot))

    def terminate_resource_reservation(
        self,
        config_index: int = 0,
        reason: int = 0,
    ) -> ControlFrame | None:
        """Send resource reservation termination (7.3.2.92)"""
        from nearlink_sdr.mac.link_control import (
            ResourceReservationTerminate,
        )
        return self.send_signaling(ResourceReservationTerminate(
            config_index=config_index, reason=reason))


# -----------------------------------------------------------------------
# Exceptions
# -----------------------------------------------------------------------

class InvalidTransition(Exception):
    """Invalid state transition."""


class InvalidState(Exception):
    """Operation not permitted in the current state."""


# -----------------------------------------------------------------------
# Event Dispatch Table
# -----------------------------------------------------------------------

_HandlerFunc = type(LinkManager._handle_start_broadcast)

_HANDLERS: dict[tuple[LinkState, EventType], _HandlerFunc] = {
    # IDLE
    (LinkState.IDLE, EventType.START_BROADCAST):
        LinkManager._handle_start_broadcast,
    (LinkState.IDLE, EventType.START_SCAN):
        LinkManager._handle_start_scan,
    # BROADCASTING
    (LinkState.BROADCASTING, EventType.STOP_BROADCAST):
        LinkManager._handle_stop_broadcast,
    (LinkState.BROADCASTING, EventType.ACCESS_REQUEST_RECEIVED):
        LinkManager._handle_access_request_received,
    # SCANNING
    (LinkState.SCANNING, EventType.STOP_SCAN):
        LinkManager._handle_stop_scan,
    (LinkState.SCANNING, EventType.BROADCAST_RECEIVED):
        LinkManager._handle_broadcast_received,
    (LinkState.SCANNING, EventType.SEND_ACCESS_REQUEST):
        LinkManager._handle_send_access_request,
    # ACCESSING
    (LinkState.ACCESSING, EventType.ACCESS_RESPONSE_RECEIVED):
        LinkManager._handle_access_response_received,
    # CONNECTED
    (LinkState.CONNECTED, EventType.SIGNALING_RECEIVED):
        LinkManager._handle_signaling_received,
    (LinkState.CONNECTED, EventType.SIGNALING_SEND):
        LinkManager._handle_signaling_send,
    (LinkState.CONNECTED, EventType.DISCONNECT_REQUEST):
        LinkManager._handle_disconnect_request,
    (LinkState.CONNECTED, EventType.DISCONNECT_RECEIVED):
        LinkManager._handle_disconnect_received,
    (LinkState.CONNECTED, EventType.SUPERVISION_TIMEOUT):
        LinkManager._handle_supervision_timeout,
    # CONNECTED → PAIRING
    (LinkState.CONNECTED, EventType.START_PAIRING):
        LinkManager._handle_start_pairing,
    # CONNECTED → DORMANT (7.2.14)
    (LinkState.CONNECTED, EventType.SLEEP_REQUEST):
        LinkManager._handle_sleep_request,
    # PAIRING
    (LinkState.PAIRING, EventType.PAIRING_COMPLETE):
        LinkManager._handle_pairing_complete,
    (LinkState.PAIRING, EventType.PAIRING_FAILED):
        LinkManager._handle_pairing_failed,
    # DORMANT (7.2.14)
    (LinkState.DORMANT, EventType.WAKE_REQUEST):
        LinkManager._handle_wake_request,
    (LinkState.DORMANT, EventType.WAKE_RECEIVED):
        LinkManager._handle_wake_received,
    (LinkState.DORMANT, EventType.DISCONNECT_REQUEST):
        LinkManager._handle_dormant_disconnect,
}
