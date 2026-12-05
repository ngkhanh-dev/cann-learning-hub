"""Access procedure management -- TXS-10002-2025 Standard 7.1.3.

Implements the complete six-phase SLE device discovery and access procedure:
  a) Broadcaster prepares and transmits connectable extended advertising frames
  b) Access initiator transmits an access request frame
  c) Broadcaster receives the request and transmits a response
  d) Access initiator receives the response and enters the connected state
  e) Data link establishment
  f) Security procedure (delegated to the security module)

Coordinates BroadcastFrame, AccessBasicInfo, TransportIndicationInfo,
AccessRequestInfo, AccessResponseInfo, and related structures for end-to-end access.
"""

from __future__ import annotations

__all__ = [
    "MAX_ADV_INTERVAL_US",
    "MAX_ADV_RANDOM_DELAY_US",
    "MIN_ADV_INTERVAL_US",
    "MIN_ADV_TO_EXT_ADV_GAP",
    "MIN_EXT_ADV_TO_REQUEST_GAP",
    "MIN_REQUEST_TO_RESPONSE_GAP",
    "AccessConfig",
    "AccessPhase",
    "AccessWhitelist",
    "BroadcasterAccessManager",
    "DiscoveryManager",
    "InitiatorAccessManager",
    "NegotiatedRole",
    "NonConnectedBroadcastConfig",
    "NonConnectedBroadcastManager",
    "NonConnectedBroadcastResult",
    "negotiate_gt_role",
    "parse_non_connected_broadcast",
    "run_access_procedure",
]


import logging
import random
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from nearlink_sdr.mac.broadcast import (
    AccessBasicInfo,
    AccessRequestInfo,
    AccessResponseEntry,
    AccessResponseInfo,
    AccessResponseType,
    BroadcastDataType,
    BroadcastFrame,
    DiscoveryAccessEntry,
    DiscoveryAccessResourceConfig,
    GTNegotiation,
    NonLinkedBroadcastLinkInfo,
    QueryRequestFilterInfo,
    SystemMgmtFrameInfo,
    TransportIndicationInfo,
)
from nearlink_sdr.mac.link_manager import (
    Event,
    EventType,
    LinkManager,
    Role,
)

log = logging.getLogger(__name__)

# ── Minimum timing intervals (Standard 7.1.3, unit: μs) ──
MIN_ADV_TO_EXT_ADV_GAP = 300
MIN_EXT_ADV_TO_REQUEST_GAP = 300
MIN_REQUEST_TO_RESPONSE_GAP = 300

# ── Advertising interval constraints (Standard 7.1.1, unit: μs) ──
MIN_ADV_INTERVAL_US = 4_000              # 4 ms
MAX_ADV_INTERVAL_US = 2_097_151_875      # 2097.151875 s
MAX_ADV_RANDOM_DELAY_US = 2_000          # 2 ms


class AccessPhase(IntEnum):
    """Access procedure phase identifier."""
    IDLE = 0
    ADV_SENDING = 1        # a: Broadcaster transmits extended advertising frame
    REQ_WINDOW = 2         # b: Access request window
    RSP_WINDOW = 3         # c: Access response window
    LINK_SETUP = 4         # d/e: Link establishment
    COMPLETED = 5          # Access completed


@dataclass
class AccessConfig:
    """Access procedure configuration parameters."""
    # Advertising/access resource configuration
    request_offset_us: int = 600       # Offset from end of extended adv frame to request window (μs)
    request_max_length: int = 64       # Max data length of access request frame (bytes)
    response_offset_us: int = 1200     # Offset from end of extended adv frame to response window (μs)
    window_count: int = 1              # Number of parallel request windows
    # GT role negotiation
    gt_preference: int = 0             # 0=prefer T-node, 1=prefer G-node
    gt_negotiable: bool = True         # Whether the role is negotiable
    # Timeout and retries
    access_timeout_ms: int = 5000      # Access timeout
    max_retries: int = 3               # Maximum retry count


@dataclass
class NegotiatedRole:
    """GT role negotiation result."""
    local_role: Role
    peer_role: Role
    negotiated: bool = False           # Whether negotiated (vs. default assignment)


# ---------------------------------------------------------------------------
# 7.1.6 Access whitelist
# ---------------------------------------------------------------------------


@dataclass
class AccessWhitelist:
    """Access whitelist (7.1.6).

    Once configured on a broadcaster, only access requests from whitelisted devices are accepted.
    Once configured on an initiator, access is only initiated toward whitelisted devices.
    """
    _addresses: set[bytes] = field(default_factory=set)
    enabled: bool = False

    def add(self, address: bytes) -> None:
        """Add a device address (6 bytes)."""
        self._addresses.add(bytes(address[:6]))

    def remove(self, address: bytes) -> None:
        """Remove a device address."""
        self._addresses.discard(bytes(address[:6]))

    def clear(self) -> None:
        """Clear the whitelist."""
        self._addresses.clear()

    def contains(self, address: bytes) -> bool:
        """Check whether the address is in the whitelist."""
        return bytes(address[:6]) in self._addresses

    def check(self, address: bytes) -> bool:
        """Check whether access for this address is allowed.

        Allows all addresses when whitelist is disabled; allows only whitelisted addresses when enabled.
        """
        if not self.enabled:
            return True
        return self.contains(address)

    @property
    def addresses(self) -> list[bytes]:
        return sorted(self._addresses)


# ---------------------------------------------------------------------------
# 7.1.2 Discovery procedure
# ---------------------------------------------------------------------------


@dataclass
class DiscoveryManager:
    """Discovery procedure manager (Standard 7.1.2).

    Implements the query request/response procedure after a discovering device receives an advertising frame:
      a) Broadcaster transmits basic and extended advertising frames
      b) Discovering device receives a queryable extended advertising frame and sends a query request frame
      c) Broadcaster receives the request and transmits a query response frame
      d) Discovering device receives the query response frame, completing discovery
    """
    local_address: bytes = b"\x00" * 6
    whitelist: AccessWhitelist = field(default_factory=AccessWhitelist)
    # Discovered device list: {address: (advertising_frame, query_response_frame)}
    _discovered: dict[bytes, tuple[BroadcastFrame, BroadcastFrame | None]] = (
        field(default_factory=dict)
    )
    # Broadcaster: data store for query request handler
    _query_responses: dict[bytes, BroadcastFrame] = field(default_factory=dict)

    # -- Discovering device side --

    def on_broadcast_received(self, frame: BroadcastFrame) -> bool:
        """Process a received advertising frame.

        Returns True if the frame contains discovery/access resource configuration and is queryable,
        indicating a query request can be sent. When the whitelist is enabled, only whitelisted devices are processed.

        :param frame: Received advertising frame.

        :returns: True if queryable and a subsequent query request should be sent.
        """
        if not self.whitelist.check(frame.local_addr):
            return False

        addr = bytes(frame.local_addr)
        self._discovered[addr] = (frame, None)

        # Check whether a queryable discovery/access resource configuration is present
        for data_type, data_bytes in frame.data_items:
            if data_type == BroadcastDataType.DISCOVERY_ACCESS_RESOURCE:
                config = DiscoveryAccessResourceConfig.unpack(data_bytes)
                if config.entries:
                    for entry in config.entries:
                        if entry.request_type == 1:  # Queryable
                            return True
        return False

    def build_query_request(
        self,
        target_addr: bytes,
        filter_info: QueryRequestFilterInfo | None = None,
        upper_layer_data: bytes = b"",
    ) -> BroadcastFrame:
        """Construct a query request frame (phase b).

        :param target_addr: Target broadcaster device address.
        :param filter_info: Query filter information (filtered by service UUID).
        :param upper_layer_data: Upper-layer advertising data.

        :returns: Query request broadcast frame.
        """
        data_items: list[tuple[int, bytes]] = []
        if filter_info is not None:
            data_items.append((
                BroadcastDataType.QUERY_REQUEST_FILTER,
                filter_info.pack(),
            ))
        if upper_layer_data:
            data_items.append((
                BroadcastDataType.UPPER_LAYER_DATA,
                upper_layer_data,
            ))

        return BroadcastFrame(
            structure_indication=0x10,
            local_addr_type=0,
            peer_addr_type=0,
            local_addr=self.local_address,
            irk_id=0,
            peer_addr=target_addr,
            data_items=data_items,
        )

    def handle_query_response(
        self, frame: BroadcastFrame,
    ) -> bool:
        """Process a query response frame (phase d).

        :param frame: Received query response frame.

        :returns: True if discovery is completed.
        """
        addr = bytes(frame.local_addr)
        if addr in self._discovered:
            original, _ = self._discovered[addr]
            self._discovered[addr] = (original, frame)
            return True
        return False

    # -- Broadcaster side --

    def handle_query_request(
        self,
        request_frame: BroadcastFrame,
        all_services_data: bytes = b"",
    ) -> BroadcastFrame:
        """Process a query request and construct a query response frame (phase c).

        :param request_frame: Received query request frame.
        :param all_services_data: All service data supported by the local device.

        :returns: Query response broadcast frame.
        """
        requester_addr = bytes(request_frame.local_addr)

        # Check whether query filter info is carried
        response_data = all_services_data
        for data_type, _data_bytes in request_frame.data_items:
            if data_type == BroadcastDataType.QUERY_REQUEST_FILTER:
                # When filter info is present, only the filtered service data should be returned
                # Simplified here: return all data and let upper layers perform finer filtering
                break

        data_items: list[tuple[int, bytes]] = []
        if response_data:
            data_items.append((
                BroadcastDataType.UPPER_LAYER_DATA, response_data,
            ))

        response = BroadcastFrame(
            structure_indication=0x10,
            local_addr_type=0,
            peer_addr_type=0,
            local_addr=self.local_address,
            irk_id=0,
            peer_addr=requester_addr,
            data_items=data_items,
        )
        self._query_responses[requester_addr] = response
        return response

    @property
    def discovered_devices(self) -> dict[bytes, tuple[BroadcastFrame, BroadcastFrame | None]]:
        """Return discovered devices along with their advertising frames and query response frames."""
        return dict(self._discovered)

    def clear(self) -> None:
        """Clear discovery results."""
        self._discovered.clear()
        self._query_responses.clear()


def negotiate_gt_role(
    broadcaster_pref: int,
    broadcaster_negotiable: bool,
    initiator_pref: int,
    initiator_negotiable: bool,
) -> NegotiatedRole:
    """Perform GT role negotiation according to Standard 7.1.3.

    Both sides indicate their role preference (0=T-node, 1=G-node) and negotiability flag.
    Default on conflict: initiator -> G-node, broadcaster -> T-node.

    :param broadcaster_pref: Broadcaster role preference (0=T, 1=G).
    :param broadcaster_negotiable: Whether the broadcaster role is negotiable.
    :param initiator_pref: Initiator (accessing device) role preference.
    :param initiator_negotiable: Whether the initiator role is negotiable.

    :returns: Negotiation result from the initiator's perspective: local_role is the initiator's role.
    """
    # Conflict if both sides have the same preference (both want G or both want T)
    if broadcaster_pref == initiator_pref:
        # Neither is negotiable -> default assignment: initiator=G, broadcaster=T
        if not broadcaster_negotiable and not initiator_negotiable:
            return NegotiatedRole(
                local_role=Role.G_NODE,
                peer_role=Role.T_NODE,
                negotiated=False,
            )
        # Broadcaster is negotiable -> initiator keeps its preference
        if broadcaster_negotiable:
            if initiator_pref == 1:
                return NegotiatedRole(Role.G_NODE, Role.T_NODE, True)
            return NegotiatedRole(Role.T_NODE, Role.G_NODE, True)
        # Initiator is negotiable -> broadcaster keeps its preference
        if broadcaster_pref == 1:
            return NegotiatedRole(Role.T_NODE, Role.G_NODE, True)
        return NegotiatedRole(Role.G_NODE, Role.T_NODE, True)

    # Complementary preferences: one wants G, the other wants T -> each gets its preference
    if initiator_pref == 1:
        return NegotiatedRole(Role.G_NODE, Role.T_NODE, True)
    return NegotiatedRole(Role.T_NODE, Role.G_NODE, True)


# ── Broadcaster access management ──


@dataclass
class BroadcasterAccessManager:
    """Broadcaster access manager (Standard 7.1.3 phases a/c).

    Responsibilities:
    - Construct connectable extended advertising frames
    - Process received access requests
    - Generate access responses
    - Complete GT role negotiation
    """
    config: AccessConfig = field(default_factory=AccessConfig)
    link_manager: LinkManager = field(default_factory=LinkManager)
    local_address: bytes = b"\x00" * 6
    # Link configuration (used for AccessBasicInfo or TransportIndicationInfo)
    use_smf: bool = True
    smf_baseline_slot: int = 0
    smf_offset: int = 300
    smf_link_id: int = 0x00000001
    smf_period: int = 800
    smf_frame_type: int = 2
    smf_bandwidth: int = 0
    smf_pilot_density: int = 0
    access_link_id: int = 0x000001
    access_period: int = 40
    access_timeout: int = 50
    sleep_clock_accuracy: int = 7
    access_crc_type: int = 0
    access_crc_init: int = 0
    hop_map: bytes = b"\xFF" * 10
    smf_channel_table: bytes = b"\x00\x01\x02"
    whitelist: AccessWhitelist = field(default_factory=AccessWhitelist)
    # Advertising interval (Standard 7.1.1, fixed time interval, unit: μs)
    adv_interval_us: int = 100_000  # Default 100 ms
    # Internal state
    _phase: AccessPhase = AccessPhase.IDLE
    _pending_requests: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not MIN_ADV_INTERVAL_US <= self.adv_interval_us <= MAX_ADV_INTERVAL_US:
            raise ValueError(
                f"adv_interval_us={self.adv_interval_us} is outside the standard range "
                f"[{MIN_ADV_INTERVAL_US}, {MAX_ADV_INTERVAL_US}] (§7.1.1)"
            )

    def next_adv_delay_us(self) -> int:
        """Compute the total interval until the next advertising event (§7.1.1).

        Returns the fixed interval plus a random delay in [0, 2 ms], in μs.
        """
        return self.adv_interval_us + random.randint(0, MAX_ADV_RANDOM_DELAY_US)

    def build_ext_adv_frame(self) -> BroadcastFrame:
        """Build a connectable extended advertising frame (phase a).

        Includes discovery/access resource configuration information (7.1.4.2).

        :returns: Populated BroadcastFrame object.
        """
        gt_neg = GTNegotiation.NEGOTIATE_G
        if self.config.gt_preference == 1:
            if self.config.gt_negotiable:
                gt_neg = GTNegotiation.NEGOTIATE_G
            else:
                gt_neg = GTNegotiation.FIXED_G
        else:
            if self.config.gt_negotiable:
                gt_neg = GTNegotiation.NEGOTIATE_T
            else:
                gt_neg = GTNegotiation.FIXED_T

        discovery_config = DiscoveryAccessResourceConfig(
            request_offset=self.config.request_offset_us,
            request_max_length=self.config.request_max_length,
            response_offset=self.config.response_offset_us,
            gt_negotiation=gt_neg,
            entry_count=self.config.window_count,
            entries=[
                DiscoveryAccessEntry(
                    request_type=1,
                    carry_info_indication=0,
                    peer_addr_type=0,
                    addr_present=0,
                    peer_addr=b"",
                )
                for _ in range(self.config.window_count)
            ],
        )

        frame = BroadcastFrame(
            structure_indication=0x11,
            local_addr_type=0,
            peer_addr_type=0,
            local_addr=self.local_address,
            irk_id=0,
            peer_addr=b"\x00" * 6,
            data_items=[
                (BroadcastDataType.DISCOVERY_ACCESS_RESOURCE,
                 discovery_config.pack()),
            ],
        )
        self._phase = AccessPhase.ADV_SENDING
        return frame

    def handle_access_request(
        self,
        request_data: bytes,
        peer_address: bytes = b"\x00" * 6,
    ) -> tuple[BroadcastFrame | None, bool]:
        """Process an access request (phase c).

        :param request_data: Access request frame data.
        :param peer_address: Requester MAC address.

        :returns: (response_frame, accepted). The response frame contains AccessResponseInfo,
            and (if accepted and role is G) AccessBasicInfo or TransportIndicationInfo.
        """
        self._phase = AccessPhase.RSP_WINDOW

        # Whitelist check (7.1.6)
        if not self.whitelist.check(peer_address):
            log.info("Access request rejected by whitelist: %s", peer_address.hex())
            return None, False

        # Unpack access request
        req = AccessRequestInfo.unpack(request_data)

        # GT role negotiation
        initiator_gt_pref = 0
        initiator_negotiable = True
        if req.gt_role is not None:
            initiator_gt_pref = req.gt_role & 0x01
            initiator_negotiable = (req.gt_role & 0x02) == 0

        negotiation = negotiate_gt_role(
            broadcaster_pref=self.config.gt_preference,
            broadcaster_negotiable=self.config.gt_negotiable,
            initiator_pref=initiator_gt_pref,
            initiator_negotiable=initiator_negotiable,
        )

        # From the initiator's perspective, negotiation.local_role is the initiator's role
        # Broadcaster role = negotiation.peer_role
        broadcaster_role = negotiation.peer_role

        # Construct response
        response_entry = AccessResponseEntry(
            peer_addr=peer_address,
            response_type=AccessResponseType.ACCEPT,
            peer_addr_type=0,
            repeat_indication=0,
        )
        response_info = AccessResponseInfo(
            entries=[response_entry],
        )

        data_items: list[tuple[int, bytes]] = [
            (BroadcastDataType.ACCESS_RESPONSE, response_info.pack()),
        ]

        # If the broadcaster becomes the G node, include link configuration in the response
        if broadcaster_role == Role.G_NODE and self.use_smf:
                access_basic = AccessBasicInfo(
                    smf_baseline_slot=self.smf_baseline_slot,
                    smf_offset=self.smf_offset,
                    smf_link_id=self.smf_link_id,
                    smf_period=self.smf_period,
                    smf_frame_type=self.smf_frame_type,
                    smf_bandwidth=self.smf_bandwidth,
                    smf_pilot_density=self.smf_pilot_density,
                    access_link_id=self.access_link_id,
                    access_period=self.access_period,
                    access_timeout=self.access_timeout,
                    sleep_clock_accuracy=self.sleep_clock_accuracy,
                    access_crc_type=self.access_crc_type,
                    access_crc_init=self.access_crc_init,
                    hop_map=self.hop_map,
                    smf_channel_count=len(self.smf_channel_table),
                    smf_channel_table=self.smf_channel_table,
                )
                data_items.append(
                    (BroadcastDataType.ACCESS_BASIC, access_basic.pack())
                )

        response_frame = BroadcastFrame(
            structure_indication=0x11,
            local_addr_type=0,
            peer_addr_type=0,
            local_addr=self.local_address,
            irk_id=0,
            peer_addr=b"\x00" * 6,
            data_items=data_items,
        )

        # Drive state machine
        self.link_manager.local_address = self.local_address
        self.link_manager.process_event(Event(
            EventType.ACCESS_REQUEST_RECEIVED,
            data={
                "accepted": True,
                "role": broadcaster_role,
                "peer_address": peer_address,
            },
        ))

        self._phase = AccessPhase.COMPLETED
        return response_frame, True

    def reject_access_request(
        self,
        peer_address: bytes = b"\x00" * 6,
        reason: AccessResponseType = AccessResponseType.USER_REJECT,
    ) -> BroadcastFrame:
        """Reject an access request.

        :param peer_address: Requester MAC address.
        :param reason: Rejection reason.

        :returns: Frame containing the rejection response.
        """
        response_entry = AccessResponseEntry(
            peer_addr=peer_address,
            response_type=reason,
            peer_addr_type=0,
            repeat_indication=0,
        )
        response_info = AccessResponseInfo(
            entries=[response_entry],
        )
        return BroadcastFrame(
            structure_indication=0x11,
            local_addr_type=0,
            peer_addr_type=0,
            local_addr=self.local_address,
            irk_id=0,
            peer_addr=b"\x00" * 6,
            data_items=[
                (BroadcastDataType.ACCESS_RESPONSE, response_info.pack()),
            ],
        )


# ── Access initiator management ──


@dataclass
class InitiatorAccessManager:
    """Access initiator manager (Standard 7.1.3 phases b/d).

    Responsibilities:
    - Parse received extended advertising frames
    - Construct access requests
    - Process access responses
    - Complete GT role negotiation
    """
    config: AccessConfig = field(default_factory=AccessConfig)
    link_manager: LinkManager = field(default_factory=LinkManager)
    local_address: bytes = b"\x00" * 6
    whitelist: AccessWhitelist = field(default_factory=AccessWhitelist)
    # Parsed broadcaster information
    _adv_frame: BroadcastFrame | None = None
    _discovery_config: DiscoveryAccessResourceConfig | None = None
    _phase: AccessPhase = AccessPhase.IDLE
    _retry_count: int = 0

    def process_ext_adv(self, frame: BroadcastFrame) -> bool:
        """Process a received connectable extended advertising frame (phase b preparation).

        Parses discovery/access resource configuration and extracts request window parameters.
        When the whitelist is enabled, only advertising frames from whitelisted devices are processed (7.1.6).

        :param frame: Received advertising frame.

        :returns: True if the frame contains valid access resource configuration.
        """
        # Whitelist check (7.1.6)
        if not self.whitelist.check(frame.local_addr):
            log.info("Advertising frame filtered out by whitelist: %s", frame.local_addr.hex())
            return False

        self._adv_frame = frame
        for data_type, data_bytes in frame.data_items:
            if data_type == BroadcastDataType.DISCOVERY_ACCESS_RESOURCE:
                self._discovery_config = DiscoveryAccessResourceConfig.unpack(
                    data_bytes
                )
                self._phase = AccessPhase.REQ_WINDOW
                # Notify link_manager
                self.link_manager.process_event(Event(
                    EventType.BROADCAST_RECEIVED, data=frame,
                ))
                return True
        return False

    def build_access_request(self) -> bytes:
        """Construct access request frame data (phase b).

        Builds AccessRequestInfo according to the local role preference.

        :returns: Serialized data of the access request frame.
        """
        gt_flag = self.config.gt_preference
        if not self.config.gt_negotiable:
            gt_flag |= 0x02

        req = AccessRequestInfo(
            structure_indication=0xFF,  # All fields present
            gt_role=gt_flag,
            frame_support=0x0F,          # Supports FT1-4
            bandwidth_support=0x07,      # Supports 1M/2M/4M
            mcs_support=0x1FFF,          # Supports all MCS
            pilot_support=0x0F,          # Four pilot densities
            slot_support=0x1F,           # Five scheduled slots
            switch_delay=0x00,           # 125 μs
            crc_support=0x03,            # CRC24 + CRC32
        )

        # Drive state machine
        self.link_manager.process_event(Event(
            EventType.SEND_ACCESS_REQUEST,
            data={
                "peer_address": self._adv_frame.local_addr
                if self._adv_frame else b"",
                "role": Role.G_NODE if self.config.gt_preference == 1
                else Role.T_NODE,
            },
        ))

        return req.pack()

    def handle_access_response(
        self,
        response_data: bytes,
    ) -> tuple[Role | None, dict[str, Any]]:
        """Process an access response (phase d).

        :param response_data: Complete access response frame data (BroadcastFrame.pack() format).

        :returns: (final_role, link_params_dict). Role is None if access is rejected.
        """
        frame = BroadcastFrame.unpack(response_data)
        link_params: dict[str, Any] = {}
        response_accepted = False
        final_role: Role | None = None

        for data_type, data_bytes in frame.data_items:
            if data_type == BroadcastDataType.ACCESS_RESPONSE:
                resp = AccessResponseInfo.unpack(data_bytes)
                if resp.entries and resp.entries[0].response_type == \
                        AccessResponseType.ACCEPT:
                    response_accepted = True
                else:
                    response_accepted = False

            elif data_type == BroadcastDataType.ACCESS_BASIC:
                access_info = AccessBasicInfo.unpack(data_bytes)
                link_params["smf_baseline_slot"] = access_info.smf_baseline_slot
                link_params["smf_offset"] = access_info.smf_offset
                link_params["smf_link_id"] = access_info.smf_link_id
                link_params["access_link_id"] = access_info.access_link_id
                link_params["supervision_timeout"] = (
                    access_info.access_timeout * 10
                )
                link_params["crc_type"] = access_info.access_crc_type
                link_params["hop_map"] = access_info.hop_map

            elif data_type == BroadcastDataType.TRANSPORT_INDICATION:
                ti = TransportIndicationInfo.unpack(data_bytes)
                link_params["event_group_period"] = ti.event_group_period
                link_params["event_period"] = ti.event_period

        if response_accepted:
            # Determine final role: presence of AccessBasicInfo in response indicates peer is G-node
            if BroadcastDataType.ACCESS_BASIC in \
                    [dt for dt, _ in frame.data_items]:
                final_role = Role.T_NODE  # Peer is G, local is T
            else:
                final_role = Role.G_NODE if self.config.gt_preference == 1 \
                    else Role.T_NODE

            self.link_manager.process_event(Event(
                EventType.ACCESS_RESPONSE_RECEIVED,
                data={"accepted": True, "role": final_role},
            ))
            self._phase = AccessPhase.COMPLETED
        else:
            self._retry_count += 1
            self.link_manager.process_event(Event(
                EventType.ACCESS_RESPONSE_RECEIVED,
                data={"accepted": False},
            ))
            self._phase = AccessPhase.IDLE

        return final_role, link_params

    @property
    def can_retry(self) -> bool:
        """Whether access can still be retried."""
        return self._retry_count < self.config.max_retries

    @property
    def discovery_config(self) -> DiscoveryAccessResourceConfig | None:
        return self._discovery_config

    @property
    def phase(self) -> AccessPhase:
        return self._phase


# ── Non-connected broadcast management (7.1.7.2) ──


@dataclass
class NonConnectedBroadcastConfig:
    """Non-connected broadcast transmission configuration."""
    # Broadcast link information
    transmission_type: int = 0           # 0=asynchronous, 1=synchronous
    service_adapt_mode: int = 0          # 0=periodic, 1=aperiodic
    system_slot_seq: int = 0
    event_group_offset: int = 0
    event_group_set_id: int = 0
    event_group_count: int = 1
    event_group_interval: int = 10
    event_group_period: int = 160
    event_period: int = 40
    event_count: int = 1
    sync_anchor_delay: int = 0
    sync_ref_delay: int = 0
    base_link_id: int = 0x000001
    frame_type: int = 2
    bandwidth: int = 0
    pilot_density: int = 0
    sdu_max: int = 128
    sdu_period: int = 1000
    pdu_max: int = 256
    new_packet_count: int = 1
    crc_type: int = 0
    crc_base_init: int = 0
    hop_map: bytes = b"\xFF" * 10
    is_5g: bool = False
    # System management frame information
    smf_baseline_slot: int = 0
    smf_offset: int = 300
    smf_access_addr: int = 0x000001
    smf_period: int = 800
    smf_frame_type: int = 2
    smf_bandwidth: int = 0
    smf_pilot_density: int = 0
    smf_channel_table: bytes = b"\x00\x01\x02"
    # Encryption parameters (optional)
    encrypted: bool = False
    giv: bytes = b""
    gskd: bytes = b""


@dataclass
class NonConnectedBroadcastManager:
    """Non-connected broadcast manager (Standard 7.1.7.2).

    Establishes non-connected broadcast transmission via extended advertising frames
    carrying non-connected broadcast information and startup system management frame information.
    """
    config: NonConnectedBroadcastConfig = field(
        default_factory=NonConnectedBroadcastConfig,
    )
    local_address: bytes = b"\x00" * 6

    def build_non_connected_broadcast_frame(self) -> BroadcastFrame:
        """Build an extended advertising frame carrying non-connected broadcast information.

        The frame contains two data items:
        - UNLINKED_BROADCAST_LINK (0x06): NonLinkedBroadcastLinkInfo
        - SYSTEM_MGMT_FRAME (0x05): SystemMgmtFrameInfo

        :returns: Constructed BroadcastFrame.
        """
        cfg = self.config

        link_info = NonLinkedBroadcastLinkInfo(
            transmission_type=cfg.transmission_type,
            service_adapt_mode=cfg.service_adapt_mode,
            system_slot_seq=cfg.system_slot_seq,
            event_group_offset=cfg.event_group_offset,
            event_group_set_id=cfg.event_group_set_id,
            event_group_count=cfg.event_group_count,
            event_group_interval=cfg.event_group_interval,
            event_group_period=cfg.event_group_period,
            event_period=cfg.event_period,
            event_count=cfg.event_count,
            sync_anchor_delay=cfg.sync_anchor_delay,
            sync_ref_delay=cfg.sync_ref_delay,
            base_link_id=cfg.base_link_id,
            frame_type=cfg.frame_type,
            bandwidth=cfg.bandwidth,
            pilot_density=cfg.pilot_density,
            sdu_max=cfg.sdu_max,
            sdu_period=cfg.sdu_period,
            pdu_max=cfg.pdu_max,
            new_packet_count=cfg.new_packet_count,
            crc_type=cfg.crc_type,
            crc_base_init=cfg.crc_base_init,
            hop_map=cfg.hop_map,
            giv=cfg.giv if cfg.encrypted else b"",
            gskd=cfg.gskd if cfg.encrypted else b"",
            is_5g=cfg.is_5g,
        )

        smf_info = SystemMgmtFrameInfo(
            baseline_slot=cfg.smf_baseline_slot,
            offset=cfg.smf_offset,
            access_addr=cfg.smf_access_addr,
            period=cfg.smf_period,
            frame_type=cfg.smf_frame_type,
            bandwidth=cfg.smf_bandwidth,
            pilot_density=cfg.smf_pilot_density,
            channel_count=len(cfg.smf_channel_table),
            channel_table=cfg.smf_channel_table,
        )

        data_items: list[tuple[int, bytes]] = [
            (BroadcastDataType.UNLINKED_BROADCAST_LINK, link_info.pack()),
            (BroadcastDataType.SYSTEM_MGMT_FRAME, smf_info.pack()),
        ]

        return BroadcastFrame(
            structure_indication=0x11,
            local_addr_type=0,
            peer_addr_type=0,
            local_addr=self.local_address,
            irk_id=0,
            peer_addr=b"\x00" * 6,
            data_items=data_items,
        )


@dataclass
class NonConnectedBroadcastResult:
    """Parsed result of a non-connected broadcast frame."""
    link_info: NonLinkedBroadcastLinkInfo
    smf_info: SystemMgmtFrameInfo
    broadcaster_addr: bytes


def parse_non_connected_broadcast(
    frame: BroadcastFrame,
) -> NonConnectedBroadcastResult | None:
    """Parse non-connected broadcast information from an extended advertising frame (7.1.7.2).

    :param frame: Received extended advertising frame.

    :returns: Parsed result; returns None if the frame does not contain non-connected broadcast info.
    """
    link_info: NonLinkedBroadcastLinkInfo | None = None
    smf_info: SystemMgmtFrameInfo | None = None

    for data_type, data_bytes in frame.data_items:
        if data_type == BroadcastDataType.UNLINKED_BROADCAST_LINK:
            link_info = NonLinkedBroadcastLinkInfo.unpack(data_bytes)
        elif data_type == BroadcastDataType.SYSTEM_MGMT_FRAME:
            smf_info = SystemMgmtFrameInfo.unpack(data_bytes)

    if link_info is None or smf_info is None:
        return None

    return NonConnectedBroadcastResult(
        link_info=link_info,
        smf_info=smf_info,
        broadcaster_addr=frame.local_addr,
    )


# ── End-to-end access procedure (for simulation/testing) ──


def run_access_procedure(
    broadcaster_addr: bytes = b"\x01\x02\x03\x04\x05\x06",
    initiator_addr: bytes = b"\x0A\x0B\x0C\x0D\x0E\x0F",
    broadcaster_config: AccessConfig | None = None,
    initiator_config: AccessConfig | None = None,
    broadcaster_use_smf: bool = True,
) -> tuple[BroadcasterAccessManager, InitiatorAccessManager]:
    """Execute the complete end-to-end access procedure (Standard 7.1.3 phases a-e).

    Used for simulation and integration testing without actual RF transmission.

    :param broadcaster_addr: Broadcaster MAC address.
    :param initiator_addr: Initiator MAC address.
    :param broadcaster_config: Broadcaster configuration.
    :param initiator_config: Initiator configuration.
    :param broadcaster_use_smf: Whether to use system management frame mode.

    :returns: Tuple of (broadcaster_manager, initiator_manager), where both
        link_manager instances are in the CONNECTED state upon success.
    """
    if broadcaster_config is None:
        broadcaster_config = AccessConfig()
    if initiator_config is None:
        initiator_config = AccessConfig()

    # Initialize broadcaster: IDLE -> BROADCASTING
    b_mgr = BroadcasterAccessManager(
        config=broadcaster_config,
        local_address=broadcaster_addr,
        use_smf=broadcaster_use_smf,
    )
    b_mgr.link_manager.local_address = broadcaster_addr
    b_mgr.link_manager.process_event(Event(EventType.START_BROADCAST))

    # Initialize initiator: IDLE -> SCANNING
    i_mgr = InitiatorAccessManager(
        config=initiator_config,
        local_address=initiator_addr,
    )
    i_mgr.link_manager.local_address = initiator_addr
    i_mgr.link_manager.process_event(Event(EventType.START_SCAN))

    # Phase a: Broadcaster builds extended advertising frame
    ext_adv_frame = b_mgr.build_ext_adv_frame()

    # Phase b: Initiator receives advertising frame, parses it, and sends access request
    i_mgr.process_ext_adv(ext_adv_frame)
    request_data = i_mgr.build_access_request()

    # Phase c: Broadcaster receives request and generates response
    response_frame, _accepted = b_mgr.handle_access_request(
        request_data, peer_address=initiator_addr,
    )

    # Phase d/e: Initiator receives response
    if response_frame is not None:
        response_bytes = response_frame.pack()
        i_mgr.handle_access_response(response_bytes)

    return b_mgr, i_mgr
