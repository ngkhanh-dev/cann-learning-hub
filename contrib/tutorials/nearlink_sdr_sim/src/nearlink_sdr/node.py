"""SLE Node Entity -- Unified Transceiver Interface.

Integrates MAC/PHY modules into a single SLE node, providing complete link
lifecycle management and data transmission/reception capabilities. Supports both
simulation mode and USRP hardware mode.
"""

from __future__ import annotations

__all__ = [
    "NodeCallback",
    "NodeConfig",
    "NodeRole",
    "NodeState",
    "RxResult",
    "SleNode",
    "TransportMode",
    "TxResult",
]


import logging
from dataclasses import dataclass, field
from enum import IntEnum, auto
from typing import TYPE_CHECKING

import numpy as np
from cryptography.exceptions import InvalidTag

from nearlink_sdr.mac.access import (
    AccessWhitelist,
    BroadcasterAccessManager,
    DiscoveryManager,
    InitiatorAccessManager,
    NonConnectedBroadcastConfig,
    NonConnectedBroadcastManager,
    run_access_procedure,
)
from nearlink_sdr.mac.broadcast import BroadcastFilter, BroadcastFrame
from nearlink_sdr.mac.frame import AsyncDataFrame, ControlFrame
from nearlink_sdr.mac.link_manager import (
    DisconnectReason,
    Event,
    EventType,
    LinkManager,
    LinkManagerCallback,
    LinkParams,
    LinkState,
    Role,
)
from nearlink_sdr.mac.power_control import PowerController
from nearlink_sdr.mac.qos import (
    ArqState,
    FlowController,
    HarqController,
    LinkQualityTracker,
    LinkType,
    Priority,
    QosManager,
    TxDecision,
    TxQueue,
)
from nearlink_sdr.mac.scheduler import (
    EventTimingParams,
    ScheduleManager,
    SmfScheduleConfig,
)
from nearlink_sdr.mac.security_manager import (
    FrameCryptoContext,
    PairingManager,
    PairingState,
)
from nearlink_sdr.mac.smf_scheduler import SMFScheduleParams, SMFTransmitScheduler
from nearlink_sdr.phy.channel import ChannelConfig, ChannelModel
from nearlink_sdr.phy.control_info import ControlInfoA2
from nearlink_sdr.phy.data_link import AsyncDataLinkParams, SyncDataLinkParams
from nearlink_sdr.phy.freq_hopping import (
    FreqTable,
    data_link_hop,
    derive_hop_param2,
)
from nearlink_sdr.phy.mac_interface import (
    MacRxResult,
    iq_to_mac,
    mac_to_iq,
)
from nearlink_sdr.phy.measurement import measurement_signal_1
from nearlink_sdr.phy.sdr_backend import SDRConfig, SDRDevice, create_device
from nearlink_sdr.phy.tx_pipeline import TxConfig
from nearlink_sdr.phy.usrp import SLETransceiver, USRPConfig, USRPDevice

if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)


# ── Node Configuration ──


class NodeRole(IntEnum):
    """Initial node role preference."""
    AUTO = 0
    G_NODE = 1
    T_NODE = 2


class TransportMode(IntEnum):
    """Transport mode."""
    SIMULATION = auto()
    USRP = auto()


@dataclass
class NodeConfig:
    """SLE node configuration.

    :ivar address: 6-byte device address.
    :ivar role: Role preference (AUTO/G_NODE/T_NODE).
    :ivar frame_type: Frame type (1-4).
    :ivar mcs_index: MCS index (0-12).
    :ivar bandwidth_mhz: Channel bandwidth (1/2/4 MHz).
    :ivar pilot_interval: Pilot insertion interval (0/4/8/16).
    :ivar max_pdu: Maximum PDU length (bytes).
    :ivar max_retransmit: Maximum number of retransmissions.
    :ivar enable_encryption: Whether to enable encryption.
    :ivar transport: Transport mode.
    :ivar band: Frequency band identifier.
    :ivar hop_param2: Frequency-hopping parameter 2 (0 means derive automatically from address).
    :ivar blocked_channels: Set of blocked channel numbers.
    :ivar tx_power_dbm: Initial transmit power (dBm).
    :ivar max_power_dbm: Maximum transmit power.
    :ivar min_power_dbm: Minimum transmit power.
    :ivar channel_config: Channel model configuration in simulation mode (None indicates an ideal channel).
    :ivar sdr_config: SDR hardware configuration (used when transport=USRP; supports mock/uhd/pluto backends).
    :ivar usrp_config: (Deprecated) USRP configuration, retained for backward compatibility; prefer sdr_config.
    :ivar smf_enabled: Whether to enable System Management Frame (SMF) scheduling.
    """
    address: bytes = b"\x00" * 6
    role: NodeRole = NodeRole.AUTO
    frame_type: int = 2
    mcs_index: int = 7
    bandwidth_mhz: int = 1
    pilot_interval: int = 8
    max_pdu: int = 256
    max_retransmit: int = 3
    enable_encryption: bool = False
    transport: TransportMode = TransportMode.SIMULATION
    band: str = "2400"
    hop_param2: int = 0
    blocked_channels: set[int] = field(default_factory=set)
    tx_power_dbm: float = 0.0
    max_power_dbm: float = 20.0
    min_power_dbm: float = -127.0
    channel_config: ChannelConfig | None = None
    sdr_config: SDRConfig | None = None
    usrp_config: USRPConfig | None = None
    smf_enabled: bool = False


# ── Node State ──


class NodeState(IntEnum):
    """High-level node state, simplified from LinkState."""
    IDLE = 0
    ADVERTISING = auto()
    SCANNING = auto()
    CONNECTING = auto()
    PAIRED = auto()
    CONNECTED = auto()
    DISCONNECTED = auto()


# ── Node Callbacks ──


class NodeCallback:
    """Node event callbacks; subclasses may override."""

    def on_state_changed(self, old: NodeState, new: NodeState) -> None:
        pass

    def on_connected(self, peer_address: bytes, role: Role) -> None:
        pass

    def on_data_received(self, data: bytes) -> None:
        pass

    def on_disconnected(self, reason: DisconnectReason) -> None:
        pass

    def on_broadcast_received(self, frame: BroadcastFrame) -> None:
        pass

    def on_discovery_complete(self, devices: dict) -> None:
        pass

    def on_measurement_result(self, result: dict) -> None:
        pass


# ── Tx/Rx Results ──


@dataclass
class TxResult:
    """Transmission result."""
    iq: np.ndarray | None
    mac_bytes: bytes | None
    decision: TxDecision
    encrypted: bool = False
    channel: int = -1


@dataclass
class RxResult:
    """Reception result."""
    data: bytes | None
    success: bool
    decrypted: bool = False


# ── SLE Node Entity ──


@dataclass
class SleNode:
    """SparkLink SLE node entity.

    Integrates link management, security, QoS, PHY pipeline, frequency hopping,
    power control, timing scheduling, access procedures, and channel modeling
    into a unified transceiver interface.

    Usage::

        node = SleNode(NodeConfig(address=b"\\x01\\x02\\x03\\x04\\x05\\x06"))
        node.send(b"hello", Priority.NORMAL)
        tx_result = node.transmit()
        # ... transmit tx_result.iq over the channel ...
        rx_result = node.receive(rx_iq, n_bytes)
    """
    config: NodeConfig = field(default_factory=NodeConfig)
    callback: NodeCallback = field(default_factory=NodeCallback)

    # Internal components (lazy-initialized)
    _link_mgr: LinkManager = field(init=False, repr=False)
    _qos: QosManager = field(init=False, repr=False)
    _tx_config: TxConfig = field(init=False, repr=False)
    _pairing: PairingManager | None = field(init=False, default=None, repr=False)
    _crypto: FrameCryptoContext | None = field(init=False, default=None, repr=False)
    _state: NodeState = field(init=False, default=NodeState.IDLE)
    _peer_address: bytes = field(init=False, default=b"")
    _tx_count: int = field(init=False, default=0)
    _rx_count: int = field(init=False, default=0)

    # Frequency-hopping management
    _freq_table: FreqTable = field(init=False, repr=False)
    _hop_param2: int = field(init=False, default=0)

    # Power control
    _power_ctrl: PowerController = field(init=False, repr=False)

    # Timing scheduling
    _scheduler: ScheduleManager = field(init=False, repr=False)

    # SMF scheduling
    _smf_scheduler: SMFTransmitScheduler | None = field(
        init=False, default=None, repr=False,
    )

    # Access procedure
    _whitelist: AccessWhitelist = field(init=False, repr=False)
    _discovery: DiscoveryManager = field(init=False, repr=False)
    _broadcast_filter: BroadcastFilter = field(init=False, repr=False)
    _broadcaster_mgr: BroadcasterAccessManager | None = field(
        init=False, default=None, repr=False,
    )
    _initiator_mgr: InitiatorAccessManager | None = field(
        init=False, default=None, repr=False,
    )

    # Data link parameters
    _data_link_params: AsyncDataLinkParams | SyncDataLinkParams | None = field(
        init=False, default=None, repr=False,
    )

    # Channel model (simulation mode)
    _channel: ChannelModel | None = field(init=False, default=None, repr=False)

    # SDR hardware device
    _sdr_device: SDRDevice | None = field(init=False, default=None, repr=False)

    # Legacy USRP transceiver (backward compatibility)
    _transceiver: SLETransceiver | None = field(
        init=False, default=None, repr=False,
    )

    def __post_init__(self) -> None:
        cfg = self.config
        self._tx_config = TxConfig(
            frame_type=cfg.frame_type,
            mcs_index=cfg.mcs_index,
            pid=int.from_bytes(cfg.address[:3], "big") if len(cfg.address) >= 3 else 0,
            whitening_seed=0x52,
            crc_seed=0x555555,
            crc_len=24,
            ctrl_bits_len=self._ctrl_bits_len(),
            pilot_interval=cfg.pilot_interval,
        )
        link_type = LinkType.ASYNC if cfg.frame_type == 2 else LinkType.SYNC
        self._qos = QosManager(
            arq=ArqState(link_type=link_type, max_retransmit=cfg.max_retransmit),
            harq=HarqController(),
            flow=FlowController(),
            quality=LinkQualityTracker(),
            tx_queue=TxQueue(max_size=cfg.max_pdu),
        )
        self._link_mgr = LinkManager(
            local_address=cfg.address,
            params=LinkParams(frame_type=cfg.frame_type, bandwidth=cfg.bandwidth_mhz),
            callback=_InternalCallback(self),
        )

        # Frequency hopping
        self._freq_table = FreqTable(
            band=cfg.band,
            bandwidth_mhz=cfg.bandwidth_mhz,
            blocked_channels=set(cfg.blocked_channels),
        )
        self._hop_param2 = (
            cfg.hop_param2 or derive_hop_param2(int.from_bytes(cfg.address, "big"))
        )

        # Power control
        self._power_ctrl = PowerController(
            tx_power_dbm=cfg.tx_power_dbm,
            min_power_dbm=cfg.min_power_dbm,
            max_power_dbm=cfg.max_power_dbm,
        )

        # Timing scheduling
        self._scheduler = ScheduleManager()

        # SMF scheduling
        if cfg.smf_enabled:
            self._smf_scheduler = SMFTransmitScheduler()

        # Access procedure
        self._whitelist = AccessWhitelist()
        self._discovery = DiscoveryManager(
            local_address=cfg.address,
            whitelist=self._whitelist,
        )
        self._broadcast_filter = BroadcastFilter()

        # Data link parameters
        if cfg.frame_type == 2:
            self._data_link_params = AsyncDataLinkParams()
        else:
            self._data_link_params = SyncDataLinkParams()

        # Channel model (simulation mode)
        if cfg.transport == TransportMode.SIMULATION and cfg.channel_config is not None:
            self._channel = ChannelModel(config=cfg.channel_config)

        # SDR hardware
        if cfg.transport == TransportMode.USRP:
            if cfg.sdr_config is not None:
                self._sdr_device = create_device(cfg.sdr_config)
            elif cfg.usrp_config is not None:
                # Backward compatibility: legacy USRPConfig -> SLETransceiver
                device = USRPDevice(config=cfg.usrp_config, use_mock=True)
                self._transceiver = SLETransceiver(device)

    def _ctrl_bits_len(self) -> int:
        ft = self.config.frame_type
        if ft == 1:
            return 20
        if ft == 2:
            return 28
        return 27

    # ── Lifecycle Management ──

    @property
    def state(self) -> NodeState:
        return self._state

    @property
    def link_state(self) -> LinkState:
        return self._link_mgr.state

    @property
    def role(self) -> Role:
        return self._link_mgr.role

    @property
    def peer_address(self) -> bytes:
        return self._peer_address

    @property
    def is_connected(self) -> bool:
        return self._state in (NodeState.CONNECTED, NodeState.PAIRED)

    def start_advertising(self) -> BroadcastFrame | None:
        """Enter advertising state, build and return an extended advertising frame."""
        self._link_mgr.process_event(Event(EventType.START_BROADCAST))
        self._set_state(NodeState.ADVERTISING)

        self._broadcaster_mgr = BroadcasterAccessManager(
            link_manager=self._link_mgr,
            local_address=self.config.address,
            whitelist=self._whitelist,
        )
        return self._broadcaster_mgr.build_ext_adv_frame()

    def start_scanning(self) -> None:
        """Enter scanning state to search for advertising nodes."""
        self._link_mgr.process_event(Event(EventType.START_SCAN))
        self._set_state(NodeState.SCANNING)
        self._initiator_mgr = InitiatorAccessManager(
            link_manager=self._link_mgr,
            local_address=self.config.address,
            whitelist=self._whitelist,
        )

    def on_broadcast_received(self, frame: BroadcastFrame) -> bool:
        """Handle a received broadcast frame.

        In the scanning state, processes the frame via the discovery manager and broadcast filter.

        :returns: True if the frame contains valid access resource configuration.
        """
        if not self._broadcast_filter.match(frame):
            return False

        self._discovery.on_broadcast_received(frame)
        self.callback.on_broadcast_received(frame)

        if self._initiator_mgr is not None:
            return self._initiator_mgr.process_ext_adv(frame)
        return False

    def connect(self, peer_address: bytes) -> None:
        """Initiate an access request."""
        self._peer_address = peer_address
        self._link_mgr.process_event(Event(EventType.SEND_ACCESS_REQUEST))
        self._set_state(NodeState.CONNECTING)

    def accept_connection(self, peer_address: bytes, role: Role = Role.G_NODE) -> None:
        """Accept an access request and enter the connected state directly.

        Automatically registers link scheduling resources after access completes.
        """
        self._peer_address = peer_address
        self._link_mgr.peer_address = peer_address
        self._link_mgr.process_event(
            Event(EventType.ACCESS_REQUEST_RECEIVED, {"accepted": True, "role": role})
        )
        self._set_state(NodeState.CONNECTED)
        self._register_link_schedule(link_id=0)

    def run_access(
        self,
        peer_address: bytes,
        is_broadcaster: bool = True,
    ) -> tuple[BroadcasterAccessManager, InitiatorAccessManager]:
        """Execute the full access orchestration procedure."""
        b_mgr, i_mgr = run_access_procedure(
            broadcaster_addr=self.config.address if is_broadcaster else peer_address,
            initiator_addr=peer_address if is_broadcaster else self.config.address,
        )
        self._peer_address = peer_address
        self._set_state(NodeState.CONNECTED)
        self._link_mgr.process_event(
            Event(EventType.ACCESS_REQUEST_RECEIVED, {"accepted": True, "role": Role.G_NODE})
        )
        self._register_link_schedule(link_id=0)
        return b_mgr, i_mgr

    def disconnect(self) -> None:
        """Disconnect the link."""
        self._link_mgr.process_event(Event(EventType.DISCONNECT_REQUEST))
        self._set_state(NodeState.DISCONNECTED)
        self._cleanup()

    def reset(self) -> None:
        """Reset to the initial state."""
        if self._link_mgr.state in (LinkState.CONNECTED, LinkState.PAIRING):
            self._link_mgr.process_event(Event(EventType.DISCONNECT_REQUEST))
        if self._link_mgr.state != LinkState.IDLE:
            self._link_mgr.reset()
        self._set_state(NodeState.IDLE)
        self._cleanup()
        self.__post_init__()

    # ── Security Pairing ──

    def start_pairing(self, peer_address: bytes) -> list:
        """Initiate the pairing procedure.

        :returns: List of pairing signaling messages to send to the peer.
        """
        is_g = self._link_mgr.role == Role.G_NODE
        self._pairing = PairingManager(
            is_g_node=is_g,
            local_address=self.config.address,
            peer_address=peer_address,
        )
        self._link_mgr.process_event(Event(EventType.START_PAIRING))
        self._set_state(NodeState.PAIRED)
        return self._pairing.start_pairing()

    def process_pairing_message(self, msg: object) -> list:
        """Process a received pairing signaling message.

        :returns: List of response signaling messages to send.
        """
        if self._pairing is None:
            return []
        responses = self._pairing.process_message(msg)
        if self._pairing.state == PairingState.COMPLETED:
            self._setup_crypto()
            self._link_mgr.process_event(Event(EventType.PAIRING_COMPLETE))
            self._set_state(NodeState.CONNECTED)
        elif self._pairing.state == PairingState.FAILED:
            self._link_mgr.process_event(Event(EventType.PAIRING_FAILED))
            self._set_state(NodeState.DISCONNECTED)
        return responses

    def _setup_crypto(self) -> None:
        if self._pairing is None or not self._pairing.is_paired:
            return
        is_g = self._link_mgr.role == Role.G_NODE
        ik = self._pairing.integrity_key
        iv_base = ik[:8] if ik else self._pairing.session_key[:8]
        self._crypto = FrameCryptoContext(
            session_key=self._pairing.session_key,
            iv_base=iv_base,
            direction=0 if is_g else 1,
            mic_len=4,
            frame_type=self.config.frame_type,
            link_id=0,
        )

    # ── Data Transmission ──

    def send(self, data: bytes, priority: Priority = Priority.NORMAL) -> bool:
        """Submit data to the transmit queue."""
        return self._qos.submit_data(data, priority)

    def transmit(self) -> TxResult:
        """Dequeue data from the transmit queue, construct a frame, and generate IQ samples.

        Automatically selects the current frequency-hopping channel and updates transmit power.
        """
        decision, item = self._qos.prepare_tx()
        if item is None:
            return TxResult(iq=None, mac_bytes=None, decision=decision)

        payload = item.data
        encrypted = False

        if self._crypto is not None and self.config.enable_encryption:
            aad = b""
            ciphertext, mic = self._crypto.encrypt(payload, aad)
            payload = ciphertext + mic
            encrypted = True

        frame = AsyncDataFrame(segment_type=0, data=payload)
        mac_bytes = frame.pack()

        ctrl_fields = self._qos.get_ctrl_fields()
        ctrl_info = _build_ctrl_info(ctrl_fields, len(mac_bytes))
        iq = mac_to_iq(mac_bytes, self._tx_config, ctrl_info=ctrl_info)

        # Frequency hopping: compute current channel
        slot = self._scheduler.slot_counter.value
        channel = data_link_hop(slot, self._hop_param2, self._freq_table)

        # SDR/USRP mode: transmit via hardware
        if self._sdr_device is not None:
            try:
                self._sdr_device.transmit(iq)
            except (OSError, RuntimeError):
                log.warning("SDR transmission failed")
        elif self._transceiver is not None:
            try:
                self._transceiver.transmit_iq(iq)
            except (OSError, RuntimeError):
                log.warning("USRP transmission failed")

        self._tx_count += 1
        return TxResult(
            iq=iq, mac_bytes=mac_bytes, decision=decision,
            encrypted=encrypted, channel=channel,
        )

    def receive(self, iq_signal: np.ndarray, n_mac_bytes: int) -> RxResult:
        """Decode data from an IQ signal.

        If a channel model is configured, channel effects are applied prior to decoding.
        """
        # Channel model
        if self._channel is not None:
            iq_signal = self._channel.apply_fading(iq_signal, self._tx_config.sps)

        rx: MacRxResult = iq_to_mac(iq_signal, self._tx_config, n_mac_bytes)

        try:
            recovered = AsyncDataFrame.unpack(rx.mac_payload)
            data = recovered.data
        except (ValueError, IndexError):
            data = None

        if not rx.crc_ok:
            # CRC failed but frame structure is intact: still return data for byte-by-byte Byte BER comparison
            return RxResult(data=data, success=False)

        data = recovered.data
        decrypted = False

        if self._crypto is not None and self.config.enable_encryption:
            mic_len = self._crypto.mic_len
            if len(data) < mic_len:
                return RxResult(data=None, success=False)
            ciphertext = data[:-mic_len]
            mic = data[-mic_len:]
            try:
                data = self._crypto.decrypt(ciphertext, mic, b"")
                decrypted = True
            except (ValueError, InvalidTag):
                return RxResult(data=None, success=False)

        self._rx_count += 1
        self.callback.on_data_received(data)
        return RxResult(data=data, success=True, decrypted=decrypted)

    def process_feedback(self, crc_ok: bool) -> TxDecision:
        """Process peer ACK/NACK feedback."""
        return self._qos.on_tx_feedback(crc_ok)

    # ── Frequency Hopping ──

    @property
    def freq_table(self) -> FreqTable:
        return self._freq_table

    @property
    def current_channel(self) -> int:
        """Current frequency-hopping channel number."""
        return data_link_hop(
            self._scheduler.slot_counter.value,
            self._hop_param2,
            self._freq_table,
        )

    def block_channel(self, channel: int) -> None:
        """Block the specified channel."""
        self._freq_table.blocked_channels.add(channel)

    def unblock_channel(self, channel: int) -> None:
        """Unblock the specified channel."""
        self._freq_table.blocked_channels.discard(channel)

    # ── Power Control ──

    @property
    def power_controller(self) -> PowerController:
        return self._power_ctrl

    @property
    def tx_power_dbm(self) -> float:
        return self._power_ctrl.tx_power_dbm

    def adjust_power(self, delta_db: float) -> float:
        """Adjust transmit power and return the updated power value."""
        req = self._power_ctrl.create_request(int(delta_db))
        resp = self._power_ctrl.handle_request(req)
        self._power_ctrl.apply_response(resp)
        return self._power_ctrl.tx_power_dbm

    # ── Timing Schedule ──

    @property
    def scheduler(self) -> ScheduleManager:
        return self._scheduler

    def advance_slot(self, n: int = 1) -> int:
        """Advance the slot counter."""
        return self._scheduler.advance_time(n)

    def _register_link_schedule(self, link_id: int = 0) -> None:
        """Register default link scheduling resources after access completes."""
        timing = EventTimingParams()
        self._scheduler.register_link(link_id, timing)

    # ── SMF ──

    @property
    def smf_scheduler(self) -> SMFTransmitScheduler | None:
        return self._smf_scheduler

    def configure_smf(self, params: SMFScheduleParams) -> None:
        """Configure SMF scheduling parameters."""
        if self._smf_scheduler is not None:
            self._smf_scheduler.configure(params)
            smf_config = SmfScheduleConfig(
                smf_interval=params.interval,
                frame_type=params.frame_type,
                bandwidth=params.bandwidth,
            )
            self._scheduler.configure_smf(smf_config)

    # ── Access Whitelist and Discovery ──

    @property
    def whitelist(self) -> AccessWhitelist:
        return self._whitelist

    @property
    def discovery(self) -> DiscoveryManager:
        return self._discovery

    @property
    def discovered_devices(self) -> dict:
        return self._discovery.discovered_devices

    def set_broadcast_filter(self, broadcast_filter: BroadcastFilter) -> None:
        """Set the broadcast frame filter."""
        self._broadcast_filter = broadcast_filter

    # ── Non-Connected Broadcast ──

    def start_non_connected_broadcast(
        self,
        nc_config: NonConnectedBroadcastConfig | None = None,
    ) -> BroadcastFrame | None:
        """Transmit a non-connected broadcast data frame."""
        if nc_config is None:
            nc_config = NonConnectedBroadcastConfig()
        mgr = NonConnectedBroadcastManager(
            config=nc_config,
            local_address=self.config.address,
        )
        return mgr.build_non_connected_broadcast_frame()

    # ── Channel Model ──

    @property
    def channel_model(self) -> ChannelModel | None:
        return self._channel

    def set_channel_model(self, config: ChannelConfig) -> None:
        """Configure the simulation channel model."""
        self._channel = ChannelModel(config=config)

    def clear_channel_model(self) -> None:
        """Clear the channel model (restore ideal channel)."""
        self._channel = None

    # ── SDR Hardware ──

    @property
    def sdr_device(self) -> SDRDevice | None:
        return self._sdr_device

    @property
    def transceiver(self) -> SLETransceiver | None:
        return self._transceiver

    def open_transceiver(self, rx_buf_size: int = 4096) -> None:
        """Open the SDR/USRP hardware transceiver."""
        if self._transceiver is not None:
            self._transceiver.open(rx_buf_size)

    def close_transceiver(self) -> None:
        """Close the SDR/USRP hardware transceiver."""
        if self._sdr_device is not None:
            self._sdr_device.close()
        if self._transceiver is not None:
            self._transceiver.close()

    def receive_iq(self, num_samps: int) -> np.ndarray | None:
        """Receive IQ samples from SDR/USRP."""
        if self._sdr_device is not None:
            return self._sdr_device.receive(num_samps)
        if self._transceiver is None:
            return None
        return self._transceiver.receive_iq(num_samps)

    # ── Measurement ──

    def generate_measurement_signal(
        self, n_measur: int = 64, security_type: int = 1,
    ) -> np.ndarray:
        """Generate narrowband measurement signal (Standard 6.2.4)."""
        return measurement_signal_1(n_measur, security_type)

    # ── Data Link Parameters ──

    @property
    def data_link_params(self) -> AsyncDataLinkParams | SyncDataLinkParams | None:
        return self._data_link_params

    # ── Signaling ──

    def send_signaling(self, msg: object) -> ControlFrame | None:
        """Send control-plane signaling via the link manager."""
        if not self.is_connected:
            return None
        return self._link_mgr.send_signaling(msg)

    def receive_signaling(self, msg: object) -> None:
        """Process received control-plane signaling."""
        self._link_mgr.process_event(Event(EventType.SIGNALING_RECEIVED, msg))

    # ── Status Queries ──

    @property
    def stats(self) -> dict:
        """Return node statistics."""
        qos_fields = self._qos.get_ctrl_fields()
        return {
            "state": self._state.name,
            "role": self._link_mgr.role.name,
            "tx_count": self._tx_count,
            "rx_count": self._rx_count,
            "tx_sn": qos_fields.get("tx_sn", 0),
            "rx_sn": qos_fields.get("rx_sn", 0),
            "fer": self._qos.quality.fer,
            "mcs": self.config.mcs_index,
            "queue_size": self._qos.tx_queue.size,
            "flow_paused": self._qos.flow.is_paused,
            "paired": self._pairing is not None and self._pairing.is_paired,
            "encrypted": self._crypto is not None,
            "channel": self.current_channel,
            "tx_power_dbm": self._power_ctrl.tx_power_dbm,
            "hop_param2": self._hop_param2,
        }

    @property
    def recommended_mcs(self) -> int:
        """Recommended MCS index based on link quality."""
        adj = self._qos.quality.suggest_mcs_adjustment()
        return max(0, min(12, self.config.mcs_index + adj))

    def update_mcs(self, mcs_index: int) -> None:
        """Update the MCS index."""
        self.config.mcs_index = max(0, min(12, mcs_index))
        self._tx_config = TxConfig(
            frame_type=self.config.frame_type,
            mcs_index=self.config.mcs_index,
            pid=self._tx_config.pid,
            whitening_seed=self._tx_config.whitening_seed,
            crc_seed=self._tx_config.crc_seed,
            crc_len=self._tx_config.crc_len,
            ctrl_bits_len=self._tx_config.ctrl_bits_len,
            pilot_interval=self._tx_config.pilot_interval,
        )

    # ── Internal Methods ──

    def _set_state(self, new: NodeState) -> None:
        old = self._state
        if old != new:
            self._state = new
            self.callback.on_state_changed(old, new)

    def _cleanup(self) -> None:
        self._peer_address = b""
        self._pairing = None
        self._crypto = None
        self._broadcaster_mgr = None
        self._initiator_mgr = None


class _InternalCallback(LinkManagerCallback):
    """Forward LinkManager callbacks to SleNode."""

    def __init__(self, node: SleNode) -> None:
        self._node = node

    def on_access_accepted(self, role: Role) -> None:
        self._node.callback.on_connected(self._node.peer_address, role)

    def on_disconnected(self, reason: DisconnectReason) -> None:
        self._node._set_state(NodeState.DISCONNECTED)
        self._node.callback.on_disconnected(reason)


def _build_ctrl_info(
    ctrl_fields: dict[str, int], data_length: int,
) -> ControlInfoA2:
    """Build A2 control information from QoS control fields."""
    return ControlInfoA2(
        packet_type=0,
        empty_packet=ctrl_fields.get("empty_packet", 0) & 1,
        tx_sn=ctrl_fields.get("tx_sn", 0) & 1,
        rx_sn=ctrl_fields.get("rx_sn", 0) & 1,
        flow_ctrl=ctrl_fields.get("flow_ctrl", 0) & 1,
        sys_mgmt_rx=0,
        reserved=0,
        data_length=data_length,
    )


def _build_ctrl_bits(
    ctrl_fields: dict[str, int], frame_type: int,
) -> np.ndarray:
    """Build control information bits from QoS control fields."""
    if frame_type == 2:
        bits = np.zeros(28, dtype=np.int8)
        bits[3] = ctrl_fields.get("tx_sn", 0) & 1
        bits[4] = ctrl_fields.get("rx_sn", 0) & 1
        bits[5] = ctrl_fields.get("flow_ctrl", 0) & 1
    elif frame_type in (3, 4):
        bits = np.zeros(27, dtype=np.int8)
        tx_sn = ctrl_fields.get("tx_sn", 0) & 0x1F
        for i in range(5):
            bits[3 + i] = (tx_sn >> (4 - i)) & 1
        rx_sn = ctrl_fields.get("rx_sn", 0) & 0x1F
        for i in range(5):
            bits[8 + i] = (rx_sn >> (4 - i)) & 1
        bits[13] = ctrl_fields.get("flow_ctrl", 0) & 1
    else:
        bits = np.zeros(20, dtype=np.int8)
    return bits
