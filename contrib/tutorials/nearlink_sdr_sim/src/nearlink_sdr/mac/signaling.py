"""Control-Plane Signaling Registry -- TXS-10002-2025 Standard 7.3.2 / Appendix G

Maintains the mapping from data_type_index to signaling types and supports
automatic encoding and decoding.
"""

from __future__ import annotations

__all__ = [
    "decode_signaling",
    "encode_signaling",
    "get_signaling_name",
    "list_registered",
    "register_signaling",
]


from typing import Any

from nearlink_sdr.mac.frame import ControlFrame
from nearlink_sdr.mac.link_control import (
    AsyncLinkParamRequest,
    AsyncLinkParamResponse,
    AsyncMulticastLinkSetup,
    AsyncMulticastParamExchangeRequest,
    AsyncMulticastParamExchangeResponse,
    AsyncMulticastParamUpdateIndication,
    AsyncMulticastParamUpdateRequest,
    AsyncMulticastReconfig,
    AsyncTTLinkSetup,
    AsyncUnicastUpdate,
    BroadcastHopMap5GUpdate,
    BroadcastHopMapUpdate,
    BroadcastLinkDisconnect,
    BroadcastLinkParamUpdate,
    BroadcastLinkSetup,
    Channel5GStatusIndication,
    ChannelReportConfig,
    ChannelStatusIndication,
    ClockAccuracyRequest,
    ClockAccuracyResponse,
    CoordinateConfig,
    CoordinateReport,
    CoordinateRequest,
    CrcSwitchIndication,
    CrcSwitchRequest,
    DataLengthRequest,
    DataLengthResponse,
    FeatureExchangeRequest,
    FeatureExchangeResponse,
    HopMap5GUpdate,
    HopMapUpdate,
    HopTableUpdate,
    IntervalUpdateIndication,
    IntervalUpdateRequest,
    IntervalUpdateResponse,
    IsochronousLinkSetup,
    IsochronousParamExchangeRequest,
    IsochronousParamExchangeResponse,
    IsochronousParamUpdateIndication,
    IsochronousParamUpdateRequest,
    LinkDisconnect,
    MinAvailableChannels,
    MulticastDisconnect,
    MultiIntervalUpdateIndication,
    MultiIntervalUpdateRequest,
    MultiIntervalUpdateResponse,
    NarrowbandDelayRequest,
    NarrowbandDelayResponse,
    NarrowbandFreqTable24Update,
    NarrowbandFreqTable51Update,
    NarrowbandFreqTable58Update,
    NarrowbandMeasAction,
    NarrowbandMeasCapRequest,
    NarrowbandMeasCapResponse,
    NarrowbandMeasConfig,
    NarrowbandMeasConfigUpdateIndication,
    NarrowbandMeasConfigUpdateRequest,
    NarrowbandMeasReport,
    NarrowbandProxySensingFeedback,
    NarrowbandProxySensingRequest,
    NarrowbandSensingAction,
    NarrowbandSensingCapRequest,
    NarrowbandSensingCapResponse,
    NarrowbandSensingConfig,
    NarrowbandSensingConfigFeedback,
    NarrowbandSensingFeedback,
    NarrowbandSensingReport,
    NarrowbandSensingRequest,
    PhyUpdateIndication,
    PhyUpdateRequest,
    PingRequest,
    PingResponse,
    ResourceReservation,
    ResourceReservationTerminate,
    RoleSwitchRequest,
    SecurityPauseRequest,
    SecurityPauseResponse,
    SecurityRequest,
    SecurityResponse,
    SecurityStartRequest,
    SecurityStartResponse,
    SensingDeviceStatusReport,
    SignalingReject,
    SMFParamUpdateIndication,
    SMFParamUpdateRequest,
    SMFSignalingTerminate,
    SMFTimeSlotUpdateRequest,
    SMFTimeSlotUpdateResponse,
    SystemTimeIndication,
    TimeOffsetIndication,
    TimeoutUpdateRequest,
    UnknownFeatureFeedback,
    UWBMeasAction,
    UWBMeasCapRequest,
    UWBMeasCapResponse,
    UWBMeasConfig,
    UWBMeasConfigFeedback,
    UWBMeasReport,
    UWBProxySensingFeedback,
    UWBProxySensingRequest,
    UWBSensingAction,
    UWBSensingCapRequest,
    UWBSensingCapResponse,
    UWBSensingConfig,
    UWBSensingConfigFeedback,
    UWBSensingProcessFeedback,
    UWBSensingProcessRequest,
    UWBSensingReport,
    VersionExchange,
)
from nearlink_sdr.mac.power_control import (
    PowerChangeIndication,
    PowerControlRequest,
    PowerControlResponse,
)
from nearlink_sdr.mac.security import (
    GNodeConfirmCode,
    GNodeConfirmCodeWithRandom,
    GNodeDHKeyVerify,
    PairingConfirm,
    PairingFailure,
    PairingInitialInfo,
    PairingInitiate,
    PairingRequest,
    PairingResponse,
    RaMessage,
    RbMessage,
    RgMessage,
    RtMessage,
    TNodeConfirmCode,
    TNodeConfirmCodeWithRandom,
    TNodeDHKeyVerify,
)

# ---------------------------------------------------------------------------
# Signaling Registry
# ---------------------------------------------------------------------------

# data_type_index -> (name, signaling_class, byte_length)
_SIGNALING_REGISTRY: dict[int, tuple[str, type, int]] = {
    0x0000: ("TX/RX Interval Update Request", IntervalUpdateRequest, 1),
    0x0001: ("TX/RX Interval Update Response", IntervalUpdateResponse, 1),
    0x0002: ("TX/RX Interval Update Indication", IntervalUpdateIndication, 8),
    0x0003: ("Signaling Reject Indication", SignalingReject, 3),
    0x0004: ("Security Request", SecurityRequest, 13),
    0x0005: ("Security Response", SecurityResponse, 12),
    0x0006: ("Security Start Request", SecurityStartRequest, 0),
    0x0007: ("Security Start Response", SecurityStartResponse, 1),
    0x0008: ("Security Pause Request", SecurityPauseRequest, 0),
    0x0009: ("Security Pause Response", SecurityPauseResponse, 0),
    0x000A: ("Feature Exchange Request", FeatureExchangeRequest, 10),
    0x000B: ("Feature Exchange Response", FeatureExchangeResponse, 10),
    0x000C: ("Unknown Feature Feedback", UnknownFeatureFeedback, 2),
    0x000D: ("Version Exchange Indication", VersionExchange, 5),
    0x000E: ("Data Length Request", DataLengthRequest, 8),
    0x000F: ("Data Length Response", DataLengthResponse, 8),
    0x0010: ("Channel Report Indication", ChannelReportConfig, 3),
    0x0011: ("Channel Status Indication", ChannelStatusIndication, 20),
    0x0012: ("Hop Table Update Indication", HopTableUpdate, 5),
    0x0013: ("Hop Map Update Indication", HopMapUpdate, 14),
    0x0014: ("Minimum Available Channels Indication", MinAvailableChannels, 2),
    0x0015: ("CRC Switch Request", CrcSwitchRequest, 12),
    0x0016: ("CRC Switch Indication", CrcSwitchIndication, 16),
    0x0017: ("PHY Update Request", PhyUpdateRequest, 4),
    0x0018: ("PHY Update Indication", PhyUpdateIndication, 8),
    0x0019: ("Power Control Request", PowerControlRequest, 3),
    0x001A: ("Power Control Response", PowerControlResponse, 4),
    0x001B: ("Power Change Indication", PowerChangeIndication, 4),
    0x001C: ("Clock Accuracy Request", ClockAccuracyRequest, 1),
    0x001D: ("Clock Accuracy Response", ClockAccuracyResponse, 1),
    0x001E: ("Link Disconnect Indication", LinkDisconnect, 4),
    0x001F: ("Async Multicast Link Parameter Reconfig Indication", AsyncMulticastReconfig, 31),
    0x0020: ("Connected-State Async Link Parameter Update Request", AsyncLinkParamRequest, 27),
    0x0021: ("Connected-State Async Link Parameter Update Response", AsyncLinkParamResponse, 27),
    0x0022: ("Synchronous Isochronous Link Setup Indication", IsochronousLinkSetup, 56),
    0x0023: ("Synchronous Isochronous Link Parameter Exchange Request", IsochronousParamExchangeRequest, 52),
    0x0024: ("Synchronous Isochronous Link Parameter Exchange Response", IsochronousParamExchangeResponse, 52),
    0x0025: ("Synchronous Isochronous Link Parameter Update Request", IsochronousParamUpdateRequest, 3),
    0x0026: ("Synchronous Isochronous Link Parameter Update Indication", IsochronousParamUpdateIndication, 9),
    0x0027: ("Connected-State Broadcast Link Setup Indication", BroadcastLinkSetup, 44),
    0x0028: ("Broadcast Link Parameter Update Indication", BroadcastLinkParamUpdate, 32),
    0x0029: ("Broadcast Link Hop Map Update Indication", BroadcastHopMapUpdate, 14),
    0x002A: ("Broadcast Link Disconnect Indication", BroadcastLinkDisconnect, 5),
    0x002B: ("SMF Parameter Update Request", SMFParamUpdateRequest, 8),
    0x002C: ("SMF Parameter Update Indication", SMFParamUpdateIndication, 12),
    0x002D: ("SMF Time Slice Update Request", SMFTimeSlotUpdateRequest, 13),
    0x002E: ("SMF Time Slice Update Response", SMFTimeSlotUpdateResponse, 9),
    0x0030: ("SMF Signaling Transmission Terminate", SMFSignalingTerminate, 1),
    0x0031: ("Role Switch Request", RoleSwitchRequest, 4),
    0x0032: ("Time Offset Indication", TimeOffsetIndication, 8),
    0x0033: ("PING Request", PingRequest, 0),
    0x0034: ("PING Response", PingResponse, 0),
    0x0035: ("5G Channel Status Indication", Channel5GStatusIndication, 50),
    0x0036: ("5G Hop Map Update", HopMap5GUpdate, 29),
    0x0037: ("Multi-Interval Update Request", MultiIntervalUpdateRequest, 31),
    0x0038: ("Multi-Interval Update Response", MultiIntervalUpdateResponse, 31),
    0x0039: ("Multi-Interval Update Indication", MultiIntervalUpdateIndication, 36),
    0x003A: ("Connected-State Unicast Async Link Parameter Update Indication", AsyncUnicastUpdate, 15),
    0x003B: ("Broadcast Link 5G Hop Map Update", BroadcastHopMap5GUpdate, 29),
    0x003C: ("Timeout Update Request", TimeoutUpdateRequest, 2),
    0x003D: ("Multicast Link Disconnect Indication", MulticastDisconnect, 3),
    0x003E: ("System Time Indication", SystemTimeIndication, 0),
    0x003F: ("Async Multicast Link Setup Indication", AsyncMulticastLinkSetup, 45),
    0x0040: ("Async Multicast Parameter Exchange Request", AsyncMulticastParamExchangeRequest, 41),
    0x0041: ("Async Multicast Parameter Exchange Response", AsyncMulticastParamExchangeResponse, 41),
    0x0042: ("Async Multicast Parameter Update Request", AsyncMulticastParamUpdateRequest, 3),
    0x0043: ("Async Multicast Parameter Update Indication", AsyncMulticastParamUpdateIndication, 9),
    0x0044: ("Narrowband Measurement Capability Request", NarrowbandMeasCapRequest, 0),
    0x0045: ("Narrowband Measurement Capability Response", NarrowbandMeasCapResponse, 32),
    0x0046: ("Narrowband 2.4G Frequency Table Update", NarrowbandFreqTable24Update, 11),
    0x0047: ("Narrowband 5.1G Frequency Table Update", NarrowbandFreqTable51Update, 26),
    0x0048: ("Narrowband 5.8G Frequency Table Update", NarrowbandFreqTable58Update, 17),
    0x0049: ("Narrowband Measurement Configuration", NarrowbandMeasConfig, 0),
    0x004A: ("Narrowband Measurement Report", NarrowbandMeasReport, 0),
    0x004B: ("Narrowband Measurement Action", NarrowbandMeasAction, 6),
    0x004C: ("Coordinate Request", CoordinateRequest, 0),
    0x004D: ("Coordinate Report", CoordinateReport, 24),
    0x004E: ("Coordinate Configuration", CoordinateConfig, 24),
    0x004F: ("Narrowband Delay Request", NarrowbandDelayRequest, 0),
    0x0050: ("Narrowband Delay Response", NarrowbandDelayResponse, 0),
    0x0051: ("Async TT Link Setup Indication", AsyncTTLinkSetup, 0),
    0x0052: ("UWB Measurement Capability Request", UWBMeasCapRequest, 0),
    0x0053: ("UWB Measurement Capability Response", UWBMeasCapResponse, 50),
    0x0054: ("UWB Measurement Configuration", UWBMeasConfig, 0),
    0x0055: ("UWB Measurement Configuration Feedback", UWBMeasConfigFeedback, 2),
    0x0056: ("UWB Measurement Report", UWBMeasReport, 0),
    0x0057: ("UWB Sensing Capability Request", UWBSensingCapRequest, 0),
    0x0058: ("UWB Sensing Capability Response", UWBSensingCapResponse, 51),
    0x0059: ("UWB Sensing Configuration", UWBSensingConfig, 0),
    0x005A: ("UWB Sensing Configuration Feedback", UWBSensingConfigFeedback, 2),
    0x005B: ("UWB Sensing Report", UWBSensingReport, 0),
    0x005C: ("UWB Sensing Action", UWBSensingAction, 6),
    0x005D: ("Resource Reservation Indication", ResourceReservation, 13),
    0x005E: ("Resource Reservation Termination", ResourceReservationTerminate, 2),
    0x005F: ("Narrowband Sensing Request", NarrowbandSensingRequest, 16),
    0x0060: ("Narrowband Sensing Feedback", NarrowbandSensingFeedback, 2),
    0x0061: ("Narrowband Proxy Sensing Request", NarrowbandProxySensingRequest, 11),
    0x0062: ("Narrowband Proxy Sensing Feedback", NarrowbandProxySensingFeedback, 14),
    0x0063: ("Narrowband Sensing Capability Request", NarrowbandSensingCapRequest, 0),
    0x0064: ("Narrowband Sensing Capability Response", NarrowbandSensingCapResponse, 50),
    0x0065: ("Narrowband Sensing Configuration", NarrowbandSensingConfig, 0),
    0x0066: ("Narrowband Sensing Configuration Feedback", NarrowbandSensingConfigFeedback, 2),
    0x0067: ("Sensing Device Status Report", SensingDeviceStatusReport, 2),
    0x0068: ("Narrowband Sensing Report", NarrowbandSensingReport, 0),
    0x0069: ("Narrowband Sensing Action", NarrowbandSensingAction, 6),
    0x006A: ("Narrowband Measurement Config Update Request", NarrowbandMeasConfigUpdateRequest, 32),
    0x006B: ("Narrowband Measurement Config Update Indication", NarrowbandMeasConfigUpdateIndication, 32),
    0x006C: ("UWB Sensing Process Request", UWBSensingProcessRequest, 16),
    0x006D: ("UWB Sensing Process Feedback", UWBSensingProcessFeedback, 2),
    0x006E: ("UWB Proxy Sensing Request", UWBProxySensingRequest, 11),
    0x006F: ("UWB Proxy Sensing Feedback", UWBProxySensingFeedback, 14),
    0x0070: ("UWB Measurement Action", UWBMeasAction, 6),
    # 9.2 Pairing and Authentication Signaling
    0x0133: ("Pairing Initiate", PairingInitiate, 1),
    0x0134: ("Pairing Request", PairingRequest, 10),
    0x0135: ("Pairing Response", PairingResponse, 10),
    0x0136: ("Pairing Confirm", PairingConfirm, 70),
    0x0137: ("Pairing Initial Info", PairingInitialInfo, 64),
    0x0138: ("T-Node Confirmation Code", TNodeConfirmCode, 16),
    0x0139: ("Ra Message", RaMessage, 16),
    0x013A: ("Rb Message", RbMessage, 16),
    0x013B: ("G-Node Confirmation Code with Random", GNodeConfirmCodeWithRandom, 32),
    0x013C: ("T-Node Confirmation Code with Random", TNodeConfirmCodeWithRandom, 32),
    0x013F: ("G-Node Confirmation Code", GNodeConfirmCode, 16),
    0x0141: ("G-Node DH Key Verify", GNodeDHKeyVerify, 16),
    0x0142: ("T-Node DH Key Verify", TNodeDHKeyVerify, 16),
    0x0147: ("Pairing Failure", PairingFailure, 1),
    0x0148: ("Rg Message", RgMessage, 64),
    0x0149: ("Rt Message", RtMessage, 64),
}


def register_signaling(data_type_index: int, name: str, cls: type, byte_length: int) -> None:
    """Register a new signaling type.

    The signaling class must implement pack() -> bytes and unpack(bytes) -> Self.
    """
    _SIGNALING_REGISTRY[data_type_index] = (name, cls, byte_length)


def encode_signaling(msg: Any) -> ControlFrame:
    """Encode a signaling message into a control-plane frame."""
    data_type_index = msg.DATA_TYPE_INDEX
    payload = msg.pack()
    return ControlFrame(data_type_index, payload)


def decode_signaling(frame: ControlFrame) -> Any:
    """Decode a control-plane frame into a signaling message.

    If data_type_index is unregistered, returns the raw ControlFrame.
    """
    entry = _SIGNALING_REGISTRY.get(frame.data_type_index)
    if entry is None:
        return frame
    _name, cls, _byte_len = entry
    return cls.unpack(frame.payload)


def get_signaling_name(data_type_index: int) -> str:
    """Get signaling name; returns 'Unknown' if unregistered."""
    entry = _SIGNALING_REGISTRY.get(data_type_index)
    return entry[0] if entry else "Unknown"


def list_registered() -> list[tuple[int, str, int]]:
    """List all registered signaling types: [(index, name, byte_length), ...]"""
    return [(idx, name, blen) for idx, (name, _cls, blen) in sorted(_SIGNALING_REGISTRY.items())]
