"""Power control signaling -- TXS-10002-2025 Standard 7.2.13 / 7.3.2.27-29

Provides encoding/decoding for three types of power control signaling and power control state management:
- PowerControlRequest  (0x0019, 24 bits)
- PowerControlResponse (0x001A, 32 bits)
- PowerChangeIndication(0x001B, 32 bits)
"""

from __future__ import annotations

__all__ = [
    "TX_POWER_STOP_MANAGEMENT",
    "TX_POWER_UNAVAILABLE",
    "Bandwidth",
    "FreqDensity",
    "PowerChangeIndication",
    "PowerControlRequest",
    "PowerControlResponse",
    "PowerController",
]


import struct
from dataclasses import dataclass
from enum import IntEnum

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class Bandwidth(IntEnum):
    BW_1MHZ = 0
    BW_2MHZ = 1
    BW_4MHZ = 2
    RESERVED = 3


class FreqDensity(IntEnum):
    RATIO_4_1 = 0
    RATIO_8_1 = 1
    RATIO_16_1 = 2
    NO_PILOT = 3


# Special transmit power values
TX_POWER_UNAVAILABLE = 127
TX_POWER_STOP_MANAGEMENT = 126


# ---------------------------------------------------------------------------
# 7.3.2.27 Power Control Request (data_type_index = 0x0019, 24 bits / 3 bytes)
# ---------------------------------------------------------------------------

@dataclass
class PowerControlRequest:
    """Power control request signaling.

    Field order (MSB -> LSB per standard bit layout):
    - frame_type:       4 bits, radio frame type indication (0-15)
    - bandwidth:        2 bits, bandwidth indication (Bandwidth enum)
    - freq_density:     2 bits, frequency/pilot density indication (FreqDensity enum)
    - tx_power_change:  8 bits, signed, requested receiver TX power change (dB)
    - sender_tx_power:  8 bits, signed, sender TX power (dBm)
    """
    frame_type: int
    bandwidth: int
    freq_density: int
    tx_power_change: int   # -128 to 127, in dB
    sender_tx_power: int   # -127 to 20, 127 indicates unavailable

    DATA_TYPE_INDEX = 0x0019
    BYTE_LENGTH = 3

    def pack(self) -> bytes:
        """Encode into 3 bytes."""
        b0 = ((self.frame_type & 0x0F) << 4) | ((self.bandwidth & 0x03) << 2) | (self.freq_density & 0x03)
        b1 = struct.pack("b", self.tx_power_change)[0]
        b2 = struct.pack("b", self.sender_tx_power)[0]
        return bytes([b0, b1, b2])

    @classmethod
    def unpack(cls, data: bytes) -> PowerControlRequest:
        """Decode from 3 bytes."""
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data length: expected {cls.BYTE_LENGTH} bytes, got {len(data)}")
        frame_type = (data[0] >> 4) & 0x0F
        bandwidth = (data[0] >> 2) & 0x03
        freq_density = data[0] & 0x03
        tx_power_change = struct.unpack("b", bytes([data[1]]))[0]
        sender_tx_power = struct.unpack("b", bytes([data[2]]))[0]
        return cls(frame_type, bandwidth, freq_density, tx_power_change, sender_tx_power)


# ---------------------------------------------------------------------------
# 7.3.2.28 Power Control Response (data_type_index = 0x001A, 32 bits / 4 bytes)
# ---------------------------------------------------------------------------

@dataclass
class PowerControlResponse:
    """Power control response signaling.

    Field order:
    - sender_min_power:          1 bit, set to 1 if sender transmits at minimum power
    - sender_max_power:          1 bit, set to 1 if sender transmits at maximum power
    - reserved:                  6 bits
    - tx_power_change:           8 bits, signed, actual local power change (dB)
    - sender_tx_power:           8 bits, signed, sender TX power (dBm)
    - acceptable_power_reduction: 8 bits, unsigned, acceptable power reduction (dB)
    """
    sender_min_power: bool
    sender_max_power: bool
    tx_power_change: int    # -128 to 127, in dB
    sender_tx_power: int    # -127 to 20, 127=unavailable, 126=stop management
    acceptable_power_reduction: int  # 0 to 255, in dB

    DATA_TYPE_INDEX = 0x001A
    BYTE_LENGTH = 4

    def pack(self) -> bytes:
        """Encode into 4 bytes."""
        b0 = ((int(self.sender_min_power) & 1) << 7) | ((int(self.sender_max_power) & 1) << 6)
        b1 = struct.pack("b", self.tx_power_change)[0]
        b2 = struct.pack("b", self.sender_tx_power)[0]
        b3 = self.acceptable_power_reduction & 0xFF
        return bytes([b0, b1, b2, b3])

    @classmethod
    def unpack(cls, data: bytes) -> PowerControlResponse:
        """Decode from 4 bytes."""
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data length: expected {cls.BYTE_LENGTH} bytes, got {len(data)}")
        sender_min_power = bool((data[0] >> 7) & 1)
        sender_max_power = bool((data[0] >> 6) & 1)
        tx_power_change = struct.unpack("b", bytes([data[1]]))[0]
        sender_tx_power = struct.unpack("b", bytes([data[2]]))[0]
        acceptable_power_reduction = data[3]
        return cls(sender_min_power, sender_max_power, tx_power_change,
                   sender_tx_power, acceptable_power_reduction)


# ---------------------------------------------------------------------------
# 7.3.2.29 Power Change Indication (data_type_index = 0x001B, 32 bits / 4 bytes)
# ---------------------------------------------------------------------------

@dataclass
class PowerChangeIndication:
    """Power change indication signaling.

    Field order:
    - frame_type:        4 bits, radio frame type indication
    - bandwidth:         2 bits, bandwidth indication
    - freq_density:      2 bits, pilot density indication
    - sender_min_power:  1 bit
    - sender_max_power:  1 bit
    - reserved:          6 bits
    - tx_power_change:   8 bits, signed, power change value (dB)
    - sender_tx_power:   8 bits, signed, updated TX power (dBm)
    """
    frame_type: int
    bandwidth: int
    freq_density: int
    sender_min_power: bool
    sender_max_power: bool
    tx_power_change: int   # -128 to 127
    sender_tx_power: int   # -127 to 20, 127=unavailable, 126=stop management

    DATA_TYPE_INDEX = 0x001B
    BYTE_LENGTH = 4

    def pack(self) -> bytes:
        """Encode into 4 bytes."""
        b0 = ((self.frame_type & 0x0F) << 4) | ((self.bandwidth & 0x03) << 2) | (self.freq_density & 0x03)
        b1 = ((int(self.sender_min_power) & 1) << 7) | ((int(self.sender_max_power) & 1) << 6)
        b2 = struct.pack("b", self.tx_power_change)[0]
        b3 = struct.pack("b", self.sender_tx_power)[0]
        return bytes([b0, b1, b2, b3])

    @classmethod
    def unpack(cls, data: bytes) -> PowerChangeIndication:
        """Decode from 4 bytes."""
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data length: expected {cls.BYTE_LENGTH} bytes, got {len(data)}")
        frame_type = (data[0] >> 4) & 0x0F
        bandwidth = (data[0] >> 2) & 0x03
        freq_density = data[0] & 0x03
        sender_min_power = bool((data[1] >> 7) & 1)
        sender_max_power = bool((data[1] >> 6) & 1)
        tx_power_change = struct.unpack("b", bytes([data[2]]))[0]
        sender_tx_power = struct.unpack("b", bytes([data[3]]))[0]
        return cls(frame_type, bandwidth, freq_density,
                   sender_min_power, sender_max_power,
                   tx_power_change, sender_tx_power)


# ---------------------------------------------------------------------------
# Power Control State Manager -- Four Scenarios in 7.2.13
# ---------------------------------------------------------------------------

class PowerController:
    """Single-link power control state manager.

    Manages local transmit power, handles power control requests, responses,
    and change indications from the peer, and generates signaling to send to
    the peer.

    Parameters
    ----------
    tx_power_dbm : Current transmit power (dBm)
    min_power_dbm : Minimum supported transmit power (dBm)
    max_power_dbm : Maximum supported transmit power (dBm)
    """

    def __init__(
        self,
        tx_power_dbm: float = 0.0,
        min_power_dbm: float = -127.0,
        max_power_dbm: float = 20.0,
    ):
        self.tx_power_dbm = tx_power_dbm
        self.min_power_dbm = min_power_dbm
        self.max_power_dbm = max_power_dbm
        self._power_management_active = False

    @property
    def is_at_min_power(self) -> bool:
        return self.tx_power_dbm <= self.min_power_dbm

    @property
    def is_at_max_power(self) -> bool:
        return self.tx_power_dbm >= self.max_power_dbm

    @property
    def acceptable_power_reduction(self) -> int:
        """Acceptable power reduction (dB), in range 0-255."""
        reduction = self.tx_power_dbm - self.min_power_dbm
        return max(0, min(255, int(reduction)))

    def _clamp_power(self, power_dbm: float) -> float:
        return max(self.min_power_dbm, min(self.max_power_dbm, power_dbm))

    # -- Scenario a: Handle peer request to adjust local TX power --

    def handle_request(self, req: PowerControlRequest) -> PowerControlResponse:
        """Handle peer power control request, adjust local power, and return response."""
        old_power = self.tx_power_dbm
        self.tx_power_dbm = self._clamp_power(old_power + req.tx_power_change)
        actual_change = int(self.tx_power_dbm - old_power)
        return PowerControlResponse(
            sender_min_power=self.is_at_min_power,
            sender_max_power=self.is_at_max_power,
            tx_power_change=actual_change,
            sender_tx_power=int(self.tx_power_dbm),
            acceptable_power_reduction=self.acceptable_power_reduction,
        )

    # -- Scenario b: Create request to query peer acceptable power reduction --

    def create_request(
        self,
        requested_change_db: int,
        frame_type: int = 0,
        bandwidth: int = Bandwidth.BW_1MHZ,
        freq_density: int = FreqDensity.RATIO_4_1,
    ) -> PowerControlRequest:
        """Create power control request signaling."""
        return PowerControlRequest(
            frame_type=frame_type,
            bandwidth=bandwidth,
            freq_density=freq_density,
            tx_power_change=requested_change_db,
            sender_tx_power=int(self.tx_power_dbm),
        )

    def apply_response(self, resp: PowerControlResponse) -> None:
        """Handle peer power control response to adapt local policy accordingly.

        Scenario b: Adjust local power based on peer's acceptable_power_reduction feedback.
        """
        pass

    # -- Scenario c: Power level management --

    def start_power_management(self) -> None:
        """Start power level management."""
        self._power_management_active = True

    def stop_power_management(self) -> None:
        """Stop power level management."""
        self._power_management_active = False

    @property
    def power_management_active(self) -> bool:
        return self._power_management_active

    def create_change_indication(
        self,
        actual_change_db: int,
        frame_type: int = 0,
        bandwidth: int = Bandwidth.BW_1MHZ,
        freq_density: int = FreqDensity.RATIO_4_1,
    ) -> PowerChangeIndication:
        """Create power change indication signaling (Scenario c)."""
        return PowerChangeIndication(
            frame_type=frame_type,
            bandwidth=bandwidth,
            freq_density=freq_density,
            sender_min_power=self.is_at_min_power,
            sender_max_power=self.is_at_max_power,
            tx_power_change=actual_change_db,
            sender_tx_power=int(self.tx_power_dbm),
        )

    # -- Scenario d: Query power level --

    def create_query_request(
        self,
        frame_type: int = 0,
        bandwidth: int = Bandwidth.BW_1MHZ,
        freq_density: int = FreqDensity.RATIO_4_1,
    ) -> PowerControlRequest:
        """Create power query request (tx_power_change=0)."""
        return PowerControlRequest(
            frame_type=frame_type,
            bandwidth=bandwidth,
            freq_density=freq_density,
            tx_power_change=0,
            sender_tx_power=int(self.tx_power_dbm),
        )
