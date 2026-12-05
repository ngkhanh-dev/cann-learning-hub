"""System Management Frame (SMF) Encoding/Decoding -- TXS-10002-2025 Standard 6.6

Implements complete encoding and decoding of the System Management Frame (SMF):
- SMFHeader: SMF packet header (segment indication + signaling number)
- ScheduleSignaling: SMF schedule signaling (6.6.2.1)
- LinkSignaling: link signaling (6.6.2.2)
- OffsetSignaling: offset signaling (6.6.2.3)
- SystemManagementFrame: complete SMF assembly and parsing
"""

from __future__ import annotations

__all__ = [
    "FrameTypeConfig",
    "LinkSignaling",
    "OffsetSignaling",
    "OffsetUnit",
    "SMFHeader",
    "SMFSignalingTLV",
    "SMFSignalingType",
    "ScheduleSignaling",
    "ScheduleSlotLength",
    "SegmentIndication",
    "SystemManagementFrame",
    "TimeResourceEntry",
    "reassemble_smf",
]


import struct
from dataclasses import dataclass, field
from enum import IntEnum

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class SegmentIndication(IntEnum):
    """Segment indication (6.6.2)"""
    COMPLETE = 0       # Unsegmented complete packet
    FIRST = 1          # First packet of a segmented SMF
    MIDDLE = 2         # Middle packet of a segmented SMF
    LAST = 3           # Last packet of a segmented SMF


class SMFSignalingType(IntEnum):
    """Signaling type (6.6.2)"""
    SCHEDULE = 0       # SMF schedule signaling
    LINK = 1           # Link signaling
    OFFSET = 2         # Offset signaling ("extended parameter signaling" in standard)


class FrameTypeConfig(IntEnum):
    """Radio frame type configuration (6.6.2.1, Table 17)"""
    FT1 = 0
    FT2 = 1
    FT3_M0 = 2
    FT3_M1 = 3
    FT3_M2 = 4
    FT3_M3 = 5
    FT3_M4 = 6
    FT3_M5 = 7
    FT4_M0 = 8
    FT4_M1 = 9
    FT4_M2 = 10
    FT4_M3 = 11
    FT4_M4 = 12
    FT4_M5 = 13


class ScheduleSlotLength(IntEnum):
    """Scheduling time slot length (6.6.2.2)"""
    US_25 = 0
    US_50 = 1
    US_75 = 2
    US_100 = 3
    US_125 = 4    # Default


class OffsetUnit(IntEnum):
    """Offset unit (6.6.2.3)"""
    US_25 = 0
    US_300 = 1


# ---------------------------------------------------------------------------
# 6.6.2 System Management Frame Packet Header
# ---------------------------------------------------------------------------


@dataclass
class SMFHeader:
    """System Management Frame packet header

    1 byte:
    - Segment indication: 2 bits (MSB)
    - Signaling number: 6 bits (LSB)
    """
    segment_indication: int = 0    # 0-3
    signaling_number: int = 0      # 0-63

    BYTE_LENGTH = 1

    def pack(self) -> bytes:
        b = ((self.segment_indication & 0x03) << 6) | (self.signaling_number & 0x3F)
        return bytes([b])

    @classmethod
    def unpack(cls, data: bytes) -> SMFHeader:
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError("Insufficient data: expected 1 byte")
        b = data[0]
        return cls(
            segment_indication=(b >> 6) & 0x03,
            signaling_number=b & 0x3F,
        )


# ---------------------------------------------------------------------------
# 6.6.2.1 SMF Schedule Signaling
# ---------------------------------------------------------------------------


@dataclass
class ScheduleSignaling:
    """SMF schedule signaling (6.6.2.1, Table 16)

    Indicates SMF interval, bandwidth, frequency channel table, and parameter effective slot.
    """
    effective_slot: int = 0       # Effective slot (4 bytes, base slot units)
    interval: int = 0             # SMF interval (2 bytes, base slot units)
    frame_type: int = 0           # Radio frame type indication (4 bits)
    bandwidth: int = 0            # Bandwidth indication (2 bits, 0=1M, 1=2M, 2=4M)
    pilot_density: int = 0        # Pilot density indication (2 bits)
    channel_count: int = 0        # Number of available channels (1 byte)
    channel_table: bytes = b""    # Channel table (channel_count bytes)

    def pack(self) -> bytes:
        buf = struct.pack(">I", self.effective_slot & 0xFFFFFFFF)
        buf += struct.pack(">H", self.interval & 0xFFFF)
        config = (
            ((self.frame_type & 0x0F) << 4)
            | ((self.bandwidth & 0x03) << 2)
            | (self.pilot_density & 0x03)
        )
        buf += bytes([config])
        buf += bytes([self.channel_count & 0xFF])
        buf += bytes(self.channel_table[:self.channel_count])
        return buf

    @classmethod
    def unpack(cls, data: bytes) -> ScheduleSignaling:
        if len(data) < 8:
            raise ValueError("Insufficient schedule signaling data: at least 8 bytes required")
        eff = struct.unpack(">I", data[0:4])[0]
        interval = struct.unpack(">H", data[4:6])[0]
        config = data[6]
        ft = (config >> 4) & 0x0F
        bw = (config >> 2) & 0x03
        pd = config & 0x03
        ch_count = data[7]
        ch_table = bytes(data[8:8 + ch_count])
        return cls(eff, interval, ft, bw, pd, ch_count, ch_table)


# ---------------------------------------------------------------------------
# 6.6.2.2 Link Signaling -- Time Resource Entry
# ---------------------------------------------------------------------------


@dataclass
class TimeResourceEntry:
    """Single time resource configuration entry (6.6.2.2)

    Describes resource allocation for a single time slice:
    - offset:       2 bytes, in scheduling slot units
    - duration:     2 bytes, in scheduling slot units
    - period:       2 bytes, in scheduling slot units
    - repeat_count: 1 byte
    """
    offset: int = 0               # Time slice offset
    duration: int = 0             # Time slice duration
    period: int = 0               # Time slice period interval
    repeat_count: int = 0         # Repeat count

    BYTE_LENGTH = 7

    def pack(self) -> bytes:
        return struct.pack(">HHHB",
                           self.offset & 0xFFFF,
                           self.duration & 0xFFFF,
                           self.period & 0xFFFF,
                           self.repeat_count & 0xFF)

    @classmethod
    def unpack(cls, data: bytes) -> TimeResourceEntry:
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError("Insufficient time resource entry data: expected 7 bytes")
        off, dur, per, rep = struct.unpack(">HHHB", data[:7])
        return cls(off, dur, per, rep)


# ---------------------------------------------------------------------------
# 6.6.2.2 Link Signaling
# ---------------------------------------------------------------------------


@dataclass
class LinkSignaling:
    """Link signaling (6.6.2.2, Table 18)

    Describes the time resource distribution of a link.
    """
    llid: int = 0                              # Logical Link ID (3 bytes)
    effective_slot: int = 0                    # Effective slot (4 bytes)
    link_period_factor: int = 0                # Link period factor (1 byte)
    schedule_slot_length: int = 4              # Scheduling slot length (3 bits, default 125us)
    resources: list[TimeResourceEntry] = field(default_factory=list)

    def pack(self) -> bytes:
        res_count = len(self.resources)
        buf = self.llid.to_bytes(3, "big")
        buf += struct.pack(">I", self.effective_slot & 0xFFFFFFFF)
        buf += bytes([self.link_period_factor & 0xFF])
        # Combine resource count (5 bits) + scheduling slot length (3 bits) into 1 byte
        config = ((res_count & 0x1F) << 3) | (self.schedule_slot_length & 0x07)
        buf += bytes([config])
        for entry in self.resources:
            buf += entry.pack()
        return buf

    @classmethod
    def unpack(cls, data: bytes) -> LinkSignaling:
        if len(data) < 9:
            raise ValueError("Insufficient link signaling data: at least 9 bytes required")
        llid = int.from_bytes(data[0:3], "big")
        eff = struct.unpack(">I", data[3:7])[0]
        lpf = data[7]
        config = data[8]
        res_count = (config >> 3) & 0x1F
        slot_len = config & 0x07
        entries: list[TimeResourceEntry] = []
        pos = 9
        for _ in range(res_count):
            if pos + TimeResourceEntry.BYTE_LENGTH > len(data):
                raise ValueError("Truncated time resource entry data")
            entries.append(TimeResourceEntry.unpack(data[pos:]))
            pos += TimeResourceEntry.BYTE_LENGTH
        return cls(llid, eff, lpf, slot_len, entries)


# ---------------------------------------------------------------------------
# 6.6.2.3 Offset Signaling
# ---------------------------------------------------------------------------


@dataclass
class OffsetSignaling:
    """Offset signaling (6.6.2.3, Table 19)

    Identifies offset information for link establishment and synchronization.
    """
    llid: int = 0                  # Logical Link ID (3 bytes)
    offset: int = 0                # Offset (15 bits)
    offset_unit: int = 0           # Offset unit (1 bit, 0=25us, 1=300us)

    BYTE_LENGTH = 5

    def pack(self) -> bytes:
        buf = self.llid.to_bytes(3, "big")
        # Offset (15 bits) + offset unit (1 bit) => 2 bytes
        val = ((self.offset & 0x7FFF) << 1) | (self.offset_unit & 0x01)
        buf += struct.pack(">H", val)
        return buf

    @classmethod
    def unpack(cls, data: bytes) -> OffsetSignaling:
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError("Insufficient offset signaling data: expected 5 bytes")
        llid = int.from_bytes(data[0:3], "big")
        val = struct.unpack(">H", data[3:5])[0]
        offset = (val >> 1) & 0x7FFF
        offset_unit = val & 0x01
        return cls(llid, offset, offset_unit)


# ---------------------------------------------------------------------------
# Signaling TLV Encapsulation
# ---------------------------------------------------------------------------


@dataclass
class SMFSignalingTLV:
    """SMF signaling TLV structure (type + length + content)"""
    sig_type: int = 0              # Signaling type (1 byte)
    content: bytes = b""           # Signaling content (0-255 bytes)

    def pack(self) -> bytes:
        length = len(self.content)
        if length > 255:
            raise ValueError(f"Signaling content exceeds max length: {length} > 255")
        return bytes([self.sig_type & 0xFF, length & 0xFF]) + self.content

    @classmethod
    def unpack(cls, data: bytes) -> tuple[SMFSignalingTLV, int]:
        """Parse one TLV and return (object, bytes consumed)"""
        if len(data) < 2:
            raise ValueError("Insufficient TLV data")
        sig_type = data[0]
        length = data[1]
        if len(data) < 2 + length:
            raise ValueError(f"Insufficient TLV content: expected {length} bytes")
        content = bytes(data[2:2 + length])
        return cls(sig_type, content), 2 + length


# ---------------------------------------------------------------------------
# Complete System Management Frame Structure
# ---------------------------------------------------------------------------


@dataclass
class SystemManagementFrame:
    """Complete System Management Frame structure (6.6.2)

    Combines SMFHeader + multiple SMFSignalingTLVs to form the full SMF payload.
    Provides high-level convenience methods for ScheduleSignaling / LinkSignaling / OffsetSignaling.
    """
    header: SMFHeader = field(default_factory=SMFHeader)
    signalings: list[SMFSignalingTLV] = field(default_factory=list)

    def pack(self) -> bytes:
        buf = self.header.pack()
        for sig in self.signalings:
            buf += sig.pack()
        return buf

    @classmethod
    def unpack(cls, data: bytes) -> SystemManagementFrame:
        if len(data) < 1:
            raise ValueError("System Management Frame data is empty")
        header = SMFHeader.unpack(data)
        signalings: list[SMFSignalingTLV] = []
        pos = SMFHeader.BYTE_LENGTH
        while pos < len(data):
            if pos + 2 > len(data):
                break
            tlv, consumed = SMFSignalingTLV.unpack(data[pos:])
            signalings.append(tlv)
            pos += consumed
        return cls(header, signalings)

    # ---- Convenience Builder Methods ----

    def add_schedule(self, sig: ScheduleSignaling) -> None:
        """Add schedule signaling"""
        self.signalings.append(SMFSignalingTLV(
            sig_type=SMFSignalingType.SCHEDULE,
            content=sig.pack(),
        ))

    def add_link(self, sig: LinkSignaling) -> None:
        """Add link signaling"""
        self.signalings.append(SMFSignalingTLV(
            sig_type=SMFSignalingType.LINK,
            content=sig.pack(),
        ))

    def add_offset(self, sig: OffsetSignaling) -> None:
        """Add offset signaling"""
        self.signalings.append(SMFSignalingTLV(
            sig_type=SMFSignalingType.OFFSET,
            content=sig.pack(),
        ))

    def get_schedules(self) -> list[ScheduleSignaling]:
        """Extract all schedule signaling entries"""
        return [
            ScheduleSignaling.unpack(tlv.content)
            for tlv in self.signalings
            if tlv.sig_type == SMFSignalingType.SCHEDULE
        ]

    def get_links(self) -> list[LinkSignaling]:
        """Extract all link signaling entries"""
        return [
            LinkSignaling.unpack(tlv.content)
            for tlv in self.signalings
            if tlv.sig_type == SMFSignalingType.LINK
        ]

    def get_offsets(self) -> list[OffsetSignaling]:
        """Extract all offset signaling entries"""
        return [
            OffsetSignaling.unpack(tlv.content)
            for tlv in self.signalings
            if tlv.sig_type == SMFSignalingType.OFFSET
        ]


# ---------------------------------------------------------------------------
# System Management Frame Segmentation & Reassembly
# ---------------------------------------------------------------------------


def reassemble_smf(fragments: list[bytes]) -> SystemManagementFrame:
    """Reassemble segmented SMF fragments into a complete frame

    Each fragment is a complete SMF payload (including SMFHeader).
    Per the segment indication rules:
    - FIRST(1): first segment, use its header's signaling number
    - MIDDLE(2): middle segment
    - LAST(3): last segment
    - COMPLETE(0): unsegmented, parse directly
    """
    if not fragments:
        raise ValueError("No segmented data to reassemble")

    if len(fragments) == 1:
        return SystemManagementFrame.unpack(fragments[0])

    # Multi-segment reassembly: extract header from first fragment and concatenate TLV data from all fragments
    first_header = SMFHeader.unpack(fragments[0])
    combined_payload = b""
    for frag in fragments:
        # Skip the 1-byte header of each fragment, keeping only the TLV payload
        combined_payload += frag[SMFHeader.BYTE_LENGTH:]

    # Rebuild using the first fragment's header + concatenated TLV payload
    full_data = first_header.pack() + combined_payload
    return SystemManagementFrame.unpack(full_data)
