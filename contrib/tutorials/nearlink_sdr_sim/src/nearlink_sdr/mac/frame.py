"""Data link layer control plane frame structures -- TXS-10002-2025 Standard 7.3.2

Control plane frames consist of data type index + data length + control plane data.
Supports registration, encoding, and decoding of signaling messages.
"""

from __future__ import annotations

__all__ = [
    "AsyncDataFrame",
    "ControlFrame",
    "MuxFrame",
    "SegmentType",
    "SyncDataFrame",
]


from dataclasses import dataclass
from enum import IntEnum


class SegmentType(IntEnum):
    """Segmentation type indication (7.3.3.2)."""
    COMPLETE = 0      # Complete single segment
    FIRST = 1         # First segment of SDU
    MIDDLE = 2        # Middle segment of SDU
    LAST = 3          # Last segment of SDU


# ---------------------------------------------------------------------------
# 7.3.2.1 Generic control plane frame structure
# ---------------------------------------------------------------------------

@dataclass
class ControlFrame:
    """Control plane frame: [data_type_index: 2B][data_length: 1B][payload: NB]"""
    data_type_index: int   # 16 bits (0x0000 - 0xFFFF)
    payload: bytes

    def pack(self) -> bytes:
        """Encode into a byte stream."""
        header = self.data_type_index.to_bytes(2, "big")
        length = len(self.payload).to_bytes(1, "big")
        return header + length + self.payload

    @classmethod
    def unpack(cls, data: bytes) -> tuple[ControlFrame, int]:
        """Decode from a byte stream; returns (frame, bytes_consumed)."""
        if len(data) < 3:
            raise ValueError(f"Control plane frame header too short: requires 3 bytes, got {len(data)}")
        data_type_index = int.from_bytes(data[0:2], "big")
        payload_len = data[2]
        total = 3 + payload_len
        if len(data) < total:
            raise ValueError(f"Control plane frame payload insufficient: requires {total} bytes, got {len(data)}")
        payload = data[3:total]
        return cls(data_type_index, payload), total


# ---------------------------------------------------------------------------
# 7.3.3.2 Asynchronous data link frame
# ---------------------------------------------------------------------------

@dataclass
class AsyncDataFrame:
    """Asynchronous data frame: [segment_type: 2b][data_length: 11b][reserved: 3b][data: NB]"""
    segment_type: int   # 2 bits
    data: bytes

    def pack(self) -> bytes:
        """Encode into a byte stream (excluding packet type index prefix)."""
        length = len(self.data)
        if length > 2047:
            raise ValueError(f"Data length exceeds 2047 bytes: {length}")
        # byte0: reserved(2b) + segment_type(2b) + data_length_high(4b)
        # byte1: data_length_low(7b) + reserved(1b)
        b0 = ((self.segment_type & 0x03) << 4) | ((length >> 7) & 0x0F)
        b1 = ((length & 0x7F) << 1)
        return bytes([b0, b1]) + self.data

    @classmethod
    def unpack(cls, data: bytes) -> AsyncDataFrame:
        """Decode from a byte stream (excluding packet type index)."""
        if len(data) < 2:
            raise ValueError(f"Async data frame header too short: requires 2 bytes, got {len(data)}")
        segment_type = (data[0] >> 4) & 0x03
        length = ((data[0] & 0x0F) << 7) | ((data[1] >> 1) & 0x7F)
        payload = data[2:2 + length]
        if len(payload) < length:
            raise ValueError(f"Async data frame payload insufficient: requires {length} bytes, got {len(payload)}")
        return cls(segment_type, payload)


# ---------------------------------------------------------------------------
# 7.3.3.3 Connected synchronous data link frame
# ---------------------------------------------------------------------------

@dataclass
class SyncDataFrame:
    """Connected synchronous data frame (aperiodic adaptation)."""
    pdu_seq: int          # 5 bits, PDU sequence number
    event_group: int      # 8 bits, event group index
    frame_format: int     # 1 bit, 0=periodic adaptation, 1=aperiodic adaptation
    segment_type: int     # 2 bits
    data: bytes
    time_offset: int | None = None    # 24 bits, microseconds, first/complete segment
    sdu_seq: int | None = None        # 5 bits, periodic adaptation only

    def pack(self) -> bytes:
        """Encode into a byte stream (excluding packet type index prefix)."""
        length = len(self.data)
        if length > 2047:
            raise ValueError(f"Data length exceeds 2047 bytes: {length}")
        # byte0: pdu_seq(5b) + reserved(3b)
        b0 = (self.pdu_seq & 0x1F) << 3
        # byte1: event_group(8b)
        b1 = self.event_group & 0xFF
        # byte2: frame_format(1b) + segment_type(2b) + data_length_high(5b)
        b2 = ((self.frame_format & 1) << 7) | ((self.segment_type & 0x03) << 5) | ((length >> 6) & 0x1F)
        # byte3: data_length_low(6b) + reserved(2b)
        b3 = ((length & 0x3F) << 2)
        result = bytes([b0, b1, b2, b3])

        # Time offset (first and complete segments, aperiodic adaptation)
        if self.frame_format == 1 and self.segment_type in (SegmentType.COMPLETE, SegmentType.FIRST):
            offset = self.time_offset if self.time_offset is not None else 0
            result += offset.to_bytes(3, "big")

        # SDU sequence number (periodic adaptation)
        if self.frame_format == 0:
            seq = self.sdu_seq if self.sdu_seq is not None else 0
            result += bytes([(seq & 0x1F) << 3])

        result += self.data
        return result

    @classmethod
    def unpack(cls, data: bytes) -> SyncDataFrame:
        """Decode from a byte stream (excluding packet type index)."""
        if len(data) < 4:
            raise ValueError(f"Sync data frame header too short: requires 4 bytes, got {len(data)}")
        pdu_seq = (data[0] >> 3) & 0x1F
        event_group = data[1]
        frame_format = (data[2] >> 7) & 1
        segment_type = (data[2] >> 5) & 0x03
        length = ((data[2] & 0x1F) << 6) | ((data[3] >> 2) & 0x3F)

        offset = 4
        time_offset = None
        sdu_seq = None

        if frame_format == 1 and segment_type in (SegmentType.COMPLETE, SegmentType.FIRST):
            if len(data) < offset + 3:
                raise ValueError("Insufficient data for time offset")
            time_offset = int.from_bytes(data[offset:offset + 3], "big")
            offset += 3

        if frame_format == 0:
            if len(data) < offset + 1:
                raise ValueError("Insufficient data for SDU sequence number")
            sdu_seq = (data[offset] >> 3) & 0x1F
            offset += 1

        payload = data[offset:offset + length]
        if len(payload) < length:
            raise ValueError(f"Sync data frame payload insufficient: requires {length} bytes, got {len(payload)}")
        return cls(pdu_seq, event_group, frame_format, segment_type,
                   payload, time_offset, sdu_seq)


# ---------------------------------------------------------------------------
# 7.3.4 Data plane and control plane multiplexed frame
# ---------------------------------------------------------------------------

@dataclass
class MuxFrame:
    """Data plane and control plane multiplexed frame.

    Stores a list of control plane frames and an optional data frame (asynchronous or synchronous).
    """
    control_frames: list[ControlFrame]
    data_frame: AsyncDataFrame | SyncDataFrame | None = None

    def pack(self) -> bytes:
        """Encode all frames into a byte stream."""
        result = bytearray()
        for cf in self.control_frames:
            result.extend(cf.pack())
        if self.data_frame is not None:
            result.extend(self.data_frame.pack())
        return bytes(result)
