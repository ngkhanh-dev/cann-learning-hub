"""MAC-PHY integration adaptation layer.

Bridges MAC-layer frame objects with the PHY-layer TX/RX pipeline, providing
byte-to-bit conversion and a complete transmit/receive chain.

QoS integration: The QosLink class encapsulates an end-to-end data link with
ARQ/HARQ/flow control.
"""

from __future__ import annotations

import struct

__all__ = [
    "MacRxResult",
    "QosLink",
    "bits_to_bytes",
    "bytes_to_bits",
    "iq_to_mac",
    "iq_to_signaling",
    "mac_to_iq",
    "roundtrip_data",
    "roundtrip_signaling",
    "signaling_to_iq",
]


from dataclasses import dataclass

import numpy as np

from nearlink_sdr.mac.frame import (
    AsyncDataFrame,
    ControlFrame,
)
from nearlink_sdr.mac.qos import (
    ArqState,
    FlowController,
    HarqController,
    LinkQualityTracker,
    Priority,
    QosManager,
    TxDecision,
    TxQueue,
)
from nearlink_sdr.mac.signaling import decode_signaling, encode_signaling
from nearlink_sdr.phy.control_info import ControlInfoA2
from nearlink_sdr.phy.rx_pipeline import rx_chain
from nearlink_sdr.phy.tx_pipeline import TxConfig, tx_chain

# -----------------------------------------------------------------------
# Byte / bit conversion
# -----------------------------------------------------------------------

def bytes_to_bits(data: bytes) -> np.ndarray:
    """Byte sequence -> bit array (MSB first)."""
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def bits_to_bytes(bits: np.ndarray) -> bytes:
    """Bit array -> byte sequence (length padded up to a multiple of 8)."""
    n = len(bits)
    padded = bits
    if n % 8 != 0:
        padded = np.concatenate([bits, np.zeros(8 - n % 8, dtype=np.uint8)])
    return np.packbits(padded.astype(np.uint8)).tobytes()


# -----------------------------------------------------------------------
# Transmitter adaptation
# -----------------------------------------------------------------------

def mac_to_iq(
    mac_payload: bytes,
    cfg: TxConfig,
    ctrl_info: ControlInfoA2 | None = None,
) -> np.ndarray:
    """MAC-layer payload -> baseband IQ signal.

    :param mac_payload: Byte stream produced by MAC frame pack().
    :param cfg: Transmission parameter configuration.
    :param ctrl_info: PHY control information. Uses default A2 configuration if None.
    :returns: IQ sample array (complex128).
    """
    data_bits = bytes_to_bits(mac_payload)

    if ctrl_info is None:
        ctrl_info = ControlInfoA2(
            packet_type=0,
            empty_packet=0,
            tx_sn=0,
            rx_sn=0,
            flow_ctrl=0,
            sys_mgmt_rx=0,
            reserved=0,
            data_length=len(mac_payload),
        )

    ctrl_bits = ctrl_info.pack(sync_seed=cfg.pid)

    return tx_chain(ctrl_bits, data_bits, cfg)


def signaling_to_iq(msg: object, cfg: TxConfig) -> np.ndarray:
    """Signaling object -> baseband IQ signal.

    Encodes a MAC signaling message into ControlFrame -> bytes -> bits -> tx_chain.
    """
    frame = encode_signaling(msg)
    mac_bytes = frame.pack()
    return mac_to_iq(mac_bytes, cfg)


# -----------------------------------------------------------------------
# Receiver adaptation
# -----------------------------------------------------------------------

@dataclass
class MacRxResult:
    """MAC-layer reception result."""
    mac_payload: bytes
    ctrl_bits: np.ndarray
    crc_ok: bool
    head_crc_ok: bool


def iq_to_mac(
    iq_signal: np.ndarray,
    cfg: TxConfig,
    n_mac_bytes: int,
) -> MacRxResult:
    """Baseband IQ signal -> MAC-layer payload bytes.

    :param iq_signal: IQ sample array.
    :param cfg: Same configuration as the transmitter.
    :param n_mac_bytes: Number of MAC-layer payload bytes (must be known in advance).
    :returns: MacRxResult.
    """
    result = rx_chain(iq_signal, cfg, n_mac_bytes)
    mac_payload = bits_to_bytes(result.data_bits[:n_mac_bytes * 8])
    return MacRxResult(
        mac_payload=mac_payload,
        ctrl_bits=result.ctrl_bits,
        crc_ok=result.crc_ok,
        head_crc_ok=result.head_crc_ok,
    )


def iq_to_signaling(
    iq_signal: np.ndarray,
    cfg: TxConfig,
    n_mac_bytes: int,
) -> tuple[object, bool]:
    """Baseband IQ signal -> signaling object.

    :returns: (signaling object, whether CRC passed).
    """
    rx = iq_to_mac(iq_signal, cfg, n_mac_bytes)
    if not rx.crc_ok:
        return None, False
    frame, _ = ControlFrame.unpack(rx.mac_payload)
    msg = decode_signaling(frame)
    return msg, True


# -----------------------------------------------------------------------
# End-to-end roundtrip (for testing/simulation)
# -----------------------------------------------------------------------

def roundtrip_signaling(
    msg: object,
    cfg: TxConfig | None = None,
) -> tuple[object | None, bool]:
    """End-to-end test: signaling encoding -> IQ -> decoding.

    Channel-free (direct loopback) verification of MAC -> PHY -> MAC data integrity.

    :returns: (recovered signaling object, whether CRC passed).
    """
    if cfg is None:
        cfg = TxConfig(frame_type=2, mcs_index=7)

    frame = encode_signaling(msg)
    mac_bytes = frame.pack()
    n_mac_bytes = len(mac_bytes)

    iq = mac_to_iq(mac_bytes, cfg)
    return iq_to_signaling(iq, cfg, n_mac_bytes)


def roundtrip_data(
    data: bytes,
    cfg: TxConfig | None = None,
    segment_type: int = 0,
) -> tuple[bytes, bool]:
    """End-to-end test: async data frame encoding -> IQ -> decoding.

    :returns: (recovered data, whether CRC passed).
    """
    if cfg is None:
        cfg = TxConfig(frame_type=2, mcs_index=7)

    frame = AsyncDataFrame(segment_type=segment_type, data=data)
    mac_bytes = frame.pack()
    n_mac_bytes = len(mac_bytes)

    iq = mac_to_iq(mac_bytes, cfg)
    rx = iq_to_mac(iq, cfg, n_mac_bytes)

    if not rx.crc_ok:
        return b"", False

    recovered = AsyncDataFrame.unpack(rx.mac_payload)
    return recovered.data, True


# -----------------------------------------------------------------------
# QoS integrated link
# -----------------------------------------------------------------------


class QosLink:
    """End-to-end data link with QoS management.

    Encapsulates ARQ sequence number management, HARQ feedback, flow control,
    and link quality tracking. Callers drive automatic retransmission via the
    submit / transmit / receive methods.

    :param cfg: Transmission parameter configuration.
    :param frame_type: Frame type (1-4), determining ARQ SN bit width.
    :param max_pdu: Maximum bytes per PDU.
    """

    def __init__(
        self,
        cfg: TxConfig | None = None,
        frame_type: int = 2,
        max_pdu: int = 256,
    ) -> None:
        if cfg is None:
            cfg = TxConfig(frame_type=frame_type, mcs_index=7)
        self.cfg = cfg
        self.max_pdu = max_pdu
        self.qos = QosManager(
            arq=ArqState(frame_type=frame_type),
            harq=HarqController(),
            flow=FlowController(),
            quality=LinkQualityTracker(),
            tx_queue=TxQueue(),
        )
        self._tx_count = 0
        self._rx_count = 0
        self._retx_count = 0

    def submit(
        self, data: bytes, priority: Priority = Priority.NORMAL
    ) -> bool:
        """Submit data to the transmit queue."""
        return self.qos.submit_data(data, priority)

    def transmit(self) -> tuple[np.ndarray | None, TxDecision]:
        """Dequeue data and generate an IQ signal.

        :returns: (IQ signal or None, transmission decision).
        """
        decision, item = self.qos.prepare_tx()

        if decision == TxDecision.EMPTY:
            return None, decision

        if decision == TxDecision.NEW_DATA and item is not None:
            data = item.data
        elif decision == TxDecision.RETRANSMIT:
            data = self.qos.arq._last_tx_data
        else:
            data = self.qos.arq._last_tx_data

        if not data:
            return None, TxDecision.EMPTY

        frame = AsyncDataFrame(segment_type=0, data=data)
        mac_bytes = frame.pack()

        fields = self.qos.get_ctrl_fields()
        ctrl = ControlInfoA2(
            packet_type=fields.get("packet_type", 0),
            empty_packet=fields["empty_packet"],
            tx_sn=fields["tx_sn"],
            rx_sn=fields["rx_sn"],
            flow_ctrl=fields["flow_ctrl"],
            sys_mgmt_rx=0,
            reserved=0,
            data_length=len(mac_bytes),
        )

        iq = mac_to_iq(mac_bytes, self.cfg, ctrl_info=ctrl)
        self._tx_count += 1
        if decision == TxDecision.RETRANSMIT:
            self._retx_count += 1

        return iq, decision

    def receive(self, iq: np.ndarray, n_mac_bytes: int) -> tuple[bytes, bool]:
        """Receive an IQ signal and process ARQ feedback.

        :returns: (recovered data, whether CRC passed).
        """
        rx = iq_to_mac(iq, self.cfg, n_mac_bytes)
        self._rx_count += 1

        self.qos.on_tx_feedback(rx.crc_ok)

        if not rx.crc_ok:
            return b"", False

        try:
            recovered = AsyncDataFrame.unpack(rx.mac_payload)
            return recovered.data, True
        except (ValueError, struct.error, IndexError):
            return b"", False

    def process_feedback(self, crc_ok: bool) -> TxDecision:
        """Process external feedback (CRC result reported by the peer)."""
        return self.qos.on_tx_feedback(crc_ok)

    @property
    def pending_retransmit(self) -> bool:
        """Whether there is data currently pending retransmission."""
        return self.qos.arq.pending_ack

    @property
    def recommended_mcs(self) -> int:
        """Recommended MCS based on link quality."""
        return self.qos.quality.apply_suggestion()

    @property
    def stats(self) -> dict[str, int | float]:
        """Link statistics."""
        return {
            "tx_count": self._tx_count,
            "rx_count": self._rx_count,
            "retx_count": self._retx_count,
            "queue_size": self.qos.tx_queue.size,
            "fer": self.qos.quality.fer,
            "current_mcs": self.qos.quality.current_mcs,
        }
