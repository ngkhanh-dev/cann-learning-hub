"""USRP loopback simulation engine.

Uses MockUSRP loopback mode to connect the complete SLE transmit/receive
pipeline through a virtual USRP device, verifying end-to-end functional correctness.

Supported simulation scenarios:
- Single-frame IQ loopback (AWGN channel)
- PHY full-link loopback (CRC → Polar → Modulation → Channel → Demodulation → Decoding → CRC)
- MAC data frame loopback (AsyncDataFrame packing → PHY → loopback → PHY → unpacking)
- MAC signaling loopback (signaling encoding → PHY → loopback → PHY → signaling decoding)
- Frequency-hopping transmit sequence
- SleNode dual-node end-to-end
"""

from __future__ import annotations

__all__ = [
    "LoopbackResult",
    "USRPLoopbackSim",
    "USRPSimResult",
]


import logging
from dataclasses import dataclass, field

import numpy as np

from nearlink_sdr.phy.channel import ChannelConfig, ChannelModel
from nearlink_sdr.phy.mac_interface import MacRxResult, iq_to_mac, mac_to_iq
from nearlink_sdr.phy.rx_pipeline import rx_chain
from nearlink_sdr.phy.tx_pipeline import TxConfig, tx_chain
from nearlink_sdr.phy.usrp import (
    LoopbackBuffer,
    SLETransceiver,
    USRPConfig,
    USRPDevice,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Simulation results
# ---------------------------------------------------------------------------

@dataclass
class LoopbackResult:
    """Single-frame loopback simulation result."""
    tx_samples: int
    rx_samples: int
    crc_ok: bool
    head_crc_ok: bool
    ber: float = 0.0
    snr_db: float = 0.0


@dataclass
class USRPSimResult:
    """Aggregated multi-frame simulation result."""
    total_frames: int = 0
    success_frames: int = 0
    failed_frames: int = 0
    avg_ber: float = 0.0
    frame_results: list[LoopbackResult] = field(default_factory=list)

    @property
    def fer(self) -> float:
        """Frame error rate."""
        if self.total_frames == 0:
            return 0.0
        return self.failed_frames / self.total_frames


# ---------------------------------------------------------------------------
# USRP loopback simulator
# ---------------------------------------------------------------------------

class USRPLoopbackSim:
    """USRP loopback simulator.

    In MockUSRP loopback mode, the IQ signal transmitted by TX passes through
    an optional channel model and is fed directly into RX, enabling full
    hardware-in-the-loop style simulation.
    """

    def __init__(
        self,
        snr_db: float = 30.0,
        channel_type: str = "awgn",
        sample_rate_hz: float = 1e6,
        seed: int = 42,
    ):
        ch_cfg = ChannelConfig(
            snr_db=snr_db,
            channel_type=channel_type,
            seed=seed,
        )
        self._channel = ChannelModel(config=ch_cfg)
        self._loopback = LoopbackBuffer(
            channel_model=self._channel,
            seed=seed,
        )
        self._usrp_cfg = USRPConfig(sample_rate_hz=sample_rate_hz)
        self._device = USRPDevice(
            config=self._usrp_cfg,
            use_mock=True,
            loopback=self._loopback,
        )
        self._xcvr = SLETransceiver(self._device)
        self._xcvr.open()

    def close(self):
        self._xcvr.close()
        self._loopback.clear()

    # ── IQ-level loopback ──

    def loopback_iq(self, iq_samples: np.ndarray) -> np.ndarray:
        """Loop back IQ samples through MockUSRP TX → loopback → RX."""
        self._loopback.clear()
        n_sent = self._xcvr.transmit_iq(iq_samples)
        rx_samples = self._xcvr.receive_iq(n_sent)
        return rx_samples

    # ── PHY full-link loopback ──

    def loopback_phy(
        self,
        data_bits: np.ndarray,
        cfg: TxConfig,
        ctrl_bits: np.ndarray | None = None,
    ) -> LoopbackResult:
        """PHY full-link loopback: encoding → modulation → USRP TX → channel → USRP RX → demodulation → decoding.

        :param data_bits: Information bits.
        :param cfg: Transmit configuration.
        :param ctrl_bits: Control information bits; all zeros if None.

        :returns: LoopbackResult containing CRC verification status and BER.
        """
        if ctrl_bits is None:
            ctrl_bits = np.zeros(cfg.ctrl_bits_len, dtype=np.int8)

        iq = tx_chain(ctrl_bits, data_bits, cfg)
        self._loopback.clear()

        n_sent = self._xcvr.transmit_iq(iq)
        rx_iq = self._xcvr.receive_iq(n_sent)

        n_data_bytes = (len(data_bits) + 7) // 8
        result = rx_chain(rx_iq, cfg, n_data_bytes)

        n_cmp = min(len(data_bits), len(result.data_bits))
        errors = int(np.sum(data_bits[:n_cmp] != result.data_bits[:n_cmp]))
        ber = errors / max(n_cmp, 1)

        return LoopbackResult(
            tx_samples=n_sent,
            rx_samples=len(rx_iq),
            crc_ok=result.crc_ok,
            head_crc_ok=result.head_crc_ok,
            ber=ber,
            snr_db=self._channel.cfg.snr_db,
        )

    # ── MAC data frame loopback ──

    def loopback_mac_data(
        self,
        mac_payload: bytes,
        cfg: TxConfig | None = None,
    ) -> tuple[MacRxResult, LoopbackResult]:
        """MAC data frame loopback: bytes → mac_to_iq → USRP → iq_to_mac.

        :param mac_payload: MAC layer payload bytes.
        :param cfg: Transmit configuration; defaults to FT2 MCS7 if None.

        :returns: (MacRxResult, LoopbackResult)
        """
        if cfg is None:
            cfg = TxConfig(frame_type=2, mcs_index=7)

        iq = mac_to_iq(mac_payload, cfg)
        self._loopback.clear()

        n_sent = self._xcvr.transmit_iq(iq)
        rx_iq = self._xcvr.receive_iq(n_sent)

        n_mac_bytes = len(mac_payload)
        mac_rx = iq_to_mac(rx_iq, cfg, n_mac_bytes)

        ber = 0.0
        if mac_rx.crc_ok:
            tx_bits = np.frombuffer(mac_payload, dtype=np.uint8)
            rx_bits = np.frombuffer(mac_rx.mac_payload, dtype=np.uint8)
            n_cmp = min(len(tx_bits), len(rx_bits))
            byte_errors = int(np.sum(tx_bits[:n_cmp] != rx_bits[:n_cmp]))
            ber = byte_errors / max(n_cmp, 1)

        lr = LoopbackResult(
            tx_samples=n_sent,
            rx_samples=len(rx_iq),
            crc_ok=mac_rx.crc_ok,
            head_crc_ok=mac_rx.head_crc_ok,
            ber=ber,
            snr_db=self._channel.cfg.snr_db,
        )
        return mac_rx, lr

    # ── Frequency-hopping loopback ──

    def loopback_hopping(
        self,
        iq_samples: np.ndarray,
        hop_sequence: list[int],
    ) -> list[tuple[int, np.ndarray]]:
        """Frequency-hopping transmit + receive loopback.

        Transmits iq_samples on each hopping channel and receives on the same channel.

        :returns: [(channel_num, rx_samples), ...]
        """
        results = []
        for ch in hop_sequence:
            self._loopback.clear()
            self._xcvr.hop_and_transmit(ch, iq_samples)
            rx = self._xcvr.hop_and_receive(ch, len(iq_samples))
            results.append((ch, rx))
        return results

    # ── Multi-frame batch simulation ──

    def run_batch(
        self,
        payloads: list[bytes],
        cfg: TxConfig | None = None,
    ) -> USRPSimResult:
        """Batch MAC frame loopback simulation.

        :param payloads: List of MAC payloads.
        :param cfg: Transmit configuration.

        :returns: USRPSimResult summary.
        """
        summary = USRPSimResult()
        for payload in payloads:
            _, lr = self.loopback_mac_data(payload, cfg)
            summary.total_frames += 1
            if lr.crc_ok:
                summary.success_frames += 1
            else:
                summary.failed_frames += 1
            summary.frame_results.append(lr)

        if summary.frame_results:
            summary.avg_ber = float(np.mean(
                [r.ber for r in summary.frame_results]
            ))
        return summary

    @property
    def device(self) -> USRPDevice:
        return self._device

    @property
    def transceiver(self) -> SLETransceiver:
        return self._xcvr
