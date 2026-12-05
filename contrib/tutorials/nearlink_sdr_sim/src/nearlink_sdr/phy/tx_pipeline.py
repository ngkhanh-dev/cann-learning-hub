"""Physical layer transmit pipeline -- TXS-10002-2025 standard 6.10

Processes the MAC-layer payload through CRC → code block segmentation → Polar encoding → scrambling →
frame assembly → modulation, outputting a baseband IQ signal ready for transmission.
"""

from __future__ import annotations

__all__ = [
    "TxConfig",
    "encode_head",
    "encode_payload",
    "tx_chain",
]


from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from nearlink_sdr.common.code_block_seg import segment_with_crc, segment_without_crc
from nearlink_sdr.common.crc import (
    CRC24A_POLY,
    CRC32_POLY,
    crc_attach,
)
from nearlink_sdr.common.mcs import Modulation, get_mcs
from nearlink_sdr.common.polar import PolarEncoder
from nearlink_sdr.common.scrambler import scramble_sequence
from nearlink_sdr.phy.control_info import polar_encode_control
from nearlink_sdr.phy.frame import FrameConfig, assemble_frame_bits, frame_to_symbols
from nearlink_sdr.phy.gfsk import GFSKModulator
from nearlink_sdr.phy.psk import PSKModulator

# Fixed coded length of Head
_HEAD_CODED_LEN = {1: 0, 2: 64, 3: 256, 4: 256}


def _head_len(frame_type: int) -> int:
    """Return the coded length of the header."""
    return _HEAD_CODED_LEN[frame_type]

# Modulation type string mapping
_MOD_STR = {
    Modulation.BPSK: "BPSK",
    Modulation.QPSK: "QPSK",
    Modulation.PSK8: "8PSK",
}


@dataclass
class TxConfig:
    """Transmit parameter configuration.

    :ivar frame_type: Frame type (1-4)
    :ivar mcs_index: Modulation and coding scheme index (0-12)
    :ivar pid: 24-bit PID, used to generate the sync word
    :ivar whitening_seed: 7-bit scrambling seed
    :ivar crc_seed: Initial CRC value
    :ivar crc_len: CRC bit length (24 or 32)
    :ivar ctrl_bits_len: Number of effective control info bits (excluding CRC12)
    :ivar pilot_interval: Pilot interval (4/8/16), 0 means no pilots
    :ivar sps: Samples per symbol (for pulse shaping)
    :ivar symbol_rate_mhz: Symbol rate (MHz)
    """
    frame_type: int = 2
    mcs_index: int = 7
    pid: int = 0
    whitening_seed: int = 0
    crc_seed: int = 0
    crc_len: int = 24
    ctrl_bits_len: int = 28
    pilot_interval: int = 8
    sps: int = 4
    symbol_rate_mhz: float = 1.0
    _mcs: object = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        self._mcs = get_mcs(self.mcs_index)

    @property
    def code_rate(self) -> Fraction:
        return self._mcs.code_rate

    @property
    def rate_str(self) -> str:
        return f"{self._mcs.code_rate.numerator}/{self._mcs.code_rate.denominator}"

    @property
    def modulation(self) -> Modulation:
        return self._mcs.modulation

    @property
    def mod_str(self) -> str:
        return _MOD_STR[self._mcs.modulation]

    @property
    def is_uncoded(self) -> bool:
        return self._mcs.code_rate == Fraction(1, 1)

    @property
    def crc_poly(self) -> int:
        return CRC32_POLY if self.crc_len == 32 else CRC24A_POLY


def encode_payload(data_bits: np.ndarray, cfg: TxConfig) -> np.ndarray:
    """Payload encoding: CRC → [segmentation → Polar] → scrambling.

    :param data_bits: Original payload bits (excluding CRC).
    :param cfg: Transmit configuration.
    :returns: Scrambled payload bits (txPyLdW).
    """
    # CRC
    with_crc = crc_attach(
        np.asarray(data_bits, dtype=int),
        cfg.crc_poly, cfg.crc_len, seed=cfg.crc_seed,
    )

    if cfg.is_uncoded:
        # rate 1/1: bypass Polar encoding
        coded = with_crc
    else:
        # Code block segmentation + Polar encoding
        if cfg.frame_type in (3, 4):
            segments = segment_with_crc(with_crc, cfg.rate_str)
        else:
            segments = segment_without_crc(with_crc, cfg.rate_str, crc_len=cfg.crc_len)
        coded_blocks: list[np.ndarray] = []
        for n_code, info in segments:
            enc = PolarEncoder(n_code, len(info))
            coded_blocks.append(enc.encode(np.asarray(info, dtype=np.int8)))
        coded = np.concatenate(coded_blocks)

    # Scrambling (offset = head coded len)
    offset = _head_len(cfg.frame_type)
    sc = scramble_sequence(offset + len(coded), cfg.whitening_seed)
    return np.asarray(coded, dtype=np.uint8) ^ sc[offset: offset + len(coded)]


def encode_head(ctrl_info_bits: np.ndarray, cfg: TxConfig) -> np.ndarray:
    """Control info header encoding: [Polar(64, K)] → scrambling.

    :param ctrl_info_bits: Control info + CRC12 bits (already packed).
    :param cfg: Transmit configuration.
    :returns: Scrambled header bits (txHeadW).
    """
    if cfg.frame_type == 1:
        # FT1: bypass Polar encoding
        coded = np.asarray(ctrl_info_bits, dtype=np.uint8)
    else:
        # FT2: Polar(64, K), FT3/4: Polar(256, K)
        coded = polar_encode_control(
            np.asarray(ctrl_info_bits, dtype=np.int8),
            n_coded=_head_len(cfg.frame_type),
        )

    # Scrambling (offset=0, head is at the start of the scrambling sequence)
    sc = scramble_sequence(len(coded), cfg.whitening_seed)
    return np.asarray(coded, dtype=np.uint8) ^ sc[:len(coded)]


def tx_chain(
    ctrl_info_bits: np.ndarray,
    data_bits: np.ndarray,
    cfg: TxConfig,
) -> np.ndarray:
    """Complete transmit chain: header encoding + payload encoding → frame assembly → modulation.

    :param ctrl_info_bits: Control info + CRC12 bits.
    :param data_bits: Original data bits (excluding CRC).
    :param cfg: Transmit configuration.
    :returns: Baseband IQ signal (complex128), length = frame_symbols × sps.
    """
    # Encoding
    head_w = encode_head(ctrl_info_bits, cfg)
    payload_w = encode_payload(data_bits, cfg)

    # Frame assembly
    frame_cfg = FrameConfig(
        frame_type=cfg.frame_type,
        symbol_rate_mhz=cfg.symbol_rate_mhz,
        pilot_interval=cfg.pilot_interval,
        crc_len=cfg.crc_len,
        sync_m_index=cfg.pid,
        mod_type=cfg.mod_str,
    )
    fields = assemble_frame_bits(head_w, payload_w, frame_cfg)
    symbols = frame_to_symbols(fields, frame_cfg)

    # Modulation → IQ
    if cfg.frame_type == 1:
        mod = GFSKModulator(sps=cfg.sps)
        return mod.modulate(symbols)
    else:
        mod = PSKModulator(mod_type=cfg.mod_str, sps=cfg.sps)
        return _pulse_shape_symbols(symbols, mod)


def _pulse_shape_symbols(symbols: np.ndarray, mod: PSKModulator) -> np.ndarray:
    """Upsample and apply RRC pulse shaping to a complex symbol sequence containing pilots."""
    sps = mod.sps
    n = len(symbols)
    # Upsampling
    upsampled = np.zeros(n * sps, dtype=complex)
    upsampled[::sps] = symbols
    # RRC shaping filter
    return np.convolve(upsampled, mod._rrc, mode="same")
