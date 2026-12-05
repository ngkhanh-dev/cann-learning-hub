"""Physical layer receive pipeline -- TXS-10002-2025 standard

Performs the inverse operations of the TX chain: IQ signal → frame sync → matched filtering/demodulation →
descrambling → Polar decoding → CRC check, recovering the MAC-layer payload.
"""

from __future__ import annotations

__all__ = [
    "RxResult",
    "decode_head",
    "decode_payload",
    "frame_sync",
    "rx_chain",
]


from dataclasses import dataclass

import numpy as np

from nearlink_sdr.common.code_block_seg import segment_with_crc, segment_without_crc
from nearlink_sdr.common.crc import (
    crc_check,
)
from nearlink_sdr.common.mcs import Modulation
from nearlink_sdr.common.polar import RATE_TABLE, get_polar_decoder
from nearlink_sdr.common.scrambler import scramble_sequence
from nearlink_sdr.phy.control_info import polar_decode_control
from nearlink_sdr.phy.frame import FrameConfig, symbols_to_data_bits
from nearlink_sdr.phy.gfsk import GFSKDemodulator
from nearlink_sdr.phy.psk import rrc_filter
from nearlink_sdr.phy.sync_sequence import (
    sync_signal_1,
    sync_signal_2,
    sync_signal_3,
    sync_signal_4,
)
from nearlink_sdr.phy.tx_pipeline import TxConfig

# Fixed coded length of Head
_HEAD_CODED_LEN = {1: 0, 2: 64, 3: 256, 4: 256}

# Modulation type string mapping
_MOD_STR = {
    Modulation.BPSK: "BPSK",
    Modulation.QPSK: "QPSK",
    Modulation.PSK8: "8PSK",
}


@dataclass
class RxResult:
    """Receive result."""
    data_bits: np.ndarray
    ctrl_bits: np.ndarray
    crc_ok: bool
    head_crc_ok: bool


def decode_payload(scrambled_bits: np.ndarray, cfg: TxConfig,
                   n_info_bits: int) -> tuple[np.ndarray, bool]:
    """Payload decoding: descrambling → [Polar decoding] → CRC check.

    :param scrambled_bits: Scrambled payload bits (txPyLdW).
    :param cfg: TX/RX configuration.
    :param n_info_bits: Number of original information bits (data_bytes * 8, excluding CRC).
    :returns: (data_bits, crc_ok) — original data bits and CRC verification result.
    """
    # Descrambling
    offset = _HEAD_CODED_LEN[cfg.frame_type]
    sc = scramble_sequence(offset + len(scrambled_bits), cfg.whitening_seed)
    coded = np.asarray(scrambled_bits, dtype=np.uint8) ^ sc[offset: offset + len(scrambled_bits)]

    if cfg.is_uncoded:
        data_with_crc = coded.astype(np.int8)
    else:
        # Determine segmentation structure using segmentation functions
        b_len = n_info_bits + cfg.crc_len
        dummy = np.zeros(b_len, dtype=int)
        if cfg.frame_type in (3, 4):
            segments = segment_with_crc(dummy, cfg.rate_str)
        else:
            segments = segment_without_crc(dummy, cfg.rate_str, crc_len=cfg.crc_len)

        # Partition coded bits by N and perform block-by-block Polar decoding
        pos = 0
        info_blocks: list[np.ndarray] = []
        for n_code, info in segments:
            k = len(info)
            block = coded[pos: pos + n_code]
            # Hard bits → LLR: 0 → +1, 1 → -1
            llr = (1.0 - 2.0 * block.astype(np.float64)) * 10.0
            dec = get_polar_decoder(n_code, k)
            info_blocks.append(dec.decode(llr))
            pos += n_code

        # FT3/FT4: handle segmentation structure from segment_with_crc
        if cfg.frame_type in (3, 4):
            K_cb = RATE_TABLE[cfg.rate_str][1024]
            C = len(segments)
            if C == 1:
                # Single code block: leading zero-padding for alignment, take trailing valid bits
                data_with_crc = np.concatenate(info_blocks)[-b_len:]
            else:
                # Multiple code blocks: each block has per-segment CRC24B, strip block by block
                L = 24  # per-segment CRC24B
                recovered: list[np.ndarray] = []
                for i, blk_decoded in enumerate(info_blocks):
                    if i < C - 1:
                        # Non-final block: first K_cb-L bits are original information
                        recovered.append(blk_decoded[:K_cb - L])
                    else:
                        # Final block: sub-segmentation may apply zero-padding alignment
                        K_r = b_len - (C - 1) * (K_cb - L) + L
                        # Remove leading zero-padding, take trailing K_r bits, then strip CRC24B
                        recovered.append(blk_decoded[-K_r:-L])
                data_with_crc = np.concatenate(recovered)
        else:
            data_with_crc = np.concatenate(info_blocks)

    # CRC check
    ok = crc_check(data_with_crc, cfg.crc_poly, cfg.crc_len, seed=cfg.crc_seed)
    data = data_with_crc[: -cfg.crc_len]
    return data, ok


def decode_head(scrambled_bits: np.ndarray, cfg: TxConfig) -> tuple[np.ndarray, bool]:
    """Header decoding: descrambling → [Polar decoding] → return control information bits.

    :param scrambled_bits: Scrambled header bits (txHeadW).
    :param cfg: TX/RX configuration.
    :returns: (ctrl_bits, crc12_ok) — control info + CRC12 bits and CRC12 verification result.
    """
    # Descrambling
    sc = scramble_sequence(len(scrambled_bits), cfg.whitening_seed)
    coded = np.asarray(scrambled_bits, dtype=np.uint8) ^ sc[:len(scrambled_bits)]

    if cfg.frame_type == 1:
        return coded.astype(np.int8), True

    # Polar decoding
    n_coded = _HEAD_CODED_LEN[cfg.frame_type]
    # Group A (FT2): CRC12, Group B (FT3/4): CRC24B
    head_crc_len = 24 if cfg.frame_type >= 3 else 12
    k_info = cfg.ctrl_bits_len + head_crc_len
    decoded = polar_decode_control(coded.astype(np.int_), k_info, n_coded=n_coded)
    return decoded, True


def frame_sync(iq_signal: np.ndarray, cfg: TxConfig) -> int:
    """Frame synchronization: cross-correlation peak search against sync sequence.

    :param iq_signal: Received baseband IQ signal (matched-filtered and downsampled to 1 sps).
    :param cfg: Configuration (requires pid to generate the sync sequence).
    :returns: Start symbol index of the sync sequence, or -1 if not detected.
    """
    if cfg.frame_type == 1:
        # FT1: 32-bit sync sequence
        sync_bits = sync_signal_1(cfg.pid)
        sync_ref = 2.0 * sync_bits.astype(np.float64) - 1.0
        signal = 2.0 * np.real(iq_signal).astype(np.float64) - 1.0
    elif cfg.frame_type == 2:
        # FT2: 64-bit sync sequence → QPSK symbols
        sync_bits = sync_signal_2(cfg.pid)
        from nearlink_sdr.phy.psk import PSKModulator
        mod = PSKModulator(mod_type="QPSK", sps=1)
        sync_ref = mod.map_symbols(sync_bits)
        signal = iq_signal
    elif cfg.frame_type == 3:
        # FT3: 62-bit sync sequence → BPSK symbols
        sync_bits = sync_signal_3(cfg.pid or 0)
        from nearlink_sdr.phy.psk import PSKModulator
        mod = PSKModulator(mod_type="BPSK", sps=1)
        sync_ref = mod.map_symbols(sync_bits)
        signal = iq_signal
    else:
        # FT4: 126-bit sync sequence → BPSK symbols
        sync_bits = sync_signal_4(cfg.pid or 0)
        from nearlink_sdr.phy.psk import PSKModulator
        mod = PSKModulator(mod_type="BPSK", sps=1)
        sync_ref = mod.map_symbols(sync_bits)
        signal = iq_signal

    n_sync = len(sync_ref)
    n_signal = len(signal)
    if n_signal < n_sync:
        return -1

    # Sliding cross-correlation
    corr = np.zeros(n_signal - n_sync + 1)
    for i in range(len(corr)):
        segment = signal[i: i + n_sync]
        corr[i] = np.abs(np.sum(segment * np.conj(sync_ref)))

    # Peak detection
    peak_idx = int(np.argmax(corr))
    peak_val = corr[peak_idx]
    mean_val = np.mean(corr)

    if peak_val < 2.0 * mean_val:
        return -1

    return peak_idx


def rx_chain(
    iq_signal: np.ndarray,
    cfg: TxConfig,
    n_data_bytes: int,
) -> RxResult:
    """Complete receive chain: IQ → frame parsing → decoding → CRC check.

    :param iq_signal: Baseband IQ signal.
    :param cfg: TX/RX parameter configuration (matching transmitter).
    :param n_data_bytes: Data length (bytes), used to determine code block segmentation.
    :returns: RxResult containing recovered data, control info, and check results.
    """
    # Matched filtering + downsampling → symbol level
    if cfg.frame_type == 1:
        demod = GFSKDemodulator(sps=cfg.sps)
        symbols = demod.demodulate(iq_signal)
    else:
        # RRC matched filtering + downsampling, preserving complex symbols (no hard decision)
        h = rrc_filter(0.4, cfg.sps)
        filtered = np.convolve(iq_signal, h, mode="same")
        symbols = filtered[::cfg.sps]

    # Frame structure parsing → extract header bits and data bits
    n_data_bits = n_data_bytes * 8
    if cfg.is_uncoded:
        total_coded_bits = n_data_bits + cfg.crc_len
    else:
        # Compute total number of coded bits
        b_len = n_data_bits + cfg.crc_len
        dummy = np.zeros(b_len, dtype=int)
        if cfg.frame_type in (3, 4):
            segments = segment_with_crc(dummy, cfg.rate_str)
        else:
            segments = segment_without_crc(dummy, cfg.rate_str, crc_len=cfg.crc_len)
        total_coded_bits = sum(n for n, _ in segments)

    frame_cfg = FrameConfig(
        frame_type=cfg.frame_type,
        symbol_rate_mhz=cfg.symbol_rate_mhz,
        pilot_interval=cfg.pilot_interval,
        crc_len=cfg.crc_len,
        sync_m_index=cfg.pid,
        mod_type=cfg.mod_str,
    )

    head_coded = _HEAD_CODED_LEN[cfg.frame_type]
    n_ctrl_coded = head_coded if head_coded > 0 else cfg.ctrl_bits_len + 12
    ctrl_bits_demod, data_bits_demod = symbols_to_data_bits(
        symbols, frame_cfg,
        n_ctrl_coded_bits=n_ctrl_coded,
        n_data_bits=total_coded_bits,
    )

    # Header decoding
    ctrl_decoded, head_ok = decode_head(ctrl_bits_demod, cfg)

    # Payload decoding
    data_decoded, crc_ok = decode_payload(data_bits_demod, cfg, n_data_bits)

    return RxResult(
        data_bits=data_decoded,
        ctrl_bits=ctrl_decoded,
        crc_ok=crc_ok,
        head_crc_ok=head_ok,
    )
