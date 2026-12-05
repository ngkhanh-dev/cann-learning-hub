"""Frame structure assembly and parsing -- TXS-10002-2025 Standard §6.3.2-6.3.5.

Supports frame types 1-4, including preamble, sync sequence, control
information, data payload, and pilot insertion.
"""


__all__ = [
    "FrameConfig",
    "FrameFields",
    "assemble_frame_bits",
    "frame_to_symbols",
    "symbols_to_data_bits",
]


from dataclasses import dataclass, field

import numpy as np

from nearlink_sdr.phy.pilot import insert_pilots, remove_pilots
from nearlink_sdr.phy.preamble import generate_preamble
from nearlink_sdr.phy.sync_sequence import (
    sync_signal_1,
    sync_signal_2,
    sync_signal_3,
    sync_signal_4,
)


@dataclass
class FrameConfig:
    """Radio frame configuration parameters."""
    frame_type: int  # 1, 2, 3, or 4
    symbol_rate_mhz: float = 1.0
    pilot_interval: int = 0  # 0=no pilot, 4/8/16
    crc_len: int = 24  # 24 or 32
    mod_type: str = ""  # auto-determined if empty
    sync_m_index: int | None = None  # m-sequence index for sync signal

    def __post_init__(self):
        if self.frame_type not in (1, 2, 3, 4):
            raise ValueError(f"frame_type must be 1-4, got {self.frame_type}")
        if not self.mod_type:
            self.mod_type = _default_mod_type(self.frame_type)


def _default_mod_type(frame_type: int) -> str:
    """Default modulation scheme for each frame type."""
    return {1: "GFSK", 2: "QPSK", 3: "QPSK", 4: "BPSK"}[frame_type]


# ── Per-frame-type parameters ──

# Sync signal configuration per frame type
_SYNC_CONFIG = {
    1: {"func": sync_signal_1, "bits": 32, "sync_mod": "GFSK"},
    2: {"func": sync_signal_2, "bits": 64, "sync_mod": "QPSK"},
    3: {"func": sync_signal_3, "bits": 62, "sync_mod": "BPSK"},
    4: {"func": sync_signal_4, "bits": 126, "sync_mod": "BPSK"},
}

# Control information coding configuration per frame type
_CTRL_CONFIG = {
    1: {"coded_bits": None, "ctrl_mod": "GFSK", "pilot_interval": 0},
    2: {"coded_bits": 64, "ctrl_mod": "QPSK", "pilot_interval": 16},
    3: {"coded_bits": 256, "ctrl_mod": "QPSK", "pilot_interval": 4},
    4: {"coded_bits": 256, "ctrl_mod": "BPSK", "pilot_interval": 4},
}


@dataclass
class FrameFields:
    """Bit/symbol arrays for each field of an assembled frame."""
    preamble_bits: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int8))
    sync_bits: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int8))
    ctrl_bits: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int8))
    data_bits: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int8))
    frame_type: int = 1


def assemble_frame_bits(
    ctrl_info_bits: np.ndarray,
    data_payload_bits: np.ndarray,
    config: FrameConfig,
) -> FrameFields:
    """Assemble the complete frame structure at the bit level.

    Generates the bit-level frame structure prior to modulation.

    :param ctrl_info_bits: Physical-layer control information bits.
    :param data_payload_bits: Data + integrity protection + CRC bits.
    :param config: Frame configuration parameters.

    :returns: FrameFields object containing all frame fields.
    """
    fields = FrameFields(frame_type=config.frame_type)

    # Preamble
    fields.preamble_bits = generate_preamble(config.frame_type, config.symbol_rate_mhz)

    # Sync sequence
    sync_cfg = _SYNC_CONFIG[config.frame_type]
    if config.frame_type in (1, 2):
        fields.sync_bits = sync_cfg["func"](config.sync_m_index)
    else:
        # sync_signal_3/4 take m_seq_index, default 0
        idx = config.sync_m_index if config.sync_m_index is not None else 0
        fields.sync_bits = sync_cfg["func"](idx)

    # Control info
    fields.ctrl_bits = ctrl_info_bits

    # Data payload
    fields.data_bits = data_payload_bits

    return fields


def frame_to_symbols(
    fields: FrameFields,
    config: FrameConfig,
) -> np.ndarray:
    """Convert frame fields into a modulated symbol stream with pilot insertion.

    Frame type 1 (GFSK) returns a concatenated bit sequence (not complex symbols).
    Frame types 2-4 (PSK) return a complex symbol stream with pilots inserted.

    :param fields: Assembled frame fields.
    :param config: Frame configuration parameters.

    :returns: Type 1: bit array (fed into GFSK modulator).
        Types 2-4: baseband complex symbol array.
    """
    if config.frame_type == 1:
        # Frame type 1: plain bit concatenation, no pilots, no channel coding
        return np.concatenate([
            fields.preamble_bits,
            fields.sync_bits,
            fields.ctrl_bits,
            fields.data_bits,
        ]).astype(np.int8)

    # PSK frame types (2, 3, 4)
    segments = []
    symbol_count = 0

    # Preamble symbols (alternating phase [π/4, 0])
    preamble_phases = np.where(
        fields.preamble_bits == 0,
        np.pi / 4,
        0.0,
    )
    preamble_syms = np.exp(1j * preamble_phases)
    segments.append(preamble_syms)
    symbol_count += len(preamble_syms)

    # Sync symbols
    sync_mod = _SYNC_CONFIG[config.frame_type]["sync_mod"]
    sync_syms = _modulate_bits(fields.sync_bits, sync_mod)
    segments.append(sync_syms)
    symbol_count += len(sync_syms)

    # Control symbols with pilot insertion
    ctrl_cfg = _CTRL_CONFIG[config.frame_type]
    ctrl_syms = _modulate_bits(fields.ctrl_bits, ctrl_cfg["ctrl_mod"])
    if ctrl_cfg["pilot_interval"] > 0:
        # Omit the trailing pilot depending on whether data symbols exist
        has_data = len(fields.data_bits) > 0
        data_has_pilot = config.pilot_interval > 0
        omit_ctrl_last = not has_data or not data_has_pilot
        ctrl_with_pilot, _ = insert_pilots(
            ctrl_syms,
            ctrl_cfg["pilot_interval"],
            ctrl_cfg["ctrl_mod"],
            start_symbol_index=symbol_count,
            omit_last_pilot=omit_ctrl_last,
        )
        segments.append(ctrl_with_pilot)
        symbol_count += len(ctrl_with_pilot)
    else:
        segments.append(ctrl_syms)
        symbol_count += len(ctrl_syms)

    # Data symbols with pilot insertion
    if len(fields.data_bits) > 0:
        data_syms = _modulate_bits(fields.data_bits, config.mod_type)
        if config.pilot_interval > 0:
            data_with_pilot, _ = insert_pilots(
                data_syms,
                config.pilot_interval,
                config.mod_type,
                start_symbol_index=symbol_count,
                omit_last_pilot=True,
            )
            segments.append(data_with_pilot)
        else:
            segments.append(data_syms)

    return np.concatenate(segments)


def symbols_to_data_bits(
    symbols: np.ndarray,
    config: FrameConfig,
    n_ctrl_coded_bits: int = 0,
    n_data_bits: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse and recover control and data bits from a received symbol stream.

    Simplified parser assuming frame parameters are known.

    :param symbols: Received complex symbol stream.
    :param config: Frame configuration parameters.
    :param n_ctrl_coded_bits: Number of coded control bits.
    :param n_data_bits: Number of data bits (before modulation).

    :returns: (ctrl_bits, data_bits) — demodulated bit arrays.
    """
    if config.frame_type == 1:
        # Frame type 1: bit-level parsing
        n_preamble = len(generate_preamble(1, config.symbol_rate_mhz))
        n_sync = 32
        offset = n_preamble + n_sync
        ctrl_bits = symbols[offset : offset + n_ctrl_coded_bits].real.astype(np.int8)
        data_start = offset + n_ctrl_coded_bits
        data_bits = symbols[data_start : data_start + n_data_bits].real.astype(np.int8)
        return ctrl_bits, data_bits

    # PSK frame types
    pos = 0

    # Skip preamble
    n_preamble = len(generate_preamble(config.frame_type, config.symbol_rate_mhz))
    pos += n_preamble

    # Skip sync sequence
    sync_bits_len = _SYNC_CONFIG[config.frame_type]["bits"]
    sync_mod = _SYNC_CONFIG[config.frame_type]["sync_mod"]
    n_sync_syms = _bits_to_symbols_count(sync_bits_len, sync_mod)
    pos += n_sync_syms

    # Control symbols
    ctrl_cfg = _CTRL_CONFIG[config.frame_type]
    n_ctrl_syms = _bits_to_symbols_count(
        ctrl_cfg["coded_bits"] or n_ctrl_coded_bits,
        ctrl_cfg["ctrl_mod"],
    )
    n_ctrl_with_pilots = n_ctrl_syms
    if ctrl_cfg["pilot_interval"] > 0:
        n_pilots = n_ctrl_syms // ctrl_cfg["pilot_interval"]
        n_ctrl_with_pilots = n_ctrl_syms + n_pilots

    ctrl_raw = symbols[pos : pos + n_ctrl_with_pilots]
    if ctrl_cfg["pilot_interval"] > 0:
        ctrl_syms = remove_pilots(ctrl_raw, ctrl_cfg["pilot_interval"])
    else:
        ctrl_syms = ctrl_raw
    ctrl_bits = _demodulate_symbols(ctrl_syms, ctrl_cfg["ctrl_mod"])
    pos += n_ctrl_with_pilots

    # Data symbols
    remaining = symbols[pos:]
    if config.pilot_interval > 0 and len(remaining) > 0:
        data_syms = remove_pilots(remaining, config.pilot_interval)
    else:
        data_syms = remaining
    data_bits = _demodulate_symbols(data_syms, config.mod_type)

    if n_data_bits > 0:
        data_bits = data_bits[:n_data_bits]

    return ctrl_bits, data_bits


# ── Internal modulation helpers ──


def _modulate_bits(bits: np.ndarray, mod_type: str) -> np.ndarray:
    """Simple bit-to-symbol mapping (without pulse shaping)."""
    if mod_type == "BPSK":
        phases = np.where(bits == 0, np.pi / 2, -np.pi / 2)
        symbols = np.exp(1j * phases)
        # Apply an additional -90 deg rotation (exp(-j*pi/2) = -j) to odd-indexed symbols
        symbols[1::2] *= -1j
        return symbols
    elif mod_type == "QPSK":
        b0 = bits[0::2].astype(np.intp)
        b1 = bits[1::2].astype(np.intp)
        idx = b0 * 2 + b1
        phase_deg = np.array([45.0, 135.0, -45.0, -135.0])
        symbols = np.exp(1j * np.deg2rad(phase_deg[idx]))
        symbols[1::2] *= np.exp(-1j * np.deg2rad(45.0))
        return symbols
    elif mod_type == "GFSK":
        return bits.astype(np.int8)
    elif mod_type == "8PSK":
        from nearlink_sdr.phy.psk import _8PSK_MAP, _8PSK_ROTATION

        remainder = len(bits) % 3
        if remainder:
            bits = np.concatenate([bits, np.zeros(3 - remainder, dtype=bits.dtype)])
        b0 = bits[0::3].astype(int)
        b1 = bits[1::3].astype(int)
        b2 = bits[2::3].astype(int)
        idx = (b0 << 2) | (b1 << 1) | b2
        map_arr = np.array([_8PSK_MAP[k] for k in range(8)])
        symbols = map_arr[idx].copy()
        symbols[1::2] *= _8PSK_ROTATION
        return symbols
    else:
        raise ValueError(f"Unsupported mod_type: {mod_type}")


def _demodulate_symbols(symbols: np.ndarray, mod_type: str) -> np.ndarray:
    """Simple symbol-to-bit hard decision (without matched filter)."""
    if mod_type == "BPSK":
        syms = symbols.copy()
        syms[1::2] *= 1j  # undo -j rotation
        return np.where(syms.imag > 0, 0, 1).astype(np.int8)
    elif mod_type == "QPSK":
        syms = symbols.copy()
        syms[1::2] *= np.exp(1j * np.deg2rad(45.0))
        phase = np.rad2deg(np.angle(syms)) % 360
        bits = np.zeros(len(syms) * 2, dtype=np.int8)
        bits[0::2] = np.where(phase >= 180, 1, 0)
        bits[1::2] = np.where((phase >= 90) & (phase < 270), 1, 0)
        return bits
    elif mod_type == "GFSK":
        return symbols.astype(np.int8)
    elif mod_type == "8PSK":
        from nearlink_sdr.phy.psk import _8PSK_MAP, _8PSK_ROTATION

        syms = symbols.copy()
        syms[1::2] *= np.conj(_8PSK_ROTATION)
        phases = np.angle(syms)
        map_phases = np.array([np.angle(_8PSK_MAP[k]) for k in range(8)])
        diffs = np.abs(
            np.exp(1j * phases[:, None]) - np.exp(1j * map_phases[None, :])
        )
        idx = np.argmin(diffs, axis=1)
        bits = np.zeros(len(syms) * 3, dtype=np.int8)
        bits[0::3] = (idx >> 2) & 1
        bits[1::3] = (idx >> 1) & 1
        bits[2::3] = idx & 1
        return bits
    else:
        raise ValueError(f"Unsupported mod_type: {mod_type}")


def _bits_to_symbols_count(n_bits: int, mod_type: str) -> int:
    """Compute the number of symbols corresponding to a given bit count."""
    if mod_type == "QPSK":
        return n_bits // 2
    elif mod_type == "8PSK":
        return n_bits // 3
    return n_bits
