"""Pilot symbol insertion and extraction -- TXS-10002-2025 standard Section 6.2.1.2."""


__all__ = [
    "EVEN_ROTATION_DEG",
    "PILOT_PHASE_DEG",
    "insert_pilots",
    "pilot_symbol",
    "remove_pilots",
]


import numpy as np

# Pilot reference phase for each modulation scheme (unit: degrees)
# Standard definition: BPSK pilot 90°, QPSK pilot 45°, 8PSK pilot 22.5°
PILOT_PHASE_DEG = {
    "BPSK": 90.0,
    "QPSK": 45.0,
    "8PSK": 22.5,
}

# Phase rotation for even-positioned symbols in each modulation scheme (clockwise, unit: degrees)
EVEN_ROTATION_DEG = {
    "BPSK": -90.0,
    "QPSK": -45.0,
    "8PSK": -22.5,
}


def pilot_symbol(mod_type: str, symbol_index: int) -> complex:
    """Generate a single pilot symbol with appropriate phase rotation.

    :param mod_type: Modulation scheme, taking "BPSK", "QPSK", or "8PSK".
    :param symbol_index: 0-based symbol index within the frame (determines odd/even position).
                 The standard specifies that the first symbol is in an odd position.

    :returns: Complex pilot symbol.
    """
    phase_deg = PILOT_PHASE_DEG[mod_type]
    # "The first symbol of a radio frame is considered to be in an odd position" → index 0 is odd, index 1 is even, ...
    is_even = (symbol_index % 2) == 1
    if is_even:
        phase_deg += EVEN_ROTATION_DEG[mod_type]
    return np.exp(1j * np.deg2rad(phase_deg))


def insert_pilots(
    data_symbols: np.ndarray,
    pilot_interval: int,
    mod_type: str,
    start_symbol_index: int = 0,
    omit_last_pilot: bool = True,
) -> tuple[np.ndarray, int]:
    """Insert pilot symbols into a data symbol stream.

    A pilot symbol is inserted after every `pilot_interval` data symbols.
    Per the standard, the last pilot in a frame should be omitted.

    :param data_symbols: Array of complex data symbols.
    :param pilot_interval: Value of N in the standard (4, 8, or 16).
    :param mod_type: Modulation scheme used for pilot phase.
    :param start_symbol_index: Absolute symbol index of the first data symbol in the frame.
    :param omit_last_pilot: Whether to omit the last pilot symbol.

    :returns: (output_symbols, total_symbol_count) — symbol array with pilots inserted and total symbol count.
    """
    if pilot_interval <= 0:
        return data_symbols.copy(), len(data_symbols)

    result = []
    sym_idx = start_symbol_index
    n_data = len(data_symbols)
    data_pos = 0
    pilot_positions = []

    while data_pos < n_data:
        # Take up to pilot_interval data symbols
        chunk_end = min(data_pos + pilot_interval, n_data)
        chunk = data_symbols[data_pos:chunk_end]
        result.append(chunk)
        sym_idx += len(chunk)
        data_pos = chunk_end

        # Insert a pilot after the current block if it is full
        if len(chunk) == pilot_interval and data_pos <= n_data:
            pilot_positions.append(len(result))
            p = pilot_symbol(mod_type, sym_idx)
            result.append(np.array([p]))
            sym_idx += 1

    output = np.concatenate(result) if result else np.array([], dtype=complex)

    # Omit the last pilot if requested
    if omit_last_pilot and pilot_positions and len(output) > 0:
        # Check whether the last element is a pilot
        # Last pilot position: locate the last inserted pilot
        # Check whether the last symbol of the output is a pilot
        total_data_inserted = n_data
        n_pilots = len(pilot_positions)
        if n_pilots > 0 and total_data_inserted % pilot_interval == 0:
            # Last symbol is a pilot → remove it
            output = output[:-1]

    return output, len(output)


def remove_pilots(
    symbols: np.ndarray,
    pilot_interval: int,
    last_pilot_omitted: bool = True,
) -> np.ndarray:
    """Remove pilot symbols from a received symbol stream.

    :param symbols: Received symbols containing pilots.
    :param pilot_interval: Value of N (4, 8, or 16).
    :param last_pilot_omitted: Whether the last pilot was omitted on the transmitter side.

    :returns: Data symbols with pilots removed.
    """
    if pilot_interval <= 0:
        return symbols.copy()

    stride = pilot_interval + 1  # data + pilot
    result = []
    pos = 0

    while pos < len(symbols):
        remaining = len(symbols) - pos
        if remaining >= stride:
            # Full group: extract data, skip pilot
            result.append(symbols[pos : pos + pilot_interval])
            pos += stride
        else:
            # Trailing incomplete group (no pilot or pilot omitted)
            result.append(symbols[pos:])
            pos = len(symbols)

    return np.concatenate(result) if result else np.array([], dtype=complex)
