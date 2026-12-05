"""TXS-10002-2025 §6.10.3 Frequency hopping sequences and frequency management.

Implements the standard-defined frequency hopping mechanisms, including:
- RF/physical channel mapping and frequency table management (§8.1.2)
- Pseudorandom number generator (§6.10.3.2)
- Data link frequency hopping (§6.10.3.3)
- System management frame link frequency hopping (§6.10.3.4)
- Measurement link frequency hopping (§6.10.3.5)
"""

from __future__ import annotations

__all__ = [
    "BAND_2400",
    "BAND_5100",
    "BAND_5800",
    "MEAS_HOP_ASCENDING",
    "MEAS_HOP_DESCENDING",
    "MEAS_HOP_RANDOM",
    "FreqTable",
    "MeasLinkHopper",
    "channel_to_freq",
    "data_link_hop",
    "derive_hop_param2",
    "freq_to_channel",
    "generate_hopping_sequence",
    "hopping_prng",
    "mgmt_frame_hop",
]


from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# 8.1.2 RF channel center frequencies and RF channel numbers
# ---------------------------------------------------------------------------

# 2.4 GHz band: Fc = 2402 + N MHz, N = 0..78, NOffset = 0
# Broadcast channels: physical channels 76, 77, 78 (RF channels 0, 22, 78; 2402, 2424, 2480 MHz)
# Data channels: physical channels 0..75 (76 channels)

BAND_2400 = "2400"
BAND_5100 = "5100"
BAND_5800 = "5800"

_BAND_PARAMS: dict[str, dict] = {
    BAND_2400: {
        "f_band_low": 2402,
        "n_offset": 0,
        "n_min": 0,
        "n_max": 78,
        "broadcast_phys": [76, 77, 78],
        "data_mod": 76,          # Modulo value for initial frequency mapping
        "data_offset": 0,        # Mapping offset
    },
    BAND_5100: {
        "f_band_low": 5152,
        "n_offset": 79,
        "n_min": 79,
        "n_max": 275,
        "broadcast_phys": [273, 274, 275],
        "data_mod": 194,
        "data_offset": 79,
    },
    BAND_5800: {
        "f_band_low": 5727,
        "n_offset": 276,
        "n_min": 276,
        "n_max": 397,
        "broadcast_phys": [],
        "data_mod": 119,
        "data_offset": 276,
    },
}

# Available physical channels for 2.4 GHz 2 MHz bandwidth (even non-broadcast RF channels, Table 45)
_2M_PHYS_2400 = [
    1, 3, 5, 7, 9, 11, 13, 15, 17, 19,
    22, 24, 26, 28, 30, 32, 34, 36, 38, 40,
    42, 44, 46, 48, 50, 52, 54, 56, 58, 60,
    62, 64, 66, 68, 70, 72, 74,
]

# Available physical channels for 2.4 GHz 4 MHz bandwidth (Table 45)
_4M_PHYS_2400 = [
    2, 6, 10, 14, 18, 25, 29, 33, 37, 41,
    45, 49, 53, 57, 61, 65, 69, 73,
]


def channel_to_freq(channel_num: int, band: str = BAND_2400) -> float:
    """Convert RF channel number to center frequency (MHz)."""
    p = _BAND_PARAMS[band]
    return p["f_band_low"] + (channel_num - p["n_offset"])


def freq_to_channel(freq_mhz: float, band: str = BAND_2400) -> int:
    """Convert center frequency (MHz) to RF channel number."""
    p = _BAND_PARAMS[band]
    return round(freq_mhz - p["f_band_low"]) + p["n_offset"]


# ---------------------------------------------------------------------------
# Frequency table management
# ---------------------------------------------------------------------------

@dataclass
class FreqTable:
    """Channel frequency table management.

    Manages full and available frequency tables, supporting 1M/2M/4M bandwidths.

    :ivar band: Band identifier, "2400" / "5100" / "5800".
    :ivar bandwidth_mhz: Channel bandwidth, 1 / 2 / 4 MHz.
    :ivar blocked_channels: Set of blocked (unavailable) physical channel numbers.
    """
    band: str = BAND_2400
    bandwidth_mhz: int = 1
    blocked_channels: set[int] = field(default_factory=set)

    def full_table(self) -> list[int]:
        """Full frequency table: all channels in the band excluding broadcast channels, sorted ascending."""
        p = _BAND_PARAMS[self.band]
        broadcast = set(p["broadcast_phys"])
        all_ch = range(p["n_min"], p["n_max"] + 1)
        full = sorted(ch for ch in all_ch if ch not in broadcast)
        return self._filter_bandwidth(full)

    def available_table(self) -> list[int]:
        """Available frequency table: full table excluding blocked channels, sorted ascending."""
        return [ch for ch in self.full_table() if ch not in self.blocked_channels]

    def _filter_bandwidth(self, channels: list[int]) -> list[int]:
        """Filter available channels by bandwidth."""
        if self.bandwidth_mhz == 1:
            return channels
        if self.band == BAND_2400:
            if self.bandwidth_mhz == 2:
                valid = set(_2M_PHYS_2400)
            elif self.bandwidth_mhz == 4:
                valid = set(_4M_PHYS_2400)
            else:
                return channels
            return [ch for ch in channels if ch in valid]
        return channels


# ---------------------------------------------------------------------------
# 6.10.3.2 Pseudorandom number generator
# ---------------------------------------------------------------------------

def _bit_reverse_byte(b: int) -> int:
    """Bit-reverse an 8-bit integer, e.g., 0b10000000 -> 0b00000001."""
    result = 0
    for _ in range(8):
        result = (result << 1) | (b & 1)
        b >>= 1
    return result


def _reverse_16(x: int) -> int:
    """Bit-reverse the lower 8 bits and upper 8 bits of a 16-bit integer independently."""
    low8 = x & 0xFF
    high8 = (x >> 8) & 0xFF
    return (_bit_reverse_byte(high8) << 8) | _bit_reverse_byte(low8)


def hopping_prng(hop_param1: int, hop_param2: int) -> int:
    """Standard §6.10.3.2 pseudorandom number generator.

    :param hop_param1: 16-bit hopping parameter 1, typically the lower 16 bits of the scheduling slot counter.
    :param hop_param2: 16-bit hopping parameter 2, derived from sync sequence / logical link ID / random seed.

    :returns: 16-bit pseudorandom number.
    """
    hop_param1 &= 0xFFFF
    hop_param2 &= 0xFFFF
    x = hop_param1 ^ hop_param2
    for _ in range(3):
        x = _reverse_16(x)
        x = (x * 17 + hop_param2) & 0xFFFF  # mod 2^16
    x = x ^ hop_param2
    return x


def derive_hop_param2(identifier: int, bit_width: int = 32) -> int:
    """Derive hopping parameter 2 from a sync sequence or logical link identifier.

    Standard §6.10.3.2:
    - 64-bit sync sequence: take lower 32 bits
    - 32-bit sync sequence: use directly
    - 24-bit logical link ID: zero-pad upper bits to 32 bits
    XOR lower 16 bits and upper 16 bits to produce hop_param2.

    :param identifier: Sync sequence value or logical link identifier.
    :param bit_width: Identifier bit width (24/32/64).

    :returns: 16-bit hop_param2.
    """
    if bit_width == 64:
        val = identifier & 0xFFFFFFFF  # take lower 32 bits
    elif bit_width == 24:
        val = identifier & 0xFFFFFF  # 24-bit, upper bits zero-padded
    else:
        val = identifier & 0xFFFFFFFF
    low16 = val & 0xFFFF
    high16 = (val >> 16) & 0xFFFF
    return low16 ^ high16


# ---------------------------------------------------------------------------
# 6.10.3.3 Data link frequency hopping
# ---------------------------------------------------------------------------

def data_link_hop(slot_counter: int, hop_param2: int,
                  freq_table: FreqTable) -> int:
    """Data link frequency hopping: determine the hopped channel from slot counter and hopping parameter.

    Standard §6.10.3.3: PRNG -> initial frequency mapping -> (if invalid) available frequency mapping.

    :param slot_counter: Current scheduling slot counter.
    :param hop_param2: 16-bit hopping parameter 2.
    :param freq_table: Frequency table manager object.

    :returns: Selected physical channel number.
    """
    hop_param1 = slot_counter & 0xFFFF
    rand16 = hopping_prng(hop_param1, hop_param2)

    # Initial frequency mapping (6.10.3.3.1)
    p = _BAND_PARAMS[freq_table.band]
    phys_ch = (rand16 % p["data_mod"]) + p["data_offset"]

    # Check frequency validity
    full = freq_table.full_table()
    avail = freq_table.available_table()

    if freq_table.bandwidth_mhz == 1:
        if phys_ch in avail:
            return phys_ch
    else:
        # 2M/4M: check if it belongs to valid channels for the corresponding bandwidth
        bw_channels = set(full)
        if phys_ch in bw_channels and phys_ch in avail:
            return phys_ch

    # Available frequency mapping (6.10.3.3.2)
    return _available_freq_map(rand16, avail)


def _available_freq_map(rand16: int, available: list[int]) -> int:
    """Available frequency mapping procedure.

    Standard §6.10.3.3.2 / §6.10.3.4.1 / §6.10.3.5.1:
    index = floor(rand16 * N_available / 2^16), then map into available frequency table.

    :param rand16: 16-bit pseudorandom number.
    :param available: Available frequency table (sorted ascending).

    :returns: Selected physical channel number.

    :raises ValueError: If the available frequency table is empty.
    """
    if not available:
        raise ValueError("Available frequency table is empty")
    idx = (rand16 * len(available)) >> 16  # floor(rand16 * N / 2^16)
    idx = min(idx, len(available) - 1)
    return available[idx]


# ---------------------------------------------------------------------------
# 6.10.3.4 System management frame link frequency hopping
# ---------------------------------------------------------------------------

def mgmt_frame_hop(slot_counter: int, hop_param2: int,
                   freq_table: FreqTable) -> int:
    """System management frame link frequency hopping.

    Standard §6.10.3.4: PRNG -> available frequency mapping, mapping directly onto the available frequency table.

    :param slot_counter: Current scheduling slot counter.
    :param hop_param2: 16-bit hopping parameter 2.
    :param freq_table: Frequency table manager object.

    :returns: Selected physical channel number.
    """
    hop_param1 = slot_counter & 0xFFFF
    rand16 = hopping_prng(hop_param1, hop_param2)
    return _available_freq_map(rand16, freq_table.available_table())


# ---------------------------------------------------------------------------
# 6.10.3.5 Measurement link frequency hopping
# ---------------------------------------------------------------------------

MEAS_HOP_ASCENDING = 0   # Scheme 1: RF channel numbers ascending
MEAS_HOP_DESCENDING = 1  # Scheme 2: RF channel numbers descending
MEAS_HOP_RANDOM = 2      # Scheme 3: Random hopping


@dataclass
class MeasLinkHopper:
    """Measurement link frequency hopper.

    Standard §6.10.3.5: supports three hopping schemes.
    Scheme 3 removes used frequencies from the available table after use and
    resets once the table is exhausted.

    :ivar mode: Hopping mode, 0/1/2.
    :ivar freq_table: Frequency table object.
    :ivar hop_param2: Hopping parameter 2 (used by Scheme 3).
    :ivar init_channel: Initialization phase channel (optional).
    """
    mode: int = MEAS_HOP_ASCENDING
    freq_table: FreqTable = field(default_factory=FreqTable)
    hop_param2: int = 0
    init_channel: int | None = None

    def __post_init__(self) -> None:
        self._current_available: list[int] = list(self.freq_table.available_table())
        self._seq_index: int = 0
        self._initialized: bool = False

    def reset(self) -> None:
        """Reset the available frequency table to its initial state."""
        self._current_available = list(self.freq_table.available_table())
        self._seq_index = 0
        self._initialized = False

    def next_channel(self, slot_counter: int = 0,
                     is_init_phase: bool = False) -> int:
        """Get the next hopped channel.

        :param slot_counter: Current scheduling slot counter (used by Scheme 3).
        :param is_init_phase: Whether currently in the initialization phase.

        :returns: Physical channel number.
        """
        if is_init_phase and self.init_channel is not None:
            return self.init_channel

        avail = self.freq_table.available_table()

        if self.mode == MEAS_HOP_ASCENDING:
            ch = avail[self._seq_index % len(avail)]
            self._seq_index += 1
            return ch

        if self.mode == MEAS_HOP_DESCENDING:
            rev = list(reversed(avail))
            ch = rev[self._seq_index % len(rev)]
            self._seq_index += 1
            return ch

        # Scheme 3: Random hopping
        if not self._current_available:
            self._current_available = list(avail)

        hop_param1 = slot_counter & 0xFFFF
        rand16 = hopping_prng(hop_param1, self.hop_param2)
        idx = (rand16 * len(self._current_available)) >> 16
        idx = min(idx, len(self._current_available) - 1)
        ch = self._current_available[idx]

        if not is_init_phase:
            self._current_available.pop(idx)

        return ch


# ---------------------------------------------------------------------------
# Hopping sequence generation (convenience function)
# ---------------------------------------------------------------------------

def generate_hopping_sequence(n_hops: int, hop_param2: int,
                              freq_table: FreqTable | None = None,
                              link_type: str = "data",
                              start_slot: int = 0) -> list[int]:
    """Generate a frequency hopping sequence of specified length.

    :param n_hops: Number of hops required.
    :param hop_param2: Hopping parameter 2.
    :param freq_table: Frequency table object; defaults to 2.4 GHz 1 MHz with all channels available.
    :param link_type: "data" / "mgmt" / "meas_asc" / "meas_desc" / "meas_rand".
    :param start_slot: Starting slot number.

    :returns: List of physical channel numbers.
    """
    if freq_table is None:
        freq_table = FreqTable()

    if link_type == "data":
        return [data_link_hop(start_slot + i, hop_param2, freq_table)
                for i in range(n_hops)]

    if link_type == "mgmt":
        return [mgmt_frame_hop(start_slot + i, hop_param2, freq_table)
                for i in range(n_hops)]

    # Measurement link
    mode_map = {
        "meas_asc": MEAS_HOP_ASCENDING,
        "meas_desc": MEAS_HOP_DESCENDING,
        "meas_rand": MEAS_HOP_RANDOM,
    }
    hopper = MeasLinkHopper(
        mode=mode_map.get(link_type, MEAS_HOP_ASCENDING),
        freq_table=freq_table,
        hop_param2=hop_param2,
    )
    return [hopper.next_channel(start_slot + i) for i in range(n_hops)]
