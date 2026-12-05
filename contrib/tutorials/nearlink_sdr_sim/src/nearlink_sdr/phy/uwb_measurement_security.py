"""UWB impulse measurement security module -- TXS-10002-2025 standard 9.5

Implements the UWB measurement security framework:
  - 9.5.2  KDF algorithm (Label + Context assembled into 256-bit message)
  - 9.5.3  Key derivation (SLPKey -> ctsKey / ctsValue / ctsGap)
  - 9.5.4  TGap generation
  - 9.5.5  CTS measurement symbol index and scrambling SC sequence generation
"""

from __future__ import annotations

__all__ = [
    "LABEL_CTS_GAP_K",
    "LABEL_CTS_INIT_C",
    "LABEL_CTS_K",
    "LABEL_CTS_V",
    "LABEL_SLP",
    "CTSKeys",
    "CTSSymbolResult",
    "EncryptionAlgo",
    "UWBMeasInputContext",
    "advance_cts_v_counter",
    "compute_tgap",
    "derive_cts_keys",
    "derive_slp_key",
    "generate_cts_symbols",
    "update_cts_keys",
]


import struct
from dataclasses import dataclass, field

from nearlink_sdr.mac.crypto import KdfType, kdf

# ---------------------------------------------------------------------------
# 9.5.2 Label definitions (Table 70, 64-bit ASCII encoding)
# ---------------------------------------------------------------------------
LABEL_SLP = bytes.fromhex("0000000000534C50")       # "SLP"
LABEL_CTS_INIT_C = bytes.fromhex("637473496E697443")  # "ctsInitC"
LABEL_CTS_K = bytes.fromhex("000000006374734B")       # "ctsK"
LABEL_CTS_GAP_K = bytes.fromhex("006374734761704B")   # "ctsGapK"
LABEL_CTS_V = bytes.fromhex("0000000063747356")       # "ctsV"


def _build_kdf_message(label: bytes, context: bytes) -> bytes:
    """Construct the 256-bit KDF Message = Reserved(64) || Label(64) || Context(128)."""
    if len(label) != 8:
        raise ValueError("Label length must be 8 bytes")
    if len(context) != 16:
        raise ValueError("Context length must be 16 bytes")
    reserved = b"\x00" * 8
    return reserved + label + context


# ---------------------------------------------------------------------------
# 9.5.3 inputContext structure (Table 71, 128 bit)
# ---------------------------------------------------------------------------
@dataclass
class UWBMeasInputContext:
    """inputContext for UWB measurement security (Standard Table 71)."""
    phy_channel: int = 0          # 8 bit: physical channel number
    ranging_method: int = 1       # 2 bit: 0=one-way single-message, 1=two-way two-message, 2=two-way three-message
    ranging_mode: int = 0         # 2 bit: 0=one-to-one
    code_len_duty: int = 0        # 4 bit: code length and duty cycle index
    symbol_index: int = 0         # 8 bit: symbol index
    nmss: int = 0                 # 32 bit: measurement symbol sequence length
    g_node_l2id: bytes = b"\x00" * 6  # 48 bit: G-node L2ID
    meas_signal_config_index: int = 0  # 8 bit: position measurement signal config index
    tx_antenna_first: int = 0     # 4 bit: first-transmitting TX antenna count
    rx_antenna_first: int = 0     # 4 bit: first-transmitting RX antenna count
    tx_antenna_second: int = 0    # 4 bit: second-transmitting TX antenna count
    rx_antenna_second: int = 0    # 4 bit: second-transmitting RX antenna count

    def pack(self) -> bytes:
        """Pack into 16 bytes (128 bit)."""
        buf = bytearray(16)
        buf[0] = self.phy_channel & 0xFF
        # Byte 1: ranging_method(2) | ranging_mode(2) | code_len_duty(4)
        buf[1] = (
            (self.ranging_method & 0x03)
            | ((self.ranging_mode & 0x03) << 2)
            | ((self.code_len_duty & 0x0F) << 4)
        )
        buf[2] = self.symbol_index & 0xFF
        # nmss: bytes 3-6 (32 bit, effectively 24 bit)
        struct.pack_into("<I", buf, 3, self.nmss & 0xFFFFFFFF)
        # g_node_l2id: bytes 7-12 (48 bit)
        buf[7:13] = self.g_node_l2id[:6]
        buf[13] = self.meas_signal_config_index & 0x3F
        # Byte 14: tx_antenna_first(4) | rx_antenna_first(4)
        buf[14] = (self.tx_antenna_first & 0x0F) | ((self.rx_antenna_first & 0x0F) << 4)
        # Byte 15: tx_antenna_second(4) | rx_antenna_second(4)
        buf[15] = (self.tx_antenna_second & 0x0F) | ((self.rx_antenna_second & 0x0F) << 4)
        return bytes(buf)


# ---------------------------------------------------------------------------
# 9.5.3 Key derivation
# ---------------------------------------------------------------------------
@dataclass
class CTSKeys:
    """CTS key set (ctsKey, ctsValue, ctsGap)."""
    cts_key: bytes = b""       # 16 bytes
    cts_value: bytes = b""     # 16 bytes
    cts_gap: bytes = b""       # 16 bytes
    cts_content: bytes = b""   # 16 bytes (MSB96 || ctsContent32Bit)
    cts_content_32bit: int = 0  # ctsContent32Bit (incrementable, lower 32 bits)


def derive_slp_key(
    link_key: bytes,
    kdf_type: KdfType = KdfType.AES_CMAC,
) -> bytes:
    """Derive SLPKey from Link Key (Step 1)."""
    context = b"\x00" * 16
    msg = _build_kdf_message(LABEL_SLP, context)
    return kdf(kdf_type, link_key, msg)


def derive_cts_keys(
    slp_key: bytes,
    input_context: bytes,
    kdf_type: KdfType = KdfType.AES_CMAC,
) -> CTSKeys:
    """Derive CTS key set from SLPKey and inputContext (Steps 2-11)."""
    if len(input_context) != 16:
        raise ValueError("inputContext length must be 16 bytes")

    # Steps 2-3: ctsInitContent = KDF(SLPKey, Reserved || ctsInitC || inputContext)
    msg_init = _build_kdf_message(LABEL_CTS_INIT_C, input_context)
    cts_init_content = kdf(kdf_type, slp_key, msg_init)

    # Step 4: ctsContent32Bit = LSB 32 bits of ctsInitContent
    cts_content_32bit = int.from_bytes(cts_init_content[:4], "little")

    # Step 5: ctsContent = MSB96 || ctsContent32Bit
    msb96 = cts_init_content[4:16]  # Upper 96 bits (bytes 4-15)
    cts_content = msb96 + cts_init_content[:4]

    return _derive_cts_from_content(
        slp_key, cts_content, cts_content_32bit, kdf_type,
    )


def update_cts_keys(
    slp_key: bytes,
    prev_keys: CTSKeys,
    kdf_type: KdfType = KdfType.AES_CMAC,
) -> CTSKeys:
    """Increment ctsContent32Bit and re-derive CTS keys (Step 12)."""
    new_32bit = (prev_keys.cts_content_32bit + 1) & 0xFFFFFFFF
    msb96 = prev_keys.cts_content[0:12]
    cts_content = msb96 + new_32bit.to_bytes(4, "little")
    return _derive_cts_from_content(slp_key, cts_content, new_32bit, kdf_type)


def _derive_cts_from_content(
    slp_key: bytes,
    cts_content: bytes,
    cts_content_32bit: int,
    kdf_type: KdfType,
) -> CTSKeys:
    """Derive ctsKey / ctsValue / ctsGap from ctsContent (Steps 6-11)."""
    # Steps 6-7: ctsKey = KDF(SLPKey, Reserved || ctsK || ctsContent)
    msg_k = _build_kdf_message(LABEL_CTS_K, cts_content)
    cts_key = kdf(kdf_type, slp_key, msg_k)

    # Steps 8-9: ctsValue = KDF(SLPKey, Reserved || ctsV || ctsContent)
    msg_v = _build_kdf_message(LABEL_CTS_V, cts_content)
    cts_value = kdf(kdf_type, slp_key, msg_v)

    # Steps 10-11: ctsGap = KDF(SLPKey, Reserved || ctsGapK || ctsContent)
    msg_gap = _build_kdf_message(LABEL_CTS_GAP_K, cts_content)
    cts_gap = kdf(kdf_type, slp_key, msg_gap)

    return CTSKeys(
        cts_key=cts_key,
        cts_value=cts_value,
        cts_gap=cts_gap,
        cts_content=cts_content,
        cts_content_32bit=cts_content_32bit,
    )


# ---------------------------------------------------------------------------
# 9.5.4 TGap generation
# ---------------------------------------------------------------------------
def compute_tgap(
    cts_gap: bytes,
    cts_gap_shift: int,
    t_base: int,
    code_len: int,
    delta_l: int,
) -> int:
    """Compute TGap (Standard 9.5.4).

    :param cts_gap: 128-bit ctsGap key.
    :param cts_gap_shift: Shift amount for the current frame (0 for first frame, +1 for each subsequent frame).
    :param t_base: Base length (in Tc units).
    :param code_len: Code length.
    :param delta_l: deltaL coefficient.

    :returns: Tgap = Tbase - Toffset (in Tc units).
    """
    # Interpret ctsGap as a 128-bit integer (little-endian)
    gap_int = int.from_bytes(cts_gap, "little")
    # Right-shift by ctsGapShift bits and extract trailing 10 bits
    raw_10bit = (gap_int >> cts_gap_shift) & 0x3FF
    # Chip transform: upper 2 bits * code_len * deltaL + lower 8 bits
    high_2 = (raw_10bit >> 8) & 0x03
    low_8 = raw_10bit & 0xFF
    t_offset = high_2 * code_len * delta_l + low_8
    return t_base - t_offset


# ---------------------------------------------------------------------------
# 9.5.5 CTS measurement symbol index and scrambling SC sequence
# ---------------------------------------------------------------------------

class EncryptionAlgo:
    """Encryption algorithm enumeration."""
    NONE = 0
    SM4_128 = 1
    AES_128 = 2
    ZUC_256 = 3
    AES_256 = 4


def _encrypt_block(algo: int, key: bytes, plaintext: bytes) -> bytes:
    """Single-block encryption (ECB mode, 16-byte input/output)."""
    if algo == EncryptionAlgo.AES_128:
        from cryptography.hazmat.primitives.ciphers import Cipher
        from cryptography.hazmat.primitives.ciphers.algorithms import AES128
        from cryptography.hazmat.primitives.ciphers.modes import ECB
        cipher = Cipher(AES128(key[:16]), ECB())
        enc = cipher.encryptor()
        return enc.update(plaintext[:16]) + enc.finalize()
    if algo == EncryptionAlgo.SM4_128:
        try:
            from cryptography.hazmat.primitives.ciphers import Cipher
            from cryptography.hazmat.primitives.ciphers.algorithms import SM4
            from cryptography.hazmat.primitives.ciphers.modes import ECB
            cipher = Cipher(SM4(key[:16]), ECB())
            enc = cipher.encryptor()
            return enc.update(plaintext[:16]) + enc.finalize()
        except ImportError:
            pass
    # Fallback: AES-128
    from cryptography.hazmat.primitives.ciphers import Cipher
    from cryptography.hazmat.primitives.ciphers.algorithms import AES128
    from cryptography.hazmat.primitives.ciphers.modes import ECB
    cipher = Cipher(AES128(key[:16]), ECB())
    enc = cipher.encryptor()
    return enc.update(plaintext[:16]) + enc.finalize()


@dataclass
class CTSSymbolResult:
    """CTS measurement symbol indices and scrambling sequence."""
    symbol_indices: list[int] = field(default_factory=list)
    sc_values: list[int] = field(default_factory=list)  # +1 or -1


def generate_cts_symbols(
    cts_key: bytes,
    cts_v_upper: bytes,
    cts_v_counter: int,
    n_cts: int,
    symbol_count: int = 32,
    encryption_algo: int = EncryptionAlgo.AES_128,
) -> CTSSymbolResult:
    """Generate CTS measurement symbol indices and scrambling SC sequence (Standard 9.5.5).

    :param cts_key: ctsKey (16 bytes).
    :param cts_v_upper: ctsVUpper (upper 96 bits = 12 bytes).
    :param cts_v_counter: ctsVCounter (32 bit).
    :param n_cts: Number of symbols in CTS data part.
    :param symbol_count: Number of symbol indices (16 or 32).
    :param encryption_algo: Encryption algorithm (default AES-128).

    :returns: CTSSymbolResult containing symbol indices and SC sequence.
    """
    result = CTSSymbolResult()
    index_bits = 4 if symbol_count <= 16 else 5
    index_mask = (1 << index_bits) - 1

    for i in range(1, n_cts + 1):
        # ctsMsg = ctsVUpper || (ctsVCounter + i - 1)
        counter_val = (cts_v_counter + i - 1) & 0xFFFFFFFF
        cts_msg = cts_v_upper[:12] + counter_val.to_bytes(4, "little")
        si_block = _encrypt_block(encryption_algo, cts_key, cts_msg)
        # Extract low bits of the corresponding encrypted output byte as the symbol index
        byte_idx = (i - 1) % 16
        si = si_block[byte_idx]
        sym_idx = si & index_mask
        sc = 1 if (si & 0x80) == 0 else -1
        result.symbol_indices.append(sym_idx)
        result.sc_values.append(sc)

    return result


def advance_cts_v_counter(cts_v_counter: int, n_cts: int) -> int:
    """Advance ctsVCounter after each frame (Standard 9.5.5)."""
    n = max(n_cts // 16, 1)
    return (cts_v_counter + n) & 0xFFFFFFFF
