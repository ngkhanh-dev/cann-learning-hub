"""Security subsystem cryptographic module -- TXS-10002-2025 Standard 9.3 / 6.10.7

Implements cryptographic functions for the SLE security subsystem:
- Key Derivation Function (KDF: AES-CMAC / HMAC-SM3)
- Secure random function (6.10.7)
- CCM Nonce construction (9.3.1.3)
- AES-CCM encryption and decryption (9.3.1.3)
- Initialization vector calculation
- Session key derivation (9.3.1.1)
- Link key and DH Key verification key (9.3.4.4)
- Confirm code generation (9.3.4.3)
- DH Key verification code (9.3.4.5)
- 6-digit numeric comparison code (9.3.4.6)
- Obfuscation algorithm (9.3.4.7)
- Multicast key management (9.3.2)
- Privacy management (9.4)
"""

from __future__ import annotations

__all__ = [
    "AuthMethod",
    "KdfType",
    "aes_ccm_decrypt",
    "aes_ccm_encrypt",
    "aes_cmac",
    "build_ccm_nonce_async",
    "build_ccm_nonce_other",
    "compute_iv",
    "derive_dh_verify_key",
    "derive_group_session_key",
    "derive_kg",
    "derive_link_key",
    "derive_session_key",
    "generate_confirm_code",
    "generate_dh_verify_code",
    "generate_group_key",
    "generate_numeric_code",
    "generate_resolvable_address",
    "hmac_sm3",
    "kdf",
    "obfuscate",
    "resolve_address",
    "secure_random_256",
]


from enum import IntEnum

from cryptography.hazmat.primitives.ciphers.aead import AESCCM
from cryptography.hazmat.primitives.ciphers.algorithms import AES128
from cryptography.hazmat.primitives.cmac import CMAC

# ---------------------------------------------------------------------------
# KDF enumeration and base functions
# ---------------------------------------------------------------------------


class KdfType(IntEnum):
    """Key derivation function type."""

    AES_CMAC = 0
    HMAC_SM3 = 1


class AuthMethod(IntEnum):
    """Authentication method (9.3.4.3)."""

    NUMERIC_COMPARISON = 0
    PASSKEY_ENTRY = 1
    PASSWORD_VERIFY = 2
    OOB = 3
    PSK = 4
    NO_INPUT = 5


def aes_cmac(key: bytes, msg: bytes) -> bytes:
    """AES-CMAC: takes a 128-bit key and outputs a 128-bit MAC."""
    c = CMAC(AES128(key))
    c.update(msg)
    return c.finalize()


def hmac_sm3(key: bytes, msg: bytes) -> bytes:
    """HMAC-SM3: outputs the lower 128 bits of the 256-bit digest."""
    try:
        from gmssl import sm3 as _sm3
    except ImportError:
        raise NotImplementedError(
            "gmssl is required: pip install gmssl"
        ) from None

    # gmssl sm3_hash accepts a bytes list
    # HMAC: H(K ^ opad || H(K ^ ipad || msg))
    block_size = 64
    if len(key) > block_size:
        k = bytes(
            _sm3.sm3_hash(list(key))
            if isinstance(_sm3.sm3_hash(list(key)), (list, bytearray))
            else bytes.fromhex(_sm3.sm3_hash(list(key)))
        )
    else:
        k = key
    k = k.ljust(block_size, b"\x00")

    ipad = bytes(b ^ 0x36 for b in k)
    opad = bytes(b ^ 0x5C for b in k)

    inner_hash_hex = _sm3.sm3_hash(list(ipad + msg))
    inner_hash = (
        bytes(inner_hash_hex)
        if isinstance(inner_hash_hex, (bytes, bytearray))
        else bytes.fromhex(inner_hash_hex)
    )
    outer_hash_hex = _sm3.sm3_hash(list(opad + inner_hash))
    digest = (
        bytes(outer_hash_hex)
        if isinstance(outer_hash_hex, (bytes, bytearray))
        else bytes.fromhex(outer_hash_hex)
    )
    # Take lower 128 bits (last 16 bytes)
    return digest[16:]


def kdf(kdf_type: KdfType, key: bytes, msg: bytes) -> bytes:
    """Select AES-CMAC or HMAC-SM3 based on kdf_type."""
    if kdf_type == KdfType.AES_CMAC:
        return aes_cmac(key, msg)
    return hmac_sm3(key, msg)


def secure_random_256(
    seed: bytes,
    time_param: int,
    kdf_type: KdfType = KdfType.AES_CMAC,
) -> bytes:
    """Secure random function (6.10.7), generating a 256-bit (32-byte) secure sequence.

    Invokes KDF twice (using time_param and time_param+1 as messages respectively),
    and concatenates the two 128-bit outputs to form a 256-bit secure sequence.

    :param seed: 128-bit secure random seed (16 bytes)
    :param time_param: 32-bit time parameter (e.g., scheduled slot number * 2)
    :param kdf_type: KDF type

    :returns: 32-byte secure sequence
    """
    m1 = time_param.to_bytes(4, "big")
    m2 = ((time_param + 1) & 0xFFFFFFFF).to_bytes(4, "big")
    return kdf(kdf_type, seed, m1) + kdf(kdf_type, seed, m2)


# ---------------------------------------------------------------------------
# CCM Nonce construction (9.3.1.3)
# ---------------------------------------------------------------------------


def build_ccm_nonce_async(
    payload_count: int,
    direction: int,
    iv_base: bytes,
    data_length: int,
    flag: int = 0x49,
) -> bytes:
    """CCM nonce (16 bytes) for asynchronous/synchronous unicast and multicast links.

    Layout: flag(1B) | payload_count[38:0] (39b) | direction (1b)
            | IV[63:0] (64b) | data_len_hi(1B) | data_len_lo(1B)
    """
    # Concatenate 39-bit payload_count + 1-bit direction = 40 bits = 5 bytes
    combined_40 = ((payload_count & 0x7FFFFFFFFF) << 1) | (direction & 1)
    nonce_part = combined_40.to_bytes(5, "big") + iv_base[:8]  # 13 bytes
    return (
        flag.to_bytes(1, "big")
        + nonce_part
        + data_length.to_bytes(2, "big")
    )


def build_ccm_nonce_other(
    system_slot_seq: int,
    day_count: int,
    iv_base: bytes,
    data_length: int,
    flag: int = 0x49,
) -> bytes:
    """CCM nonce (16 bytes) for other links.

    Layout: flag(1B) | system_slot_seq[29:0] (30b) | day_count[9:0] (10b)
            | IV[63:0] (64b) | data_len_hi(1B) | data_len_lo(1B)
    """
    # 30-bit slot_seq + 10-bit day_count = 40 bits = 5 bytes
    combined_40 = (
        ((system_slot_seq & 0x3FFFFFFF) << 10)
        | (day_count & 0x3FF)
    )
    nonce_part = combined_40.to_bytes(5, "big") + iv_base[:8]  # 13 bytes
    return (
        flag.to_bytes(1, "big")
        + nonce_part
        + data_length.to_bytes(2, "big")
    )


# ---------------------------------------------------------------------------
# AES-CCM encryption and decryption (9.3.1.3)
# ---------------------------------------------------------------------------


def aes_ccm_encrypt(
    key: bytes,
    nonce: bytes,
    plaintext: bytes,
    associated_data: bytes = b"",
    mic_len: int = 4,
) -> tuple[bytes, bytes]:
    """AES-CCM encryption; returns (ciphertext, MIC)."""
    aesccm = AESCCM(key, tag_length=mic_len)
    ct_and_tag = aesccm.encrypt(
        nonce, plaintext, associated_data or None
    )
    ciphertext = ct_and_tag[:-mic_len]
    mic = ct_and_tag[-mic_len:]
    return ciphertext, mic


def aes_ccm_decrypt(
    key: bytes,
    nonce: bytes,
    ciphertext: bytes,
    mic: bytes,
    associated_data: bytes = b"",
    mic_len: int = 4,
) -> bytes:
    """AES-CCM decryption; raises InvalidTag on verification failure."""
    aesccm = AESCCM(key, tag_length=mic_len)
    return aesccm.decrypt(
        nonce,
        ciphertext + mic,
        associated_data or None,
    )


# ---------------------------------------------------------------------------
# Initialization vector calculation
# ---------------------------------------------------------------------------


def compute_iv(
    iv_base: bytes,
    sync_or_link_id: int,
    frame_type: int,
) -> bytes:
    """Compute final IV (8 bytes).

    FT1/FT2: lower 32 bits of iv_base XOR lower 32 bits of sync_seq
    FT3/FT4: lower 24 bits of iv_base XOR 24-bit link_id
    """
    iv_int = int.from_bytes(iv_base[:8], "big")
    if frame_type in (1, 2):
        mask = sync_or_link_id & 0xFFFFFFFF
        iv_int ^= mask
    else:
        mask = sync_or_link_id & 0xFFFFFF
        iv_int ^= mask
    return iv_int.to_bytes(8, "big")


# ---------------------------------------------------------------------------
# Session key derivation (9.3.1.1)
# ---------------------------------------------------------------------------


def derive_session_key(
    kdf_type: KdfType,
    link_key: bytes,
    g_diversifier: bytes,
    t_diversifier: bytes,
    use_authenticated: bool = True,
) -> tuple[bytes, bytes | None]:
    """Derive session key(s).

    Authenticated encryption: SK = KDF(link_key, g_div || t_div), returns (SK, None)
    Separate algorithms: EnK / InK derived separately, returns (EnK, InK)
    """
    diversifier = g_diversifier + t_diversifier
    if use_authenticated:
        sk = kdf(kdf_type, link_key, diversifier)
        return sk, None
    enk = kdf(kdf_type, link_key, b"enk" + diversifier)
    ink = kdf(kdf_type, link_key, b"ink" + diversifier)
    return enk, ink


# ---------------------------------------------------------------------------
# Link key and DH Key verification key (9.3.4.4)
# ---------------------------------------------------------------------------


def derive_link_key(
    kdf_type: KdfType,
    dh_key: bytes,
    ra: bytes,
    rb: bytes,
    g_addr: bytes,
    t_addr: bytes,
) -> bytes:
    """Link Key = KDF(dh_key_low128, "lk" || Ra || Rb || G_addr || T_addr)."""
    key = dh_key[-16:]  # lower 128 bits
    msg = b"lk" + ra + rb + g_addr + t_addr
    return kdf(kdf_type, key, msg)


def derive_dh_verify_key(
    kdf_type: KdfType,
    dh_key: bytes,
    ra: bytes,
    rb: bytes,
    g_addr: bytes,
    t_addr: bytes,
) -> bytes:
    """DH Key verification key = KDF(dh_key_low128, "dk" || ...)."""
    key = dh_key[-16:]
    msg = b"dk" + ra + rb + g_addr + t_addr
    return kdf(kdf_type, key, msg)


# ---------------------------------------------------------------------------
# Confirm code generation (9.3.4.3)
# ---------------------------------------------------------------------------


def generate_confirm_code(
    kdf_type: KdfType,
    auth_method: AuthMethod,
    random_value: bytes,
    g_pubkey: bytes,
    t_pubkey: bytes,
    obfuscated: bytes = b"",
    is_g_node: bool = True,
) -> bytes:
    """Generate confirm code (16 bytes).

    random_value: Ra (G node) or Rb (T node), or PSK for PSK authentication
    obfuscated: obfuscated code for passkey/password auth, or peer nonce for PSK auth
    """
    if auth_method == AuthMethod.NUMERIC_COMPARISON:
        msg = g_pubkey + t_pubkey
    elif auth_method in (
        AuthMethod.PASSKEY_ENTRY,
        AuthMethod.PASSWORD_VERIFY,
    ):
        msg = g_pubkey + t_pubkey + obfuscated
    elif auth_method == AuthMethod.OOB:
        msg = g_pubkey if is_g_node else t_pubkey
    elif auth_method == AuthMethod.PSK:
        msg = g_pubkey + t_pubkey + obfuscated
    else:
        msg = g_pubkey + t_pubkey
    return kdf(kdf_type, random_value, msg)


# ---------------------------------------------------------------------------
# DH Key verification code (9.3.4.5)
# ---------------------------------------------------------------------------


def generate_dh_verify_code(
    kdf_type: KdfType,
    verify_key: bytes,
    random_value: bytes,
    salt: bytes,
    g_io_cap: int,
    t_io_cap: int,
    auth_method: int,
    crypto_alg: int,
    g_psk_ind: int,
    t_psk_ind: int,
    g_addr: bytes,
    t_addr: bytes,
) -> bytes:
    """Generate DH Key verification code (16 bytes)."""
    msg = (
        random_value
        + salt
        + g_io_cap.to_bytes(1, "big")
        + t_io_cap.to_bytes(1, "big")
        + auth_method.to_bytes(1, "big")
        + crypto_alg.to_bytes(1, "big")
        + g_psk_ind.to_bytes(1, "big")
        + t_psk_ind.to_bytes(1, "big")
        + g_addr
        + t_addr
    )
    return kdf(kdf_type, verify_key, msg)


# ---------------------------------------------------------------------------
# 6-digit numeric comparison code (9.3.4.6)
# ---------------------------------------------------------------------------


def generate_numeric_code(
    kdf_type: KdfType,
    g_pubkey_x: bytes,
    t_pubkey: bytes,
    ra: bytes,
    rb: bytes,
) -> int:
    """Generate 6-digit numeric comparison code (0-999999).

    K = lower 128 bits of G-node public key X (last 16 bytes of g_pubkey_x)
    M = upper 128 bits of G-node public key X || T-node public key || Ra || Rb
    """
    key = g_pubkey_x[-16:]  # lower 128 bits
    msg = g_pubkey_x[:16] + t_pubkey + ra + rb  # upper 128 bits + T pubkey + Ra + Rb
    mac = kdf(kdf_type, key, msg)
    return int.from_bytes(mac, "big") % 1_000_000


# ---------------------------------------------------------------------------
# Obfuscation algorithm (9.3.4.7)
# ---------------------------------------------------------------------------


def obfuscate(
    kdf_type: KdfType,
    g_pubkey_x: bytes,
    value: bytes,
) -> bytes:
    """Obfuscation algorithm; returns a 16-byte obfuscated code.

    K = lower 128 bits of G-node public key X (last 16 bytes of g_pubkey_x)
    Output = KDF(K, value)
    """
    return kdf(kdf_type, g_pubkey_x[-16:], value)


# ---------------------------------------------------------------------------
# Multicast key management (9.3.2)
# ---------------------------------------------------------------------------


def generate_group_key(
    kdf_type: KdfType,
    rand1: bytes,
    rand2: bytes,
) -> bytes:
    """GK = KDF(RAND1, RAND2)."""
    return kdf(kdf_type, rand1, rand2)


def derive_group_session_key(
    kdf_type: KdfType,
    gk: bytes,
    use_authenticated: bool = True,
) -> tuple[bytes, bytes | None]:
    """Derive multicast session key(s).

    Authenticated encryption: GSK = KDF(GK, "gsk"), returns (GSK, None)
    Separate algorithms: GEnK / GInK derived separately, returns (GEnK, GInK)
    """
    if use_authenticated:
        return kdf(kdf_type, gk, b"gsk"), None
    genk = kdf(kdf_type, gk, b"genk")
    gink = kdf(kdf_type, gk, b"gink")
    return genk, gink


def derive_kg(
    kdf_type: KdfType,
    link_key: bytes,
    rand: bytes,
) -> bytes:
    """Kg = KDF(link_key, rand)."""
    return kdf(kdf_type, link_key, rand)


# ---------------------------------------------------------------------------
# Privacy management (9.4)
# ---------------------------------------------------------------------------


def generate_resolvable_address(
    kdf_type: KdfType,
    irk: bytes,
    rand_part: int,
) -> int:
    """Generate resolvable random address (48 bits).

    hash_part = KDF(IRK, rand_part) mod 2^16

    :returns: upper 16-bit marker || middle 16-bit random || lower 16-bit hash
    """
    msg = rand_part.to_bytes(2, "big")
    mac = kdf(kdf_type, irk, msg)
    hash_part = int.from_bytes(mac, "big") & 0xFFFF
    # Upper 16 bits: fixed marker for resolvable random address (starts with 01)
    marker = 0x4000 | ((rand_part >> 2) & 0x3FFF)
    return (marker << 32) | (rand_part << 16) | hash_part


def resolve_address(
    kdf_type: KdfType,
    irk: bytes,
    resolvable_addr: int,
) -> bool:
    """Verify resolvable random address."""
    rand_part = (resolvable_addr >> 16) & 0xFFFF
    hash_expected = resolvable_addr & 0xFFFF
    msg = rand_part.to_bytes(2, "big")
    mac = kdf(kdf_type, irk, msg)
    hash_actual = int.from_bytes(mac, "big") & 0xFFFF
    return hash_actual == hash_expected
