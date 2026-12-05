"""Security Layer Pairing and Authentication Signaling -- TXS-10002-2025 Standard 9.2

Implements encoding and decoding of signaling messages required for SLE pairing
and authentication management.
"""

from __future__ import annotations

__all__ = [
    "AddrType",
    "GNodeAddress",
    "GNodeConfirmCode",
    "GNodeConfirmCodeWithRandom",
    "GNodeDHKeyVerify",
    "GNodeIRK",
    "MulticastAlgorithmConfig",
    "MulticastKeyConfig",
    "PairingConfirm",
    "PairingFailure",
    "PairingInitialInfo",
    "PairingInitiate",
    "PairingRequest",
    "PairingResponse",
    "RaMessage",
    "RbMessage",
    "ResolutionAlgorithm",
    "RgMessage",
    "RtMessage",
    "TNodeAddress",
    "TNodeConfirmCode",
    "TNodeConfirmCodeWithRandom",
    "TNodeDHKeyVerify",
    "TNodeIRK",
]


import struct
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Helper Base Class: Fixed-Length Pure-Bytes Message
# ---------------------------------------------------------------------------

@dataclass
class _BytesMessage:
    """Base class for messages containing a single bytes field.

    Subclasses must define DATA_TYPE_INDEX, BYTE_LENGTH, and one bytes field.
    """

    def pack(self) -> bytes:
        # Retrieve the value of the first dataclass field
        val: bytes = getattr(self, self.__dataclass_fields__.__iter__().__next__())
        if len(val) != self.BYTE_LENGTH:
            raise ValueError(
                f"Field length {len(val)} != {self.BYTE_LENGTH}"
            )
        return val

    @classmethod
    def unpack(cls, data: bytes):
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data: expected {cls.BYTE_LENGTH} bytes")
        return cls(data[: cls.BYTE_LENGTH])


# ---------------------------------------------------------------------------
# Dual-Bytes Field Base Class (Public Key X/Y or Confirm Code + Random)
# ---------------------------------------------------------------------------

@dataclass
class _TwoBytesMessage:
    """Base class for messages containing two equal-length bytes fields."""

    def pack(self) -> bytes:
        names = list(self.__dataclass_fields__)
        a: bytes = getattr(self, names[0])
        b: bytes = getattr(self, names[1])
        half = self.BYTE_LENGTH // 2
        if len(a) != half or len(b) != half:
            raise ValueError(f"Invalid field length: expected {half} bytes each")
        return a + b

    @classmethod
    def unpack(cls, data: bytes):
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data: expected {cls.BYTE_LENGTH} bytes")
        half = cls.BYTE_LENGTH // 2
        return cls(data[:half], data[half: cls.BYTE_LENGTH])


# ---------------------------------------------------------------------------
# 9.2 Pairing Initiate (0x0133, 1 byte)
# ---------------------------------------------------------------------------

@dataclass
class PairingInitiate:
    """Pairing Initiate (Standard 9.2).

    auth_request field layout (8 bits):
      Security attributes (2 bits) | MITM protection flag (1 bit) | Keypress notification (1 bit) | Reserved (4 bits)
    """
    auth_request: int  # 1 byte

    DATA_TYPE_INDEX: int = 0x0133
    BYTE_LENGTH: int = 1

    def pack(self) -> bytes:
        return struct.pack("B", self.auth_request & 0xFF)

    @classmethod
    def unpack(cls, data: bytes) -> PairingInitiate:
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data: expected {cls.BYTE_LENGTH} bytes")
        return cls(auth_request=struct.unpack("B", data[:1])[0])


# ---------------------------------------------------------------------------
# 9.2 Pairing Request (0x0134, 10 bytes)
# ---------------------------------------------------------------------------

@dataclass
class PairingRequest:
    """Pairing Request (Standard 9.2).

    Fields:
    - io_capability:      1 byte, I/O capability
    - oob_data_flag:      1 byte, OOB data flag
    - auth_request:       1 byte, authentication request
    - max_key_length:     1 byte, maximum key length
    - security_dist_info: 1 byte, security distribution info
    - crypto_capability:  4 bytes, cryptographic capability
    - psk_indication:     1 byte, PSK indication
    """
    io_capability: int       # 0x00-0x04
    oob_data_flag: int       # 0x00/0x01
    auth_request: int        # 1 byte
    max_key_length: int      # Default 16
    security_dist_info: int  # 1 byte
    crypto_capability: bytes  # 4 bytes
    psk_indication: int      # 0x00/0x01

    DATA_TYPE_INDEX: int = 0x0134
    BYTE_LENGTH: int = 10

    def pack(self) -> bytes:
        if len(self.crypto_capability) != 4:
            raise ValueError("crypto_capability must be 4 bytes")
        return struct.pack(
            "5B", self.io_capability, self.oob_data_flag,
            self.auth_request, self.max_key_length,
            self.security_dist_info,
        ) + self.crypto_capability + struct.pack("B", self.psk_indication)

    @classmethod
    def unpack(cls, data: bytes) -> PairingRequest:
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data: expected {cls.BYTE_LENGTH} bytes")
        vals = struct.unpack("5B", data[:5])
        crypto = data[5:9]
        psk = struct.unpack("B", data[9:10])[0]
        return cls(
            io_capability=vals[0],
            oob_data_flag=vals[1],
            auth_request=vals[2],
            max_key_length=vals[3],
            security_dist_info=vals[4],
            crypto_capability=crypto,
            psk_indication=psk,
        )


# ---------------------------------------------------------------------------
# 9.2 Pairing Response (0x0135, 10 bytes)
# ---------------------------------------------------------------------------

@dataclass
class PairingResponse:
    """Pairing Response (Standard 9.2).

    Fields are identical to PairingRequest.
    """
    io_capability: int
    oob_data_flag: int
    auth_request: int
    max_key_length: int
    security_dist_info: int
    crypto_capability: bytes  # 4 bytes
    psk_indication: int

    DATA_TYPE_INDEX: int = 0x0135
    BYTE_LENGTH: int = 10

    def pack(self) -> bytes:
        if len(self.crypto_capability) != 4:
            raise ValueError("crypto_capability must be 4 bytes")
        return struct.pack(
            "5B", self.io_capability, self.oob_data_flag,
            self.auth_request, self.max_key_length,
            self.security_dist_info,
        ) + self.crypto_capability + struct.pack("B", self.psk_indication)

    @classmethod
    def unpack(cls, data: bytes) -> PairingResponse:
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data: expected {cls.BYTE_LENGTH} bytes")
        vals = struct.unpack("5B", data[:5])
        crypto = data[5:9]
        psk = struct.unpack("B", data[9:10])[0]
        return cls(
            io_capability=vals[0],
            oob_data_flag=vals[1],
            auth_request=vals[2],
            max_key_length=vals[3],
            security_dist_info=vals[4],
            crypto_capability=crypto,
            psk_indication=psk,
        )


# ---------------------------------------------------------------------------
# 9.2 Pairing Confirm (0x0136, 70 bytes)
# ---------------------------------------------------------------------------

@dataclass
class PairingConfirm:
    """Pairing Confirm (Standard 9.2).

    Fields:
    - key_length:       1 byte, key length
    - auth_method:      1 byte, authentication method
    - crypto_algorithm: 4 bytes, cryptographic algorithm capabilities
    - g_public_key_x:  32 bytes, G-node public key X coordinate
    - g_public_key_y:  32 bytes, G-node public key Y coordinate
    """
    key_length: int          # 1 byte
    auth_method: int         # 0x00-0x05
    crypto_algorithm: bytes  # 4 bytes
    g_public_key_x: bytes    # 32 bytes
    g_public_key_y: bytes    # 32 bytes

    DATA_TYPE_INDEX: int = 0x0136
    BYTE_LENGTH: int = 70

    def pack(self) -> bytes:
        if len(self.crypto_algorithm) != 4:
            raise ValueError("crypto_algorithm must be 4 bytes")
        if len(self.g_public_key_x) != 32:
            raise ValueError("g_public_key_x must be 32 bytes")
        if len(self.g_public_key_y) != 32:
            raise ValueError("g_public_key_y must be 32 bytes")
        return (
            struct.pack("2B", self.key_length, self.auth_method)
            + self.crypto_algorithm
            + self.g_public_key_x
            + self.g_public_key_y
        )

    @classmethod
    def unpack(cls, data: bytes) -> PairingConfirm:
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data: expected {cls.BYTE_LENGTH} bytes")
        key_length, auth_method = struct.unpack("2B", data[:2])
        return cls(
            key_length=key_length,
            auth_method=auth_method,
            crypto_algorithm=data[2:6],
            g_public_key_x=data[6:38],
            g_public_key_y=data[38:70],
        )


# ---------------------------------------------------------------------------
# 9.2 Pairing Initial Info (0x0137, 64 bytes)
# ---------------------------------------------------------------------------

@dataclass
class PairingInitialInfo(_TwoBytesMessage):
    """Pairing Initial Info (Standard 9.2): T-node public key."""
    t_public_key_x: bytes  # 32 bytes
    t_public_key_y: bytes  # 32 bytes

    DATA_TYPE_INDEX: int = 0x0137
    BYTE_LENGTH: int = 64


# ---------------------------------------------------------------------------
# 9.2 T-Node Confirmation Code (0x0138, 16 bytes)
# ---------------------------------------------------------------------------

@dataclass
class TNodeConfirmCode(_BytesMessage):
    """T-node confirmation code (Standard 9.2)."""
    confirm_code: bytes  # 16 bytes

    DATA_TYPE_INDEX: int = 0x0138
    BYTE_LENGTH: int = 16


# ---------------------------------------------------------------------------
# 9.2 Ra Message (0x0139, 16 bytes)
# ---------------------------------------------------------------------------

@dataclass
class RaMessage(_BytesMessage):
    """Ra random number message (Standard 9.2)."""
    ra: bytes  # 16 bytes

    DATA_TYPE_INDEX: int = 0x0139
    BYTE_LENGTH: int = 16


# ---------------------------------------------------------------------------
# 9.2 Rb Message (0x013A, 16 bytes)
# ---------------------------------------------------------------------------

@dataclass
class RbMessage(_BytesMessage):
    """Rb random number message (Standard 9.2)."""
    rb: bytes  # 16 bytes

    DATA_TYPE_INDEX: int = 0x013A
    BYTE_LENGTH: int = 16


# ---------------------------------------------------------------------------
# 9.2 G-Node Confirmation Code + Random (0x013B, 32 bytes)
# ---------------------------------------------------------------------------

@dataclass
class GNodeConfirmCodeWithRandom(_TwoBytesMessage):
    """G-node confirmation code with random value (Standard 9.2)."""
    confirm_code: bytes  # 16 bytes
    ra: bytes            # 16 bytes

    DATA_TYPE_INDEX: int = 0x013B
    BYTE_LENGTH: int = 32


# ---------------------------------------------------------------------------
# 9.2 T-Node Confirmation Code + Random (0x013C, 32 bytes)
# ---------------------------------------------------------------------------

@dataclass
class TNodeConfirmCodeWithRandom(_TwoBytesMessage):
    """T-node confirmation code with random value (Standard 9.2)."""
    confirm_code: bytes  # 16 bytes
    rb: bytes            # 16 bytes

    DATA_TYPE_INDEX: int = 0x013C
    BYTE_LENGTH: int = 32


# ---------------------------------------------------------------------------
# 9.2 G-Node Confirmation Code (0x013F, 16 bytes)
# ---------------------------------------------------------------------------

@dataclass
class GNodeConfirmCode(_BytesMessage):
    """G-node confirmation code (Standard 9.2)."""
    confirm_code: bytes  # 16 bytes

    DATA_TYPE_INDEX: int = 0x013F
    BYTE_LENGTH: int = 16


# ---------------------------------------------------------------------------
# 9.2 G-Node DH Key Verification (0x0141, 16 bytes)
# ---------------------------------------------------------------------------

@dataclass
class GNodeDHKeyVerify(_BytesMessage):
    """G-node DH key verification code (Standard 9.2)."""
    verify_code: bytes  # 16 bytes

    DATA_TYPE_INDEX: int = 0x0141
    BYTE_LENGTH: int = 16


# ---------------------------------------------------------------------------
# 9.2 T-Node DH Key Verification (0x0142, 16 bytes)
# ---------------------------------------------------------------------------

@dataclass
class TNodeDHKeyVerify(_BytesMessage):
    """T-node DH key verification code (Standard 9.2)."""
    verify_code: bytes  # 16 bytes

    DATA_TYPE_INDEX: int = 0x0142
    BYTE_LENGTH: int = 16


# ---------------------------------------------------------------------------
# 9.2 Pairing Failure (0x0147, 1 byte)
# ---------------------------------------------------------------------------

@dataclass
class PairingFailure:
    """Pairing Failure (Standard 9.2, Table 68).

    reason values 0x01-0x0C:
      0x01 Passkey entry failed       0x02 OOB not available
      0x03 Authentication reqs        0x04 Confirm value failed
      0x05 Pairing not supported      0x06 Encryption key size insufficient
      0x07 Command not supported      0x08 Unspecified pairing failure
      0x09 Repeated attempts          0x0A Invalid parameters
      0x0B DHKey check failed         0x0C Numeric comparison failed
    """
    reason: int  # 0x01-0x0C

    DATA_TYPE_INDEX: int = 0x0147
    BYTE_LENGTH: int = 1

    def pack(self) -> bytes:
        return struct.pack("B", self.reason & 0xFF)

    @classmethod
    def unpack(cls, data: bytes) -> PairingFailure:
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data: expected {cls.BYTE_LENGTH} bytes")
        return cls(reason=struct.unpack("B", data[:1])[0])


# ---------------------------------------------------------------------------
# 9.2 Rg Message (0x0148, 64 bytes)
# ---------------------------------------------------------------------------

@dataclass
class RgMessage(_TwoBytesMessage):
    """Rg random number message (Standard 9.2)."""
    rg_x: bytes  # 32 bytes
    rg_y: bytes  # 32 bytes

    DATA_TYPE_INDEX: int = 0x0148
    BYTE_LENGTH: int = 64


# ---------------------------------------------------------------------------
# 9.2 Rt Message (0x0149, 64 bytes)
# ---------------------------------------------------------------------------

@dataclass
class RtMessage(_TwoBytesMessage):
    """Rt random number message (Standard 9.2)."""
    rt_x: bytes  # 32 bytes
    rt_y: bytes  # 32 bytes

    DATA_TYPE_INDEX: int = 0x0149
    BYTE_LENGTH: int = 64


# ---------------------------------------------------------------------------
# 9.3.3 Security Info Distribution — G-Node Identity Resolving Key (0x0143, 18 bytes)
# ---------------------------------------------------------------------------

class ResolutionAlgorithm:
    """Address resolution algorithm enumeration (Standard 9.3.3)."""
    HMAC_SM3 = 0x01
    AES_CMAC_128 = 0x02


class AddrType:
    """MAC layer address type (Standard 9.3.3)."""
    UNION_ALLOCATED = 0x00
    THIRD_PARTY_LOCAL = 0x02
    UNION_RESERVED = 0x05
    PRIVATE = 0x06


@dataclass
class GNodeIRK:
    """G-node Identity Resolving Key info (Standard 9.3.3)."""
    resolution_algorithm: int  # 1 byte
    irk: bytes                 # 16 bytes (128 bit)
    irk_id: int                # 1 byte

    DATA_TYPE_INDEX: int = 0x0143
    BYTE_LENGTH: int = 18

    def pack(self) -> bytes:
        if len(self.irk) != 16:
            raise ValueError("IRK length must be 16 bytes")
        return struct.pack("B", self.resolution_algorithm) + self.irk + struct.pack("B", self.irk_id)

    @classmethod
    def unpack(cls, data: bytes) -> GNodeIRK:
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data: expected {cls.BYTE_LENGTH} bytes")
        return cls(
            resolution_algorithm=data[0],
            irk=bytes(data[1:17]),
            irk_id=data[17],
        )


# ---------------------------------------------------------------------------
# 9.3.3 Security Info Distribution — T-Node Identity Resolving Key (0x0144, 18 bytes)
# ---------------------------------------------------------------------------

@dataclass
class TNodeIRK:
    """T-node Identity Resolving Key info (Standard 9.3.3)."""
    resolution_algorithm: int
    irk: bytes  # 16 bytes
    irk_id: int

    DATA_TYPE_INDEX: int = 0x0144
    BYTE_LENGTH: int = 18

    def pack(self) -> bytes:
        if len(self.irk) != 16:
            raise ValueError("IRK length must be 16 bytes")
        return struct.pack("B", self.resolution_algorithm) + self.irk + struct.pack("B", self.irk_id)

    @classmethod
    def unpack(cls, data: bytes) -> TNodeIRK:
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data: expected {cls.BYTE_LENGTH} bytes")
        return cls(
            resolution_algorithm=data[0],
            irk=bytes(data[1:17]),
            irk_id=data[17],
        )


# ---------------------------------------------------------------------------
# 9.3.3 Security Info Distribution — G-Node MAC Address (0x0145, 7 bytes)
# ---------------------------------------------------------------------------

@dataclass
class GNodeAddress:
    """G-node MAC layer address info (Standard 9.3.3)."""
    addr_type: int   # 1 byte
    addr: bytes      # 6 bytes (48 bit)

    DATA_TYPE_INDEX: int = 0x0145
    BYTE_LENGTH: int = 7

    def pack(self) -> bytes:
        if len(self.addr) != 6:
            raise ValueError("Address length must be 6 bytes")
        return struct.pack("B", self.addr_type) + self.addr

    @classmethod
    def unpack(cls, data: bytes) -> GNodeAddress:
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data: expected {cls.BYTE_LENGTH} bytes")
        return cls(addr_type=data[0], addr=bytes(data[1:7]))


# ---------------------------------------------------------------------------
# 9.3.3 Security Info Distribution — T-Node MAC Address (0x0146, 7 bytes)
# ---------------------------------------------------------------------------

@dataclass
class TNodeAddress:
    """T-node MAC layer address info (Standard 9.3.3)."""
    addr_type: int
    addr: bytes  # 6 bytes

    DATA_TYPE_INDEX: int = 0x0146
    BYTE_LENGTH: int = 7

    def pack(self) -> bytes:
        if len(self.addr) != 6:
            raise ValueError("Address length must be 6 bytes")
        return struct.pack("B", self.addr_type) + self.addr

    @classmethod
    def unpack(cls, data: bytes) -> TNodeAddress:
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data: expected {cls.BYTE_LENGTH} bytes")
        return cls(addr_type=data[0], addr=bytes(data[1:7]))


# ---------------------------------------------------------------------------
# 9.3.2 Multicast Security Algorithm Indication (0x0148, 19 bytes)
# Note: shares data_type_index with RgMessage; disambiguated by protocol state machine
# ---------------------------------------------------------------------------

@dataclass
class MulticastAlgorithmConfig:
    """Multicast security algorithm indication message (Standard 9.3.2)."""
    rand: bytes               # 16 bytes (128 bit)
    kdf_type: int             # 1 byte
    encryption_algo: int      # 1 byte
    integrity_algo: int       # 1 byte

    DATA_TYPE_INDEX: int = 0x0148
    BYTE_LENGTH: int = 19

    def pack(self) -> bytes:
        if len(self.rand) != 16:
            raise ValueError("RAND length must be 16 bytes")
        return self.rand + struct.pack("BBB", self.kdf_type,
                                       self.encryption_algo,
                                       self.integrity_algo)

    @classmethod
    def unpack(cls, data: bytes) -> MulticastAlgorithmConfig:
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data: expected {cls.BYTE_LENGTH} bytes")
        return cls(
            rand=bytes(data[:16]),
            kdf_type=data[16],
            encryption_algo=data[17],
            integrity_algo=data[18],
        )


# ---------------------------------------------------------------------------
# 9.3.2 Multicast Key Configuration (0x0149, 16 bytes)
# Note: shares data_type_index with RtMessage; disambiguated by protocol state machine
# ---------------------------------------------------------------------------

@dataclass
class MulticastKeyConfig:
    """Multicast key configuration message (Standard 9.3.2)."""
    c: bytes  # 16 bytes (C = Kg XOR GK)

    DATA_TYPE_INDEX: int = 0x0149
    BYTE_LENGTH: int = 16

    def pack(self) -> bytes:
        if len(self.c) != 16:
            raise ValueError("C length must be 16 bytes")
        return self.c

    @classmethod
    def unpack(cls, data: bytes) -> MulticastKeyConfig:
        if len(data) < cls.BYTE_LENGTH:
            raise ValueError(f"Insufficient data: expected {cls.BYTE_LENGTH} bytes")
        return cls(c=bytes(data[:16]))
