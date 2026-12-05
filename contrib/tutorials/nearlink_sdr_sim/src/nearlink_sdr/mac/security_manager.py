"""Security Procedure Integration Manager -- TXS-10002-2025 Standard 9.2-9.4.

Integrates pairing signaling (security.py), cryptographic primitives (crypto.py),
and link management into an end-to-end security workflow:
- Pairing state machine (PairingManager): drives pairing signaling exchange and key agreement
- Frame encryption context (FrameCryptoContext): manages payload_count and AES-CCM encryption/decryption
- ECDH key exchange (P-256): generates key pairs and shared secrets
"""

from __future__ import annotations

__all__ = [
    "ECDHKeyPair",
    "FrameCryptoContext",
    "PairingFailureReason",
    "PairingManager",
    "PairingState",
    "run_pairing_procedure",
]


import logging
import os
from dataclasses import dataclass, field
from enum import IntEnum, auto

from nearlink_sdr.mac.crypto import (
    AuthMethod,
    KdfType,
    aes_ccm_decrypt,
    aes_ccm_encrypt,
    build_ccm_nonce_async,
    compute_iv,
    derive_link_key,
    derive_session_key,
    generate_confirm_code,
)
from nearlink_sdr.mac.security import (
    GNodeConfirmCode,
    PairingConfirm,
    PairingFailure,
    PairingInitialInfo,
    PairingInitiate,
    PairingRequest,
    PairingResponse,
    RaMessage,
    RbMessage,
    TNodeConfirmCode,
)

log = logging.getLogger(__name__)


# ── Pairing States ──


class PairingState(IntEnum):
    """Pairing procedure states."""
    IDLE = 0
    INITIATED = auto()
    REQUEST_SENT = auto()
    RESPONSE_SENT = auto()
    CONFIRM_SENT = auto()
    PUBLIC_KEY_EXCHANGED = auto()
    CONFIRM_CODE_SENT = auto()
    COMPLETED = auto()
    FAILED = auto()


class PairingFailureReason(IntEnum):
    """Pairing failure reasons (Standard 9.2)."""
    PASSKEY_ENTRY_FAILED = 0x01
    OOB_NOT_AVAILABLE = 0x02
    AUTHENTICATION_REQUIREMENTS = 0x03
    CONFIRM_VALUE_FAILED = 0x04
    PAIRING_NOT_SUPPORTED = 0x05
    ENCRYPTION_KEY_SIZE = 0x06
    COMMAND_NOT_SUPPORTED = 0x07
    UNSPECIFIED_REASON = 0x08
    REPEATED_ATTEMPTS = 0x09
    INVALID_PARAMETERS = 0x0A
    DHKEY_CHECK_FAILED = 0x0B
    NUMERIC_COMPARISON_FAILED = 0x0C


# ── ECDH P-256 Key Exchange ──


@dataclass
class ECDHKeyPair:
    """P-256 elliptic curve key pair."""
    private_key_bytes: bytes = b""
    public_key_x: bytes = b""
    public_key_y: bytes = b""

    @classmethod
    def generate(cls) -> ECDHKeyPair:
        """Generate a P-256 key pair."""
        from cryptography.hazmat.primitives.asymmetric.ec import (
            SECP256R1,
            generate_private_key,
        )
        from cryptography.hazmat.primitives.serialization import (
            Encoding,
            NoEncryption,
            PrivateFormat,
            PublicFormat,
        )

        private_key = generate_private_key(SECP256R1())
        private_bytes = private_key.private_bytes(
            Encoding.DER, PrivateFormat.PKCS8, NoEncryption(),
        )
        public_bytes = private_key.public_key().public_bytes(
            Encoding.X962, PublicFormat.UncompressedPoint,
        )
        # X962 uncompressed: 0x04 || X(32B) || Y(32B)
        pub_x = public_bytes[1:33]
        pub_y = public_bytes[33:65]
        return cls(
            private_key_bytes=private_bytes,
            public_key_x=pub_x,
            public_key_y=pub_y,
        )

    def compute_shared_secret(self, peer_pub_x: bytes, peer_pub_y: bytes) -> bytes:
        """Compute ECDH shared secret.

        :returns: Shared secret (32 bytes).
        """
        from cryptography.hazmat.primitives.asymmetric.ec import (
            ECDH,
            SECP256R1,
            EllipticCurvePublicKey,
        )
        from cryptography.hazmat.primitives.serialization import (
            load_der_private_key,
        )

        private_key = load_der_private_key(self.private_key_bytes, password=None)
        # Construct peer public key
        peer_pub_bytes = b"\x04" + peer_pub_x + peer_pub_y
        peer_public_key = EllipticCurvePublicKey.from_encoded_point(
            SECP256R1(), peer_pub_bytes,
        )
        shared_key = private_key.exchange(ECDH(), peer_public_key)
        return shared_key


# ── Pairing Manager ──


@dataclass
class PairingManager:
    """Pairing procedure state machine (Standard 9.2).

    Drives pairing signaling exchange between G-node and T-node to complete:
    1. Pairing initiation / request / response
    2. ECDH public key exchange
    3. Mutual confirmation code verification
    4. Link key derivation
    5. Session key derivation

    :ivar is_g_node: Whether the local node is a G-node.
    :ivar kdf_type: Key derivation function type.
    :ivar auth_method: Authentication method.
    :ivar max_key_length: Maximum key length (bytes).
    """
    is_g_node: bool = True
    kdf_type: KdfType = KdfType.AES_CMAC
    auth_method: AuthMethod = AuthMethod.NUMERIC_COMPARISON
    max_key_length: int = 16
    local_address: bytes = b"\x00" * 6
    peer_address: bytes = b"\x00" * 6

    # State
    state: PairingState = PairingState.IDLE
    failure_reason: PairingFailureReason | None = None

    # Key material
    local_keypair: ECDHKeyPair = field(default_factory=ECDHKeyPair)
    peer_pub_x: bytes = b""
    peer_pub_y: bytes = b""
    local_random: bytes = b""
    peer_random: bytes = b""
    dh_key: bytes = b""
    link_key: bytes = b""
    session_key: bytes = b""
    integrity_key: bytes | None = None

    # Signaling history
    _outgoing: list[object] = field(default_factory=list)

    def start_pairing(self) -> list[object]:
        """Initiate pairing and return the list of outgoing signaling messages.

        G-node sends: PairingInitiate -> PairingRequest
        T-node sends: (waits for G-node initiation)
        """
        self.state = PairingState.IDLE
        self._outgoing.clear()

        # Generate local key pair
        self.local_keypair = ECDHKeyPair.generate()
        # Generate local random number
        self.local_random = os.urandom(16)

        if self.is_g_node:
            initiate = PairingInitiate(auth_request=0x01)
            request = PairingRequest(
                io_capability=0x03,
                oob_data_flag=0,
                auth_request=0x01,
                max_key_length=self.max_key_length,
                security_dist_info=0x01,
                crypto_capability=b"\x01\x00\x00\x00",
                psk_indication=0,
            )
            self._outgoing.extend([initiate, request])
            self.state = PairingState.REQUEST_SENT
        else:
            # T-node waits to receive
            self.state = PairingState.INITIATED

        return list(self._outgoing)

    def process_message(self, msg: object) -> list[object]:
        """Process received pairing signaling and return outgoing response messages."""
        responses: list[object] = []

        if isinstance(msg, PairingInitiate):
            responses = self._handle_initiate(msg)
        elif isinstance(msg, PairingRequest):
            responses = self._handle_request(msg)
        elif isinstance(msg, PairingResponse):
            responses = self._handle_response(msg)
        elif isinstance(msg, PairingConfirm):
            responses = self._handle_confirm(msg)
        elif isinstance(msg, PairingInitialInfo):
            responses = self._handle_initial_info(msg)
        elif isinstance(msg, RaMessage):
            responses = self._handle_ra(msg)
        elif isinstance(msg, RbMessage):
            responses = self._handle_rb(msg)
        elif isinstance(msg, TNodeConfirmCode):
            responses = self._handle_t_confirm(msg)
        elif isinstance(msg, GNodeConfirmCode):
            responses = self._handle_g_confirm(msg)
        elif isinstance(msg, PairingFailure):
            self.state = PairingState.FAILED
            self.failure_reason = PairingFailureReason(msg.reason)
            log.warning("Pairing failed: %s", self.failure_reason.name)

        self._outgoing.extend(responses)
        return responses

    def _handle_initiate(self, msg: PairingInitiate) -> list[object]:
        if not self.is_g_node:
            self.state = PairingState.INITIATED
        return []

    def _handle_request(self, msg: PairingRequest) -> list[object]:
        if not self.is_g_node:
            # T-node: respond to pairing request
            response = PairingResponse(
                io_capability=0x03,
                oob_data_flag=0,
                auth_request=0x01,
                max_key_length=self.max_key_length,
                security_dist_info=0x01,
                crypto_capability=b"\x01\x00\x00\x00",
                psk_indication=0,
            )
            self.state = PairingState.RESPONSE_SENT
            return [response]
        return []

    def _handle_response(self, msg: PairingResponse) -> list[object]:
        if self.is_g_node:
            # G-node: send PairingConfirm (including public key)
            confirm = PairingConfirm(
                key_length=self.max_key_length,
                auth_method=int(self.auth_method),
                crypto_algorithm=b"\x01\x00\x00\x00",
                g_public_key_x=self.local_keypair.public_key_x,
                g_public_key_y=self.local_keypair.public_key_y,
            )
            self.state = PairingState.CONFIRM_SENT
            return [confirm]
        return []

    def _handle_confirm(self, msg: PairingConfirm) -> list[object]:
        if not self.is_g_node:
            # T-node: store G public key, send T public key
            self.peer_pub_x = msg.g_public_key_x
            self.peer_pub_y = msg.g_public_key_y
            initial_info = PairingInitialInfo(
                t_public_key_x=self.local_keypair.public_key_x,
                t_public_key_y=self.local_keypair.public_key_y,
            )
            self.state = PairingState.PUBLIC_KEY_EXCHANGED
            return [initial_info]
        return []

    def _handle_initial_info(self, msg: PairingInitialInfo) -> list[object]:
        if self.is_g_node:
            # G-node: store T public key, compute DH Key, send Ra
            self.peer_pub_x = msg.t_public_key_x
            self.peer_pub_y = msg.t_public_key_y
            self._compute_dh_key()
            ra = RaMessage(ra=self.local_random)
            self.state = PairingState.PUBLIC_KEY_EXCHANGED
            return [ra]
        return []

    def _handle_ra(self, msg: RaMessage) -> list[object]:
        if not self.is_g_node:
            # T-node: store Ra, compute DH Key, send Rb
            self.peer_random = msg.ra
            self._compute_dh_key()
            rb = RbMessage(rb=self.local_random)
            return [rb]
        return []

    def _handle_rb(self, msg: RbMessage) -> list[object]:
        if self.is_g_node:
            # G-node: store Rb, generate and send confirmation code
            self.peer_random = msg.rb
            confirm_code = self._generate_confirm_code()
            g_confirm = GNodeConfirmCode(confirm_code=confirm_code)
            self.state = PairingState.CONFIRM_CODE_SENT
            return [g_confirm]
        return []

    def _handle_t_confirm(self, msg: TNodeConfirmCode) -> list[object]:
        if self.is_g_node:
            # G-node: verify T confirmation code
            expected = self._generate_peer_confirm_code()
            if msg.confirm_code == expected:
                self._derive_keys()
                self.state = PairingState.COMPLETED
                log.info("Pairing completed (G-node)")
            else:
                self.state = PairingState.FAILED
                self.failure_reason = PairingFailureReason.CONFIRM_VALUE_FAILED
                return [PairingFailure(reason=0x04)]
        return []

    def _handle_g_confirm(self, msg: GNodeConfirmCode) -> list[object]:
        if not self.is_g_node:
            # T-node: verify G confirmation code, send T confirmation code
            expected = self._generate_peer_confirm_code()
            if msg.confirm_code == expected:
                confirm_code = self._generate_confirm_code()
                t_confirm = TNodeConfirmCode(confirm_code=confirm_code)
                self._derive_keys()
                self.state = PairingState.COMPLETED
                log.info("Pairing completed (T-node)")
                return [t_confirm]
            else:
                self.state = PairingState.FAILED
                self.failure_reason = PairingFailureReason.CONFIRM_VALUE_FAILED
                return [PairingFailure(reason=0x04)]
        return []

    def _compute_dh_key(self) -> None:
        """Compute ECDH shared secret."""
        self.dh_key = self.local_keypair.compute_shared_secret(
            self.peer_pub_x, self.peer_pub_y,
        )

    def _generate_confirm_code(self) -> bytes:
        """Generate local confirmation code."""
        if self.is_g_node:
            g_pub = self.local_keypair.public_key_x + self.local_keypair.public_key_y
            t_pub = self.peer_pub_x + self.peer_pub_y
        else:
            g_pub = self.peer_pub_x + self.peer_pub_y
            t_pub = self.local_keypair.public_key_x + self.local_keypair.public_key_y

        return generate_confirm_code(
            self.kdf_type,
            self.auth_method,
            self.local_random,
            g_pub,
            t_pub,
        )

    def _generate_peer_confirm_code(self) -> bytes:
        """Generate peer confirmation code (for verification)."""
        if self.is_g_node:
            g_pub = self.local_keypair.public_key_x + self.local_keypair.public_key_y
            t_pub = self.peer_pub_x + self.peer_pub_y
        else:
            g_pub = self.peer_pub_x + self.peer_pub_y
            t_pub = self.local_keypair.public_key_x + self.local_keypair.public_key_y

        return generate_confirm_code(
            self.kdf_type,
            self.auth_method,
            self.peer_random,
            g_pub,
            t_pub,
        )

    def _derive_keys(self) -> None:
        """Derive link key and session key from DH Key."""
        ra = self.local_random if self.is_g_node else self.peer_random
        rb = self.peer_random if self.is_g_node else self.local_random
        g_addr = self.local_address if self.is_g_node else self.peer_address
        t_addr = self.peer_address if self.is_g_node else self.local_address

        self.link_key = derive_link_key(
            self.kdf_type, self.dh_key, ra, rb, g_addr, t_addr,
        )

        # Deterministically generate diversifiers: take first 8 bytes of Ra and Rb
        g_div = ra[:8]
        t_div = rb[:8]
        self.session_key, self.integrity_key = derive_session_key(
            self.kdf_type, self.link_key, g_div, t_div,
            use_authenticated=True,
        )

    @property
    def is_paired(self) -> bool:
        return self.state == PairingState.COMPLETED


# ── Frame Encryption Context ──


@dataclass
class FrameCryptoContext:
    """Frame-level AES-CCM encryption and decryption context.

    Manages monotonically increasing payload_count and nonce construction,
    providing encryption/decryption services for MAC frames.

    :ivar session_key: Session key (16 bytes).
    :ivar iv_base: Initialization vector base (8 bytes).
    :ivar direction: Transmission direction (0=G->T, 1=T->G).
    :ivar mic_len: MIC length (bytes, 4/8/12/16).
    :ivar frame_type: Frame type (for IV computation).
    :ivar link_id: Link identifier (for IV computation).
    """
    session_key: bytes = b"\x00" * 16
    iv_base: bytes = b"\x00" * 8
    direction: int = 0
    mic_len: int = 4
    frame_type: int = 2
    link_id: int = 0

    _tx_payload_count: int = 0
    _rx_payload_count: int = 0

    @property
    def tx_count(self) -> int:
        return self._tx_payload_count

    @property
    def rx_count(self) -> int:
        return self._rx_payload_count

    def _build_nonce(self, payload_count: int, data_length: int) -> bytes:
        """Construct CCM nonce (13 bytes).

        build_ccm_nonce_async returns a 16-byte B0 block:
        flag(1B) | nonce(13B) | data_length(2B)
        AESCCM requires the 13-byte nonce portion.
        """
        iv = compute_iv(self.iv_base, self.link_id, self.frame_type)
        b0_block = build_ccm_nonce_async(
            payload_count=payload_count,
            direction=self.direction,
            iv_base=iv,
            data_length=data_length,
        )
        return b0_block[1:14]

    def encrypt(self, plaintext: bytes, aad: bytes = b"") -> tuple[bytes, bytes]:
        """Encrypt a frame of data and automatically increment payload_count.

        :param plaintext: Plaintext data.
        :param aad: Additional authenticated data (not encrypted, integrity-protected).

        :returns: (ciphertext, MIC).
        """
        nonce = self._build_nonce(self._tx_payload_count, len(plaintext))
        ciphertext, mic = aes_ccm_encrypt(
            self.session_key, nonce, plaintext, aad, self.mic_len,
        )
        self._tx_payload_count += 1
        return ciphertext, mic

    def decrypt(self, ciphertext: bytes, mic: bytes, aad: bytes = b"") -> bytes:
        """Decrypt a frame of data and automatically increment payload_count.

        :param ciphertext: Ciphertext data.
        :param mic: Message integrity code.
        :param aad: Additional authenticated data.

        :returns: Decrypted plaintext.
        """
        nonce = self._build_nonce(self._rx_payload_count, len(ciphertext))
        plaintext = aes_ccm_decrypt(
            self.session_key, nonce, ciphertext, mic, aad, self.mic_len,
        )
        self._rx_payload_count += 1
        return plaintext

    def reset_counters(self) -> None:
        """Reset payload counters."""
        self._tx_payload_count = 0
        self._rx_payload_count = 0


# ── End-to-End Pairing Procedure (Simulation/Testing) ──


def run_pairing_procedure(
    g_address: bytes = b"\x01\x02\x03\x04\x05\x06",
    t_address: bytes = b"\x0A\x0B\x0C\x0D\x0E\x0F",
    kdf_type: KdfType = KdfType.AES_CMAC,
    auth_method: AuthMethod = AuthMethod.NUMERIC_COMPARISON,
) -> tuple[PairingManager, PairingManager]:
    """Execute a complete end-to-end pairing procedure.

    Simulates pairing signaling exchange between a G-node and a T-node to
    complete key exchange and session key derivation.

    :returns: (G-node manager, T-node manager).
    """
    g_mgr = PairingManager(
        is_g_node=True,
        kdf_type=kdf_type,
        auth_method=auth_method,
        local_address=g_address,
        peer_address=t_address,
    )
    t_mgr = PairingManager(
        is_g_node=False,
        kdf_type=kdf_type,
        auth_method=auth_method,
        local_address=t_address,
        peer_address=g_address,
    )

    # G-node initiates
    g_msgs = g_mgr.start_pairing()
    # T-node also prepares its key pair
    t_mgr.start_pairing()

    # Messages generated by G go to T; messages generated by T go to G
    # Track message origin using (source, msg) tuples
    pending: list[tuple[str, object]] = [("g", m) for m in g_msgs]
    max_rounds = 20

    for _ in range(max_rounds):
        if not pending:
            break

        next_pending: list[tuple[str, object]] = []
        for source, msg in pending:
            if source == "g":
                # Messages sent by G are processed by T
                responses = t_mgr.process_message(msg)
                next_pending.extend(("t", r) for r in responses)
            else:
                # Messages sent by T are processed by G
                responses = g_mgr.process_message(msg)
                next_pending.extend(("g", r) for r in responses)

        pending = next_pending

        if (g_mgr.state == PairingState.COMPLETED
                and t_mgr.state == PairingState.COMPLETED):
            break

    return g_mgr, t_mgr
