"""Persist login cookies without storing passwords or RSA ciphertext."""

import ctypes
import json
import os
import stat
import tempfile
from pathlib import Path


DEFAULT_SESSION_FILE = Path.home() / ".cannjudge" / "session.json"
DPAPI_PREFIX = b"CANNJUDGE-DPAPI\0"


def _dpapi(data: bytes, decrypt: bool = False) -> bytes:
    """Use Windows account-bound encryption; never fall back to plaintext."""
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    function = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    function.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p,
                        ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p,
                        wintypes.DWORD, ctypes.POINTER(Blob)]
    function.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    buffer = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source = Blob(len(data), buffer)
    target = Blob()
    if not function(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target)):
        raise OSError("Unable to protect or read the login session using the current Windows account")
    try:
        return ctypes.string_at(target.data, target.size)
    finally:
        kernel32.LocalFree(target.data)


def save_session(path: Path, data: dict):
    """Write atomically: POSIX mode 0600; Windows DPAPI ciphertext."""
    payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
    if os.name == "nt":
        payload = DPAPI_PREFIX + _dpapi(payload)
    path = Path(path).expanduser()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Session file must not be a symbolic link")
    fd, temporary = tempfile.mkstemp(prefix=".session-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_session(path: Path) -> dict:
    path = Path(path).expanduser()
    if path.is_symlink():
        raise ValueError("Session file must not be a symbolic link")
    with path.open("rb") as stream:
        if os.name != "nt":
            metadata = os.fstat(stream.fileno())
            if metadata.st_uid != os.getuid() or stat.S_IMODE(metadata.st_mode) & 0o077:
                raise ValueError("Session file must be owned by the current user with mode 600; please log in again")
        payload = stream.read()
    if os.name == "nt":
        if not payload.startswith(DPAPI_PREFIX):
            raise ValueError("Windows session must be encrypted with the current account; please log in again")
        payload = _dpapi(payload[len(DPAPI_PREFIX):], decrypt=True)
    elif payload.startswith(DPAPI_PREFIX):
        raise ValueError("Windows sessions cannot be reused across platforms; please log in again on this machine")
    return json.loads(payload)
