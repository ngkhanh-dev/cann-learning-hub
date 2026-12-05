#!/usr/bin/env python3
"""
RSA Key Pair Generation Script

Run once on the server to generate an RSA-2048 key pair:
  - private.pem → Keep on the server for password decryption (never share externally)
  - public.pem  → Copy to your personal PC for password encryption

Usage:
    python3 generate_key.py

Dependencies:
    pip install pycryptodome
"""

from Crypto.PublicKey import RSA
import os

PRIVATE_KEY_PATH = "private.pem"
PUBLIC_KEY_PATH = "public.pem"


def generate_keys():
    if os.path.exists(PRIVATE_KEY_PATH) and os.path.exists(PUBLIC_KEY_PATH):
        print(f"Key files already exist: {PRIVATE_KEY_PATH}, {PUBLIC_KEY_PATH}")
        print("To regenerate, please delete the existing files first.")
        return

    key = RSA.generate(2048)

    private_key = key.export_key()
    with open(PRIVATE_KEY_PATH, "wb") as f:
        f.write(private_key)
    os.chmod(PRIVATE_KEY_PATH, 0o600)
    public_key = key.publickey().export_key()
    with open(PUBLIC_KEY_PATH, "wb") as f:
        f.write(public_key)

    print("=" * 60)
    print("RSA-2048 key pair generated")
    print("=" * 60)
    print(f"\nPrivate key saved to: {PRIVATE_KEY_PATH}  (Keep on the server only; never share externally)")
    print(f"Public key saved to: {PUBLIC_KEY_PATH}  (Copy to your personal PC for encryption)")
    print(f"\nPublic key content (you may also copy the content below directly to your PC):\n")
    print(public_key.decode())


if __name__ == "__main__":
    generate_keys()
